"""Generate two direct FP32 SDPA references for the approved Phase 3 smokes.

Reads the frozen Replay inputs without modifying them. Reference A follows the
original WB explicit QK^T * scale -> softmax -> PV expression. Reference B calls
PyTorch scaled_dot_product_attention on exactly the same tensors.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
MODELS = WORKSPACE / "pc" / "structured_memory" / "gpu_fine_profile" / "dynamic_models"
OUT = HERE / "references"
CASES = ("dynamic_topk_f007_l0", "dynamic_mtp_f007_l1")
SCALE = 0.0625
ATOL = 1e-4
RTOL = 1e-4


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    a = actual.detach().to(device="cpu", dtype=torch.float32).contiguous()
    b = expected.detach().to(device="cpu", dtype=torch.float32).contiguous()
    finite = torch.isfinite(a) & torch.isfinite(b)
    diff = (a - b).abs()
    threshold = ATOL + RTOL * b.abs()
    violations = (diff > threshold) | ~finite
    bad_count = int(violations.sum().item())
    first = None
    if bad_count:
        index = int(violations.reshape(-1).nonzero()[0].item())
        query, dim = divmod(index, b.shape[-1])
        first = {"flat_index": index, "query": query, "dim": dim,
                 "actual": float(a.reshape(-1)[index]), "reference": float(b.reshape(-1)[index]),
                 "abs_diff": float(diff.reshape(-1)[index]),
                 "threshold": float(threshold.reshape(-1)[index])}
    l2 = torch.linalg.vector_norm(diff.reshape(-1)).item()
    ref_l2 = torch.linalg.vector_norm(b.reshape(-1)).item()
    safe_diff = torch.where(finite, diff, torch.full_like(diff, float("inf")))
    max_index = int(safe_diff.reshape(-1).argmax().item())
    max_query, max_dim = divmod(max_index, b.shape[-1])
    return {
        "elements": b.numel(),
        "shape": list(b.shape),
        "dtype": "float32",
        "atol": ATOL,
        "rtol": RTOL,
        "maxabs": float(diff[finite].max().item()) if finite.any() else None,
        "maxabs_index": {"query": max_query, "dim": max_dim},
        "maxrel": float((diff[finite] / b.abs()[finite].clamp_min(1e-12)).max().item()) if finite.any() else None,
        "relative_l2": float(l2 / max(ref_l2, 1e-30)),
        "rmse": float(torch.sqrt(torch.mean(diff[finite] ** 2)).item()) if finite.any() else None,
        "violations": bad_count,
        "violation_ratio": bad_count / b.numel(),
        "nonfinite": int((~finite).sum().item()),
        "first_violation": first,
        "pass": bad_count == 0,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the frozen PC reference run")
    device = torch.device("cuda:0")
    environment = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(device),
        "device_capability": list(torch.cuda.get_device_capability(device)),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "scale": SCALE,
        "layout": "[1,1,N,256] contiguous FP32; saved raw files are [N,256] row-major",
        "reference_a": "torch.matmul(Q, K.transpose(-2,-1)) * 0.0625; torch.softmax(dim=-1); torch.matmul(P,V)",
        "reference_b": "F.scaled_dot_product_attention(Q,K,V,dropout_p=0.0,is_causal=False,scale=0.0625)",
    }
    (OUT / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    rows = []
    stop = False
    for case in CASES:
        src = MODELS / case
        dst = OUT / case
        dst.mkdir(parents=True, exist_ok=True)
        inputs = []
        input_hashes = {}
        for i, expected_tokens in enumerate((4096, None, None)):
            path = src / f"input_{i}.bin"
            array = np.fromfile(path, dtype="<f4")
            if array.size % 256:
                raise RuntimeError(f"Invalid input size: {path}")
            array = array.reshape(-1, 256).copy()
            if expected_tokens is not None and array.shape[0] != expected_tokens:
                raise RuntimeError(f"Unexpected Nq: {array.shape}")
            inputs.append(torch.from_numpy(array).reshape(1, 1, array.shape[0], 256).to(device))
            input_hashes[f"input_{i}.bin"] = {"sha256": sha256(path), "shape": list(array.shape)}
        q, k, v = inputs
        if q.shape[-1] != 256 or k.shape != v.shape or q.shape[0:2] != (1, 1):
            raise RuntimeError(f"Unexpected Q/K/V shapes: {q.shape}, {k.shape}, {v.shape}")
        scores_a = torch.matmul(q, k.transpose(-2, -1)) * SCALE
        probabilities_a = torch.softmax(scores_a, dim=-1)
        ref_a = torch.matmul(probabilities_a, v).contiguous()
        del scores_a, probabilities_a
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as prof:
            ref_b = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False, scale=SCALE).contiguous()
        torch.cuda.synchronize()
        backend_ops = [{"name": event.name, "input_shapes": event.input_shapes}
                       for event in prof.events() if "scaled_dot_product" in event.name or "sdpa" in event.name.lower()]
        a_cpu = ref_a.reshape(4096, 256).cpu()
        b_cpu = ref_b.reshape(4096, 256).cpu()
        a_path = dst / "reference_a_wb.bin"
        b_path = dst / "reference_b_sdpa.bin"
        a_cpu.numpy().astype("<f4", copy=False).tofile(a_path)
        b_cpu.numpy().astype("<f4", copy=False).tofile(b_path)
        comparison = metrics(b_cpu, a_cpu)
        record = {
            "case": case,
            "nq": q.shape[-2],
            "nk_prime": k.shape[-2],
            "head_count": 1,
            "head_dim": 256,
            "scale": SCALE,
            "dropout": 0.0,
            "causal": False,
            "extra_sdpa_mask": False,
            "rope_applied_before_input": True,
            "token_order": "unchanged frozen Replay order",
            "inputs": input_hashes,
            "reference_a": {"path": str(a_path), "sha256": sha256(a_path)},
            "reference_b": {"path": str(b_path), "sha256": sha256(b_path)},
            "b_vs_a": comparison,
            "profiler_backend_ops": backend_ops,
            "final_reference": {"path": str(src / "ref_0.bin"), "sha256": sha256(src / "ref_0.bin")},
            "model_param": {"path": str(src / "model.param"), "sha256": sha256(src / "model.param")},
            "model_bin": {"path": str(src / "model.bin"), "sha256": sha256(src / "model.bin")},
        }
        (dst / "reference_manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        (dst / "reference_b_vs_a.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        rows.append({"case": case, "nq": q.shape[-2], "nk_prime": k.shape[-2], **{k: v for k, v in comparison.items() if k not in ("shape", "first_violation", "maxabs_index")}})
        print(json.dumps({"case": case, "backend_ops": backend_ops, "b_vs_a": comparison}, indent=2), flush=True)
        if not comparison["pass"]:
            stop = True
    with (OUT / "reference_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"cases": len(rows), "all_a_b_within_strict_tolerance": not stop,
               "device_phase_allowed": not stop,
               "note": "A/B PASS is only a reference-consistency gate, not a device result."}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 3 if stop else 0


if __name__ == "__main__":
    raise SystemExit(main())
