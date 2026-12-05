"""Recover pre-BF16 FP32 Memory Encoder references from frozen causal tensors.

This runs only the original PyTorch Memory Encoder on the already captured F0-F7
inputs. It does not rerun image/video inference. The generated raw references are
checked against the legacy ONNX graphs and against the original causal BF16 bank.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
SM = WORKSPACE / "pc" / "structured_memory"
for path in (HERE, SM, WORKSPACE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import p0_smr_trace as p0  # noqa: E402
from export_b1 import np_metrics, sha256, write_json  # noqa: E402

REF = ROOT / "artifacts/phase_c_video/reference"
OUT = ROOT / "results/phase_c/video/memory_encoder_fp32_reference.json"


def bf16_round(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float32)
    bits = value.view(np.uint32).copy()
    bits += np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    bits &= np.uint32(0xFFFF0000)
    return bits.view(np.float32)


def main():
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    predictor = p0.build_predictor("topk").eval()
    device = next(predictor.parameters()).device
    records = []
    for frame in range(8):
        fn = f"F{frame:02d}"
        source = REF / fn
        if frame == 0:
            pix = np.load(source / "fpn2.npy", allow_pickle=False)
        else:
            curr = np.load(source / "curr.npy", allow_pickle=False)
            if curr.shape != (4096, 1, 256):
                raise RuntimeError(f"Unexpected {fn} curr shape: {curr.shape}")
            pix = np.ascontiguousarray(curr[:, 0, :].T.reshape(1, 256, 64, 64))
        mask = np.load(source / "mask_logits.npy", allow_pickle=False)
        score = np.load(source / "object_score_logits.npy", allow_pickle=False)
        current = torch.from_numpy(pix).to(device).flatten(2).permute(2, 0, 1).contiguous()
        with torch.inference_mode():
            features, _ = predictor._encode_new_memory(
                [current], [(64, 64)], torch.from_numpy(mask).to(device),
                torch.from_numpy(score).to(device), is_mask_from_pts=(frame == 0),
            )
        raw = features.detach().float().cpu().numpy()
        causal = np.load(REF / f"{fn}_memory_encoder_o0.npy", allow_pickle=False)
        rounded = bf16_round(raw)
        storage_exact = bool(np.array_equal(rounded, causal))
        if not storage_exact:
            diff = np.abs(rounded - causal)
            raise RuntimeError(f"{fn} recovered FP32 reference does not reproduce causal BF16 bank: {diff.max()}")
        model = WORKSPACE / f"pc/outputs/onnx/memenc_{'binarize' if frame == 0 else 'sigmoid'}.onnx"
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        got = session.run(["maskmem_features"], {
            "pix_feat": pix, "pred_masks_high_res": mask, "object_score_logits": score,
        })[0]
        ort_check = np_metrics(got, raw)
        if not ort_check["pass"]:
            raise RuntimeError(f"{fn} legacy Memory Encoder ONNX mismatch: {ort_check}")
        target = source / "memory_encoder_fp32.npy"
        np.save(target, raw)
        records.append({
            "frame": frame, "shape": list(raw.shape), "raw_reference": str(target.relative_to(ROOT)).replace("\\", "/"),
            "raw_reference_sha256": sha256(target), "causal_bf16_storage_exact": storage_exact,
            "ort_check": ort_check, "onnx_sha256": sha256(model),
            "reference_stage": "original PyTorch Memory Encoder output before BF16 memory-bank rounding",
        })
        print(f"PHASE_C_MEMORY_REFERENCE {fn} PASS max_ort={ort_check['max_absolute_error']:.9g}", flush=True)
    write_json(OUT, {
        "status": "PASS", "frames": list(range(8)), "records": records,
        "full_video_rerun": False, "frozen_causal_tensors_only": True,
        "all_causal_bf16_storage_exact": True, "all_ort_checks_pass": True,
        "source_reference_manifest_sha256": sha256(REF / "manifest.json"),
    })
    print("PHASE_C_MEMORY_FP32_REFERENCE_PASS frames=8", flush=True)


if __name__ == "__main__":
    main()
