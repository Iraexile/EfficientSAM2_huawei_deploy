"""Prepare isolated, fixed-shape ncnn SDPA+output-projection Trace Replay cases.

The Q/K/V and final output come from the original WB_RoPEAttention_ca path.
Only SDPA and output projection are exported for device replay. Token selection,
Q/K/V projections and RoPE are performed and checked on PC, never billed as
measured device stages. No original weight, ONNX, or historical baseline is changed.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import re
import subprocess
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import p0_smr_trace as p0  # noqa: E402
from build_model.window_bypass import apply_rotary_enc_prune  # noqa: E402

OUT = HERE / "dynamic_models"
PNNX = ROOT / "dependencies/pnnx/pnnx-20261020-windows/pnnx.exe"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class AttentionOutProjection(nn.Module):
    def __init__(self, out_proj):
        super().__init__()
        self.out_proj = out_proj

    def forward(self, q, k, v):
        # Export through the same SDPA abstraction used by the Full G0 ncnn graphs.
        # The numerical reference remains the original explicit WB matmul/softmax path.
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        out = out.transpose(1, 2).reshape(1, 4096, 256)
        return self.out_proj(out)


def reshape_shape(line):
    """Translate a fixed ncnn Reshape parameter line to the diagnostic shape manifest."""
    t = line.split()
    params = dict(x.split("=", 1) for x in t[6:] if "=" in x)
    if "6" in params:
        raise RuntimeError("Dynamic expression Reshape needs explicit audit: " + line)
    vals = {int(k): int(float(v)) for k, v in params.items() if k in {"0", "1", "2", "11"}}
    if 11 in vals:
        dims, w, h, d, c = 4, vals[0], vals[1], vals[11], vals[2]
    elif 2 in vals:
        dims, w, h, d, c = 3, vals[0], vals[1], 1, vals[2]
    elif 1 in vals:
        dims, w, h, d, c = 2, vals[0], vals[1], 1, 1
    elif 0 in vals:
        dims, w, h, d, c = 1, vals[0], 1, 1, 1
    else:
        raise RuntimeError("Missing Reshape shape: " + line)
    if min(w, h, d, c) <= 0:
        raise RuntimeError("Dynamic/nonpositive Reshape shape: " + line)
    return f"{t[1]} {dims} {w} {h} {d} {c}"


def derive_case(predictor, cfg, frame, layer):
    source = ROOT / f"pc/structured_memory/p1/layer_io/{cfg}/layerio_f{frame:03d}_l{layer}.npz"
    d = np.load(source, allow_pickle=False)
    q0 = torch.from_numpy(d["q"]).cuda()
    k0 = torch.from_numpy(d["k"]).cuda()
    v0 = torch.from_numpy(d["v"]).cuda()
    saved = torch.from_numpy(d["out"]).cuda()
    mask = torch.from_numpy(d["mem_mask"]).cuda()
    num_excl = int(d["num_k_exclude_rope"])
    mod = predictor.memory_attention.layers[layer].cross_attn_image
    n_k = int(k0.shape[1])
    start, end = 4096, 24576
    # Spatial memory is fixed at 7*4096=28672; object pointers add 4 per frame.
    assert n_k == 28672 + num_excl and mask.numel() == end - start
    k_sel = k0[:, start:end, :][:, mask, :]
    v_sel = v0[:, start:end, :][:, mask, :]
    k_raw = torch.cat([k0[:, :start, :], k_sel, k0[:, end:, :]], dim=1)
    v_raw = torch.cat([v0[:, :start, :], v_sel, v0[:, end:, :]], dim=1)
    n_kp = int(k_raw.shape[1])
    assert n_kp == 4096 + int(mask.sum()) + 4096 + num_excl

    with torch.inference_mode():
        q = mod.q_proj(q0)
        k = mod.k_proj(k_raw)
        v = mod.v_proj(v_raw)
        q = mod._separate_heads(q, mod.num_heads)
        k = mod._separate_heads(k, mod.num_heads)
        v = mod._separate_heads(v, mod.num_heads)
        if mod.freqs_cis.shape[0] != q.shape[-2]:
            mod.freqs_cis = mod.compute_cis(end_x=64, end_y=64).to(q.device)
        n_rope = n_kp - num_excl
        q, k[:, :, :n_rope] = apply_rotary_enc_prune(
            q, k[:, :, :n_rope], freqs_cis=mod.freqs_cis,
            repeat_freqs_k=mod.rope_k_repeat, prune_mask=mask,
            N_k=n_k, MTP_id_st=start, MTP_id_ed=end)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(q.size(-1)))
        probs = torch.softmax(scores, dim=-1)
        attn = torch.matmul(probs, v)
        out = mod.out_proj(mod._recombine_heads(attn))
    delta = (out - saved).abs()
    tolerance = 1e-4 + 1e-4 * saved.abs()
    violations = int((delta > tolerance).sum())
    if violations:
        raise RuntimeError(f"PC WB reconstruction failed: violations={violations}, maxabs={delta.max().item()}")
    arrays = [x.detach().float().cpu().numpy().copy() for x in (q, k, v)]
    meta = {
        "case": f"dynamic_{cfg}_f{frame:03d}_l{layer}", "config": cfg,
        "frame": frame, "layer": layer, "source_npz": str(source.relative_to(ROOT)),
        "source_npz_sha256": sha256(source), "source_shapes": {k: list(d[k].shape) for k in d.files},
        "N_k": n_k, "N_k_p": n_kp, "mask_kept": int(mask.sum()),
        "num_k_exclude_rope": num_excl, "Nq": 4096, "heads": 1, "head_dim": 256,
        "dtype": "float32", "pc_reconstruction_maxabs": float(delta.max()),
        "pc_reconstruction_violations": violations,
        "device_scope": "SDPA + output projection only; selection/QKV projection/RoPE are PC-derived inputs",
    }
    return arrays, out.detach().float().cpu().numpy().copy(), mod.out_proj, meta


def convert_case(arrays, reference, out_proj, meta):
    case = OUT / meta["case"]
    case.mkdir(parents=True, exist_ok=True)
    for i, a in enumerate(arrays):
        np.save(case / f"trace_input_{i}.npy", a)
    module = AttentionOutProjection(out_proj).eval()
    example = tuple(torch.from_numpy(a).cuda() for a in arrays)
    onnx_path = case / "source.onnx"
    with torch.inference_mode():
        torch.onnx.export(module, example, str(onnx_path), input_names=["q", "k", "v"],
                          output_names=["out"], opset_version=17, do_constant_folding=False,
                          dynamo=False)
    args = [str(PNNX), str(onnx_path), "fp16=0",
            "input=" + ",".join(str(case / f"trace_input_{i}.npy") for i in range(3))]
    for key, filename in [("pnnxparam", "model.pnnx.param"), ("pnnxbin", "model.pnnx.bin"),
                          ("pnnxpy", "model_pnnx.py"), ("pnnxonnx", "model.pnnx.onnx"),
                          ("ncnnparam", "model.param"), ("ncnnbin", "model.bin"),
                          ("ncnnpy", "model_ncnn.py")]:
        args.append(key + "=" + str(case / filename))
    with (case / "conversion.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, timeout=300)
    if proc.returncode:
        raise RuntimeError(f"pnnx exit {proc.returncode}; see {case / 'conversion.log'}")
    lines = (case / "model.param").read_text(encoding="utf-8").splitlines()
    kinds = [x.split()[0] for x in lines[2:] if x.strip()]
    if kinds.count("SDPA") != 1 or kinds.count("Gemm") != 1:
        raise RuntimeError(f"Expected one SDPA and one output Gemm, got {dict((x, kinds.count(x)) for x in set(kinds))}")
    unresolved = sorted({x for x in kinds if x.startswith(("onnx.", "pnnx.", "torch.", "Tensor."))})
    if unresolved:
        raise RuntimeError("Unresolved operators: " + ",".join(unresolved))
    shape_lines = [reshape_shape(x) for x in lines[2:] if x.startswith("Reshape ")]
    (case / "shapes.txt").write_text("\n".join(shape_lines) + "\n", encoding="utf-8")

    sys.path.insert(0, str(ROOT / "dependencies/python"))
    import ncnn
    generated = (case / "model_ncnn.py").read_text(encoding="utf-8")
    batch_indices = re.findall(r"batch_index=(\d+)", generated)
    input_lines = []
    files = ["model.param", "model.bin", "inputs.txt", "shapes.txt", "refs.txt"]
    for i, a in enumerate(arrays):
        batch = int(batch_indices[i]) if i < len(batch_indices) else 233
        m = ncnn.Mat(np.ascontiguousarray(a), batch_index=batch)
        filename = f"input_{i}.bin"
        np.ascontiguousarray(a, dtype=np.float32).tofile(case / filename)
        input_lines.append(f"in{i} {m.dims} {m.w} {m.h} {m.d} {m.c} {m.n} float32 {filename}")
        files.append(filename)
        if m.n != 1:
            raise RuntimeError(f"Unexpected input batch {m.n}")
    reference.astype(np.float32).reshape(-1).tofile(case / "ref_0.bin")
    files.append("ref_0.bin")
    (case / "inputs.txt").write_text("\n".join(input_lines) + "\n", encoding="utf-8")
    (case / "refs.txt").write_text(f"out0 {reference.size} ref_0.bin ref_0.bin\n", encoding="utf-8")
    (case / "files.json").write_text(json.dumps(files, indent=2), encoding="utf-8")
    meta.update({"status": "PREPARED", "ncnn_operator_counts": {x: kinds.count(x) for x in sorted(set(kinds))},
                 "onnx_sha256": sha256(onnx_path), "ncnn_param_sha256": sha256(case / "model.param"),
                 "ncnn_bin_sha256": sha256(case / "model.bin"), "reference": "original WB final output in source NPZ"})
    (case / "status.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="topk,mtp")
    ap.add_argument("--frames", default="7,12,17")
    ap.add_argument("--layers", default="0,1,2,3")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    if not PNNX.exists():
        raise SystemExit(f"Missing {PNNX}")
    OUT.mkdir(parents=True, exist_ok=True)
    predictor = p0.build_predictor("topk")
    predictor.eval()
    records = []
    for cfg in args.configs.split(","):
        for frame in map(int, args.frames.split(",")):
            for layer in map(int, args.layers.split(",")):
                name = f"dynamic_{cfg}_f{frame:03d}_l{layer}"
                status_path = OUT / name / "status.json"
                if args.skip_existing and status_path.exists():
                    print("SKIP", name, flush=True)
                    records.append(json.loads(status_path.read_text(encoding="utf-8")))
                    continue
                print("DERIVE", name, flush=True)
                arrays, reference, out_proj, meta = derive_case(predictor, cfg, frame, layer)
                print("CONVERT", name, "Nk", meta["N_k_p"], flush=True)
                records.append(convert_case(arrays, reference, out_proj, meta))
                (OUT / "preparation.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Prepared", len(records), "cases under", OUT, flush=True)


if __name__ == "__main__":
    main()
