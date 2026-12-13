"""KVR-02 graph export: 3 variants x 10 shapes x {profile,precheck} + cond_k_init.

Each graph is built from the frozen memory_attention, validated on real dog
capture inputs (ORT vs PyTorch, atol=rtol=1e-4, integer outputs exact), then
converted to MindSpore Lite via the WSL converter_lite. R1/R4 outputs must
also match R0 on identical inputs within the same tolerance.

kinds:
  profile  = diagnostic=False (lean, used for ABBA timing runs)
  precheck = diagnostic=True  (block_scores + recent_scores exposed for
                               device correctness runs; computed anyway)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import onnxruntime as ort
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
SM = WORKSPACE / "pc" / "structured_memory"
V3SRC = SM / "v3_practical_u50" / "src"
for path in (HERE, SM, V3SRC, WORKSPACE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import p0_smr_trace as p0  # noqa: E402
from b1_graphs import np_metrics  # noqa: E402
from kvr_graph import (CondKInitGraph, KvrOnlineGraph, kvr_input_names,  # noqa: E402
                       kvr_output_names)

CAPTURE = ROOT / "artifacts" / "captures" / "dog" / "reference"
OUT = ROOT / "artifacts" / "export"
ATOL = RTOL = 1e-4
SHAPE_DIR = [(frame, 28 + 4 * (frame - 7)) for frame in range(7, 17)]
WSL_CONVERT = ("~/mslite/mindspore-lite-2.11.0-linux-x64/tools/converter/converter/converter_lite")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def frame_inputs(frame: int) -> dict:
    base = CAPTURE / f"F{frame:02d}"
    memory = np.load(base / "memory.npy", allow_pickle=False)
    memory_pos = np.load(base / "memory_pos.npy", allow_pickle=False)
    masks = [np.load(base / f"history_mask{l}.npy", allow_pickle=False).astype(bool)
             for l in range(4)]
    return {"memory": memory, "memory_pos": memory_pos, "masks": masks,
            "curr": np.load(base / "curr.npy", allow_pickle=False),
            "curr_pos": np.load(base / "curr_pos.npy", allow_pickle=False),
            "num_ptr": int(memory.shape[0] - 28672)}


def build_inputs(mode: str, raw: dict, cond_k, cond_v, v_valid) -> dict:
    memory, memory_pos, masks = raw["memory"], raw["memory_pos"], raw["masks"]
    history = memory[4096:24576]
    history_pos = memory_pos[4096:24576]
    recent = memory[24576:28672]
    recent_pos = memory_pos[24576:28672]
    pointer = memory[28672:]
    pointer_pos = memory_pos[28672:]
    inputs = {"curr": raw["curr"], "curr_pos": raw["curr_pos"]}
    for layer in range(4):
        mask = masks[layer]
        history_ids = 4096 + np.nonzero(mask)[0].astype(np.int64)
        inputs[f"cond_raw{layer}"] = memory[:4096]
        if mode == "R0":
            inputs[f"cond_pos{layer}"] = memory_pos[:4096]
        if mode in ("R1", "R4"):
            inputs[f"cond_k{layer}"] = cond_k[layer]
        if mode == "R4":
            inputs[f"cond_v{layer}"] = cond_v[layer]
            inputs[f"v_valid{layer}"] = v_valid[layer]
        inputs[f"tail_raw{layer}"] = np.ascontiguousarray(
            np.concatenate((history[mask], recent, pointer), axis=0))
        inputs[f"tail_pos{layer}"] = np.ascontiguousarray(
            np.concatenate((history_pos[mask], recent_pos, pointer_pos), axis=0))
        inputs[f"tail_pos_ids{layer}"] = np.concatenate(
            (history_ids, np.arange(24576, 28672, dtype=np.int64)))
    return inputs


def compare(name, actual, expected, integer=False):
    row = np_metrics(np.asarray(actual), np.asarray(expected), integer=integer)
    ok = row["exact_equal"] if integer else row["pass"]
    if not ok:
        raise RuntimeError(f"{name}: {row}")
    return row


def torch_run(mode, base, raw, cond_k, cond_v, v_valid, diagnostic):
    graph = KvrOnlineGraph(copy.deepcopy(base), mode, raw["num_ptr"],
                           diagnostic=diagnostic).eval()
    inputs = build_inputs(mode, raw, cond_k, cond_v, v_valid)
    args = [torch.from_numpy(inputs["curr"]), torch.from_numpy(inputs["curr_pos"])]
    args += [torch.from_numpy(inputs[name]) for name in kvr_input_names(mode)[2:]]
    with torch.inference_mode():
        values = list(graph(*args))
    return graph, inputs, dict(zip(kvr_output_names(mode, diagnostic), values))


def ort_check(mode, graph_inputs, onnx_path, torch_map, diagnostic):
    names = kvr_output_names(mode, diagnostic)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    active = {item.name: graph_inputs[item.name] for item in session.get_inputs()}
    values = session.run(names, active)
    rows = []
    for name, actual, expected in zip(names, values, torch_map.values()):
        integer = np.asarray(expected).dtype.kind in "iu"
        rows.append(compare(f"ORT-{mode}.{name}", actual, expected.numpy(), integer=integer))
    return rows


def convert_ms(onnx_path: Path) -> str:
    out_path = onnx_path.with_suffix("")
    command = (
        f"export LD_LIBRARY_PATH=~/mslite/mindspore-lite-2.11.0-linux-x64/runtime/lib:"
        f"~/mslite/mindspore-lite-2.11.0-linux-x64/tools/converter/lib:$LD_LIBRARY_PATH; "
        f"{WSL_CONVERT} --fmk=ONNX "
        f"--modelFile={str(onnx_path).replace('C:', '/mnt/c').replace(chr(92), '/')} "
        f"--outputFile={str(out_path).replace('C:', '/mnt/c').replace(chr(92), '/')}"
    )
    result = subprocess.run(["wsl", "bash", "-lc", command], capture_output=True)
    stdout = (result.stdout or b"").decode("utf-8", errors="replace")
    stderr = (result.stderr or b"").decode("utf-8", errors="replace")
    ms = out_path.with_suffix(".ms")
    if result.returncode != 0 or not ms.is_file():
        raise RuntimeError(f"MS convert failed {onnx_path}: {stdout[-400:]} {stderr[-400:]}")
    return sha256_file(ms)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kinds", default="profile,precheck")
    parser.add_argument("--modes", default="R0,R1,R4")
    args = parser.parse_args()
    kinds = tuple(args.kinds.split(","))
    modes = tuple(args.modes.split(","))
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    predictor = p0.build_predictor("topk").eval()
    base = copy.deepcopy(predictor.memory_attention).cpu().eval()
    del predictor
    torch.cuda.empty_cache()

    # Condition (F0) caches from the dog capture; identical for every shape.
    f0 = frame_inputs(7)
    cond_raw = torch.from_numpy(f0["memory"][:4096])
    cond_pos = torch.from_numpy(f0["memory_pos"][:4096])
    init_graph = CondKInitGraph(copy.deepcopy(base)).eval()
    with torch.inference_mode():
        cond_k = [value.numpy() for value in init_graph(cond_raw, cond_pos)]
    cond_v = []
    with torch.inference_mode():
        for layer, mod in enumerate(base.layers):
            cross = mod.cross_attn_image
            cond_v.append(cross.v_proj(cond_raw.transpose(0, 1))[0].numpy())
    v_valid_full = [np.ones(4096, dtype=np.float32) for _ in range(4)]

    frames = {frame: frame_inputs(frame) for frame, _ in SHAPE_DIR}
    r0_maps = {}
    records = []
    for kind in kinds:
        diagnostic = kind == "precheck"
        for mode in modes:
            for frame, expected_ptr in SHAPE_DIR:
                raw = frames[frame]
                if raw["num_ptr"] != expected_ptr:
                    raise RuntimeError(f"F{frame}: ptr {raw['num_ptr']} != {expected_ptr}")
                graph, inputs, torch_map = torch_run(mode, base, raw, cond_k, cond_v,
                                                     v_valid_full, diagnostic)
                if mode == "R0":
                    r0_maps[(kind, frame)] = torch_map
                else:
                    reference = r0_maps.get((kind, frame))
                    if reference is None:
                        _, _, ref_map = torch_run("R0", base, raw, cond_k, cond_v,
                                                  v_valid_full, diagnostic)
                        r0_maps[(kind, frame)] = ref_map
                        reference = ref_map
                    for name, value in torch_map.items():
                        if name not in reference:
                            # R4-only outputs (v_miss_flags/v_miss_values) are
                            # validated against an independent recompute in
                            # pc_check and via ORT above; skip the R0 pairing.
                            continue
                        integer = np.asarray(value).dtype.kind in "iu"
                        compare(f"{mode}-vs-R0.{kind}.F{frame}.{name}", value.numpy(),
                                reference[name].numpy(), integer=integer)
                dest = OUT / mode / kind / f"S{frame:02d}"
                dest.mkdir(parents=True, exist_ok=True)
                onnx_path = dest / "model.onnx"
                if onnx_path.exists():
                    onnx_path.unlink()
                args_in = [torch.from_numpy(inputs["curr"]), torch.from_numpy(inputs["curr_pos"])]
                args_in += [torch.from_numpy(inputs[name]) for name in kvr_input_names(mode)[2:]]
                torch.onnx.export(graph.eval(), tuple(args_in), str(onnx_path),
                                  input_names=kvr_input_names(mode),
                                  output_names=kvr_output_names(mode, diagnostic),
                                  opset_version=17, dynamo=False,
                                  do_constant_folding=False)
                ort_rows = ort_check(mode, inputs, onnx_path, torch_map, diagnostic)
                ms_sha = convert_ms(onnx_path)
                ms_path = onnx_path.with_suffix(".ms")
                records.append({"mode": mode, "kind": kind, "shape": f"S{frame:02d}",
                                "num_ptr": expected_ptr, "frame": frame,
                                "onnx_sha256": sha256_file(onnx_path),
                                "ms_sha256": ms_sha, "ms_bytes": ms_path.stat().st_size,
                                "ort_outputs_checked": len(ort_rows)})
                print(f"EXPORT_OK {mode} {kind} S{frame:02d}", flush=True)
                del graph
            # cond_k_init once per mode chain (shared graph, inputs are per-video).
        if "R1" in modes or "R4" in modes:
            dest = OUT / "cond_k_init" / kind
            dest.mkdir(parents=True, exist_ok=True)
            onnx_path = dest / "model.onnx"
            if onnx_path.exists():
                onnx_path.unlink()
            torch.onnx.export(init_graph.eval(), (cond_raw, cond_pos), str(onnx_path),
                              input_names=["cond_raw", "cond_pos"],
                              output_names=[f"cond_k{l}" for l in range(4)],
                              opset_version=17, dynamo=False, do_constant_folding=False)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 4
            session = ort.InferenceSession(str(onnx_path), sess_options=options,
                                           providers=["CPUExecutionProvider"])
            ort_values = session.run([f"cond_k{l}" for l in range(4)],
                                     {"cond_raw": cond_raw.numpy(), "cond_pos": cond_pos.numpy()})
            for layer, (actual, expected) in enumerate(zip(ort_values, cond_k)):
                compare(f"ORT-cond_k_init.cond_k{layer}", actual, expected)
            ms_sha = convert_ms(onnx_path)
            records.append({"mode": "cond_k_init", "kind": kind,
                            "onnx_sha256": sha256_file(onnx_path), "ms_sha256": ms_sha,
                            "ms_bytes": onnx_path.with_suffix('.ms').stat().st_size,
                            "ort_outputs_checked": 4})
            print(f"EXPORT_OK cond_k_init {kind}", flush=True)
    manifest = {"status": "PASS", "capture": "dog reference F07..F16",
                "atol": ATOL, "rtol": RTOL, "graphs": records,
                "onnx_policy": "Local-only model artifacts; never published"}
    OUT.mkdir(parents=True, exist_ok=True)
    prior_path = OUT / "export_manifest.json"
    if prior_path.is_file():
        try:
            prior = json.loads(prior_path.read_text(encoding="utf-8"))
            keep = [row for row in prior.get("graphs", [])
                    if not any(row.get("mode") == rec.get("mode") and
                               row.get("kind") == rec.get("kind") and
                               row.get("shape") == rec.get("shape") for rec in records)]
            keep = [row for row in keep
                    if row.get("shape") is None
                    or (OUT / row["mode"] / row["kind"] / row["shape"] / "model.ms").is_file()]
            manifest["graphs"] = keep + records
        except (json.JSONDecodeError, KeyError):
            pass
    (OUT / "export_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"status": "PASS", "graphs": len(records)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
