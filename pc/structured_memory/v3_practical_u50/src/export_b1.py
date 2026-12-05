"""Export B.1 graphs from four immutable real traces and validate them with ORT."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np
import onnxruntime as ort
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
SM = WORKSPACE / "pc" / "structured_memory"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SM))

import p0_smr_trace as p0  # noqa: E402
from b1_graphs import (  # noqa: E402
    ATOL, RTOL, BlockMassReduction, CompactCrossAttention, DynamicIDConversion,
    FFNGraph, GatherPack, ProjectionReuseCrossAttention, QuerySampling,
    S64QK, ScoreKProjectionRoPE, SelectorCombined, SelfAttentionGraph,
    Softmax, Top128, np_metrics, select_s64_reference,
)
from replay_graph import rotate_real  # noqa: E402
from v3_layer_sensitivity.src.block_selection import indices_from_blocks  # noqa: E402

OUT = ROOT / "artifacts/b1_models"
RESULTS = ROOT / "results/b1"
CASES = ["bike_f07_o0", "blackswan_f25_o0", "dogsjump_f33_o2", "cows_f52_o0"]


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def export_one(dest: Path, graph, inputs: dict[str, np.ndarray], output_names: list[str]) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    args = [torch.from_numpy(v) for v in inputs.values()]
    with torch.inference_mode():
        raw = graph.eval()(*args)
    outputs = list(raw) if isinstance(raw, (tuple, list)) else [raw]
    if len(outputs) != len(output_names):
        raise RuntimeError(f"Output count mismatch {dest}: {len(outputs)} != {len(output_names)}")
    onnx = dest / "model.onnx"
    torch.onnx.export(graph.eval(), tuple(args), str(onnx), input_names=list(inputs),
                      output_names=output_names, opset_version=17, dynamo=False,
                      do_constant_folding=False)
    arrays, integer = [], []
    for value in outputs:
        array = value.detach().cpu().numpy()
        arrays.append(array)
        integer.append(array.dtype.kind in "iu")
    for i, (name, value) in enumerate(zip(inputs, inputs.values())):
        value.tofile(dest / f"input_{i}.bin")
    with (dest / "case.txt").open("w", encoding="utf-8", newline="\n") as f:
        for i, (name, value) in enumerate(zip(inputs, inputs.values())):
            f.write(f"tensor in_{name} {value.dtype} {value.ndim} {' '.join(map(str, value.shape))} input_{i}.bin\n")
        for i, (name, value) in enumerate(zip(output_names, arrays)):
            value.tofile(dest / f"ref_{i}.bin")
            f.write(f"tensor out_{name} {value.dtype} {value.ndim} {' '.join(map(str, value.shape))} ref_{i}.bin\n")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx), sess_options=options, providers=["CPUExecutionProvider"])
    active_inputs = {item.name: inputs[item.name] for item in session.get_inputs()}
    got = session.run(output_names, active_inputs)
    checks = []
    for name, actual, expected, is_int in zip(output_names, got, arrays, integer):
        row = np_metrics(actual, expected, integer=is_int)
        row["output"] = name
        checks.append(row)
        if is_int and not row["exact_equal"]:
            raise RuntimeError(f"ORT integer mismatch {dest}/{name}: {row}")
        if not is_int and not row["pass"]:
            raise RuntimeError(f"ORT float mismatch {dest}/{name}: {row}")
    dynamic_check = None
    if "block_ids" in inputs:
        alternate = dict(inputs)
        alternate["block_ids"] = np.sort((inputs["block_ids"] + 129) % 256).astype(np.int64)
        with torch.inference_mode():
            alternate_raw = graph.eval()(*[torch.from_numpy(v) for v in alternate.values()])
        alternate_outputs = list(alternate_raw) if isinstance(alternate_raw, (tuple, list)) else [alternate_raw]
        alternate_arrays = [v.detach().cpu().numpy() for v in alternate_outputs]
        alternate_active = {item.name: alternate[item.name] for item in session.get_inputs()}
        alternate_got = session.run(output_names, alternate_active)
        restored_got = session.run(output_names, active_inputs)
        alternate_checks = []
        for i, (name, actual, expected, is_int) in enumerate(zip(output_names, alternate_got, alternate_arrays, integer)):
            row = np_metrics(actual, expected, integer=is_int); row["output"] = name; alternate_checks.append(row)
            if is_int and not row["exact_equal"]: raise RuntimeError(f"ORT alternate integer mismatch {dest}/{name}")
            if not is_int and not row["pass"]: raise RuntimeError(f"ORT alternate float mismatch {dest}/{name}")
            alternate_arrays[i].tofile(dest / f"alternate_ref_{i}.bin")
        for i, value in enumerate(alternate.values()): value.tofile(dest / f"alternate_input_{i}.bin")
        dynamic_check = {"same_session_primary_alternate_primary": True,
                         "alternate_checks": alternate_checks,
                         "restored_primary_exact": all(np.array_equal(a, b) for a, b in zip(got, restored_got))}
        if not dynamic_check["restored_primary_exact"]: raise RuntimeError(f"Primary restore failed: {dest}")
    # For int64 source IDs, the runner performs checked narrowing if MS exposes int32.
    return {"model": "model.ms", "onnx_sha256": sha256(onnx), "inputs": list(inputs),
            "input_dtypes": {k: str(v.dtype) for k, v in inputs.items()},
            "input_shapes": {k: list(v.shape) for k, v in inputs.items()},
            "output_names": output_names, "ort_checks": checks, "dynamic_check": dynamic_check,
            "onnx_bytes": onnx.stat().st_size}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--layer", type=int)
    parser.add_argument("--only", default="", help="optional graph-name substring for development smoke")
    args = parser.parse_args()
    cases = args.cases.split(",")
    if any(c not in CASES for c in cases):
        raise SystemExit("Only the four frozen formal cases are allowed")
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    predictor = p0.build_predictor("topk").eval()
    ma = copy.deepcopy(predictor.memory_attention).cpu().eval()
    del predictor
    torch.cuda.empty_cache()
    RESULTS.mkdir(parents=True, exist_ok=True)
    all_records = []
    for case_id in cases:
        trace_root = ROOT / "artifacts/traces" / case_id
        manifest = json.loads((trace_root / "trace_manifest.json").read_text(encoding="utf-8"))
        records = {r["name"]: r for r in manifest["tensors"]}
        def load(name):
            a = np.load(trace_root / records[name]["path"], allow_pickle=False)
            if list(a.shape) != records[name]["shape"]:
                raise RuntimeError(f"Trace shape changed: {case_id}/{name}")
            return a
        num_ptr = int(manifest["target_events"][0]["num_obj_ptr_tokens"])
        for layer in range(4):
            if args.layer is not None and layer != args.layer:
                continue
            print(f"B1_EXPORT {case_id} L{layer}", flush=True)
            prefix = f"layer{layer}/"
            q_pre = load(prefix + "q_pre_projection")
            q_post = load(prefix + "e0_q_post_rope")
            k_pre = load(prefix + "e0_k_packed_pre_projection")
            v_pre = load(prefix + "e0_v_packed_pre_projection")
            k_post = load(prefix + "e0_k_post_rope")
            mask = load(prefix + "history_mask").astype(bool)
            base = copy.deepcopy(ma.layers[layer]).eval()
            module = base.cross_attn_image
            # Use exactly the same real-valued axial RoPE constants as RealReplayGraph.
            from sam2.modeling.position_encoding import compute_axial_cis
            from pc.structured_memory.v3_practical_u50.src.sampled_o1 import QUERY_INDICES
            dim = module.internal_dim // module.num_heads
            angles = torch.view_as_real(compute_axial_cis(dim=dim, end_x=64, end_y=64, theta=10000.0))
            cos, sin = angles[..., 0].contiguous(), angles[..., 1].contiguous()
            all_cos, all_sin = cos.repeat(7, 1), sin.repeat(7, 1)
            self_angles = torch.view_as_real(compute_axial_cis(dim=base.self_attn.internal_dim // base.self_attn.num_heads, end_x=64, end_y=64, theta=10000.0))
            self_cos, self_sin = self_angles[..., 0].contiguous(), self_angles[..., 1].contiguous()
            with torch.inference_mode():
                expected_ids, expected_scores = select_s64_reference(torch.from_numpy(q_post), torch.from_numpy(k_post))
            token_ids = indices_from_blocks(expected_ids)
            score_graph = ScoreKProjectionRoPE(module, all_cos, all_sin, mask, num_ptr).eval()
            # Freeze only the S64 IDs as validation evidence, never as TopK/Gather graph inputs.
            np.save(RESULTS / f"{case_id}_L{layer}_s64_block_ids.npy", expected_ids)
            compact_graph = CompactCrossAttention(module, all_cos, all_sin, mask, num_ptr).eval()
            with torch.inference_mode():
                p1_reference = compact_graph(torch.from_numpy(q_post), torch.from_numpy(k_pre),
                                             torch.from_numpy(v_pre), torch.from_numpy(expected_ids)).numpy()
            graphs = []
            def add(name, graph, inputs, outputs=("output",)):
                if args.only and args.only not in name:
                    return
                graphs.append((name, graph, inputs, list(outputs)))
            add("query_sampling", QuerySampling(mask, num_ptr), {"q_post": q_post})
            add("score_k_projection_rope", score_graph, {"k_pre": k_pre})
            sampled_q = q_post[:, :, QUERY_INDICES["S64"], :]
            qk_graph = S64QK()
            with torch.inference_mode():
                scores = qk_graph(torch.from_numpy(sampled_q), torch.from_numpy(k_post)).numpy()
            add("s64_qk", qk_graph, {"sampled_q": sampled_q, "k_post": k_post})
            add("softmax", Softmax(), {"scores": scores})
            probabilities = torch.softmax(torch.from_numpy(scores), dim=-1).numpy()
            add("block_mass_reduction", BlockMassReduction(mask, num_ptr), {"probabilities": probabilities})
            add("top128", Top128(), {"block_scores": expected_scores.numpy()})
            add("dynamic_id_conversion", DynamicIDConversion(mask, num_ptr), {"block_ids": expected_ids})
            add("gather_pack", GatherPack(mask, num_ptr), {"k_pre": k_pre, "v_pre": v_pre, "block_ids": expected_ids}, ("packed_k", "packed_v"))
            add("compact_cross_attention", compact_graph, {"q_post": q_post, "k_pre": k_pre, "v_pre": v_pre, "block_ids": expected_ids})
            add("selector_combined", SelectorCombined(module, all_cos, all_sin, mask, num_ptr), {"q_post": q_post, "k_pre": k_pre, "v_pre": v_pre}, ("block_ids", "packed_k", "packed_v"))
            add("p0", ProjectionReuseCrossAttention(module, all_cos, all_sin, mask, num_ptr, "P0"), {"q_post": q_post, "k_pre": k_pre, "v_pre": v_pre}, ("output", "block_ids"))
            add("p1", ProjectionReuseCrossAttention(module, all_cos, all_sin, mask, num_ptr, "P1"), {"q_post": q_post, "k_pre": k_pre, "v_pre": v_pre}, ("output", "block_ids"))
            layer_input = load(prefix + "layer_input_tgt")
            curr_pos = load("ma_input/curr_pos").transpose(1, 0, 2).copy()
            add("self_attention", SelfAttentionGraph(base, self_cos, self_sin), {"tgt": layer_input, "query_pos": curr_pos})
            # FFN input is derived from the real pre-self state, actual self graph and captured real E0 CA.
            self_graph = SelfAttentionGraph(base, self_cos, self_sin).eval()
            with torch.inference_mode():
                self_out = self_graph(torch.from_numpy(layer_input), torch.from_numpy(curr_pos))
            ffn_input = (self_out + torch.from_numpy(load(prefix + "e0_ca_output"))).numpy()
            add("ffn", FFNGraph(base), {"tgt": ffn_input})
            for name, graph, inputs, outputs in graphs:
                dest = OUT / case_id / f"L{layer}" / name
                if (dest / "model.ms").is_file() and (dest / "manifest.json").is_file():
                    record = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
                    if record.get("status") == "PASS":
                        print(f"B1_SKIP {case_id} L{layer} {name}", flush=True)
                        all_records.append({"case_id": case_id, "layer": layer, "name": name, **record})
                        continue
                if dest.exists():
                    shutil.rmtree(dest)
                print(f"B1_GRAPH {case_id} L{layer} {name}", flush=True)
                record = export_one(dest, graph, inputs, outputs)
                record.update({"status": "PASS", "case_id": case_id, "layer": layer, "name": name,
                               "s64_block_ids_sha256": hashlib.sha256(expected_ids.tobytes()).hexdigest(),
                               "s64_condition_tokens_sha256": hashlib.sha256(token_ids.tobytes()).hexdigest(),
                               "num_obj_ptr_tokens": num_ptr, "atol": ATOL, "rtol": RTOL})
                if name in ("p0", "p1", "compact_cross_attention"):
                    # Independent comparison against the P1 real-weight reference.
                    record["reference_check"] = np_metrics(np.fromfile(dest / "ref_0.bin", dtype=np.float32).reshape(p1_reference.shape), p1_reference)
                    if not record["reference_check"]["pass"]:
                        raise RuntimeError(f"Cross-attention reference mismatch: {case_id} L{layer} {name}")
                write_json(dest / "manifest.json", record)
                all_records.append(record)
                write_json(RESULTS / "export_progress.json", {"status": "IN_PROGRESS", "records": all_records})
        write_json(RESULTS / "export_progress.json", {"status": "IN_PROGRESS", "records": all_records})
    write_json(RESULTS / "export_manifest.json", {"status": "PASS", "records": all_records,
               "protocol_sha256": sha256(ROOT / "configs/b1_protocol.json")})
    print(f"B1_EXPORT_PASS graphs={len(all_records)}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        RESULTS.mkdir(parents=True, exist_ok=True)
        write_json(RESULTS / "export_failure.json", {"error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()})
        raise
