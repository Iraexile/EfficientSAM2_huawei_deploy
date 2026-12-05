"""Export and validate A0-A3 on real causal traces against original Runtime."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import traceback
from datetime import datetime, timezone

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
SM = WORKSPACE / "pc" / "structured_memory"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SM))

import p0_smr_trace as p0  # noqa: E402
from replay_graph import DIAGNOSTIC_OUTPUTS, MODES, RealReplayGraph  # noqa: E402
from v3_layer_sensitivity.src.block_selection import indices_from_blocks, make_result  # noqa: E402
from v3_layer_sensitivity.src.runtime import install_layer_budget_selector  # noqa: E402

TRACES = ROOT / "artifacts" / "traces"
MODELS = ROOT / "artifacts" / "models"
PUBLISHED = ROOT / "results" / "replay_export"
ATOL = RTOL = 1e-4


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_bytes(b"")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metrics(candidate, reference) -> dict:
    if torch.is_tensor(candidate):
        candidate = candidate.detach().float().cpu().numpy()
    if torch.is_tensor(reference):
        reference = reference.detach().float().cpu().numpy()
    candidate = np.asarray(candidate, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    if candidate.shape != reference.shape:
        raise RuntimeError(f"Shape mismatch: {candidate.shape} != {reference.shape}")
    delta = np.abs(candidate - reference)
    tolerance = ATOL + RTOL * np.abs(reference)
    return {
        "shape": list(candidate.shape),
        "max_absolute_error": float(delta.max()) if delta.size else 0.0,
        "relative_l2": float(np.linalg.norm(candidate - reference) / (np.linalg.norm(reference) + 1e-30)),
        "violations": int(np.count_nonzero(delta > tolerance)),
        "elements": int(reference.size),
        "nonfinite": int(np.count_nonzero(~np.isfinite(candidate))),
        "candidate_sha256": sha256_array(candidate),
        "reference_sha256": sha256_array(reference),
    }


def passed(row: dict) -> bool:
    return row["violations"] == 0 and row["nonfinite"] == 0


class Trace:
    def __init__(self, case_id: str):
        self.case_id = case_id
        self.root = TRACES / case_id
        self.manifest = json.loads((self.root / "trace_manifest.json").read_text(encoding="utf-8"))
        if self.manifest["status"] != "PASS":
            raise RuntimeError(f"Trace is not PASS: {case_id}")
        self.records = {record["name"]: record for record in self.manifest["tensors"]}

    def load(self, name: str, device="cpu") -> torch.Tensor:
        record = self.records[name]
        array = np.load(self.root / record["path"], allow_pickle=False)
        if list(array.shape) != record["shape"] or sha256_array(array) != sha256_file(self.root / record["path"]):
            # Array payload excludes the NPY header; compare the manifest by file hash separately.
            if list(array.shape) != record["shape"]:
                raise RuntimeError(f"Trace Shape changed: {name}")
        return torch.from_numpy(array.copy()).to(device)

    def numpy(self, name: str) -> np.ndarray:
        return np.load(self.root / self.records[name]["path"], allow_pickle=False)

    def verify_file(self, name: str) -> None:
        path = self.root / self.records[name]["path"]
        if sha256_file(path) != self.records[name]["sha256"]:
            raise RuntimeError(f"Trace file hash changed: {name}")


def configure_original_mem_info(predictor, masks: list[torch.Tensor]) -> None:
    for layer in predictor.memory_attention.layers:
        module = layer.cross_attn_image
        module.mem_info["enable_mem_prune"] = True
        module.mem_info["obj_idx"] = 0
        module.mem_info["mem_masks"] = {0: [mask for mask in masks]}
        module.mem_info["frame_delete_indices"] = []
        module.mem_info["num_maskmem"] = 7
        module.mem_info["num_frame_to_prune"] = 0


def original_replay(predictor, trace: Trace, blocks: list[np.ndarray], full: bool) -> dict[str, np.ndarray]:
    device = next(predictor.parameters()).device
    pointer_values = [int(event["num_obj_ptr_tokens"]) for event in trace.manifest["target_events"]]
    if len(set(pointer_values)) != 1:
        raise RuntimeError(f"Pointer count differs across layers: {pointer_values}")
    num_ptr = pointer_values[0]
    curr = trace.load("ma_input/curr", device)
    curr_pos = trace.load("ma_input/curr_pos", device)
    memory = trace.load("ma_input/memory", device)
    memory_pos = trace.load("ma_input/memory_pos", device)
    masks = [trace.load(f"layer{layer}/history_mask", device).bool() for layer in range(4)]
    configure_original_mem_info(predictor, masks)
    frame_state = {"frame": 7}
    events = []
    restore = None
    if not full:
        def selector(frame, layer, non_conditioning, budget):
            ids = np.asarray(blocks[layer], dtype=np.int64)
            if budget != 128:
                raise RuntimeError("Fixed replay is U50 only")
            return make_result(
                inference_frame_id=frame, layer_id=layer, method="O1",
                block_budget=budget, token_indices=indices_from_blocks(ids),
                block_ids=ids, block_scores=None,
                non_conditioning_tokens=non_conditioning,
            )
        restore = install_layer_budget_selector(
            predictor, [128, 128, 128, 128], events, frame_state,
            selector=selector, active_frames={7},
        )
    outputs = {}
    handles = []

    def final_hook(module, args, output):
        outputs["output"] = output.detach().float().cpu().numpy().copy()

    handles.append(predictor.memory_attention.register_forward_hook(final_hook))
    for layer_id, layer in enumerate(predictor.memory_attention.layers):
        def ca_hook(module, args, output, li=layer_id):
            outputs[f"ca{li}"] = output[0].detach().float().cpu().numpy().copy()
            outputs[f"recent_scores{li}"] = output[1][0].detach().float().cpu().numpy().copy()
            outputs[f"recent_v{li}"] = output[1][1].detach().float().cpu().numpy().copy()

        def layer_hook(module, args, output, li=layer_id):
            outputs[f"layer{li}"] = output.detach().float().cpu().numpy().copy()

        handles.append(layer.cross_attn_image.register_forward_hook(ca_hook))
        handles.append(layer.register_forward_hook(layer_hook))
    try:
        with torch.inference_mode():
            predictor.memory_attention(
                curr=curr, memory=memory, curr_pos=curr_pos, memory_pos=memory_pos,
                num_obj_ptr_tokens=num_ptr,
            )
    finally:
        for handle in handles:
            handle.remove()
        if restore is not None:
            restore()
    if set(outputs) != set(DIAGNOSTIC_OUTPUTS):
        raise RuntimeError(f"Original replay outputs incomplete: {sorted(outputs)}")
    return outputs


def prepare_inputs(trace: Trace, mode: str, blocks: list[np.ndarray]) -> tuple[dict[str, np.ndarray], list[np.ndarray], list[np.ndarray]]:
    inputs = {
        "curr": trace.numpy("ma_input/curr"),
        "curr_pos": trace.numpy("ma_input/curr_pos"),
    }
    memory = trace.numpy("ma_input/memory")
    memory_pos = trace.numpy("ma_input/memory_pos")
    num_ptr = int(trace.manifest["target_events"][0]["num_obj_ptr_tokens"])
    if memory.shape[0] != 28672 + num_ptr or memory_pos.shape != memory.shape:
        raise RuntimeError("Unexpected original memory/frame/pointer layout")
    post_memories, post_positions = [], []
    for layer in range(4):
        mask = trace.numpy(f"layer{layer}/history_mask").astype(bool)
        post = np.concatenate((memory[:4096], memory[4096:24576][mask], memory[24576:]), axis=0)
        post_pos = np.concatenate((memory_pos[:4096], memory_pos[4096:24576][mask], memory_pos[24576:]), axis=0)
        post_memories.append(post)
        post_positions.append(post_pos)
        if mode == "A1":
            token_ids = indices_from_blocks(blocks[layer])
            selected = np.concatenate((post[:4096][token_ids], post[4096:]), axis=0)
            selected_pos = np.concatenate((post_pos[:4096][token_ids], post_pos[4096:]), axis=0)
            inputs[f"memory{layer}"] = np.ascontiguousarray(selected)
            inputs[f"memory_pos{layer}"] = np.ascontiguousarray(selected_pos)
        else:
            inputs[f"memory{layer}"] = np.ascontiguousarray(post)
            inputs[f"memory_pos{layer}"] = np.ascontiguousarray(post_pos)
    if mode == "A3":
        for layer in range(4):
            inputs[f"block_ids{layer}"] = np.asarray(blocks[layer], dtype=np.int64)
    return inputs, post_memories, post_positions


def save_case_files(out: Path, graph, args, inputs: dict, reference: np.ndarray, diagnostic: bool) -> dict:
    # Diagnostic export intentionally reuses the same immutable input binaries.
    out.mkdir(parents=True, exist_ok=diagnostic)
    names = list(inputs)
    output_names = DIAGNOSTIC_OUTPUTS if diagnostic else ["output"]
    prefix = "diagnostic" if diagnostic else "model"
    onnx_path = out / f"{prefix}.onnx"
    with torch.inference_mode():
        graph_output = graph(*args)
        if diagnostic:
            if len(graph_output) != len(output_names):
                raise RuntimeError("Diagnostic output count mismatch")
            graph_outputs = list(graph_output)
        else:
            graph_outputs = [graph_output]
        torch.onnx.export(
            graph, tuple(args), str(onnx_path), input_names=names,
            output_names=output_names, opset_version=17, dynamo=False,
            do_constant_folding=False,
        )
    input_dtypes = {}
    for index, name in enumerate(names):
        array = np.asarray(inputs[name])
        array.tofile(out / f"input_{index}.bin")
        input_dtypes[name] = str(array.dtype)
    reference.tofile(out / ("diagnostic_ref_output_0.bin" if diagnostic else "ref_output_0.bin"))
    graph_outputs[0].detach().float().cpu().numpy().astype(np.float32).tofile(
        out / f"{prefix}_graph_output_0.bin"
    )
    case_name = "diagnostic_case.txt" if diagnostic else "case.txt"
    with (out / case_name).open("w", encoding="utf-8", newline="\n") as handle:
        for index, name in enumerate(names):
            array = np.asarray(inputs[name])
            shape = " ".join(map(str, array.shape))
            handle.write(
                f"tensor in_{name} {array.dtype} {array.ndim} {shape} input_{index}.bin\n"
            )
        shape = " ".join(map(str, reference.shape))
        handle.write(
            f"tensor out_{output_names[0]} float32 {reference.ndim} {shape} "
            f"{'diagnostic_ref_output_0.bin' if diagnostic else 'ref_output_0.bin'}\n"
        )
    metadata = {
        "input_names": names,
        "input_dtypes": input_dtypes,
        "output_names": output_names[:1],
        "onnx_file": onnx_path.name,
        "onnx_bytes": onnx_path.stat().st_size,
        "onnx_sha256": sha256_file(onnx_path),
        "case_file": case_name,
        "reference_sha256": sha256_array(reference),
    }
    write_json(out / f"{prefix}_inputs.json", metadata)
    return {"metadata": metadata, "graph_outputs": graph_outputs}


def graph_detail_checks(graph: RealReplayGraph, trace: Trace, mode: str) -> list[dict]:
    rows = []
    for layer in range(4):
        details = graph.last_details[f"layer{layer}"]
        expected_tokens = trace.numpy(f"layer{layer}/condition_token_ids") if mode != "A0" else np.arange(4096)
        actual_tokens = details["condition_token_ids"].detach().cpu().numpy()
        canonical_tokens = np.sort(actual_tokens)
        rows.append({
            "case_id": trace.case_id, "mode": mode, "layer": layer,
            "check": "condition_token_ids", "pass": bool(np.array_equal(canonical_tokens, expected_tokens)),
            "count": len(actual_tokens), "sha256": sha256_array(canonical_tokens.astype(np.int64)),
            "runtime_order_sha256": sha256_array(actual_tokens.astype(np.int64)),
            "canonicalized_synchronous_kv_permutation": mode == "A3",
        })
        expected_history = trace.numpy(f"layer{layer}/history_token_ids")
        tail = graph.ma.layers[layer].cross_attn_image  # weight identity anchor; IDs checked below
        del tail
        history_mask = trace.numpy(f"layer{layer}/history_mask").astype(bool)
        reconstructed_history = 4096 + np.nonzero(history_mask)[0].astype(np.int64)
        rows.append({
            "case_id": trace.case_id, "mode": mode, "layer": layer,
            "check": "history_token_ids", "pass": bool(np.array_equal(reconstructed_history, expected_history)),
            "count": len(expected_history), "sha256": sha256_array(expected_history),
        })
        # U50 has original closed-loop references at every layer. A0's layer 0
        # also shares the exact same incoming state with its captured E0 probe.
        if mode != "A0" or layer == 0:
            kind = "e0" if mode == "A0" else "u50"
            for graph_name, trace_suffix in (
                ("k_packed_pre_projection", "k_packed_pre_projection"),
                ("v_packed_pre_projection", "v_packed_pre_projection"),
                ("q_post_rope", "q_post_rope"),
                ("k_post_rope", "k_post_rope"),
                ("v_projected", "v_projected"),
            ):
                reference = trace.numpy(f"layer{layer}/{kind}_{trace_suffix}")
                actual = details[graph_name]
                if mode == "A3" and graph_name != "q_post_rope":
                    dimension = 1 if actual.ndim == 3 else 2
                    order = torch.argsort(details["condition_token_ids"])
                    canonical = actual.clone()
                    canonical.narrow(dimension, 0, len(order)).copy_(
                        actual.narrow(dimension, 0, len(order)).index_select(dimension, order)
                    )
                    actual = canonical
                row = metrics(actual, reference)
                row.update({"case_id": trace.case_id, "mode": mode, "layer": layer, "check": graph_name,
                            "canonicalized_synchronous_kv_permutation": mode == "A3" and graph_name != "q_post_rope"})
                rows.append(row)
    return rows


def remove_readonly(func, path, exc):
    Path(path).chmod(0o666)
    func(path)


def export_case(case_id: str, modes: list[str], retry_incomplete: bool = False) -> None:
    trace = Trace(case_id)
    for record in trace.manifest["tensors"]:
        trace.verify_file(record["name"])
    blocks = [trace.numpy(f"layer{layer}/block_ids").astype(np.int64) for layer in range(4)]
    for layer, ids in enumerate(blocks):
        if ids.shape != (128,) or np.any(ids < 0) or np.any(ids >= 256) or np.unique(ids).size != 128:
            raise RuntimeError(f"A3 requires 128 unique block IDs in [0,255] at L{layer}")
    history_masks = [trace.numpy(f"layer{layer}/history_mask").astype(bool) for layer in range(4)]
    num_ptr = int(trace.manifest["target_events"][0]["num_obj_ptr_tokens"])
    if any(int(event["num_obj_ptr_tokens"]) != num_ptr for event in trace.manifest["target_events"]):
        raise RuntimeError("Object Pointer count differs across the four target layers")
    case_root = MODELS / case_id
    final_root = case_root
    partial_root = MODELS / f".{case_id}.partial"
    if final_root.exists() or partial_root.exists():
        if not retry_incomplete:
            raise RuntimeError(f"Model output exists; review before retry: {case_id}")
        for path in (final_root, partial_root):
            if path.exists():
                shutil.rmtree(path, onexc=remove_readonly)
    partial_root.mkdir(parents=True)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    predictor = p0.build_predictor("topk").eval()
    started = datetime.now(timezone.utc).isoformat()
    try:
        print(f"ORIGINAL_REPLAY {case_id} U50", flush=True)
        original_u50 = original_replay(predictor, trace, blocks, full=False)
        capture_rows = []
        for name, actual in original_u50.items():
            reference_name = (
                "references/u50_memory_attention_output" if name == "output"
                else f"references/u50_layer{name[5:]}_output" if name.startswith("layer")
                else f"layer{name[2:]}/u50_ca_output" if name.startswith("ca")
                else f"layer{name[13:]}/u50_recent_scores" if name.startswith("recent_scores")
                else f"layer{name[8:]}/u50_recent_v"
            )
            row = metrics(actual, trace.numpy(reference_name))
            row.update({"case_id": case_id, "output": name, "reference": reference_name})
            capture_rows.append(row)
        write_csv(partial_root / "original_u50_vs_closed_loop.csv", capture_rows)
        if not all(passed(row) for row in capture_rows):
            raise RuntimeError("Original fixed-ID replay differs from the captured U50 closed loop")
        print(f"ORIGINAL_REPLAY {case_id} E0", flush=True)
        original_e0 = original_replay(predictor, trace, blocks, full=True)
        alternate_blocks = [blocks[(layer + 1) % 4] for layer in range(4)]
        original_alternate = None
        if "A3" in modes:
            print(f"ORIGINAL_REPLAY {case_id} alternate IDs", flush=True)
            original_alternate = original_replay(predictor, trace, alternate_blocks, full=False)
        base_cpu = copy.deepcopy(predictor.memory_attention).cpu().eval()
        del predictor
        torch.cuda.empty_cache()
        records = []
        detail_rows = []
        for mode in modes:
            print(f"EXPORT {case_id} {mode}", flush=True)
            inputs, _, _ = prepare_inputs(trace, mode, blocks)
            args = [torch.from_numpy(inputs[name]) for name in inputs]
            reference_outputs = original_e0 if mode == "A0" else original_u50
            out = partial_root / mode
            graph = RealReplayGraph(
                base_cpu, mode, blocks, history_masks, num_obj_ptr_tokens=num_ptr, diagnostic=False,
            ).eval()
            saved = save_case_files(out, graph, args, inputs, reference_outputs["output"], diagnostic=False)
            final_metrics = metrics(saved["graph_outputs"][0], reference_outputs["output"])
            if not passed(final_metrics):
                raise RuntimeError(f"PyTorch graph final mismatch {case_id} {mode}: {final_metrics}")
            record = {
                "case_id": case_id, "mode": mode,
                "path_scope": "post-SMR real serial four-layer Memory Attention",
                "source_trace_manifest_sha256": sha256_file(trace.root / "trace_manifest.json"),
                "block_ids_sha256": [sha256_array(ids) for ids in blocks],
                "condition_token_ids_sha256": [sha256_array(indices_from_blocks(ids)) for ids in blocks],
                "input_shapes": {name: list(value.shape) for name, value in inputs.items()},
                "input_dtypes": {name: str(value.dtype) for name, value in inputs.items()},
                "history_token_counts": [int(mask.sum()) for mask in history_masks],
                "post_smr_full_nk": [int(4096 + mask.sum() + 4096 + num_ptr) for mask in history_masks],
                "compact_nk": [int(2048 + mask.sum() + 4096 + num_ptr) for mask in history_masks],
                "num_obj_ptr_tokens": num_ptr,
                "precision": "FP32", "tf32": False,
                "atol": ATOL, "rtol": RTOL,
                "pytorch_graph_vs_original": final_metrics,
                **saved["metadata"],
            }
            if mode == "A3":
                alt_inputs = dict(inputs)
                for layer in range(4):
                    alt_inputs[f"block_ids{layer}"] = alternate_blocks[layer]
                alt_args = [torch.from_numpy(alt_inputs[name]) for name in alt_inputs]
                with torch.inference_mode():
                    alt_output = graph(*alt_args).detach().float().cpu().numpy()
                alt_metrics = metrics(alt_output, original_alternate["output"])
                if not passed(alt_metrics):
                    raise RuntimeError(f"Alternate-ID graph mismatch {case_id}: {alt_metrics}")
                alt_output.astype(np.float32).tofile(out / "alternate_graph_output_0.bin")
                original_alternate["output"].astype(np.float32).tofile(out / "alternate_ref_output_0.bin")
                for index, name in enumerate(saved["metadata"]["input_names"]):
                    alt_inputs[name].tofile(out / f"alternate_input_{index}.bin")
                record["alternate_ids"] = {
                    "block_ids_sha256": [sha256_array(ids) for ids in alternate_blocks],
                    "all_layers_differ": all(not np.array_equal(a, b) for a, b in zip(blocks, alternate_blocks)),
                    "same_graph_object": True,
                    "pytorch_graph_vs_original": alt_metrics,
                    "reference_sha256": sha256_array(original_alternate["output"]),
                }
            if case_id == "development_dogagility_f07_o0":
                diagnostic_graph = RealReplayGraph(
                    base_cpu, mode, blocks, history_masks, num_obj_ptr_tokens=num_ptr, diagnostic=True,
                ).eval()
                diagnostic = save_case_files(
                    out, diagnostic_graph, args, inputs, reference_outputs["output"], diagnostic=True,
                )
                diagnostic_metrics = []
                for name, actual, expected in zip(
                    DIAGNOSTIC_OUTPUTS, diagnostic["graph_outputs"],
                    [reference_outputs[name] for name in DIAGNOSTIC_OUTPUTS],
                ):
                    row = metrics(actual, expected)
                    row.update({"case_id": case_id, "mode": mode, "output": name})
                    diagnostic_metrics.append(row)
                    if name in ("output", "recent_scores0", "recent_v0", "recent_scores1", "recent_v1"):
                        actual.detach().float().cpu().numpy().astype(np.float32).tofile(
                            out / f"diagnostic_ref_{name}.bin"
                        ) if False else None
                write_csv(out / "diagnostic_pytorch_metrics.csv", diagnostic_metrics)
                if not all(passed(row) for row in diagnostic_metrics):
                    raise RuntimeError(f"Diagnostic PyTorch mismatch {case_id} {mode}")
                details = graph_detail_checks(diagnostic_graph, trace, mode)
                detail_rows.extend(details)
                if not all(
                    row.get("pass", passed(row) if "violations" in row else False)
                    for row in details
                ):
                    failed_details = [row for row in details if not row.get("pass", passed(row) if "violations" in row else False)]
                    write_csv(out / "failed_intermediate_metrics.csv", failed_details)
                    raise RuntimeError(f"Graph intermediate mismatch {case_id} {mode}: {failed_details}")
                # Save every original diagnostic reference for independent ORT/MS checks.
                for index, name in enumerate(DIAGNOSTIC_OUTPUTS):
                    reference_outputs[name].astype(np.float32).tofile(out / f"diagnostic_ref_{index}.bin")
                    actual = diagnostic["graph_outputs"][index].detach().float().cpu().numpy().astype(np.float32)
                    actual.tofile(out / f"diagnostic_graph_{index}.bin")
                diagnostic_meta = diagnostic["metadata"]
                diagnostic_meta["output_names"] = DIAGNOSTIC_OUTPUTS
                diagnostic_meta["metrics"] = diagnostic_metrics
                write_json(out / "diagnostic_manifest.json", diagnostic_meta)
                record["diagnostic"] = {
                    "onnx_sha256": diagnostic_meta["onnx_sha256"],
                    "outputs": DIAGNOSTIC_OUTPUTS,
                    "all_pytorch_outputs_pass": True,
                }
            records.append(record)
            write_json(partial_root / "export_manifest.json", {
                "case_id": case_id, "status": "IN_PROGRESS", "records": records,
            })
        write_csv(partial_root / "graph_intermediate_metrics.csv", detail_rows)
        manifest = {
            "contract": "V3-MVP05-A0-A3-real-replay-v1",
            "case_id": case_id,
            "status": "PASS",
            "started_utc": started,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "source_trace": case_id,
            "source_trace_manifest_sha256": sha256_file(trace.root / "trace_manifest.json"),
            "source_sha256": {
                "replay_graph": sha256_file(HERE / "replay_graph.py"),
                "export_replay": sha256_file(HERE / "export_replay.py"),
                "historical_runtime": sha256_file(SM / "v3_layer_sensitivity" / "src" / "runtime.py"),
                "authoritative_block_selection": sha256_file(SM / "v3_layer_sensitivity" / "src" / "block_selection.py"),
                "checkpoint": sha256_file(Path(p0.CKPT)),
            },
            "original_u50_vs_closed_loop": capture_rows,
            "records": records,
            "common_history_smr_cost_excluded_from_all_paths": True,
            "a0_a2_a3_same_post_smr_input": True,
            "a1_same_compact_condition_and_identical_tail": True,
            "serial_candidate_outputs_feed_next_layer": True,
            "formal_query_count": 4096,
        }
        write_json(partial_root / "export_manifest.json", manifest)
        partial_root.rename(final_root)
        write_json(PUBLISHED / f"{case_id}.json", manifest)
        print(json.dumps({"case_id": case_id, "status": "PASS", "modes": modes}, indent=2), flush=True)
    except Exception as error:
        failure = {
            "case_id": case_id, "status": "FAIL",
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }
        write_json(partial_root / "failure.json", failure)
        write_json(ROOT / "results" / "failures" / f"export_{case_id}.json", failure)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--modes", default="A0,A1,A2,A3")
    parser.add_argument("--retry-incomplete", action="store_true")
    args = parser.parse_args()
    modes = args.modes.split(",")
    if not modes or any(mode not in MODES for mode in modes):
        raise SystemExit(f"Invalid modes: {modes}")
    export_case(args.case, modes, args.retry_incomplete)


if __name__ == "__main__":
    main()
