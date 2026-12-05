"""Capture real causal U50-O1 DAVIS traces without changing historical adapters.

The historical selector remains the executing implementation. A local wrapper only
requests its existing detailed tensors on the preregistered target frame/object
and persists CPU references. E0 denotes the same-state full-condition probe;
U50 denotes the actual candidate serial closed-loop execution.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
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
FEASIBILITY = SM / "v3_feasibility_first"
sys.path.insert(0, str(FEASIBILITY / "src"))
sys.path.insert(0, str(SM))

import davis_runtime as dr  # noqa: E402
from v3_layer_sensitivity.src.block_selection import indices_from_blocks  # noqa: E402

PROTOCOL = ROOT / "configs" / "protocol.json"
TRACE_ROOT = ROOT / "artifacts" / "traces"
PUBLISHED_MANIFESTS = ROOT / "results" / "trace_manifest"
DATASET_MANIFEST = FEASIBILITY / "manifests" / "dataset_manifest.csv"
DEVELOPMENT_CASE = {
    "case_id": "development_dogagility_f07_o0",
    "subset": "train",
    "sequence": "dog-agility",
    "frame": 7,
    "obj_idx": 0,
    "object_id": 1,
    "role": "Train development smoke only; not a formal hardware case",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def load_cases() -> dict[str, dict]:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    cases = {case["case_id"]: case for case in protocol["phase_a"]["hardware_cases"]}
    cases[DEVELOPMENT_CASE["case_id"]] = DEVELOPMENT_CASE
    return cases


def validate_case_against_manifest(case: dict) -> dict:
    with DATASET_MANIFEST.open("r", encoding="utf-8", newline="") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["subset"] == case["subset"] and row["sequence"] == case["sequence"]
        ]
    if len(rows) != 1 or rows[0]["status"] != "PASS":
        raise RuntimeError(f"Missing validated dataset row for {case['case_id']}")
    row = rows[0]
    object_ids = [int(value) for value in row["first_frame_object_ids"].split(";")]
    if not 0 <= case["frame"] < int(row["frame_count"]):
        raise RuntimeError(f"Target frame is outside {case['sequence']}")
    if not 0 <= case["obj_idx"] < len(object_ids):
        raise RuntimeError(f"Target obj_idx is outside {case['sequence']}")
    if object_ids[case["obj_idx"]] != case["object_id"]:
        raise RuntimeError(f"Object identity disagrees for {case['case_id']}")
    return {
        "frame_count": int(row["frame_count"]),
        "height": int(row["height"]),
        "width": int(row["width"]),
        "first_frame_object_ids": object_ids,
        "dataset_manifest_sha256": sha256_file(DATASET_MANIFEST),
    }


class TraceWriter:
    def __init__(self, partial: Path):
        self.partial = partial
        self.partial.mkdir(parents=True, exist_ok=False)
        self.records = []
        self.saved = set()

    def save(self, name: str, value, *, preserve_numpy: bool = False) -> None:
        if name in self.saved:
            raise RuntimeError(f"Duplicate trace tensor: {name}")
        if torch.is_tensor(value):
            original_dtype = str(value.dtype)
            if preserve_numpy:
                array = value.detach().cpu().numpy().copy()
            else:
                array = value.detach().float().cpu().numpy().copy()
        else:
            original_dtype = str(np.asarray(value).dtype)
            array = np.asarray(value).copy()
        if not np.isfinite(array).all():
            raise RuntimeError(f"Non-finite trace tensor: {name}")
        relative = Path("tensors") / f"{name}.npy"
        destination = self.partial / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as handle:
            np.save(handle, array, allow_pickle=False)
        self.saved.add(name)
        self.records.append({
            "name": name,
            "path": relative.as_posix(),
            "shape": list(array.shape),
            "saved_dtype": str(array.dtype),
            "source_dtype": original_dtype,
            "bytes": destination.stat().st_size,
            "sha256": sha256_file(destination),
        })

    def manifest(self) -> list[dict]:
        return list(self.records)


class CaptureInstaller:
    def __init__(self, case: dict, writer: TraceWriter):
        self.case = case
        self.writer = writer
        self.handles = []
        self.qkv_ids = {}
        self.original_condition_forward = dr._closed_loop.condition_forward
        self.original_installer = dr.install_phase_d_selector

    def active(self, frame_state: dict) -> bool:
        return bool(
            int(frame_state["frame"]) == self.case["frame"]
            and int(frame_state["obj_idx"]) == self.case["obj_idx"]
        )

    @staticmethod
    def argument(args, kwargs, index: int, name: str):
        return args[index] if len(args) > index else kwargs[name]

    def install(self, predictor, budgets, events, frame_state, active_frames, consumed_sink):
        def capturing_condition_forward(
            module, q, k, v, num_k_exclude_rope, layer_idx, selection,
            capture_details=False,
        ):
            target = bool(
                self.active(frame_state)
                and int(selection.layer_id) == int(layer_idx)
                and int(selection.inference_frame_id) == self.case["frame"]
            )
            if target:
                capture_details = True
            out, recent, details = self.original_condition_forward(
                module, q, k, v, num_k_exclude_rope, layer_idx, selection,
                capture_details=capture_details,
            )
            if target:
                layer = int(layer_idx)
                prefix = f"layer{layer}"
                if selection.method == "Oracle-Full-Probe":
                    kind = "e0"
                    self.qkv_ids[layer] = (id(q), id(k), id(v))
                    self.writer.save(f"{prefix}/q_pre_projection", q)
                    self.writer.save(f"{prefix}/k_pre_projection", k)
                    self.writer.save(f"{prefix}/v_pre_projection", v)
                    mem_mask = module.mem_info["mem_masks"][module.mem_info["obj_idx"]][layer]
                    self.writer.save(f"{prefix}/history_mask", mem_mask, preserve_numpy=True)
                    history_ids = 4096 + np.nonzero(mem_mask.detach().cpu().numpy())[0].astype(np.int64)
                    self.writer.save(f"{prefix}/history_token_ids", history_ids)
                elif selection.method == "O1":
                    kind = "u50"
                    if self.qkv_ids.get(layer) != (id(q), id(k), id(v)):
                        raise RuntimeError(f"E0/U50 probes do not share q/k/v at L{layer}")
                    block_ids = np.asarray(selection.block_ids, dtype=np.int64)
                    self.writer.save(f"{prefix}/block_ids", block_ids)
                    self.writer.save(
                        f"{prefix}/condition_token_ids",
                        indices_from_blocks(block_ids),
                    )
                else:
                    raise RuntimeError(f"Unexpected selection method on target: {selection.method}")
                self.writer.save(f"{prefix}/{kind}_ca_output", out)
                self.writer.save(f"{prefix}/{kind}_recent_scores", recent[0])
                self.writer.save(f"{prefix}/{kind}_recent_v", recent[1])
                self.writer.save(f"{prefix}/{kind}_q_post_rope", details["q_post_rope"])
                self.writer.save(f"{prefix}/{kind}_k_post_rope", details["k_post_rope"])
                self.writer.save(f"{prefix}/{kind}_v_projected", details["v_post_rope"])
                self.writer.save(
                    f"{prefix}/{kind}_k_packed_pre_projection",
                    details["k_packed_pre_projection"],
                )
                self.writer.save(
                    f"{prefix}/{kind}_v_packed_pre_projection",
                    details["v_packed_pre_projection"],
                )
            return out, recent, details

        dr._closed_loop.condition_forward = capturing_condition_forward
        restore_historical = self.original_installer(
            predictor, budgets, events, frame_state, active_frames, consumed_sink,
        )

        def ma_pre(module, args, kwargs):
            if not self.active(frame_state):
                return
            curr = self.argument(args, kwargs, 0, "curr")
            memory = self.argument(args, kwargs, 1, "memory")
            curr_pos = self.argument(args, kwargs, 2, "curr_pos")
            memory_pos = self.argument(args, kwargs, 3, "memory_pos")
            if isinstance(curr, list):
                if len(curr) != 1 or not isinstance(curr_pos, list) or len(curr_pos) != 1:
                    raise RuntimeError("Expected one current image feature and position list entry")
                curr, curr_pos = curr[0], curr_pos[0]
            self.writer.save("ma_input/curr", curr)
            self.writer.save("ma_input/curr_pos", curr_pos)
            self.writer.save("ma_input/memory", memory)
            self.writer.save("ma_input/memory_pos", memory_pos)

        def ma_post(module, args, output):
            if self.active(frame_state):
                self.writer.save("references/u50_memory_attention_output", output)

        self.handles.append(predictor.memory_attention.register_forward_pre_hook(ma_pre, with_kwargs=True))
        self.handles.append(predictor.memory_attention.register_forward_hook(ma_post))
        for layer_id, layer in enumerate(predictor.memory_attention.layers):
            def layer_pre(module, args, kwargs, li=layer_id):
                if self.active(frame_state):
                    tgt = self.argument(args, kwargs, 0, "tgt")
                    self.writer.save(f"layer{li}/layer_input_tgt", tgt)

            def layer_post(module, args, output, li=layer_id):
                if self.active(frame_state):
                    self.writer.save(f"references/u50_layer{li}_output", output)

            self.handles.append(layer.register_forward_pre_hook(layer_pre, with_kwargs=True))
            self.handles.append(layer.register_forward_hook(layer_post))

        def restore():
            for handle in reversed(self.handles):
                handle.remove()
            restore_historical()
            dr._closed_loop.condition_forward = self.original_condition_forward

        return restore


def source_hashes() -> dict:
    files = {
        "protocol": PROTOCOL,
        "capture_trace": HERE / "capture_trace.py",
        "davis_adapter": FEASIBILITY / "src" / "davis_runtime.py",
        "historical_closed_loop": SM / "v3_layer_sensitivity" / "src" / "closed_loop.py",
        "historical_runtime": SM / "v3_layer_sensitivity" / "src" / "runtime.py",
        "historical_replay": SM / "v3_layer_sensitivity" / "src" / "replay.py",
        "authoritative_block_selection": SM / "v3_layer_sensitivity" / "src" / "block_selection.py",
        "checkpoint": Path(dr.p0.CKPT),
    }
    return {name: sha256_file(path) for name, path in files.items()}


def historical_bike_ids_match(target_events: list[dict]) -> bool | None:
    path = FEASIBILITY / "results" / "raw" / "track_a" / "U50" / "bike-packing" / "selection_events.json"
    if not path.is_file():
        return None
    events = json.loads(path.read_text(encoding="utf-8"))
    expected = [
        event for event in events
        if event.get("event") == "condition_select"
        and event.get("frame") == 7 and event.get("obj_idx") == 0
    ]
    expected.sort(key=lambda event: event["layer"])
    actual = sorted(target_events, key=lambda event: event["layer"])
    return len(actual) == len(expected) == 4 and all(
        a["block_ids"] == b["block_ids"] for a, b in zip(actual, expected)
    )


def verify_saved_trace(final_dir: Path, manifest: dict) -> None:
    expected_layers = {f"layer{layer}" for layer in range(4)}
    for record in manifest["tensors"]:
        path = final_dir / record["path"]
        if not path.is_file() or path.stat().st_size != record["bytes"]:
            raise RuntimeError(f"Missing or truncated trace file: {record['path']}")
        if sha256_file(path) != record["sha256"]:
            raise RuntimeError(f"Trace hash mismatch: {record['path']}")
        array = np.load(path, allow_pickle=False, mmap_mode="r")
        if list(array.shape) != record["shape"] or str(array.dtype) != record["saved_dtype"]:
            raise RuntimeError(f"Trace metadata mismatch: {record['path']}")
    for layer in range(4):
        for kind in ("e0", "u50"):
            for suffix in (
                "ca_output", "recent_scores", "recent_v", "q_post_rope",
                "k_post_rope", "v_projected", "k_packed_pre_projection",
                "v_packed_pre_projection",
            ):
                name = f"layer{layer}/{kind}_{suffix}"
                if name not in {record["name"] for record in manifest["tensors"]}:
                    raise RuntimeError(f"Missing required reference: {name}")
    if {event["layer"] for event in manifest["target_events"]} != {0, 1, 2, 3}:
        raise RuntimeError("Target events do not cover exactly four layers")
    if set(manifest["captured_layer_groups"]) != expected_layers:
        raise RuntimeError("Capture groups are incomplete")


def capture(case: dict, davis_root: Path, retry_incomplete: bool = False) -> Path:
    dataset = validate_case_against_manifest(case)
    final_dir = TRACE_ROOT / case["case_id"]
    partial = TRACE_ROOT / f".{case['case_id']}.partial"
    manifest_path = final_dir / "trace_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") == "PASS" and manifest.get("source_sha256") == source_hashes():
            verify_saved_trace(final_dir, manifest)
            print(f"SKIP completed {case['case_id']}", flush=True)
            return final_dir
        raise RuntimeError(f"Completed trace has stale identity: {final_dir}")
    if final_dir.exists():
        raise RuntimeError(f"Incomplete final path already exists: {final_dir}")
    if partial.exists():
        if not retry_incomplete:
            raise RuntimeError(f"Incomplete capture exists; use --retry-incomplete after review: {partial}")
        shutil.rmtree(partial)

    writer = TraceWriter(partial)
    original_installer_symbol = dr.install_phase_d_selector
    installer = CaptureInstaller(case, writer)

    def install_wrapper(predictor, budgets, events, frame_state, active_frames, consumed_sink):
        return installer.install(
            predictor, budgets, events, frame_state, active_frames, consumed_sink,
        )

    dr.install_phase_d_selector = install_wrapper
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = utc_now()
    try:
        result = dr.run_video(
            config_id="U50",
            budgets=[128, 128, 128, 128],
            subset=case["subset"],
            sequence=case["sequence"],
            davis_root=davis_root,
            prediction_root=partial / "predictions",
        )
        target_events = [
            event for event in result["events"]
            if event.get("event") == "condition_select"
            and event.get("frame") == case["frame"]
            and event.get("obj_idx") == case["obj_idx"]
        ]
        target_events.sort(key=lambda event: event["layer"])
        if len(target_events) != 4 or any(event["method"] != "O1" for event in target_events):
            raise RuntimeError(f"Invalid target selection events: {target_events}")
        if len(result["frame_names"]) != dataset["frame_count"]:
            raise RuntimeError("Trace source was not a complete causal video run")
        if not result["condition_memory_unmodified"]:
            raise RuntimeError("Conditioning memory changed during capture")
        groups = sorted({record["name"].split("/")[0] for record in writer.records if record["name"].startswith("layer")})
        bike_match = historical_bike_ids_match(target_events) if case["case_id"] == "bike_f07_o0" else None
        if bike_match is False:
            raise RuntimeError("New bike F7 O1 IDs differ from the historical U50 closed loop")
        manifest = {
            "trace_contract": "V3-MVP05-real-causal-U50-O1-v1",
            "status": "PASS",
            "case": case,
            "dataset": dataset,
            "capture_started_utc": started,
            "capture_finished_utc": utc_now(),
            "trace_source": "Complete causal U50-O1 run from first-frame GT; no later GT or injected reference state",
            "controlled_reference": "E0 full-condition and U50 compact probes share the exact target-layer q/k/v and history mask",
            "serial_reference": "U50 layer outputs and final Memory Attention output come from the actual four-layer candidate execution",
            "complete_video_frames": len(result["frame_names"]),
            "complete_video_object_ids": result["object_ids"],
            "all_logits_finite": bool(np.isfinite(result["logits"]).all()),
            "complete_video_masks_sha256": sha256_array(result["masks"]),
            "complete_video_logits_sha256": sha256_array(result["logits"]),
            "condition_memory_unmodified": result["condition_memory_unmodified"],
            "condition_memory_sha256_before": result["condition_memory_sha256_before"],
            "condition_memory_sha256_after": result["condition_memory_sha256_after"],
            "selector_events_total": len(result["events"]),
            "target_events": target_events,
            "historical_bike_ids_match": bike_match,
            "wall_time_s_quality_only_not_profiling": result["wall_time_s_quality_only_not_profiling"],
            "source_sha256": source_hashes(),
            "environment": {
                "python": sys.version,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
                "future_ground_truth_used": False,
            },
            "captured_layer_groups": groups,
            "tensors": writer.manifest(),
            "large_artifact_git_policy": "Local-only; this manifest and all file hashes are the published trace identity",
        }
        write_json(partial / "trace_manifest.json", manifest)
        os.rename(partial, final_dir)
        verify_saved_trace(final_dir, manifest)
        write_json(PUBLISHED_MANIFESTS / f"{case['case_id']}.json", manifest)
        print(json.dumps({
            "case_id": case["case_id"], "status": "PASS",
            "frames": len(result["frame_names"]),
            "tensor_files": len(writer.records),
            "historical_bike_ids_match": bike_match,
            "path": str(final_dir),
        }, indent=2, ensure_ascii=False), flush=True)
        return final_dir
    except Exception as error:
        failure = {
            "status": "FAIL",
            "case": case,
            "started_utc": started,
            "failed_utc": utc_now(),
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
            "source_sha256": source_hashes(),
        }
        write_json(partial / "failure.json", failure)
        write_json(ROOT / "results" / "failures" / f"{case['case_id']}.json", failure)
        raise
    finally:
        dr.install_phase_d_selector = original_installer_symbol


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=sorted(load_cases()))
    parser.add_argument("--davis-root", type=Path, required=True)
    parser.add_argument("--retry-incomplete", action="store_true")
    args = parser.parse_args()
    capture(load_cases()[args.case], args.davis_root.resolve(), args.retry_incomplete)


if __name__ == "__main__":
    main()
