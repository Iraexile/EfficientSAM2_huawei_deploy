"""Recapture D3 candidate states and gate fixed-ID replay before any timing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .historical import MVP02
from .io_utils import error_metrics, sha256_array, sha256_file, write_csv, write_json

from v3_mvp02_historical_src.assets import VIDEO  # noqa: E402
from v3_mvp02_historical_src.block_selection import indices_from_blocks, make_result  # noqa: E402
from v3_mvp02_historical_src.closed_loop import install_phase_d_selector  # noqa: E402
from v3_mvp02_historical_src.runtime import (  # noqa: E402
    install_layer_budget_selector, p0,
)

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
RAW = HERE / "results/raw"
SUMMARY = HERE / "results/summary"
CORRECTNESS = HERE / "results/correctness"
HISTORY = MVP02 / "results/closed_loop"
HISTORICAL_NPZ = HISTORY / "raw/D3_Protect_L0.npz"
HISTORICAL_EVENTS = HISTORY / "selection_events_D3_Protect_L0.json"
ACTIVE = set(range(7, 18))
STATE_FRAMES = {7, 12, 17}
BUDGETS = [256, 128, 128, 128]


class OutputAndStateRecorder:
    """Outer read-only instrumentation; the selector remains the actual runtime."""

    def __init__(self, predictor, frame_state, *, save_states: bool, run_id: str):
        self.predictor = predictor
        self.frame_state = frame_state
        self.save_states = save_states
        self.run_id = run_id
        self.pending = {}
        self.rows = []
        self.generated_rows = []
        self.files = []
        self.handles = []
        self.originals = []
        self.reference = np.load(HISTORICAL_NPZ, allow_pickle=False)
        self.output_dir = RAW / "candidate_states"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def wanted_state(self, frame: int, layer: int) -> bool:
        return self.save_states and frame in ACTIVE and (layer > 0 or frame in STATE_FRAMES)

    def attach(self):
        for layer_id, layer in enumerate(self.predictor.memory_attention.layers):
            def pre_hook(module, args, kwargs, li=layer_id):
                frame = int(self.frame_state["frame"])
                if frame in ACTIVE:
                    tgt = kwargs["tgt"] if "tgt" in kwargs else args[0]
                    self.pending[(frame, li)] = {
                        "layer_input": tgt.detach().float().cpu().numpy().copy()
                    }

            def post_hook(module, args, kwargs, output, li=layer_id):
                frame = int(self.frame_state["frame"])
                key = (frame, li)
                record = self.pending.get(key)
                if record is None:
                    return
                actual = output.detach().float().cpu().numpy().copy()
                expected = self.reference[f"f{frame:03d}_l{li}_layer_output"]
                self.rows.append({
                    "run_id": self.run_id, "frame": frame, "layer": li, "stage": "layer_output",
                    **error_metrics(actual, expected),
                })
                if self.wanted_state(frame, li):
                    record["layer_output"] = actual
                    path = self.output_dir / f"f{frame:03d}_l{li}.npz"
                    np.savez(path, **record)
                    self.files.append(path)
                del self.pending[key]

            self.handles.append(layer.register_forward_pre_hook(pre_hook, with_kwargs=True))
            self.handles.append(layer.register_forward_hook(post_hook, with_kwargs=True))
            module = layer.cross_attn_image
            original = module.forward
            self.originals.append((module, original))

            def make_wrapper(mod, original_forward, li):
                def wrapper(*args, **kwargs):
                    frame = int(self.frame_state["frame"])
                    key = (frame, li)
                    wanted = self.wanted_state(frame, li)
                    q = args[0] if len(args) > 0 else kwargs["q"]
                    k = args[1] if len(args) > 1 else kwargs["k"]
                    v = args[2] if len(args) > 2 else kwargs["v"]
                    num_excl = int(args[3] if len(args) > 3 else kwargs.get("num_k_exclude_rope", 0))
                    if wanted:
                        record = self.pending.setdefault(key, {})
                        record.update({
                            "q": q.detach().float().cpu().numpy().copy(),
                            "k": k.detach().float().cpu().numpy().copy(),
                            "v": v.detach().float().cpu().numpy().copy(),
                            "num_obj_ptr_tokens": np.int64(num_excl),
                        })
                        mem_masks = mod.mem_info["mem_masks"].get(mod.mem_info["obj_idx"])
                        record["mem_mask"] = mem_masks[li].detach().cpu().numpy().copy()
                    result = original_forward(*args, **kwargs)
                    if frame in ACTIVE:
                        actual = result[0].detach().float().cpu().numpy().copy()
                        expected = self.reference[f"f{frame:03d}_l{li}_ca_output"]
                        self.rows.append({
                            "run_id": self.run_id, "frame": frame, "layer": li, "stage": "ca_output",
                            **error_metrics(actual, expected),
                        })
                        if wanted:
                            self.pending[key]["ca_output"] = actual
                    return result
                return wrapper

            module.forward = make_wrapper(module, original, layer_id)

        def final_hook(module, args, output):
            frame = int(self.frame_state["frame"])
            if frame in ACTIVE:
                actual = output.detach().float().cpu().numpy().copy()
                expected = self.reference[f"f{frame:03d}_memory_attention_output"]
                self.rows.append({
                    "run_id": self.run_id, "frame": frame, "layer": -1,
                    "stage": "memory_attention_output", **error_metrics(actual, expected),
                })
                if self.save_states:
                    path = self.output_dir / f"f{frame:03d}_memory_attention_output.npy"
                    np.save(path, actual, allow_pickle=False)
                    self.files.append(path)

        self.handles.append(self.predictor.memory_attention.register_forward_hook(final_hook))
        return self.restore

    def check_generated(self, frame: int, layers) -> None:
        for layer, mask in enumerate(layers):
            key = f"f{frame:03d}_l{layer}_generated_fifo_mask"
            if key not in self.reference:
                continue
            actual = mask.detach().cpu().numpy().copy()
            expected = self.reference[key]
            self.generated_rows.append({
                "run_id": self.run_id, "frame": frame, "layer": layer,
                **error_metrics(actual, expected),
            })

    def restore(self):
        for handle in self.handles:
            handle.remove()
        for module, original in self.originals:
            module.forward = original
        self.reference.close()


def event_checks(events: list[dict], expected: list[dict], run_id: str) -> list[dict]:
    rows = []
    for index, (actual, reference) in enumerate(zip(events, expected)):
        actual_blocks = actual.get("block_ids")
        implicit_full = (
            actual_blocks is None and actual["block_budget"] == 256
            and bool(actual["original_path"])
        )
        if implicit_full:
            # The untouched vendor path implicitly retains every condition token.
            actual_blocks = list(range(256))
        rows.append({
            "run_id": run_id, "event_index": index,
            "frame": actual["frame"], "layer": actual["layer"],
            "frame_layer_match": (actual["frame"], actual["layer"]) == (reference["frame"], reference["layer"]),
            "block_ids_source": "implicit_full_original_path" if implicit_full else "explicit",
            "block_ids_bitwise": actual_blocks == reference.get("block_ids"),
            "smr_mask_sha256_match": actual["smr_mask_sha256"] == reference["smr_mask_sha256"],
            "history_count_match": actual["history_token_count"] == reference["history_token_count"],
            "object_pointer_count_match": actual["num_obj_ptr_tokens"] == reference["num_obj_ptr_tokens"],
            "actual_nk_match": actual["actual_nk"] == reference["actual_nk"],
        })
    return rows


def run_one(mode: str) -> dict:
    run_id = "d3_online_recapture" if mode == "online" else "d3_fixed_id_replay"
    print(f"START {run_id}", flush=True)
    expected_events = json.loads(HISTORICAL_EVENTS.read_text(encoding="utf-8"))
    expected_by_key = {(event["frame"], event["layer"]): event for event in expected_events}
    predictor = p0.build_predictor("topk")
    predictor.eval()
    frame_state = {"frame": -1}
    events = []
    recorder = OutputAndStateRecorder(predictor, frame_state, save_states=mode == "online", run_id=run_id)
    if mode == "online":
        consumed = {}
        restore_selector = install_phase_d_selector(
            predictor, BUDGETS, events, frame_state, ACTIVE, consumed,
        )
    else:
        def fixed_selector(frame, layer, non_conditioning, budget):
            reference = expected_by_key[(frame, layer)]
            blocks = np.asarray(reference["block_ids"], dtype=np.int64)
            if len(blocks) != budget:
                raise RuntimeError(f"Historical budget mismatch at F{frame} L{layer}")
            return make_result(
                inference_frame_id=frame, layer_id=layer, method="D3-Fixed-ID",
                block_budget=budget, token_indices=indices_from_blocks(blocks),
                block_ids=blocks, block_scores=None, non_conditioning_tokens=non_conditioning,
            )

        restore_selector = install_layer_budget_selector(
            predictor, BUDGETS, events, frame_state, selector=fixed_selector,
            active_frames=ACTIVE, capture_block_ids=True,
        )
    restore_recorder = recorder.attach()
    import sam2.modeling.sam2_base as sb
    original_track_step = sb.SAM2Base.track_step

    def tracked_step(self, frame_idx, *args, **kwargs):
        frame_state["frame"] = frame_idx
        output = original_track_step(self, frame_idx, *args, **kwargs)
        stack = self.mem_info.get("mem_masks_stack", {}).get(0, [])
        if stack:
            recorder.check_generated(frame_idx, stack[-1])
        return output

    sb.SAM2Base.track_step = tracked_step
    masks = []
    condition = None
    condition_before = condition_after = None
    started = time.time()
    try:
        with torch.inference_mode():
            state = predictor.init_state(video_path=str(VIDEO))
            predictor.add_new_points_or_box(
                inference_state=state, frame_idx=0, obj_id=p0.OBJ_ID, box=p0.BOX,
            )
            for frame_idx, _, video_res_masks in predictor.propagate_in_video_wj(
                state, max_frame_num_to_track=17
            ):
                masks.append((video_res_masks[0, 0] > 0).detach().cpu().numpy().copy())
                if frame_idx == 0:
                    condition = state["output_dict_per_obj"][0]["cond_frame_outputs"][0]
                    condition_before = condition["maskmem_features"].detach().cpu().contiguous().view(torch.uint16).numpy().copy()
            if condition is None:
                raise RuntimeError("Conditioning output missing")
            condition_after = condition["maskmem_features"].detach().cpu().contiguous().view(torch.uint16).numpy().copy()
    finally:
        sb.SAM2Base.track_step = original_track_step
        restore_recorder()
        restore_selector()

    actual_masks = np.stack(masks)
    with np.load(HISTORICAL_NPZ, allow_pickle=False) as historical:
        reference_masks = historical["masks"]
        mask_metrics = error_metrics(actual_masks, reference_masks)
    checks = event_checks(events, expected_events, run_id)
    output_pass = bool(recorder.rows) and all(row["bitwise"] for row in recorder.rows)
    generated_pass = bool(recorder.generated_rows) and all(row["bitwise"] for row in recorder.generated_rows)
    events_pass = len(events) == len(expected_events) == 44 and all(
        all(value for key, value in row.items() if key.endswith("_match") or key.endswith("_bitwise"))
        for row in checks
    )
    condition_unmodified = bool(np.array_equal(condition_before, condition_after))
    result = {
        "run_id": run_id, "mode": mode, "event_count": len(events),
        "events_pass": events_pass, "output_row_count": len(recorder.rows),
        "all_ca_layer_and_final_outputs_bitwise_historical": output_pass,
        "generated_fifo_row_count": len(recorder.generated_rows),
        "all_generated_fifo_bitwise_historical": generated_pass,
        "final_masks": mask_metrics, "condition_memory_unmodified": condition_unmodified,
        "condition_memory_sha256_before": sha256_array(condition_before),
        "condition_memory_sha256_after": sha256_array(condition_after),
        "raw_state_file_count": len(recorder.files),
        "wall_time_s_quality_only_not_profiling": time.time() - started,
    }
    result["status"] = "PASS" if all([
        events_pass, output_pass, generated_pass, mask_metrics["bitwise"], condition_unmodified,
        len(recorder.rows) == 99,
    ]) else "FAIL"
    write_csv(CORRECTNESS / f"{run_id}_outputs.csv", recorder.rows)
    write_csv(CORRECTNESS / f"{run_id}_generated_fifo.csv", recorder.generated_rows)
    write_csv(CORRECTNESS / f"{run_id}_events.csv", checks)
    write_json(CORRECTNESS / f"{run_id}.json", result)
    if mode == "online":
        np.savez(RAW / "d3_online_masks.npz", masks=actual_masks)
        manifest = [{
            "path": str(path.relative_to(HERE)), "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        } for path in sorted(recorder.files)]
        write_json(SUMMARY / "d3_capture_manifest.json", {
            "run_id": run_id, "files": manifest,
            "arrays_per_state": [
                "q", "k", "v", "mem_mask", "num_obj_ptr_tokens", "layer_input",
                "ca_output", "layer_output",
            ],
            "state_cases": "L1-L3 F7-F17 plus L0 F7/F12/F17",
            "raw_not_git_delivered": True,
        })
    print(json.dumps(result, indent=2), flush=True)
    del predictor, state
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["online", "fixed", "all"], default="all")
    args = parser.parse_args()
    online = run_one("online") if args.mode in ("online", "all") else json.loads(
        (CORRECTNESS / "d3_online_recapture.json").read_text(encoding="utf-8")
    )
    fixed = run_one("fixed") if args.mode in ("fixed", "all") and online["status"] == "PASS" else None
    gate = {
        "phase": "A-preflight", "online_recapture_status": online["status"],
        "fixed_replay_status": None if fixed is None else fixed["status"],
        "fixed_id_replay_equivalence_verified": fixed is not None and fixed["status"] == "PASS",
        "profiling_eligible": online["status"] == "PASS" and fixed is not None and fixed["status"] == "PASS",
        "equivalence_contract": "All recorded Block IDs, SMR masks, CA/layer/final MA outputs, generated FIFO and final masks bitwise equal historical D3",
        "performance_claim_forbidden_if_false": True,
    }
    write_json(CORRECTNESS / "phase_a_replay_gate.json", gate)
    print(json.dumps(gate, indent=2), flush=True)
    if not gate["profiling_eligible"] and args.mode == "all":
        raise SystemExit("D3 replay equivalence gate failed; profiling is not eligible")


if __name__ == "__main__":
    main()
