"""B1: one independent causal Q2-RF bedroom18 closed loop (F0-F17)."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .phase_b_common import (
    ACTIVE_FRAMES, BUDGETS, CALIBRATION_FRAMES, CORRECTNESS, D_MODEL,
    E0_RAW, LAYERS, NQ, RAW, SUMMARY,
    build_causal_basis, build_q2_metadata, post_rope_qk, q2_select,
    selection_for,
)
from v3_mvp03_src.io_utils import sha256_array, sha256_file, write_json
from v3_mvp02_historical_src.block_selection import indices_from_blocks
from v3_mvp02_historical_src.closed_loop import install_phase_d_trace
from v3_mvp02_historical_src.runtime import condition_forward, p0

RUN_ID = "Q2_RF_Causal"
RUN_RAW = RAW / "phase_b_closed_loop"
CALIBRATION_RAW = RAW / "phase_b_closed_loop_calibration"
BASIS_RAW = RAW / "phase_b_closed_loop_basis"


def _attention_flops(nk: int) -> dict:
    value = int(2 * NQ * nk * D_MODEL)
    return {"main_qk_flops": value, "main_pv_flops": value}


def run_rf() -> tuple[dict, dict]:
    predictor = p0.build_predictor("topk")
    predictor.eval()
    frame_state = {"frame": -1}
    events, traces, generated, consumed, memory = [], {}, {}, {}, {}
    masks, logits = [], []
    calibration = {(frame, layer): {} for frame in CALIBRATION_FRAMES for layer in LAYERS}
    bases, metadata, f7_blocks = {}, {}, {}
    basis_ready = {"value": False}
    calibration_rows, basis_rows, selector_rows = [], [], []
    originals = []
    restore_trace = install_phase_d_trace(predictor, frame_state, set(ACTIVE_FRAMES), traces)

    for layer_id, layer in enumerate(predictor.memory_attention.layers):
        module = layer.cross_attn_image
        original = module.forward
        originals.append((module, original))

        def make_wrapper(mod, original_forward, li):
            def wrapper(*args, **kwargs):
                frame = int(frame_state["frame"])
                mem_masks = mod.mem_info["mem_masks"].get(mod.mem_info["obj_idx"])
                smr_active = bool(mod.mem_info["enable_mem_prune"]) and mem_masks is not None and len(mem_masks) != 0
                q = args[0] if args else kwargs["q"]
                k = args[1] if len(args) > 1 else kwargs["k"]
                v = args[2] if len(args) > 2 else kwargs["v"]
                num_excl = args[3] if len(args) > 3 else kwargs.get("num_k_exclude_rope", 0)
                layer_idx = args[4] if len(args) > 4 else kwargs.get("layer_idx", li)

                if frame in CALIBRATION_FRAMES and li in LAYERS:
                    # Original path first; extra features cannot alter this frame's output.
                    output = original_forward(*args, **kwargs)
                    key = (frame, li)
                    if calibration[key]:
                        raise RuntimeError(f"Duplicate RF calibration call F{frame} L{li}")
                    torch.cuda.synchronize(); started = time.perf_counter_ns()
                    q_post, k_post = post_rope_qk(mod, q, k)
                    q_np = q_post.detach().cpu().numpy().copy()
                    k_np = k_post.detach().cpu().numpy().copy()
                    torch.cuda.synchronize()
                    calibration[key] = {"q": q_np, "k": k_np}
                    calibration_rows.append({
                        "frame": frame, "layer": li,
                        "standalone_qk_projection_rope_and_d2h_ms": (time.perf_counter_ns() - started) / 1e6,
                        "q_sha256": sha256_array(q_np), "k_sha256": sha256_array(k_np),
                        "attention_oracle_calls": 0,
                    })
                    return output

                if not smr_active or frame not in ACTIVE_FRAMES:
                    return original_forward(*args, **kwargs)

                mem_mask = mem_masks[li]
                non_conditioning = int(mem_mask.sum()) + NQ + int(num_excl)
                consumed[(frame, li)] = mem_mask.detach().cpu().numpy().copy()
                selector_called = False
                selection_source = 7 if li in LAYERS else frame
                if li == 0:
                    out, recent = original_forward(*args, **kwargs)
                    blocks = np.arange(256, dtype=np.int64)
                    method = "E0"
                    original_path = True
                    selection = None
                else:
                    if not basis_ready["value"]:
                        raise RuntimeError("F7 arrived before causal basis construction")
                    if frame == 7:
                        # Q2 needs only projection/RoPE features, not an Attention probe.
                        q_post, k_post = post_rope_qk(mod, q, k)
                        torch.cuda.synchronize(); started = time.perf_counter_ns()
                        metadata[li] = build_q2_metadata(k_post, bases[li]["basis"])
                        torch.cuda.synchronize()
                        metadata_ms = (time.perf_counter_ns() - started) / 1e6
                        torch.cuda.synchronize(); started = time.perf_counter_ns()
                        blocks, scores = q2_select(q_post, metadata[li])
                        torch.cuda.synchronize()
                        selector_ms = (time.perf_counter_ns() - started) / 1e6
                        if len(blocks) != 128 or len(set(blocks.tolist())) != 128:
                            raise RuntimeError("Q2-RF selection budget/uniqueness failure")
                        f7_blocks[li] = blocks.copy()
                        selector_rows.extend([
                            {"layer": li, "stage": "f7_metadata", "wall_ms": metadata_ms},
                            {"layer": li, "stage": "f7_selector", "wall_ms": selector_ms},
                        ])
                        selector_called = True
                    else:
                        # No current Q/K features, scores, Oracle, or selection call here.
                        blocks = f7_blocks[li]
                    selection = selection_for(frame, li, blocks, non_conditioning, "Q2-RF")
                    out, recent, _ = condition_forward(
                        mod, q, k, v, num_excl, layer_idx, selection,
                    )
                    method = "Q2-RF"
                    original_path = False

                actual_nk = int(BUDGETS[li] * 16 + non_conditioning)
                event = {
                    "event": "condition_select", "frame": frame, "layer": li,
                    "method": method, "block_budget": BUDGETS[li],
                    "block_ids": blocks.tolist(),
                    "block_ids_sha256": hashlib.sha256(indices_from_blocks(blocks).tobytes(order="C")).hexdigest(),
                    "selection_source_frame": selection_source,
                    "selection_age_frames": frame - selection_source,
                    "selector_called": selector_called,
                    "selected_condition_tokens": BUDGETS[li] * 16,
                    "condition_compression_rate": BUDGETS[li] / 256.0,
                    "actual_nk": actual_nk, "probe_nk": 0,
                    "pre_smr_input_nk": int(k.shape[1]),
                    "history_token_count": int(mem_mask.sum()),
                    "non_conditioning_tokens": non_conditioning,
                    "num_obj_ptr_tokens": int(num_excl),
                    "original_path": original_path,
                    "oracle_full_attention_probes": 0,
                    "oracle_uses_candidate_current_state": False,
                    "full_condition_attention_mass": None,
                    "retained_condition_mass": None,
                    "condition_mass_retention": None,
                    "excluded_global_mass": None,
                    "query_mass_loss_p50": None, "query_mass_loss_p90": None,
                    "query_mass_loss_p99": None, "query_mass_loss_max": None,
                    "local_ca_relative_l2": 0.0 if li == 0 else None,
                    "mass_basis": "not measured in the real RF path; no hidden full-attention probe",
                    **_attention_flops(actual_nk),
                    "probe_qk_flops": 0, "probe_pv_flops": 0,
                    "total_qk_flops_including_probe": 2 * NQ * actual_nk * D_MODEL,
                    "total_pv_flops_including_probe": 2 * NQ * actual_nk * D_MODEL,
                    "smr_mask_sha256": hashlib.sha256(mem_mask.detach().cpu().numpy().tobytes(order="C")).hexdigest(),
                }
                events.append(event)
                if not torch.isfinite(out).all():
                    raise RuntimeError(f"Non-finite RF CA output F{frame} L{li}")
                return out, recent
            return wrapper

        module.forward = make_wrapper(module, original, layer_id)

    import sam2.modeling.sam2_base as sb
    original_track_step = sb.SAM2Base.track_step

    def tracked_step(self, frame_idx, *args, **kwargs):
        frame_state["frame"] = frame_idx
        output = original_track_step(self, frame_idx, *args, **kwargs)
        stack = self.mem_info.get("mem_masks_stack", {}).get(0, [])
        if stack:
            generated[frame_idx] = [m.detach().cpu().numpy().copy() for m in stack[-1]]
        return output

    sb.SAM2Base.track_step = tracked_step
    condition_out = None
    condition_before = condition_after = None
    wall_started = time.perf_counter()
    try:
        with torch.inference_mode():
            state = predictor.init_state(video_path=str(p0.FRAME_DIR))
            predictor.add_new_points_or_box(
                inference_state=state, frame_idx=0, obj_id=p0.OBJ_ID, box=p0.BOX,
            )
            for frame_idx, _, video_res_masks in predictor.propagate_in_video_wj(state, max_frame_num_to_track=17):
                current = video_res_masks[0, 0].detach().float().cpu().numpy().copy()
                logits.append(current)
                masks.append(current > 0)
                obj_output = state["output_dict_per_obj"][0]
                current_output = obj_output["cond_frame_outputs"].get(
                    frame_idx, obj_output["non_cond_frame_outputs"].get(frame_idx),
                )
                if current_output is not None and current_output.get("maskmem_features") is not None:
                    memory[frame_idx] = current_output["maskmem_features"].detach().float().cpu().numpy().copy()
                if frame_idx == 0:
                    condition_out = obj_output["cond_frame_outputs"][0]
                    condition_before = condition_out["maskmem_features"].detach().cpu().contiguous().view(torch.uint16).numpy().copy()
                if frame_idx == max(CALIBRATION_FRAMES):
                    # This happens after F6 and before the generator advances to F7.
                    for layer in LAYERS:
                        q_frames = [calibration[(f, layer)]["q"] for f in CALIBRATION_FRAMES]
                        k_frames = [calibration[(f, layer)]["k"] for f in CALIBRATION_FRAMES]
                        torch.cuda.synchronize(); started = time.perf_counter_ns()
                        bases[layer] = build_causal_basis(q_frames, k_frames)
                        torch.cuda.synchronize()
                        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
                        full = bases[layer]["full_basis"]
                        orthogonality = full.T @ full
                        basis_rows.append({
                            "layer": layer, "calibration_frames": list(CALIBRATION_FRAMES),
                            "source_maximum_frame": 6, "basis_wall_ms": elapsed_ms,
                            "orthogonality_max_absolute_error": float((orthogonality - torch.eye(D_MODEL, device="cuda")).abs().max()),
                            "coordinates_sha256": sha256_array(bases[layer]["coordinates"].cpu().numpy()),
                            "basis_sha256": sha256_array(bases[layer]["basis"].cpu().numpy()),
                        })
                    basis_ready["value"] = True
                    print("B1 CAUSAL BASIS ready after F6", flush=True)
                print(f"B1 RF frame={frame_idx}", flush=True)
            if condition_out is None or condition_before is None:
                raise RuntimeError("RF conditioning memory missing")
            condition_after = condition_out["maskmem_features"].detach().cpu().contiguous().view(torch.uint16).numpy().copy()
    finally:
        sb.SAM2Base.track_step = original_track_step
        restore_trace()
        for module, original in reversed(originals):
            module.forward = original

    result = {
        "run_id": RUN_ID, "budgets": list(BUDGETS), "masks": np.stack(masks), "logits": np.stack(logits),
        "events": events, "traces": traces, "generated": generated, "consumed": consumed,
        "memory": memory, "condition_memory_unmodified": bool(np.array_equal(condition_before, condition_after)),
        "condition_memory_sha256_before": sha256_array(condition_before),
        "condition_memory_sha256_after": sha256_array(condition_after),
        "wall_time_s_quality_only_not_profiling": time.perf_counter() - wall_started,
    }
    provenance = {
        "run_id": RUN_ID, "calibration_frames": list(CALIBRATION_FRAMES),
        "maximum_calibration_frame": max(CALIBRATION_FRAMES),
        "calibration_cases": len([item for item in calibration.values() if item]),
        "calibration_case_rows": calibration_rows, "basis_rows": basis_rows,
        "selector_rows": selector_rows,
        "basis_constructed_after_f6_before_f7": basis_ready["value"],
        "checkpoint_sha256": sha256_file(Path(p0.CKPT)), "video_path": str(p0.FRAME_DIR),
        "prompt_box": p0.BOX.tolist(), "object_id": p0.OBJ_ID,
        "tf32": False, "future_information_used": False,
        "frozen_mvp03_states_used_to_drive_run": False,
        "current_q2_or_o1_read_on_f8_f17": False,
        "full_attention_oracle_probes": 0,
        "payload_reuse_implemented": False,
    }
    return result, provenance


def save_raw(result: dict) -> None:
    RUN_RAW.mkdir(parents=True, exist_ok=True)
    arrays = {"masks": result["masks"], "logits": result["logits"]}
    for (frame, layer, stage), value in result["traces"].items():
        name = f"f{frame:03d}_memory_attention_output" if layer == -1 else f"f{frame:03d}_l{layer}_{stage}"
        arrays[name] = value
    for frame, value in result["memory"].items():
        arrays[f"f{frame:03d}_memory_encoder_output"] = value
    for frame, layers in result["generated"].items():
        for layer, value in enumerate(layers):
            arrays[f"f{frame:03d}_l{layer}_generated_fifo_mask"] = value
    for (frame, layer), value in result["consumed"].items():
        arrays[f"f{frame:03d}_l{layer}_consumed_fifo_mask"] = value
    np.savez_compressed(RUN_RAW / f"{result['run_id']}.npz", **arrays)
    write_json(RUN_RAW / f"selection_events_{result['run_id']}.json", result["events"])


def validate(result: dict, provenance: dict) -> dict:
    with np.load(E0_RAW, allow_pickle=False) as reference:
        early_masks = bool(np.array_equal(result["masks"][:7], reference["masks"][:7]))
        early_logits = bool(np.array_equal(result["logits"][:7], reference["logits"][:7]))
    active_events = [event for event in result["events"] if event["frame"] in ACTIVE_FRAMES]
    per_frame_tokens = {
        frame: sum(event["selected_condition_tokens"] for event in active_events if event["frame"] == frame)
        for frame in ACTIVE_FRAMES
    }
    f7_hashes = {(event["layer"]): event["block_ids_sha256"] for event in active_events if event["frame"] == 7 and event["layer"] in LAYERS}
    checks = {
        "all_18_frames": result["masks"].shape[0] == result["logits"].shape[0] == 18,
        "f0_f6_masks_bitwise_e0": early_masks,
        "f0_f6_logits_bitwise_e0": early_logits,
        "all_44_layer_events": len(active_events) == 44,
        "all_active_condition_tokens_10240": set(per_frame_tokens.values()) == {10240},
        "selector_calls_exactly_three": sum(event["selector_called"] for event in active_events) == 3,
        "selector_only_f7_l1_l3": all(event["selector_called"] == (event["frame"] == 7 and event["layer"] in LAYERS) for event in active_events),
        "f8_f17_reuse_f7_hashes": all(event["block_ids_sha256"] == f7_hashes[event["layer"]] for event in active_events if event["layer"] in LAYERS),
        "l0_original_full_path": all(event["original_path"] and event["block_budget"] == 256 for event in active_events if event["layer"] == 0),
        "condition_memory_unmodified": result["condition_memory_unmodified"],
        "all_logits_finite": bool(np.isfinite(result["logits"]).all()),
        "all_memory_finite": all(np.isfinite(value).all() for value in result["memory"].values()),
        "no_full_attention_probes": sum(event["oracle_full_attention_probes"] for event in active_events) == 0,
        "basis_after_f6_before_f7": provenance["basis_constructed_after_f6_before_f7"],
        "all_18_calibration_cases": provenance["calibration_cases"] == 18,
        "no_frozen_states_driving_run": not provenance["frozen_mvp03_states_used_to_drive_run"],
        "no_current_scores_on_reuse_frames": not provenance["current_q2_or_o1_read_on_f8_f17"],
    }
    return {
        "phase": "MVP04-B1", "run_id": RUN_ID,
        "status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
        "per_frame_condition_tokens": per_frame_tokens,
        "quality_evaluation_authorized": all(checks.values()),
        "performance_or_generalization_authorized_here": False,
    }


def main() -> None:
    causal_path = CORRECTNESS / "phase_b_causal_validation.json"
    if not causal_path.exists():
        raise RuntimeError("B0 validation is missing")
    causal = json.loads(causal_path.read_text(encoding="utf-8"))
    if causal.get("status") != "PASS" or not causal.get("b1_authorized"):
        raise RuntimeError("B0 gate has not passed; B1 is forbidden")
    result, provenance = run_rf()
    save_raw(result)
    write_json(CORRECTNESS / "phase_b_closed_loop_provenance.json", provenance)
    validation = validate(result, provenance)
    write_json(CORRECTNESS / "phase_b_closed_loop_validation.json", validation)
    print(json.dumps(validation, indent=2), flush=True)
    if validation["status"] != "PASS":
        raise RuntimeError("B1 correctness gate failed; quality screening is forbidden")


if __name__ == "__main__":
    main()
