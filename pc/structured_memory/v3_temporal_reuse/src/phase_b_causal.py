"""B0: causal F1-F6 calibration and frozen-state Q2-RF diagnostics.

The frozen replay in this file is deliberately not closed-loop evidence.  Its
only selection input is current F7 Q plus metadata built from current F7 K and
the causal basis.  Current-frame Q2/O1 values on later frames are references.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from .phase_b_common import (
    ACTIVE_FRAMES, CALIBRATION_FRAMES, CORRECTNESS, D3_EVENTS, D_MODEL,
    E0_RAW, LAYERS, MVP03_RAW, NQ, RAW, SCALE, SUMMARY,
    build_causal_basis, build_q2_metadata, full_selection, jaccard,
    post_rope_qk, q2_scores, q2_select, relative_l2, selection_for,
)
from v3_mvp03_src.phase_a_timing import load_case, prepare_module
from v3_mvp03_src.io_utils import sha256_array, sha256_file, write_csv, write_json
from v3_mvp02_historical_src.block_selection import select_scores
from v3_mvp02_historical_src.replay import oracle_scores
from v3_mvp02_historical_src.runtime import condition_forward, p0

CALIBRATION_RAW = RAW / "phase_b_causal_calibration"
BASIS_RAW = RAW / "phase_b_causal_basis"
SELECTION_RAW = RAW / "phase_b_causal_frozen_selections"


def _uint16_hash(value: torch.Tensor) -> str:
    return sha256_array(value.detach().cpu().contiguous().view(torch.uint16).numpy())


def collect_calibration() -> tuple[dict, list[dict], dict]:
    """Run the untouched model through F6, then compute read-only Q/K features."""
    predictor = p0.build_predictor("topk")
    predictor.eval()
    frame_state = {"frame": -1}
    features = {(frame, layer): {} for frame in CALIBRATION_FRAMES for layer in LAYERS}
    timing_rows = []
    originals = []

    for layer in LAYERS:
        module = predictor.memory_attention.layers[layer].cross_attn_image
        original = module.forward
        originals.append((module, original))

        def make_wrapper(mod, original_forward, layer_id):
            def wrapper(*args, **kwargs):
                # The model output and recent-frame semantics are returned untouched.
                output = original_forward(*args, **kwargs)
                frame = int(frame_state["frame"])
                if frame not in CALIBRATION_FRAMES:
                    return output
                key = (frame, layer_id)
                if features[key]:
                    raise RuntimeError(f"Duplicate calibration call F{frame} L{layer_id}")
                q = args[0] if args else kwargs["q"]
                k = args[1] if len(args) > 1 else kwargs["k"]
                torch.cuda.synchronize()
                started = time.perf_counter_ns()
                q_post, k_post = post_rope_qk(mod, q, k)
                q_np = q_post.detach().cpu().numpy().copy()
                k_np = k_post.detach().cpu().numpy().copy()
                torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter_ns() - started) / 1e6
                features[key] = {"q": q_np, "k": k_np}
                timing_rows.append({
                    "frame": frame, "layer": layer_id,
                    "standalone_qk_projection_rope_and_d2h_ms": elapsed_ms,
                    "q_sha256": sha256_array(q_np), "k_sha256": sha256_array(k_np),
                    "original_forward_returned_before_extra_work": True,
                    "attention_oracle_calls": 0,
                })
                return output
            return wrapper

        module.forward = make_wrapper(module, original, layer)

    import sam2.modeling.sam2_base as sb
    original_track_step = sb.SAM2Base.track_step

    def tracked_step(self, frame_idx, *args, **kwargs):
        frame_state["frame"] = frame_idx
        return original_track_step(self, frame_idx, *args, **kwargs)

    sb.SAM2Base.track_step = tracked_step
    masks, logits = [], []
    condition_out = None
    condition_before = condition_after = None
    wall_started = time.perf_counter()
    try:
        with torch.inference_mode():
            state = predictor.init_state(video_path=str(p0.FRAME_DIR))
            predictor.add_new_points_or_box(
                inference_state=state, frame_idx=0, obj_id=p0.OBJ_ID, box=p0.BOX,
            )
            for frame_idx, _, video_res_masks in predictor.propagate_in_video_wj(
                state, max_frame_num_to_track=max(CALIBRATION_FRAMES),
            ):
                current = video_res_masks[0, 0].detach().float().cpu().numpy().copy()
                logits.append(current)
                masks.append(current > 0)
                obj_output = state["output_dict_per_obj"][0]
                if frame_idx == 0:
                    condition_out = obj_output["cond_frame_outputs"][0]
                    condition_before = condition_out["maskmem_features"].detach().cpu().contiguous().view(torch.uint16).numpy().copy()
                print(f"B0 CALIBRATION frame={frame_idx}", flush=True)
            if condition_out is None or condition_before is None:
                raise RuntimeError("F0 conditioning memory missing")
            condition_after = condition_out["maskmem_features"].detach().cpu().contiguous().view(torch.uint16).numpy().copy()
    finally:
        sb.SAM2Base.track_step = original_track_step
        for module, original in reversed(originals):
            module.forward = original

    CALIBRATION_RAW.mkdir(parents=True, exist_ok=True)
    manifest = []
    for (frame, layer), item in sorted(features.items()):
        if not item:
            raise RuntimeError(f"Missing causal features F{frame} L{layer}")
        path = CALIBRATION_RAW / f"f{frame:03d}_l{layer}.npz"
        np.savez(path, q=item["q"], k_condition=item["k"], source_frame=np.int64(frame))
        manifest.append({
            "frame": frame, "layer": layer, "path": str(path.relative_to(RAW.parents[1])),
            "q_sha256": sha256_array(item["q"]), "k_sha256": sha256_array(item["k"]),
        })

    condition_memory_float = condition_out["maskmem_features"].detach().float().cpu().numpy()
    with np.load(E0_RAW, allow_pickle=False) as reference:
        expected_masks = reference["masks"][:7]
        expected_logits = reference["logits"][:7]
        f0_memory_reference = reference["f000_memory_encoder_output"]
    masks_np, logits_np = np.stack(masks), np.stack(logits)
    checks = {
        "frames_run": list(range(len(masks))),
        "calibration_frames": list(CALIBRATION_FRAMES),
        "maximum_calibration_frame": max(CALIBRATION_FRAMES),
        "f0_has_memory_attention_qk": False,
        "f0_f6_masks_bitwise_e0": bool(np.array_equal(masks_np, expected_masks)),
        "f0_f6_logits_bitwise_e0": bool(np.array_equal(logits_np, expected_logits)),
        "f0_memory_bitwise_e0": bool(np.array_equal(condition_memory_float, f0_memory_reference)),
        "condition_memory_unmodified": bool(np.array_equal(condition_before, condition_after)),
        "condition_memory_sha256_before": sha256_array(condition_before),
        "condition_memory_sha256_after": sha256_array(condition_after),
        "calibration_case_count": len(features),
        "all_calibration_cases_present": all(bool(value) for value in features.values()),
        "oracle_full_attention_probes": 0,
        "future_frames_read_for_basis": False,
        "wall_time_s_including_original_video": time.perf_counter() - wall_started,
        "checkpoint_sha256": sha256_file(Path(p0.CKPT)),
        "video_path": str(p0.FRAME_DIR),
        "prompt_box": p0.BOX.tolist(), "object_id": p0.OBJ_ID,
        "tf32": False,
    }
    del predictor, state
    torch.cuda.empty_cache()
    return features, timing_rows, {"checks": checks, "manifest": manifest}


def build_bases(features: dict) -> tuple[dict, list[dict], list[dict]]:
    BASIS_RAW.mkdir(parents=True, exist_ok=True)
    bases, diagnostics, timing = {}, [], []
    for layer in LAYERS:
        q_frames = [features[(frame, layer)]["q"] for frame in CALIBRATION_FRAMES]
        k_frames = [features[(frame, layer)]["k"] for frame in CALIBRATION_FRAMES]
        torch.cuda.synchronize()
        started = time.perf_counter_ns()
        basis = build_causal_basis(q_frames, k_frames)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter_ns() - started) / 1e6
        bases[layer] = basis
        full = basis["full_basis"]
        orthogonality = full.T @ full
        identity = torch.eye(D_MODEL, device=full.device)
        coordinates = basis["coordinates"].detach().cpu().numpy()
        path = BASIS_RAW / f"l{layer}.npz"
        np.savez(
            path,
            full_basis=full.detach().cpu().numpy(), basis=basis["basis"].detach().cpu().numpy(),
            coordinates=coordinates, singular_values=basis["singular_values"].detach().cpu().numpy(),
            saliency_original=basis["saliency_original"].detach().cpu().numpy(),
            saliency_transformed=basis["saliency_transformed"].detach().cpu().numpy(),
            calibration_frames=np.asarray(CALIBRATION_FRAMES, dtype=np.int64),
        )
        diagnostics.append({
            "layer": layer, "calibration_frames": list(CALIBRATION_FRAMES),
            "calibration_query_count": len(CALIBRATION_FRAMES) * NQ,
            "basis_shape": list(full.shape), "rank": len(coordinates),
            "coordinates_sha256": sha256_array(coordinates),
            "basis_sha256": sha256_array(basis["basis"].detach().cpu().numpy()),
            "orthogonality_max_absolute_error": float((orthogonality - identity).abs().max()),
            "orthogonality_allclose_1e-5": bool(torch.allclose(orthogonality, identity, atol=1e-5, rtol=1e-5)),
            "source_maximum_frame": max(CALIBRATION_FRAMES),
            "future_information_used": False,
        })
        timing.append({"layer": layer, "stage": "f1_f6_svd_and_coordinate_selection", "wall_ms": elapsed_ms})
        print(f"B0 CAUSAL BASIS L{layer} wall_ms={elapsed_ms:.3f}", flush=True)
    return bases, diagnostics, timing


def _mass_metrics(probabilities: torch.Tensor, token_indices: np.ndarray) -> dict:
    condition = probabilities[..., :NQ]
    selected = torch.from_numpy(token_indices).to(probabilities.device)
    retained_per_query = condition.index_select(-1, selected).sum(dim=-1)
    condition_per_query = condition.sum(dim=-1)
    loss = (condition_per_query - retained_per_query).detach().float().flatten().cpu().numpy()
    retained = float(retained_per_query.mean())
    total = float(condition_per_query.mean())
    return {
        "full_condition_attention_mass": total,
        "retained_condition_mass": retained,
        "condition_mass_retention": retained / (total + 1e-12),
        "global_mass_loss": float(loss.mean()),
        "query_mass_loss_p50": float(np.quantile(loss, 0.5)),
        "query_mass_loss_p90": float(np.quantile(loss, 0.9)),
        "query_mass_loss_p99": float(np.quantile(loss, 0.99)),
        "query_mass_loss_max": float(loss.max()),
    }


def _block_jaccard(left: np.ndarray, right: np.ndarray) -> float:
    a = np.zeros(256, dtype=bool); a[left] = True
    b = np.zeros(256, dtype=bool); b[right] = True
    return jaccard(a, b)


def verify_rope_and_frozen_replay(predictor, bases: dict, historical_events: dict):
    """Verify F7 bitwise, then evaluate fixed F7 IDs on all frozen cases."""
    SELECTION_RAW.mkdir(parents=True, exist_ok=True)
    metadata, f7_blocks, f7_scores = {}, {}, {}
    rope_checks, metadata_timing = [], []
    rows = []
    with torch.inference_mode():
        for layer in LAYERS:
            case = load_case(7, layer)
            module = predictor.memory_attention.layers[layer].cross_attn_image
            prepare_module(module, case)
            non_conditioning = int(case["mask"].sum()) + NQ + case["num_excl"]
            full = full_selection(7, layer, non_conditioning)
            _, _, details = condition_forward(
                module, case["q"], case["k"], case["v"], case["num_excl"], layer,
                full, capture_details=True,
            )
            q_standalone, k_standalone = post_rope_qk(module, case["q"], case["k"])
            q_actual = details["q_post_rope"][0, 0]
            k_actual = details["k_post_rope"][0, 0, :NQ]
            q_bitwise = bool(torch.equal(q_standalone, q_actual))
            k_bitwise = bool(torch.equal(k_standalone, k_actual))
            rope_checks.append({
                "frame": 7, "layer": layer,
                "q_bitwise": q_bitwise, "k_bitwise": k_bitwise,
                "q_max_absolute_error": float((q_standalone - q_actual).abs().max()),
                "k_max_absolute_error": float((k_standalone - k_actual).abs().max()),
                "q_sha256": sha256_array(q_standalone.cpu().numpy()),
                "k_sha256": sha256_array(k_standalone.cpu().numpy()),
            })
            if not (q_bitwise and k_bitwise):
                raise RuntimeError(f"Standalone Q/K RoPE mismatch at F7 L{layer}")
            torch.cuda.synchronize()
            started = time.perf_counter_ns()
            metadata[layer] = build_q2_metadata(k_standalone, bases[layer]["basis"])
            torch.cuda.synchronize()
            metadata_ms = (time.perf_counter_ns() - started) / 1e6
            torch.cuda.synchronize(); started = time.perf_counter_ns()
            blocks, scores = q2_select(q_standalone, metadata[layer])
            torch.cuda.synchronize()
            selector_ms = (time.perf_counter_ns() - started) / 1e6
            f7_blocks[layer], f7_scores[layer] = blocks, scores
            metadata_timing.extend([
                {"layer": layer, "stage": "f7_q2_metadata", "wall_ms": metadata_ms},
                {"layer": layer, "stage": "f7_q2_selector", "wall_ms": selector_ms},
            ])
            del details, case
            torch.cuda.empty_cache()

        for frame in ACTIVE_FRAMES:
            for layer in LAYERS:
                case = load_case(frame, layer)
                module = predictor.memory_attention.layers[layer].cross_attn_image
                prepare_module(module, case)
                non_conditioning = int(case["mask"].sum()) + NQ + case["num_excl"]
                full = full_selection(frame, layer, non_conditioning)
                full_output, _, details = condition_forward(
                    module, case["q"], case["k"], case["v"], case["num_excl"], layer,
                    full, capture_details=True,
                )
                q_post = details["q_post_rope"][0, 0]
                oracle = oracle_scores(details["probabilities"], details["v_post_rope"])
                o1_blocks = select_scores(oracle["o1"].detach().cpu().numpy(), 128)
                historical_blocks = np.asarray(historical_events[(frame, layer)]["block_ids"], dtype=np.int64)
                if not np.array_equal(o1_blocks, historical_blocks):
                    raise RuntimeError(f"Historical O1 mismatch F{frame} L{layer}")
                current_q2_scores = q2_scores(q_post, metadata[layer])
                current_q2_blocks = select_scores(current_q2_scores.detach().cpu().numpy(), 128)
                selections = {
                    "RF": selection_for(frame, layer, f7_blocks[layer], non_conditioning, "Q2-RF"),
                    "Current-Q2": selection_for(frame, layer, current_q2_blocks, non_conditioning, "Q2-current-reference"),
                    "O1": selection_for(frame, layer, o1_blocks, non_conditioning, "O1-reference"),
                }
                outputs = {}
                for method, selection in selections.items():
                    output, _, _ = condition_forward(
                        module, case["q"], case["k"], case["v"], case["num_excl"], layer, selection,
                    )
                    outputs[method] = output
                    if not torch.isfinite(output).all():
                        raise RuntimeError(f"Non-finite output {method} F{frame} L{layer}")
                mass = _mass_metrics(details["probabilities"], selections["RF"].original_token_indices)
                row = {
                    "frame": frame, "layer": layer, "method": "Q2-RF",
                    "selection_source_frame": 7, "selection_age_frames": frame - 7,
                    "selector_called": frame == 7,
                    "block_count": len(f7_blocks[layer]),
                    "unique_block_count": len(set(f7_blocks[layer].tolist())),
                    "block_ids_sha256": hashlib.sha256(selections["RF"].original_token_indices.tobytes()).hexdigest(),
                    "source_block_ids_sha256": hashlib.sha256(indices_bytes(f7_blocks[layer])).hexdigest(),
                    "recall_at_128_vs_current_q2": len(set(f7_blocks[layer]) & set(current_q2_blocks)) / 128,
                    "jaccard_vs_current_q2": _block_jaccard(f7_blocks[layer], current_q2_blocks),
                    "recall_at_128_vs_current_o1": len(set(f7_blocks[layer]) & set(o1_blocks)) / 128,
                    "jaccard_vs_current_o1": _block_jaccard(f7_blocks[layer], o1_blocks),
                    "new_blocks_vs_previous_frame_rf": 0 if frame > 7 else None,
                    "replaced_blocks_vs_previous_frame_rf": 0 if frame > 7 else None,
                    "relative_l2_vs_full": relative_l2(outputs["RF"].cpu().numpy(), full_output.cpu().numpy()),
                    "relative_l2_vs_current_q2": relative_l2(outputs["RF"].cpu().numpy(), outputs["Current-Q2"].cpu().numpy()),
                    "relative_l2_vs_current_o1": relative_l2(outputs["RF"].cpu().numpy(), outputs["O1"].cpu().numpy()),
                    "current_q2_relative_l2_vs_full": relative_l2(outputs["Current-Q2"].cpu().numpy(), full_output.cpu().numpy()),
                    "current_o1_relative_l2_vs_full": relative_l2(outputs["O1"].cpu().numpy(), full_output.cpu().numpy()),
                    "output_finite": True,
                    "offline_frozen_replay_not_closed_loop": True,
                    "future_information_used_for_rf_selection": False,
                    **mass,
                }
                rows.append(row)
                np.savez(
                    SELECTION_RAW / f"f{frame:03d}_l{layer}.npz",
                    rf_blocks=f7_blocks[layer], current_q2_blocks=current_q2_blocks,
                    o1_blocks=o1_blocks, rf_scores_f7=f7_scores[layer],
                    current_q2_scores=current_q2_scores.detach().float().cpu().numpy(),
                    selection_source_frame=np.int64(7),
                )
                print(
                    f"B0 FROZEN F{frame} L{layer} recallQ2={row['recall_at_128_vs_current_q2']:.6f} "
                    f"fullL2={row['relative_l2_vs_full']:.6f}", flush=True,
                )
                del case, details, oracle, outputs, full_output
                torch.cuda.empty_cache()
    return rows, rope_checks, metadata_timing, metadata


def indices_bytes(blocks: np.ndarray) -> bytes:
    from v3_mvp02_historical_src.block_selection import indices_from_blocks
    return indices_from_blocks(blocks).tobytes(order="C")


def main() -> None:
    for path in (CORRECTNESS, SUMMARY):
        path.mkdir(parents=True, exist_ok=True)
    features, calibration_timing, calibration = collect_calibration()
    write_csv(SUMMARY / "phase_b_calibration_case_timing.csv", calibration_timing)
    write_json(CORRECTNESS / "phase_b_calibration_provenance.json", calibration)
    if not all(calibration["checks"][key] for key in (
        "f0_f6_masks_bitwise_e0", "f0_f6_logits_bitwise_e0", "f0_memory_bitwise_e0",
        "condition_memory_unmodified", "all_calibration_cases_present",
    )):
        raise RuntimeError(f"B0 calibration control failed: {calibration['checks']}")

    bases, basis_rows, basis_timing = build_bases(features)
    del features
    torch.cuda.empty_cache()
    write_csv(SUMMARY / "phase_b_causal_basis_diagnostics.csv", basis_rows)

    predictor = p0.build_predictor("topk")
    predictor.eval()
    events = json.loads(D3_EVENTS.read_text(encoding="utf-8"))
    historical_events = {(event["frame"], event["layer"]): event for event in events}
    rows, rope_checks, metadata_timing, _ = verify_rope_and_frozen_replay(
        predictor, bases, historical_events,
    )
    write_csv(SUMMARY / "phase_b_frozen_replay_metrics.csv", rows)
    write_csv(SUMMARY / "phase_b_rope_bitwise_checks.csv", rope_checks)
    write_csv(SUMMARY / "phase_b_initialization_timing.csv", basis_timing + metadata_timing)
    required = {
        "calibration_maximum_frame_is_6": max(CALIBRATION_FRAMES) == 6,
        "f0_f6_original_path_bitwise": all(calibration["checks"][key] for key in (
            "f0_f6_masks_bitwise_e0", "f0_f6_logits_bitwise_e0", "f0_memory_bitwise_e0",
        )),
        "condition_memory_unmodified": calibration["checks"]["condition_memory_unmodified"],
        "all_18_calibration_cases": calibration["checks"]["calibration_case_count"] == 18,
        "rope_bitwise_all_layers": all(row["q_bitwise"] and row["k_bitwise"] for row in rope_checks),
        "basis_orthogonal_all_layers": all(row["orthogonality_allclose_1e-5"] for row in basis_rows),
        "no_future_information_for_basis": not any(row["future_information_used"] for row in basis_rows),
        "frozen_rows_33": len(rows) == 33,
        "all_rf_source_f7": all(row["selection_source_frame"] == 7 for row in rows),
        "selector_called_only_f7": all(row["selector_called"] == (row["frame"] == 7) for row in rows),
        "all_128_unique_blocks": all(row["block_count"] == row["unique_block_count"] == 128 for row in rows),
        "all_outputs_finite": all(row["output_finite"] for row in rows),
        "no_hidden_oracle_in_calibration": calibration["checks"]["oracle_full_attention_probes"] == 0,
    }
    validation = {
        "phase": "MVP04-B0",
        "status": "PASS" if all(required.values()) else "FAIL",
        "checks": required,
        "calibration": calibration["checks"],
        "basis_diagnostics": basis_rows,
        "rope_checks": rope_checks,
        "frozen_replay_scope": "offline diagnostics only; not RF closed-loop evidence",
        "historical_phase_a_q2_rf_scope": "same-video offline diagnostic using noncausal F7/F8/F9 basis",
        "b1_authorized": all(required.values()),
    }
    write_json(CORRECTNESS / "phase_b_causal_validation.json", validation)
    print(json.dumps(validation, indent=2), flush=True)
    del predictor
    torch.cuda.empty_cache()
    if not all(required.values()):
        raise RuntimeError("B0 gate failed; B1 is forbidden")


if __name__ == "__main__":
    main()
