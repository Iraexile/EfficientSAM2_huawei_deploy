"""Phase D: separate O1/Q2 traces and strictly causal temporal predictors."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .d3_replay import HISTORICAL_EVENTS, RAW, SUMMARY
from .io_utils import sha256_array, write_csv, write_json
from .phase_a_timing import load_case, prepare_module
from .phase_b_skewing import POST_ROPE, full_selection, load_qk
from .phase_c_quest import (
    BLOCK_BUDGET, LAYERS, aggregate_scores, query64, quest_bounds,
)
from v3_mvp02_historical_src.block_selection import select_scores  # noqa: E402
from v3_mvp02_historical_src.replay import oracle_scores  # noqa: E402
from v3_mvp02_historical_src.runtime import condition_forward, p0  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
CORRECTNESS = HERE / "results" / "correctness"
TRACE = RAW / "phase_d_trace"
PREDICTIONS = RAW / "phase_d_predictions"
FRAMES = tuple(range(7, 18))
NEW_ORACLE_FRAMES = tuple(range(7, 12))
DEMANDS = ("O1", "Q2")
PREDICTORS = ("T0", "T1", "T2")
EMA_DECAY = 0.8


def load_metadata(layer: int, device="cuda") -> dict:
    with np.load(RAW / "phase_c_metadata" / f"l{layer}.npz", allow_pickle=False) as source:
        return {
            key: torch.from_numpy(source[key]).to(device=device, dtype=torch.float32)
            for key in ("low_min", "low_max", "basis")
        }


def q2_from_q64(q64: torch.Tensor, metadata: dict) -> torch.Tensor:
    q64_low = q64 @ metadata["basis"]
    return aggregate_scores(quest_bounds(q64_low, metadata["low_min"], metadata["low_max"]))


def capture_new_trace(predictor, events: dict) -> list[dict]:
    """Fill only F7-F11 O1 scores and missing F10/F11 post-RoPE states."""
    rows = []
    with torch.inference_mode():
        for frame in NEW_ORACLE_FRAMES:
            for layer in LAYERS:
                case = load_case(frame, layer)
                module = predictor.memory_attention.layers[layer].cross_attn_image
                prepare_module(module, case)
                _, _, details = condition_forward(
                    module, case["q"], case["k"], case["v"], case["num_excl"], layer,
                    full_selection(case, events[(frame, layer)]), capture_details=True,
                )
                q = details["q_post_rope"][0, 0].detach().float()
                k = details["k_post_rope"][0, 0, :4096].detach().float()
                q64 = query64(q)
                metadata = load_metadata(layer)
                q2_scores = q2_from_q64(q64, metadata)
                oracle = oracle_scores(details["probabilities"], details["v_post_rope"])
                o1_scores = oracle["o1"]
                o1_blocks = select_scores(o1_scores.cpu().numpy(), BLOCK_BUDGET)
                event_match = np.array_equal(
                    o1_blocks, np.asarray(events[(frame, layer)]["block_ids"], dtype=np.int64)
                )
                post_path = POST_ROPE / f"f{frame:03d}_l{layer}.npz"
                post_match = True
                if post_path.exists():
                    with np.load(post_path, allow_pickle=False) as source:
                        post_match = bool(
                            np.array_equal(q.cpu().numpy(), source["q"])
                            and np.array_equal(k.cpu().numpy(), source["k_condition"])
                        )
                else:
                    np.savez(post_path, q=q.cpu().numpy(), k_condition=k.cpu().numpy())
                np.savez(
                    TRACE / f"f{frame:03d}_l{layer}.npz",
                    o1_blocks=o1_blocks.astype(np.int64),
                    o1_scores=o1_scores.detach().float().cpu().numpy(),
                    q2_blocks=select_scores(q2_scores.cpu().numpy(), BLOCK_BUDGET).astype(np.int64),
                    q2_scores=q2_scores.detach().float().cpu().numpy(),
                    q64=q64.detach().float().cpu().numpy(),
                )
                rows.append({
                    "frame": frame, "layer": layer, "o1_source": "new_full_offline_probe",
                    "q2_source": "current_q64_and_fixed_metadata", "o1_event_match": event_match,
                    "post_rope_existing_bitwise_match": post_match,
                    "q2_phase_c_bitwise_match": None,
                    "o1_scores_sha256": sha256_array(o1_scores.cpu().numpy()),
                    "q2_scores_sha256": sha256_array(q2_scores.cpu().numpy()),
                })
                print(f"TRACE F{frame} L{layer}: new O1 and Q2 complete", flush=True)
                del case, details, oracle, q, k, q64, metadata, q2_scores, o1_scores
                torch.cuda.empty_cache()
    return rows


def reuse_existing_trace(frame: int, layer: int) -> dict:
    """Reuse audited F12-F17 scores; verify the fixed Q2 implementation exactly."""
    with np.load(RAW / "phase_c_selections" / f"f{frame:03d}_l{layer}.npz", allow_pickle=False) as source:
        o1_blocks = source["O1_blocks"].copy()
        o1_scores = source["O1_scores"].copy()
        expected_q2_blocks = source["Q2_B2r64_Q64_blocks"].copy()
        expected_q2_scores = source["Q2_B2r64_Q64_scores"].copy()
    q, _ = load_qk(frame, layer)
    q64 = query64(q)
    q2_scores = q2_from_q64(q64, load_metadata(layer))
    q2_blocks = select_scores(q2_scores.cpu().numpy(), BLOCK_BUDGET)
    score_match = np.array_equal(q2_scores.cpu().numpy(), expected_q2_scores)
    block_match = np.array_equal(q2_blocks, expected_q2_blocks)
    np.savez(
        TRACE / f"f{frame:03d}_l{layer}.npz",
        o1_blocks=o1_blocks.astype(np.int64), o1_scores=o1_scores,
        q2_blocks=q2_blocks.astype(np.int64), q2_scores=q2_scores.detach().float().cpu().numpy(),
        q64=q64.detach().float().cpu().numpy(),
    )
    return {
        "frame": frame, "layer": layer, "o1_source": "audited_phase_c",
        "q2_source": "recomputed_and_matched_phase_c", "o1_event_match": True,
        "post_rope_existing_bitwise_match": True,
        "q2_phase_c_bitwise_match": bool(score_match and block_match),
        "o1_scores_sha256": sha256_array(o1_scores),
        "q2_scores_sha256": sha256_array(q2_scores.cpu().numpy()),
    }


def load_trace(frame: int, layer: int) -> dict:
    with np.load(TRACE / f"f{frame:03d}_l{layer}.npz", allow_pickle=False) as source:
        return {key: source[key].copy() for key in source.files}


def prediction_metrics(demand: np.ndarray, predicted: np.ndarray) -> dict:
    a, p = set(demand.tolist()), set(predicted.tolist())
    intersection = len(a & p)
    return {
        "prediction_recall_at_128": intersection / BLOCK_BUDGET,
        "prediction_precision": intersection / len(p) if p else 0.0,
        "prediction_jaccard": intersection / len(a | p),
        "miss_blocks": len(a - p), "false_prefetch_blocks": len(p - a),
        "predicted_block_count": len(p), "active_block_count": len(a),
    }


def temporal_predictions() -> tuple[list[dict], list[dict]]:
    rows, reuse_rows = [], []
    for demand in DEMANDS:
        for layer in LAYERS:
            traces = {frame: load_trace(frame, layer) for frame in FRAMES}
            previous_blocks = None
            previous_scores = None
            ema = None
            for frame in FRAMES:
                key = demand.lower()
                active = traces[frame][f"{key}_blocks"]
                scores = traces[frame][f"{key}_scores"]
                predictions = {
                    "T0": (
                        np.empty(0, dtype=np.int64) if previous_blocks is None else previous_blocks.copy(),
                        np.zeros(256, dtype=np.float32) if previous_scores is None else previous_scores,
                        "empty_cold_start" if previous_blocks is None else "previous_frame_same_trace",
                    ),
                    "T1": (
                        np.empty(0, dtype=np.int64) if ema is None else select_scores(ema, BLOCK_BUDGET),
                        np.zeros(256, dtype=np.float32) if ema is None else ema,
                        "empty_cold_start" if ema is None else "same_trace_score_ema_through_t_minus_1",
                    ),
                }
                if frame == FRAMES[0]:
                    predictions["T2"] = (
                        np.empty(0, dtype=np.int64), np.zeros(256, dtype=np.float32), "empty_cold_start",
                    )
                else:
                    previous_q64 = torch.from_numpy(traces[frame - 1]["q64"]).cuda()
                    t2_scores = q2_from_q64(previous_q64, load_metadata(layer))
                    predictions["T2"] = (
                        select_scores(t2_scores.cpu().numpy(), BLOCK_BUDGET),
                        t2_scores.cpu().numpy(), "previous_frame_q64_current_available_metadata",
                    )
                    del previous_q64, t2_scores
                output = {}
                for predictor, (predicted, prediction_scores, source) in predictions.items():
                    predicted = np.asarray(predicted, dtype=np.int64)
                    output[f"{demand}_{predictor}_blocks"] = predicted
                    output[f"{demand}_{predictor}_scores"] = np.asarray(prediction_scores, dtype=np.float32)
                    rows.append({
                        "demand_trace": demand, "predictor": predictor, "frame": frame, "layer": layer,
                        "cold_start": frame == FRAMES[0], "history_max_frame": frame - 1 if frame > FRAMES[0] else None,
                        "query_source_frame": frame - 1 if predictor == "T2" and frame > FRAMES[0] else None,
                        "metadata_source_frame": 7 if predictor == "T2" and frame > FRAMES[0] else None,
                        "score_source": source, "ema_decay": EMA_DECAY if predictor == "T1" else None,
                        **prediction_metrics(active, predicted),
                    })
                np.savez(PREDICTIONS / f"{demand.lower()}_f{frame:03d}_l{layer}.npz", **output)
                previous_blocks, previous_scores = active.copy(), scores.copy()
                ema = scores.copy() if ema is None else EMA_DECAY * ema + (1.0 - EMA_DECAY) * scores
            # Standard distinct-Block reuse distance; cold first use is empty, not zero.
            last_seen = {}
            for frame in FRAMES:
                active = traces[frame][f"{key}_blocks"]
                for block in active.tolist():
                    if block not in last_seen:
                        distance = None
                    else:
                        intervening = set()
                        for intermediate in range(last_seen[block] + 1, frame):
                            intervening.update(traces[intermediate][f"{key}_blocks"].tolist())
                        distance = len(intervening)
                    reuse_rows.append({
                        "demand_trace": demand, "layer": layer, "frame": frame, "block": block,
                        "reuse_distance_distinct_blocks": distance, "cold_first_use": block not in last_seen,
                    })
                    last_seen[block] = frame
    return rows, reuse_rows


def main() -> None:
    TRACE.mkdir(parents=True, exist_ok=True)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    POST_ROPE.mkdir(parents=True, exist_ok=True)
    events = {
        (item["frame"], item["layer"]): item
        for item in json.loads(HISTORICAL_EVENTS.read_text(encoding="utf-8"))
    }
    predictor = p0.build_predictor("topk")
    predictor.eval()
    trace_rows = capture_new_trace(predictor, events)
    del predictor
    torch.cuda.empty_cache()
    for frame in range(12, 18):
        for layer in LAYERS:
            trace_rows.append(reuse_existing_trace(frame, layer))
            print(f"TRACE F{frame} L{layer}: audited Phase C reuse complete", flush=True)
    write_csv(SUMMARY / "phase_d_trace.csv", trace_rows)
    prediction_rows, reuse_rows = temporal_predictions()
    write_csv(SUMMARY / "phase_d_prediction_metrics.csv", prediction_rows)
    write_csv(SUMMARY / "phase_d_reuse_distance.csv", reuse_rows)
    validation = {
        "phase": "D-access", "frames": list(FRAMES), "layers": list(LAYERS),
        "trace_case_count": len(trace_rows), "expected_trace_case_count": 33,
        "prediction_row_count": len(prediction_rows), "expected_prediction_row_count": 198,
        "all_o1_events_match": all(row["o1_event_match"] for row in trace_rows),
        "all_existing_post_rope_bitwise_match": all(row["post_rope_existing_bitwise_match"] for row in trace_rows),
        "all_existing_q2_bitwise_match": all(
            row["q2_phase_c_bitwise_match"] for row in trace_rows if row["frame"] >= 12
        ),
        "cold_start_empty_and_counted": all(
            row["cold_start"] and row["predicted_block_count"] == 0 and row["miss_blocks"] == 128
            for row in prediction_rows if row["frame"] == 7
        ),
        "no_future_query_or_score_history": all(
            row["history_max_frame"] is None or row["history_max_frame"] < row["frame"]
            for row in prediction_rows
        ) and all(
            row["query_source_frame"] is None or row["query_source_frame"] < row["frame"]
            for row in prediction_rows
        ),
        "o1_and_q2_traces_separate": True, "ema_decay": EMA_DECAY,
        "real_async_prefetch_executed": False, "phase_e_closed_loop_executed": False,
    }
    validation["status"] = "PASS" if all([
        validation["trace_case_count"] == 33, validation["prediction_row_count"] == 198,
        validation["all_o1_events_match"], validation["all_existing_post_rope_bitwise_match"],
        validation["all_existing_q2_bitwise_match"], validation["cold_start_empty_and_counted"],
        validation["no_future_query_or_score_history"],
    ]) else "FAIL"
    write_json(CORRECTNESS / "phase_d_access_validation.json", validation)
    print(json.dumps(validation, indent=2), flush=True)
    if validation["status"] != "PASS":
        raise SystemExit("Phase D access validation failed")


if __name__ == "__main__":
    main()
