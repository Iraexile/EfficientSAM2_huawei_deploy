"""Phase C fixed QUEST/Skewing selection and real compact-attention replay."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from .d3_replay import HISTORICAL_EVENTS, RAW, SUMMARY
from .io_utils import sha256_array, write_csv, write_json
from .phase_a_timing import load_case, prepare_module
from .phase_b_skewing import BASIS, POST_ROPE, load_qk
from v3_mvp02_historical_src.block_selection import (  # noqa: E402
    BLOCK_TOKENS, indices_from_blocks, make_result, select_random, select_scores,
)
from v3_mvp02_historical_src.replay import oracle_scores  # noqa: E402
from v3_mvp02_historical_src.runtime import condition_forward, p0  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
CORRECTNESS = HERE / "results" / "correctness"
METADATA = RAW / "phase_c_metadata"
SELECTIONS = RAW / "phase_c_selections"
INVARIANCE_FRAMES = (7, 8, 9, 12, 13, 14, 15, 16, 17)
EVALUATION_FRAMES = (12, 13, 14, 15, 16, 17)
LAYERS = (1, 2, 3)
NQ = 4096
D_MODEL = 256
RANK = 64
BLOCK_BUDGET = 128
SCALE = math.sqrt(D_MODEL)
METHODS = (
    "O1", "R0", "X1_Q4096", "X1_Q64", "Q1_Q4096", "Q1_Q64",
    "Q2_B2r64_Q64", "Q3_B2r64_Q64",
)


def blocked(values: torch.Tensor, block_tokens: torch.Tensor) -> torch.Tensor:
    """Convert [..., 4096, D] to [..., 256, 16, D] without changing coordinates."""
    return values.index_select(-2, block_tokens.reshape(-1)).reshape(
        *values.shape[:-2], 256, 16, values.shape[-1]
    )


def query64(q: torch.Tensor) -> torch.Tensor:
    """Fixed 8x8 spatial groups, each represented by its 64-Query mean."""
    if q.shape != (NQ, D_MODEL):
        raise ValueError(f"Unexpected Query shape: {q.shape}")
    return q.reshape(8, 8, 8, 8, D_MODEL).mean(dim=(1, 3)).reshape(64, D_MODEL)


def aggregate_scores(block_values: torch.Tensor) -> torch.Tensor:
    """Candidate normalization only; this is not the original Attention Mass."""
    return torch.softmax(block_values, dim=-1).mean(dim=0)


def true_block_max(q: torch.Tensor, k: torch.Tensor, block_tokens: torch.Tensor, chunk=128) -> torch.Tensor:
    outputs = []
    for start in range(0, q.shape[0], chunk):
        scores = (q[start:start + chunk] @ k.T) / SCALE
        current = scores.index_select(1, block_tokens.reshape(-1)).reshape(-1, 256, 16)
        outputs.append(current.amax(dim=-1))
    return torch.cat(outputs, dim=0)


def quest_bounds(q: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, chunk=32) -> torch.Tensor:
    outputs = []
    for start in range(0, q.shape[0], chunk):
        current = q[start:start + chunk, None, :]
        bound = torch.maximum(current * lower[None], current * upper[None]).sum(dim=-1) / SCALE
        outputs.append(bound)
    return torch.cat(outputs, dim=0)


def distribution(values: torch.Tensor, prefix: str) -> dict:
    flat = values.detach().float().reshape(-1)
    return {
        f"{prefix}_mean": float(flat.mean()),
        f"{prefix}_p50": float(torch.quantile(flat, 0.5)),
        f"{prefix}_p90": float(torch.quantile(flat, 0.9)),
        f"{prefix}_p99": float(torch.quantile(flat, 0.99)),
        f"{prefix}_min": float(flat.min()),
        f"{prefix}_max": float(flat.max()),
    }


def bound_metrics(true: torch.Tensor, upper: torch.Tensor, *, guaranteed: bool) -> dict:
    tolerance = 1e-4 + 1e-4 * upper.abs()
    violation = true - upper
    row = {
        "guaranteed_full_space_upper_bound": guaranteed,
        "upper_bound_violation_count": int((violation > tolerance).sum()),
        "zero_tolerance_violation_count": int((violation > 0).sum()),
        "maximum_violation": float(violation.max()),
        "query_or_group_count": true.shape[0],
        "block_count": true.shape[1],
        "attention_scale_denominator": SCALE,
    }
    row.update(distribution(upper - true, "upper_bound_gap"))
    return row


def check_key_invariance() -> list[dict]:
    rows = []
    for layer in LAYERS:
        with np.load(POST_ROPE / f"f007_l{layer}.npz", allow_pickle=False) as source:
            reference = source["k_condition"].copy()
        with np.load(RAW / "candidate_states" / f"f007_l{layer}.npz", allow_pickle=False) as source:
            pre_reference = source["k"][:, :NQ].copy()
        reference_sha = sha256_array(reference)
        pre_reference_sha = sha256_array(pre_reference)
        for frame in INVARIANCE_FRAMES:
            with np.load(POST_ROPE / f"f{frame:03d}_l{layer}.npz", allow_pickle=False) as source:
                current = source["k_condition"].copy()
            with np.load(RAW / "candidate_states" / f"f{frame:03d}_l{layer}.npz", allow_pickle=False) as source:
                pre_current = source["k"][:, :NQ].copy()
            rows.append({
                "layer": layer, "frame": frame, "reference_frame": 7,
                "post_rope_shape": list(current.shape),
                "post_rope_bitwise": bool(np.array_equal(current, reference)),
                "post_rope_max_absolute_error": float(np.abs(current - reference).max()),
                "post_rope_sha256": sha256_array(current), "reference_post_rope_sha256": reference_sha,
                "pre_projection_condition_bitwise": bool(np.array_equal(pre_current, pre_reference)),
                "pre_projection_condition_max_absolute_error": float(np.abs(pre_current - pre_reference).max()),
                "pre_projection_condition_sha256": sha256_array(pre_current),
                "reference_pre_projection_sha256": pre_reference_sha,
                "includes_original_memory_position_time_rope_and_fixed_layer_weights": True,
            })
    return rows


def build_metadata() -> tuple[dict, list[dict]]:
    metadata, rows = {}, []
    block_tokens = torch.from_numpy(BLOCK_TOKENS).cuda()
    for layer in LAYERS:
        _, k = load_qk(7, layer)
        with np.load(BASIS / f"l{layer}.npz", allow_pickle=False) as source:
            full_basis = torch.from_numpy(source["r"]).cuda()
            saliency = torch.from_numpy(source["saliency_transformed"]).cuda()
        coordinates = torch.topk(saliency, RANK).indices.sort().values
        basis = full_basis[:, coordinates].contiguous()
        k_low = k @ basis
        k_blocks = blocked(k, block_tokens)
        low_blocks = blocked(k_low, block_tokens)
        residual = k - k_low @ basis.T
        rho = torch.linalg.vector_norm(residual, dim=-1)
        rho = rho.index_select(0, block_tokens.reshape(-1)).reshape(256, 16).amax(dim=-1)
        item = {
            "full_min": k_blocks.amin(dim=1).contiguous(),
            "full_max": k_blocks.amax(dim=1).contiguous(),
            "low_min": low_blocks.amin(dim=1).contiguous(),
            "low_max": low_blocks.amax(dim=1).contiguous(),
            "basis": basis,
            "coordinates": coordinates,
            "rho": rho.contiguous(),
            "k_low": k_low,
        }
        metadata[layer] = item
        logical_bytes = int(sum(
            value.numel() * value.element_size() for key, value in item.items() if key != "k_low"
        ))
        rows.append({
            "layer": layer, "source_inference_frame": 7, "conditioning_frame": 0,
            "method": "B2", "rank": RANK, "full_key_dimension": D_MODEL,
            "coordinate_ids_sha256": sha256_array(coordinates.cpu().numpy()),
            "metadata_logical_bytes_excluding_cached_low_keys": logical_bytes,
            "cached_low_key_logical_bytes": int(item["k_low"].numel() * item["k_low"].element_size()),
            "reuse_requires_bitwise_key_invariance": True,
        })
        np.savez(
            METADATA / f"l{layer}.npz",
            full_min=item["full_min"].cpu().numpy(), full_max=item["full_max"].cpu().numpy(),
            low_min=item["low_min"].cpu().numpy(), low_max=item["low_max"].cpu().numpy(),
            basis=basis.cpu().numpy(), coordinates=coordinates.cpu().numpy(), rho=rho.cpu().numpy(),
            k_low=k_low.cpu().numpy(), source_inference_frame=np.int64(7),
        )
        del k, k_low, k_blocks, low_blocks, residual
    return metadata, rows


def output_metrics(candidate: torch.Tensor, reference: torch.Tensor) -> dict:
    a = candidate.reshape(NQ, D_MODEL).float()
    b = reference.reshape(NQ, D_MODEL).float()
    delta = a - b
    per_query_l2 = torch.linalg.vector_norm(delta, dim=1)
    denominator = torch.linalg.vector_norm(b, dim=1) + 1e-12
    per_query_relative = per_query_l2 / denominator
    worst = int(torch.argmax(per_query_relative).item())
    return {
        "output_rmse": float(delta.square().mean().sqrt()),
        "output_relative_l2": float(torch.linalg.vector_norm(delta) / (torch.linalg.vector_norm(b) + 1e-12)),
        "output_cosine_similarity": float(torch.nn.functional.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1))[0]),
        "output_query_relative_l2_p50": float(torch.quantile(per_query_relative, 0.5)),
        "output_query_relative_l2_p90": float(torch.quantile(per_query_relative, 0.9)),
        "output_query_relative_l2_p99": float(torch.quantile(per_query_relative, 0.99)),
        "output_query_relative_l2_max": float(per_query_relative.max()),
        "worst_query_index": worst, "worst_query_y": worst // 64, "worst_query_x": worst % 64,
        "output_finite": bool(torch.isfinite(a).all()),
    }


def evaluate_case(frame: int, layer: int, predictor, event: dict, metadata: dict, block_tokens: torch.Tensor):
    case = load_case(frame, layer)
    module = predictor.memory_attention.layers[layer].cross_attn_image
    prepare_module(module, case)
    non_conditioning = int(case["mask"].sum()) + NQ + case["num_excl"]
    all_blocks = np.arange(256, dtype=np.int64)
    full_selection = make_result(
        inference_frame_id=frame, layer_id=layer, method="C-Full-Reference",
        block_budget=256, token_indices=indices_from_blocks(all_blocks), block_ids=all_blocks,
        block_scores=None, non_conditioning_tokens=non_conditioning,
    )
    with torch.inference_mode():
        full_output, _, details = condition_forward(
            module, case["q"], case["k"], case["v"], case["num_excl"], layer,
            full_selection, capture_details=True,
        )
        # O1 is an offline Oracle reference, never an input to Q1/Q2/Q3 scoring.
        oracle = oracle_scores(details["probabilities"], details["v_post_rope"])
        o1_scores = oracle["o1"]
        o1_blocks_np = select_scores(o1_scores.cpu().numpy(), BLOCK_BUDGET)
        if not np.array_equal(o1_blocks_np, np.asarray(event["block_ids"], dtype=np.int64)):
            raise RuntimeError(f"O1 event mismatch F{frame} L{layer}")

        q, k = load_qk(frame, layer)
        q64 = query64(q)
        true4096 = true_block_max(q, k, block_tokens)
        true64 = true_block_max(q64, k, block_tokens)
        x1_4096_scores = aggregate_scores(true4096)
        x1_64_scores = aggregate_scores(true64)
        q1_4096 = quest_bounds(q, metadata["full_min"], metadata["full_max"])
        q1_64 = quest_bounds(q64, metadata["full_min"], metadata["full_max"])
        q1_4096_scores = aggregate_scores(q1_4096)
        q1_64_scores = aggregate_scores(q1_64)

        # Fixed from Phase B before evaluation: B2-r64; fixed low-cost aggregation: Q64.
        basis = metadata["basis"]
        q64_low = q64 @ basis
        q2 = quest_bounds(q64_low, metadata["low_min"], metadata["low_max"])
        true64_low = true_block_max(q64_low, metadata["k_low"], block_tokens)
        q64_residual = q64 - q64_low @ basis.T
        residual_term = torch.linalg.vector_norm(q64_residual, dim=1)[:, None] * metadata["rho"][None, :] / SCALE
        q3 = q2 + residual_term
        q2_scores = aggregate_scores(q2)
        q3_scores = aggregate_scores(q3)

        score_map = {
            "O1": o1_scores,
            "X1_Q4096": x1_4096_scores, "X1_Q64": x1_64_scores,
            "Q1_Q4096": q1_4096_scores, "Q1_Q64": q1_64_scores,
            "Q2_B2r64_Q64": q2_scores, "Q3_B2r64_Q64": q3_scores,
        }
        seed = 20261204 + frame * 10 + layer
        selections = {
            method: select_scores(scores.detach().cpu().numpy(), BLOCK_BUDGET)
            for method, scores in score_map.items()
        }
        selections["R0"] = select_random(BLOCK_BUDGET, seed)

        bound_rows = []
        for method, true, upper, guaranteed in (
            ("Q1_Q4096", true4096, q1_4096, True),
            ("Q1_Q64", true64, q1_64, True),
            ("Q2_B2r64_Q64", true64, q2, False),
            ("Q3_B2r64_Q64", true64, q3, True),
        ):
            bound_rows.append({
                "frame": frame, "layer": layer, "method": method, "rank": RANK if method.startswith(("Q2", "Q3")) else 256,
                "query_mode": "Q4096" if method.endswith("Q4096") else "Q64",
                **bound_metrics(true, upper, guaranteed=guaranteed),
            })
        low_bound = bound_metrics(true64_low, q2, guaranteed=False)
        bound_rows[2].update({f"low_space_{key}": value for key, value in low_bound.items() if key.startswith("upper_bound_") or key in ("zero_tolerance_violation_count", "maximum_violation")})

        np.savez(
            SELECTIONS / f"f{frame:03d}_l{layer}.npz",
            **{f"{method}_blocks": blocks.astype(np.int64) for method, blocks in selections.items()},
            **{f"{method}_scores": scores.detach().float().cpu().numpy() for method, scores in score_map.items()},
            o1_condition_token_mass=oracle["token_mass"].detach().float().cpu().numpy(),
            query_condition_mass=oracle["query_cond_mass"].detach().float().cpu().numpy(),
            random_seed=np.int64(seed),
        )
        selection_rows = [{
            "frame": frame, "layer": layer, "method": method,
            "block_ids": json.dumps(blocks.tolist(), separators=(",", ":")),
            "block_count": len(blocks), "unique_block_count": len(set(blocks.tolist())),
            "random_seed": seed if method == "R0" else None,
            "score_source": (
                "offline_full_attention" if method == "O1" else
                "deterministic_random" if method == "R0" else
                "offline_full_qk" if method.startswith("X1") else
                "q_and_metadata_only"
            ),
        } for method, blocks in selections.items()]

        replay_rows, outputs = [], {}
        o1_output = None
        o1_full_relative_l2 = None
        token_mass = oracle["token_mass"]
        probabilities = details["probabilities"][0, 0]
        query_condition_mass = oracle["query_cond_mass"]
        condition_mean = float(query_condition_mass.mean())
        with np.load(RAW / "candidate_states" / f"f{frame:03d}_l{layer}.npz", allow_pickle=False) as source:
            historical_o1_output = torch.from_numpy(source["ca_output"]).cuda()
        for method in METHODS:
            blocks = selections[method]
            selection = make_result(
                inference_frame_id=frame, layer_id=layer, method=method,
                block_budget=BLOCK_BUDGET, token_indices=indices_from_blocks(blocks), block_ids=blocks,
                block_scores=None, non_conditioning_tokens=non_conditioning,
            )
            output, _, _ = condition_forward(
                module, case["q"], case["k"], case["v"], case["num_excl"], layer, selection,
            )
            outputs[method] = output
            token_indices = torch.from_numpy(indices_from_blocks(blocks)).cuda()
            selected_mass = float(token_mass[token_indices].sum())
            selected_per_query = probabilities.index_select(1, token_indices).sum(dim=1)
            query_loss = query_condition_mass - selected_per_query
            reference_blocks = selections["O1"]
            intersection = len(set(blocks.tolist()) & set(reference_blocks.tolist()))
            union = len(set(blocks.tolist()) | set(reference_blocks.tolist()))
            row = {
                "frame": frame, "layer": layer, "method": method, "block_budget": BLOCK_BUDGET,
                "o1_recall_at_128": intersection / BLOCK_BUDGET,
                "block_jaccard": intersection / union,
                "condition_attention_mass": condition_mean,
                "selected_attention_mass": selected_mass,
                "retained_condition_mass": selected_mass / condition_mean,
                "excluded_global_mass": condition_mean - selected_mass,
                "query_mass_loss_p50": float(torch.quantile(query_loss, 0.5)),
                "query_mass_loss_p90": float(torch.quantile(query_loss, 0.9)),
                "query_mass_loss_p99": float(torch.quantile(query_loss, 0.99)),
                "query_mass_loss_max": float(query_loss.max()),
                "actual_nk": selection.actual_nk,
                **output_metrics(output, full_output),
            }
            if method == "O1":
                o1_output = output
                o1_full_relative_l2 = row["output_relative_l2"]
                row["o1_replay_historical_output_bitwise"] = bool(torch.equal(output, historical_o1_output))
                row["output_relative_l2_to_o1"] = 0.0
                row["output_rmse_to_o1"] = 0.0
                row["output_relative_l2_increment_vs_o1"] = 0.0
            replay_rows.append(row)
        for row in replay_rows:
            method = row["method"]
            if method == "O1":
                continue
            comparison = output_metrics(outputs[method], o1_output)
            row["output_relative_l2_to_o1"] = comparison["output_relative_l2"]
            row["output_rmse_to_o1"] = comparison["output_rmse"]
            row["output_relative_l2_increment_vs_o1"] = row["output_relative_l2"] - o1_full_relative_l2

    del case, details, oracle, probabilities, outputs
    torch.cuda.empty_cache()
    return replay_rows, bound_rows, selection_rows


def main() -> None:
    METADATA.mkdir(parents=True, exist_ok=True)
    SELECTIONS.mkdir(parents=True, exist_ok=True)
    invariance = check_key_invariance()
    write_csv(SUMMARY / "phase_c_key_invariance.csv", invariance)
    reuse_allowed = all(row["post_rope_bitwise"] and row["pre_projection_condition_bitwise"] for row in invariance)
    if not reuse_allowed:
        raise SystemExit("Phase C metadata reuse is forbidden: projected or original condition keys changed")
    metadata, metadata_rows = build_metadata()
    write_csv(SUMMARY / "phase_c_metadata.csv", metadata_rows)
    events = {
        (item["frame"], item["layer"]): item
        for item in json.loads(HISTORICAL_EVENTS.read_text(encoding="utf-8"))
    }
    predictor = p0.build_predictor("topk")
    predictor.eval()
    block_tokens = torch.from_numpy(BLOCK_TOKENS).cuda()
    replay_rows, bound_rows, selection_rows = [], [], []
    for frame in EVALUATION_FRAMES:
        for layer in LAYERS:
            current_replay, current_bounds, current_selections = evaluate_case(
                frame, layer, predictor, events[(frame, layer)], metadata[layer], block_tokens,
            )
            replay_rows.extend(current_replay)
            bound_rows.extend(current_bounds)
            selection_rows.extend(current_selections)
            print(f"REPLAY F{frame} L{layer}: 8 candidates complete", flush=True)
    write_csv(SUMMARY / "phase_c_replay_metrics.csv", replay_rows)
    write_csv(SUMMARY / "phase_c_bound_metrics.csv", bound_rows)
    write_csv(SUMMARY / "phase_c_selections.csv", selection_rows)
    guaranteed = [row for row in bound_rows if row["guaranteed_full_space_upper_bound"]]
    validation = {
        "phase": "C", "evaluation_case_count": len({(row["frame"], row["layer"]) for row in replay_rows}),
        "expected_evaluation_case_count": 18, "candidate_methods": list(METHODS),
        "replay_row_count": len(replay_rows), "expected_replay_row_count": 144,
        "metadata_reuse_allowed_by_bitwise_invariance": reuse_allowed,
        "all_selections_exactly_128_unique_blocks": all(
            row["block_count"] == BLOCK_BUDGET and row["unique_block_count"] == BLOCK_BUDGET for row in selection_rows
        ),
        "all_outputs_finite": all(row["output_finite"] for row in replay_rows),
        "all_o1_replays_bitwise_historical": all(
            row["o1_replay_historical_output_bitwise"] for row in replay_rows if row["method"] == "O1"
        ),
        "guaranteed_upper_bound_violations": sum(row["upper_bound_violation_count"] for row in guaranteed),
        "q2_low_space_upper_bound_violations": sum(
            row["low_space_upper_bound_violation_count"] for row in bound_rows if row["method"] == "Q2_B2r64_Q64"
        ),
        "q2_is_not_full_space_bound": True,
        "q64_bounds_apply_only_to_mean_representatives": True,
        "q2_q3_fixed_b2_r64_q64_budget128": True,
        "condition_frame_original_memory_preserved": True,
        "phase_e_closed_loop_executed": False,
    }
    validation["status"] = "PASS" if (
        validation["evaluation_case_count"] == 18 and len(replay_rows) == 144
        and validation["all_selections_exactly_128_unique_blocks"] and validation["all_outputs_finite"]
        and validation["all_o1_replays_bitwise_historical"]
        and validation["guaranteed_upper_bound_violations"] == 0
        and validation["q2_low_space_upper_bound_violations"] == 0
    ) else "FAIL"
    write_json(CORRECTNESS / "phase_c_validation.json", validation)
    print(json.dumps(validation, indent=2), flush=True)
    if validation["status"] != "PASS":
        raise SystemExit("Phase C validation failed")


if __name__ == "__main__":
    main()
