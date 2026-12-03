"""V3-MVP02 Phase B: mathematical attribution on 24 frozen replay cases.

No new video traces are generated. Large per-query arrays remain local under
results/attribution/raw; publication artifacts contain aggregated CSV data.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from src.assets import CASES, P0_ROOT, case_name, environment, load_case_status  # noqa: E402
from src.block_selection import BLOCK_TOKENS, NUM_BLOCKS, NUM_TOKENS, indices_from_blocks  # noqa: E402
from src.common import write_csv, write_json  # noqa: E402
from src.replay import explicit_attention, load_frozen_case, replay_selection  # noqa: E402
from src.runtime import p0  # noqa: E402

OUT = HERE / "results" / "attribution"
RAW = OUT / "raw"
RAW.mkdir(parents=True, exist_ok=True)
EPS = 1e-12
BUDGETS = {"B50": 128, "B75": 192}
SOURCES = ["conditioning", "history_0", "history_1", "history_2", "history_3", "history_4", "recent", "object_pointer"]
THRESHOLDS = (0.90, 0.95, 0.99)


def stats(values) -> dict:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return {key: None for key in ("mean", "std", "min", "p50", "p90", "p99", "max")}
    return {
        "mean": float(x.mean()), "std": float(x.std()), "min": float(x.min()),
        "p50": float(np.quantile(x, 0.5)), "p90": float(np.quantile(x, 0.9)),
        "p99": float(np.quantile(x, 0.99)), "max": float(x.max()),
    }


def entropy(values: np.ndarray, axis=-1) -> np.ndarray:
    p = np.asarray(values, dtype=np.float64)
    return -(np.where(p > 0, p * np.log(np.maximum(p, EPS)), 0.0)).sum(axis=axis)


def required_blocks(cumulative: np.ndarray, threshold: float) -> np.ndarray:
    hit = cumulative >= threshold
    return np.argmax(hit, axis=-1) + 1


def set_overlap(a: np.ndarray, b: np.ndarray, budget: int) -> tuple[np.ndarray, np.ndarray]:
    intersection = (a & b).sum(axis=-1).astype(np.float64)
    union = (a | b).sum(axis=-1).astype(np.float64)
    return intersection / budget, np.divide(intersection, union, out=np.ones_like(intersection), where=union > 0)


def source_analysis(probabilities: torch.Tensor, mask: np.ndarray, num_excl: int) -> tuple[np.ndarray, list[int], float]:
    p = probabilities[0, 0]
    counts = mask.reshape(5, 4096).sum(axis=1).astype(np.int64)
    kept = int(counts.sum())
    history_ids = np.repeat(np.arange(5), counts)
    parts = [p[:, :4096].sum(dim=1)]
    history = p[:, 4096:4096 + kept]
    for history_id in range(5):
        index = torch.from_numpy(np.flatnonzero(history_ids == history_id)).to(p.device)
        parts.append(history.index_select(1, index).sum(dim=1))
    recent_start = 4096 + kept
    parts.append(p[:, recent_start:recent_start + 4096].sum(dim=1))
    parts.append(p[:, recent_start + 4096:].sum(dim=1))
    source_mass = torch.stack(parts, dim=1).detach().float().cpu().numpy()
    token_counts = [4096, *counts.tolist(), 4096, int(num_excl)]
    assert source_mass.shape == (4096, 8)
    assert recent_start + 4096 + num_excl == p.shape[1]
    return source_mass, token_counts, float(np.abs(source_mass.sum(axis=1) - 1).max())


def feature_analysis(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[list[dict], list[dict], dict]:
    summaries, spectra = [], []
    raw = {}
    permutation = torch.from_numpy(BLOCK_TOKENS.reshape(-1)).to(v.device)
    value_blocks = v.index_select(0, permutation).reshape(256, 16, 256)
    within_i, within_j = np.triu_indices(16, 1)
    within = torch.linalg.vector_norm(
        value_blocks[:, within_i, :] - value_blocks[:, within_j, :], dim=-1,
    ).detach().cpu().numpy().ravel()
    centers = value_blocks.mean(dim=1)
    between_i, between_j = np.triu_indices(256, 1)
    between = torch.linalg.vector_norm(
        centers[between_i] - centers[between_j], dim=-1,
    ).detach().cpu().numpy().ravel()
    sample_ids = torch.arange(0, 4096, 8, device=q.device)
    for name, matrix in (("Q", q), ("K", k), ("V", v)):
        singular = torch.linalg.svdvals(matrix).detach().float().cpu().numpy().astype(np.float64)
        energy = singular ** 2
        total = float(energy.sum())
        cumulative = np.cumsum(energy) / (total + EPS)
        probabilities = singular / (singular.sum() + EPS)
        nonzero = probabilities > 0
        effective_rank = float(np.exp(-(probabilities[nonzero] * np.log(probabilities[nonzero])).sum()))
        norms = torch.linalg.vector_norm(matrix, dim=-1).detach().float().cpu().numpy()
        normalized = matrix / (torch.linalg.vector_norm(matrix, dim=-1, keepdim=True) + EPS)
        sampled = normalized.index_select(0, sample_ids)
        cosine = (sampled @ sampled.T).detach().float().cpu().numpy()
        tri = np.triu_indices(len(sample_ids), 1)
        row = {
            "feature": name, "singular_count": len(singular),
            "effective_rank_entropy_singular_values": effective_rank,
            "cosine_sample": "every_8th_token_512_tokens_upper_triangle",
            "value_within_block_pair_count": len(within) if name == "V" else None,
            "value_between_block_centroid_pair_count": len(between) if name == "V" else None,
        }
        for rank in (16, 32, 64, 128):
            row[f"energy_r{rank}"] = float(cumulative[rank - 1])
        for key, value in stats(norms).items():
            row[f"feature_norm_{key}"] = value
        for key, value in stats(cosine[tri]).items():
            row[f"token_cosine_{key}"] = value
        if name == "V":
            for key, value in stats(within).items():
                row[f"value_within_block_l2_{key}"] = value
            for key, value in stats(between).items():
                row[f"value_between_block_centroid_l2_{key}"] = value
        summaries.append(row)
        spectra.extend({
            "feature": name, "singular_index": index, "singular_value": float(value),
            "squared_energy_fraction": float(value * value / (total + EPS)),
            "cumulative_energy": float(cumulative[index - 1]),
        } for index, value in enumerate(singular, 1))
        raw[f"{name.lower()}_feature_norm"] = norms.astype(np.float32)
    return summaries, spectra, raw


def analyze_case(predictor, policy: str, frame: int, layer: int) -> dict[str, list[dict]]:
    case = load_frozen_case(policy, frame, layer)
    status = load_case_status(policy, frame, layer)
    module = predictor.memory_attention.layers[layer].cross_attn_image
    mask = np.load(P0_ROOT / policy / "masks" / f"consume_f{frame:03d}_o0_l{layer}.npy")
    with torch.inference_mode():
        full_out, full_attn, probabilities = explicit_attention(
            module, case["q"], case["k"], case["v"], return_probs=True,
        )
        reference_np = case["reference"].detach().cpu().numpy()
        full_np = full_out.detach().cpu().numpy()
        if not np.array_equal(full_np, reference_np):
            raise RuntimeError(f"Frozen reference mismatch: {case_name(policy, frame, layer)}")
        source_mass, source_counts, source_sum_error = source_analysis(probabilities, mask, status["num_k_exclude_rope"])
        p = probabilities[0, 0]
        p_cond = p[:, :4096]
        cond_mass = p_cond.sum(dim=1).detach().float().cpu().numpy().astype(np.float64)
        p_cond_np = p_cond.detach().float().cpu().numpy().astype(np.float64)
        permuted = p_cond_np[:, BLOCK_TOKENS.reshape(-1)].reshape(4096, 256, 16)
        block_mass = permuted.sum(axis=2)
        safe_cond = np.maximum(cond_mass, EPS)
        token_normalized = p_cond_np / safe_cond[:, None]
        block_normalized = block_mass / safe_cond[:, None]
        zero_cond = cond_mass <= EPS
        token_entropy = entropy(token_normalized)
        block_entropy = entropy(block_normalized)
        token_entropy[zero_cond] = np.nan
        block_entropy[zero_cond] = np.nan
        global_token = p_cond_np.mean(axis=0)
        global_token /= global_token.sum()
        global_block = block_mass.mean(axis=0)
        global_block /= global_block.sum()
        shared_order = np.argsort(-global_block, kind="stable")
        independent_order = np.argsort(-block_normalized, axis=1, kind="stable")
        independent_sorted = np.take_along_axis(block_normalized, independent_order, axis=1)
        independent_cumulative = np.cumsum(independent_sorted, axis=1)
        shared_cumulative = np.cumsum(global_block[shared_order])

        case_id = case_name(policy, frame, layer)
        base = {"case": case_id, "policy": policy, "frame": frame, "layer": layer}
        source_rows = []
        for source_id, (source, count) in enumerate(zip(SOURCES, source_counts)):
            values = source_mass[:, source_id]
            row = {**base, "source": source, "source_id": source_id, "token_count": count,
                   "mass_per_token": float(values.mean() / count),
                   "zero_mass_query_count": int((values <= EPS).sum())}
            row.update({f"mass_{key}": value for key, value in stats(values).items()})
            normalized = values / count
            row.update({f"normalized_{key}": value for key, value in stats(normalized).items()})
            source_rows.append(row)

        entropy_rows = []
        for scope, ent, size in (
            ("query_token", token_entropy, 4096), ("query_block", block_entropy, 256),
        ):
            effective = np.exp(ent)
            row = {**base, "scope": scope, "support_size": size,
                   "zero_condition_mass_queries": int(zero_cond.sum())}
            row.update({f"entropy_{key}": value for key, value in stats(ent).items()})
            row.update({f"normalized_entropy_{key}": value for key, value in stats(ent / math.log(size)).items()})
            row.update({f"effective_count_{key}": value for key, value in stats(effective).items()})
            entropy_rows.append(row)
        for scope, ent, size in (
            ("global_token", entropy(global_token), 4096), ("global_block", entropy(global_block), 256),
        ):
            entropy_rows.append({**base, "scope": scope, "support_size": size,
                                 "zero_condition_mass_queries": int(zero_cond.sum()),
                                 "entropy_mean": float(ent), "normalized_entropy_mean": float(ent / math.log(size)),
                                 "effective_count_mean": float(np.exp(ent))})
        curve_rows = []
        for block_count in range(1, 257):
            curve_rows.append({**base, "method": "shared_global_O1", "block_count": block_count,
                               "retained_condition_mass": float(shared_cumulative[block_count - 1])})
            curve_rows.append({**base, "method": "query_independent_diagnostic", "block_count": block_count,
                               "retained_condition_mass": float(independent_cumulative[:, block_count - 1].mean())})
        for threshold in THRESHOLDS:
            per_query = required_blocks(independent_cumulative, threshold)
            entropy_rows.append({**base, "scope": f"query_blocks_for_{int(threshold*100)}pct",
                                 "support_size": 256, "zero_condition_mass_queries": int(zero_cond.sum()),
                                 **{f"effective_count_{key}": value for key, value in stats(per_query).items()}})
            entropy_rows.append({**base, "scope": f"global_blocks_for_{int(threshold*100)}pct",
                                 "support_size": 256, "zero_condition_mass_queries": int(zero_cond.sum()),
                                 "effective_count_mean": int(required_blocks(shared_cumulative, threshold))})

        overlap_rows = []
        raw = {
            "source_mass": source_mass.astype(np.float32), "source_token_counts": np.asarray(source_counts),
            "block_mass": block_mass.astype(np.float32), "condition_mass": cond_mass.astype(np.float32),
            "query_token_entropy": token_entropy.astype(np.float32), "query_block_entropy": block_entropy.astype(np.float32),
            "query_effective_tokens": np.exp(token_entropy).astype(np.float32),
            "query_effective_blocks": np.exp(block_entropy).astype(np.float32),
        }
        grid = np.arange(4096).reshape(64, 64)
        near_a = np.concatenate((grid[:, :-1].ravel(), grid[:-1, :].ravel()))
        near_b = np.concatenate((grid[:, 1:].ravel(), grid[1:, :].ravel()))
        far_a = np.concatenate((grid[:, :-32].ravel(), grid[:-32, :].ravel(), grid[:-32, :-32].ravel()))
        far_b = np.concatenate((grid[:, 32:].ravel(), grid[32:, :].ravel(), grid[32:, 32:].ravel()))
        query_group = (np.arange(4096) // 64 // 8) * 8 + (np.arange(4096) % 64 // 8)
        raw["query_group"] = query_group.astype(np.int16)
        error_rows = []
        worst_rows = []
        for budget_name, budget in BUDGETS.items():
            shared_blocks = np.sort(shared_order[:budget])
            shared_mask = np.zeros(256, dtype=bool)
            shared_mask[shared_blocks] = True
            independent_mask = np.zeros((4096, 256), dtype=bool)
            np.put_along_axis(independent_mask, independent_order[:, :budget], True, axis=1)
            query_overlap, query_jaccard = set_overlap(independent_mask, shared_mask[None, :], budget)
            near_overlap, near_jaccard = set_overlap(independent_mask[near_a], independent_mask[near_b], budget)
            far_overlap, far_jaccard = set_overlap(independent_mask[far_a], independent_mask[far_b], budget)
            shared_coverage = block_normalized[:, shared_blocks].sum(axis=1)
            independent_coverage = np.take_along_axis(
                block_normalized, independent_order[:, :budget], axis=1,
            ).sum(axis=1)
            shared_loss = 1.0 - shared_coverage
            independent_loss = 1.0 - independent_coverage
            group_mass = block_mass.reshape(8, 8, 8, 8, 256).transpose(0, 2, 1, 3, 4).reshape(64, 64, 256).sum(axis=1)
            group_order = np.argsort(-group_mass, axis=1, kind="stable")[:, :budget]
            group_mask = np.zeros((64, 256), dtype=bool)
            np.put_along_axis(group_mask, group_order, True, axis=1)
            group_intersection = (group_mask.astype(np.int16) @ group_mask.astype(np.int16).T).astype(np.float64)
            group_overlap = group_intersection / budget
            group_union_count = budget * 2 - group_intersection
            group_jaccard = np.divide(group_intersection, group_union_count, out=np.ones_like(group_intersection), where=group_union_count > 0)
            offdiag = ~np.eye(64, dtype=bool)
            union_ratio = float(group_mask.any(axis=0).sum() / 256)
            row = {**base, "budget_name": budget_name, "block_budget": budget,
                   "near_pair_count": len(near_a), "far_pair_count": len(far_a),
                   "near_definition": "horizontal_or_vertical_1_token", "far_definition": "horizontal_vertical_or_diagonal_32_tokens",
                   "group_count": 64, "group_union_block_count": int(group_mask.any(axis=0).sum()),
                   "group_union_ratio": union_ratio,
                   "group_overlap_offdiag_mean": float(group_overlap[offdiag].mean()),
                   "group_jaccard_offdiag_mean": float(group_jaccard[offdiag].mean())}
            for prefix, values in (
                ("query_overlap", query_overlap), ("query_jaccard", query_jaccard),
                ("near_overlap", near_overlap), ("near_jaccard", near_jaccard),
                ("far_overlap", far_overlap), ("far_jaccard", far_jaccard),
                ("shared_coverage", shared_coverage), ("independent_coverage", independent_coverage),
                ("shared_mass_loss", shared_loss), ("independent_mass_loss", independent_loss),
                ("independent_minus_shared_coverage", independent_coverage - shared_coverage),
            ):
                row.update({f"{prefix}_{key}": value for key, value in stats(values).items()})
            overlap_rows.append(row)
            raw[f"shared_blocks_{budget_name}"] = shared_blocks.astype(np.int16)
            raw[f"query_overlap_{budget_name}"] = query_overlap.astype(np.float32)
            raw[f"query_jaccard_{budget_name}"] = query_jaccard.astype(np.float32)
            raw[f"shared_coverage_{budget_name}"] = shared_coverage.astype(np.float32)
            raw[f"independent_coverage_{budget_name}"] = independent_coverage.astype(np.float32)
            raw[f"shared_mass_loss_{budget_name}"] = shared_loss.astype(np.float32)
            raw[f"independent_mass_loss_{budget_name}"] = independent_loss.astype(np.float32)
            raw[f"group_mass_{budget_name}"] = group_mass.astype(np.float32)
            raw[f"group_overlap_{budget_name}"] = group_overlap.astype(np.float32)
            raw[f"group_jaccard_{budget_name}"] = group_jaccard.astype(np.float32)

            token_indices = indices_from_blocks(shared_blocks)
            compact_out, compact_attn, compact_probabilities = replay_selection(
                module, case, token_indices, return_probs=True,
            )
            selected = torch.from_numpy(token_indices).to(p.device)
            excluded_mask = torch.ones(4096, dtype=torch.bool, device=p.device)
            excluded_mask[selected] = False
            delta = cond_mass - p.index_select(1, selected).sum(dim=1).detach().float().cpu().numpy().astype(np.float64)
            excluded_mass = p[:, :4096][:, excluded_mask]
            excluded_values = case["v"][0, 0, :4096][excluded_mask]
            numerator = excluded_mass @ excluded_values
            delta_torch = p[:, :4096][:, excluded_mask].sum(dim=1)
            output_dropped = numerator / torch.clamp(delta_torch[:, None], min=EPS)
            output_full = full_attn[0, 0]
            output_selected = compact_attn[0, 0]
            actual_delta = output_full - output_selected
            value_difference = torch.linalg.vector_norm(output_dropped - output_selected, dim=1)
            actual_error = torch.linalg.vector_norm(actual_delta, dim=1)
            identity_error = actual_error - delta_torch * value_difference
            original_pre = torch.linalg.vector_norm(output_full, dim=1)
            original_post = torch.linalg.vector_norm(full_out[0], dim=1)
            projected_delta = full_out[0] - compact_out[0]
            projected_error = torch.linalg.vector_norm(projected_delta, dim=1)
            arrays = {name: value.detach().float().cpu().numpy().astype(np.float64) for name, value in (
                ("delta", delta_torch), ("value_difference", value_difference), ("actual_error", actual_error),
                ("identity_error", identity_error), ("original_pre", original_pre),
                ("original_post", original_post), ("projected_error", projected_error),
            )}
            arrays["delta"] = delta
            zero_delta = arrays["delta"] <= EPS
            zero_pre = arrays["original_pre"] <= EPS
            zero_post = arrays["original_post"] <= EPS
            relative_pre = np.divide(arrays["actual_error"], arrays["original_pre"], out=np.full(4096, np.nan), where=~zero_pre)
            relative_post = np.divide(arrays["projected_error"], arrays["original_post"], out=np.full(4096, np.nan), where=~zero_post)
            pre_norm = float(np.linalg.norm(actual_delta.detach().float().cpu().numpy()))
            post_norm = float(np.linalg.norm(projected_delta.detach().float().cpu().numpy()))
            full_pre_norm = float(np.linalg.norm(output_full.detach().float().cpu().numpy()))
            full_post_norm = float(np.linalg.norm(full_out[0].detach().float().cpu().numpy()))
            projection_spectral_norm = float(torch.linalg.svdvals(module.out_proj.weight.detach().float())[0])
            projection_amplification = post_norm / (pre_norm + EPS)
            error_row = {**base, "budget_name": budget_name, "block_budget": budget,
                         "zero_delta_query_count": int(zero_delta.sum()),
                         "zero_original_pre_norm_count": int(zero_pre.sum()),
                         "zero_original_post_norm_count": int(zero_post.sum()),
                         "global_relative_l2_pre_projection": pre_norm / (full_pre_norm + EPS),
                         "global_relative_l2_post_projection": post_norm / (full_post_norm + EPS),
                         "projection_error_amplification": projection_amplification,
                         "projection_operator_spectral_norm": projection_spectral_norm,
                         "projection_amplification_within_operator_bound": bool(
                             projection_amplification <= projection_spectral_norm * 1.0001
                         ),
                         "identity_max_absolute_error": float(np.abs(arrays["identity_error"]).max()),
                         "identity_rms_absolute_error": float(np.sqrt(np.mean(arrays["identity_error"] ** 2))),
                         "identity_global_relative_error": float(np.linalg.norm(arrays["identity_error"]) / (pre_norm + EPS))}
            for prefix, values in (
                ("mass_loss", arrays["delta"]), ("value_difference", arrays["value_difference"]),
                ("actual_error_pre", arrays["actual_error"]), ("identity_product", arrays["delta"] * arrays["value_difference"]),
                ("original_norm_pre", arrays["original_pre"]), ("original_norm_post", arrays["original_post"]),
                ("actual_error_post", arrays["projected_error"]), ("query_relative_l2_pre", relative_pre),
                ("query_relative_l2_post", relative_post),
            ):
                error_row.update({f"{prefix}_{key}": value for key, value in stats(values).items()})
            error_rows.append(error_row)
            for name, values in arrays.items():
                raw[f"{name}_{budget_name}"] = values.astype(np.float32)
            raw[f"query_relative_l2_pre_{budget_name}"] = relative_pre.astype(np.float32)
            raw[f"query_relative_l2_post_{budget_name}"] = relative_post.astype(np.float32)
            worst = int(np.argmax(arrays["actual_error"]))
            worst_rows.append({**base, "budget_name": budget_name, "worst_query_id": worst,
                               "worst_query_y": worst // 64, "worst_query_x": worst % 64,
                               "actual_error_pre": arrays["actual_error"][worst],
                               "mass_loss": arrays["delta"][worst],
                               "value_difference": arrays["value_difference"][worst],
                               "query_relative_l2_pre": relative_pre[worst],
                               "query_relative_l2_post": relative_post[worst]})
            del compact_out, compact_attn, compact_probabilities, numerator, output_dropped
            torch.cuda.empty_cache()

        feature_rows, spectrum_rows, feature_raw = feature_analysis(
            case["q"][0, 0], case["k"][0, 0, :4096], case["v"][0, 0, :4096],
        )
        for row in feature_rows + spectrum_rows:
            row.update(base)
        raw.update(feature_raw)
        np.savez_compressed(RAW / f"{case_id}.npz", **raw)
        manifest = {**base, "nq": 4096, "nk": int(p.shape[1]), "mask_kept": int(mask.sum()),
                    "history_counts": mask.reshape(5, 4096).sum(axis=1).tolist(),
                    "num_object_pointer_tokens": status["num_k_exclude_rope"],
                    "source_mass_sum_max_absolute_error": source_sum_error,
                    "frozen_full_output_bitwise": True,
                    "raw_query_file": f"results/attribution/raw/{case_id}.npz"}
        del case, probabilities, p, p_cond, p_cond_np, permuted, full_out, full_attn
        torch.cuda.empty_cache()
    return {
        "memory_source_mass": source_rows, "entropy_summary": entropy_rows,
        "block_topk_curves": curve_rows, "query_overlap": overlap_rows,
        "error_decomposition": error_rows, "worst_queries": worst_rows,
        "feature_summary": feature_rows, "feature_singular_values": spectrum_rows,
        "case_manifest": [manifest],
    }


def main() -> None:
    started = time.time()
    all_rows = {name: [] for name in (
        "memory_source_mass", "entropy_summary", "block_topk_curves", "query_overlap",
        "error_decomposition", "worst_queries", "feature_summary", "feature_singular_values", "case_manifest",
    )}
    predictor = p0.build_predictor("topk")
    predictor.eval()
    try:
        for index, (policy, frame, layer) in enumerate(CASES, 1):
            print(f"PHASE B {index}/24 {case_name(policy, frame, layer)}", flush=True)
            rows = analyze_case(predictor, policy, frame, layer)
            for name in all_rows:
                all_rows[name].extend(rows[name])
            for name in all_rows:
                write_csv(OUT / f"{name}.csv", all_rows[name])
    finally:
        del predictor
        torch.cuda.empty_cache()
    metadata = {
        "phase": "B", "case_count": len(all_rows["case_manifest"]),
        "expected_case_count": 24, "policies": ["topk", "mtp"], "frames": [7, 12, 17], "layers": [0, 1, 2, 3],
        "budgets": BUDGETS, "query_count_per_case": 4096, "query_independence_warning": "Queries, frames and layers come from one video and are not independent video samples.",
        "shared_selector": "Global O1: mean per-query conditioning token mass summed over fixed 4x4 blocks.",
        "independent_selector": "Per-query offline diagnostic only; not deployable and no kernel is proposed.",
        "source_mass_definition": "Full-key softmax mass, including all non-conditioning keys in the denominator.",
        "normalized_mass_definition": "Per-query source mass divided by source token count.",
        "entropy_definition": "Natural-log Shannon entropy after conditioning-internal normalization; zero-mass queries excluded from finite summaries.",
        "history_mapping": "P0 consumed 20480-bit mask reshaped as 5x4096; compact history order preserves boolean mask order.",
        "group_definition": "Fixed nonoverlapping 8x8 query windows; 64 groups.",
        "cosine_definition": "Deterministic every-eighth-token 512-token sample, upper triangle excluding self-similarity.",
        "ground_truth_available": False, "phase_d": "NOT EXECUTED / NOT AUTHORIZED",
        "wall_time_s_quality_only_not_profiling": time.time() - started, "environment": environment(),
    }
    errors = all_rows["error_decomposition"]
    valid = (
        len(all_rows["case_manifest"]) == 24
        and all(row["frozen_full_output_bitwise"] for row in all_rows["case_manifest"])
        and max(row["source_mass_sum_max_absolute_error"] for row in all_rows["case_manifest"]) < 1e-5
        and max(row["identity_max_absolute_error"] for row in errors) < 1e-4
        and all(row["projection_amplification_within_operator_bound"] for row in errors)
    )
    metadata["status"] = "PASS" if valid else "FAIL"
    write_json(OUT / "analysis_metadata.json", metadata)
    print(json.dumps({"phase": "B", "status": metadata["status"], **{name: len(rows) for name, rows in all_rows.items()}}, indent=2), flush=True)
    if not valid:
        raise SystemExit("Phase B failed")


if __name__ == "__main__":
    main()
