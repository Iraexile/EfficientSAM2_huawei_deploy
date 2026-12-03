"""Phase B: 24 frozen cases × fixed-budget structured and token selectors."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from src.assets import CASES, P0_ROOT, case_name, environment, load_case_status  # noqa: E402
from src.block_selection import (  # noqa: E402
    NUM_BLOCKS, NUM_TOKENS, indices_from_blocks, make_result, make_spatial_prior,
    select_random, select_scores, select_spatial, select_token_mass,
)
from src.replay import (  # noqa: E402
    error_metrics, explicit_attention, load_frozen_case, mass_metrics,
    oracle_scores, replay_selection, validate_ablation_identity,
)
from src.runtime import p0  # noqa: E402
from src.stats import importance_summary, jaccard, spatial_metrics, spearman  # noqa: E402

RAW = HERE / "results" / "raw"
SUMMARY = HERE / "results" / "summary"
LOCALITY = HERE / "results" / "locality"
SELECTIONS = RAW / "selections"
IMPORTANCE = RAW / "importance"
REPORTS = HERE / "reports"
for directory in (RAW, SUMMARY, LOCALITY, SELECTIONS, IMPORTANCE, REPORTS):
    directory.mkdir(parents=True, exist_ok=True)

BUDGET_LABEL = {256: "B100", 192: "B75", 128: "B50", 64: "B25"}


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_selection(case: str, selection, seed=None):
    label = BUDGET_LABEL[selection.block_budget]
    suffix = f"_s{seed}" if seed is not None else ""
    directory = SELECTIONS / case
    directory.mkdir(parents=True, exist_ok=True)
    metadata = selection.metadata()
    # Full score maps live in importance NPZ; retain them in the selection contract too.
    np.savez_compressed(
        directory / f"{selection.method}_{label}{suffix}.npz",
        block_ids=np.array([] if selection.block_ids is None else selection.block_ids, dtype=np.int64),
        original_token_indices=selection.original_token_indices,
        block_scores=np.array([] if selection.block_scores is None else selection.block_scores, dtype=np.float32),
        metadata=np.array(json.dumps(metadata, ensure_ascii=False)),
    )


def base_row(policy, frame, layer, selection, seed, status):
    return {
        "run_id": "V3B-MVP01", "video_id": "bedroom18", "case": case_name(policy, frame, layer),
        "frame_id": frame, "layer_id": layer, "conditioning_frame_id": 0, "smr_policy": policy,
        "selector_method": selection.method, "block_size": 4,
        "block_budget": selection.block_budget, "budget_label": BUDGET_LABEL[selection.block_budget],
        "seed": seed, "nq": 4096, "nk_base": selection.actual_nk if selection.method == "E0" else None,
        "num_pointer": status["num_k_exclude_rope"],
        "source_npz_sha256": status["source_npz_sha256"],
        "selection_sha256": hashlib.sha256(selection.original_token_indices.tobytes()).hexdigest(),
    }


def complete_row(row, selection, scores, probs, status, baseline_out, baseline_attn, out, attn, prior):
    nk_base = int(status["N_k_p"])
    nk_selected = selection.actual_nk
    nq = 4096
    row.update({
        "nk_base": nk_base, "nk_selected": nk_selected,
        "n_cond": selection.selected_token_count,
        "n_recent": 4096,
        "n_history": nk_base - 8192 - status["num_k_exclude_rope"],
        "n_pointer": status["num_k_exclude_rope"],
        "budget_error": selection.selected_token_count - selection.block_budget * 16,
        "kv_reduction": 1.0 - nk_selected / nk_base,
        "flops_reduction": 1.0 - nk_selected / nk_base,
        "qk_flops": 2 * nq * nk_selected * 256,
        "pv_flops": 2 * nq * nk_selected * 256,
        "sdpa_matmul_flops": 4 * nq * nk_selected * 256,
        "padding_tokens": 0, "shape_count": 1,
        "memory64_logical_gather_bytes": 2 * nk_selected * 64 * 4,
        "kv256_logical_bytes": 2 * nk_selected * 256 * 4,
        "score_logical_elements": nq * nk_selected,
        "score_logical_bytes": nq * nk_selected * 4,
    })
    row.update(error_metrics(out, baseline_out))
    attn_error = error_metrics(attn, baseline_attn)
    row["attn_pre_projection_relative_l2"] = attn_error["relative_l2"]
    row["attn_pre_projection_rmse"] = attn_error["rmse"]
    row.update(mass_metrics(scores, probs, selection.original_token_indices))
    row.update(spatial_metrics(prior, selection.original_token_indices, selection.block_ids))
    row["foreground_empty"] = prior.foreground_empty
    row["foreground_blocks_exceed_budget"] = int((prior.coverage > 0).sum()) > selection.block_budget
    row["is_actual_compact_replay"] = True
    return row


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["smr_policy"], row["selector_method"], row["block_budget"])].append(row)
    output = []
    for (policy, method, budget), items in sorted(groups.items()):
        record = {
            "smr_policy": policy, "selector_method": method, "block_budget": budget,
            "budget_label": BUDGET_LABEL[budget], "sample_count": len(items),
            "random_seed_count": len({r["seed"] for r in items if r["seed"] is not None}),
        }
        for key in ("relative_l2", "max_absolute_error", "rmse", "condition_mass_retention", "kv_reduction", "nk_selected"):
            values = [float(r[key]) for r in items if r.get(key) is not None]
            record[f"{key}_mean"] = float(np.mean(values))
            record[f"{key}_max"] = float(np.max(values))
            record[f"{key}_min"] = float(np.min(values))
        for key in ("cosine_similarity", "foreground_token_recall", "boundary_token_coverage"):
            values = [float(r[key]) for r in items if r.get(key) is not None]
            record[f"{key}_mean"] = float(np.mean(values)) if values else None
            record[f"{key}_min"] = float(np.min(values)) if values else None
        output.append(record)
    return output


def main():
    if not P0_ROOT.joinpath("full", "video_res_masks.npz").exists():
        raise SystemExit("Missing P0 conditioning mask")
    condition_mask = np.load(P0_ROOT / "full" / "video_res_masks.npz")["masks"][0]
    prior = make_spatial_prior(condition_mask)
    print(f"S1 foreground tokens={prior.mask_binary.sum()} empty={prior.foreground_empty}", flush=True)
    predictor = p0.build_predictor("topk")
    predictor.eval()
    rows, importance_rows, ablation_rows = [], [], []
    selection_lookup = {}
    started = time.time()
    with torch.inference_mode():
        for case_index, (policy, frame, layer) in enumerate(CASES, 1):
            name = case_name(policy, frame, layer)
            status = load_case_status(policy, frame, layer)
            case = load_frozen_case(policy, frame, layer)
            module = predictor.memory_attention.layers[layer].cross_attn_image
            baseline_out, baseline_attn, probs = explicit_attention(
                module, case["q"], case["k"], case["v"], return_probs=True,
            )
            if not torch.equal(baseline_out, case["reference"]):
                raise RuntimeError(f"E0 replay is not bitwise equal: {name}")
            scores = oracle_scores(probs, case["v"])
            token_mass = scores["token_mass"].cpu().numpy()
            o1 = scores["o1"].cpu().numpy()
            o2 = scores["o2"].cpu().numpy()
            np.savez_compressed(
                IMPORTANCE / f"{name}.npz", mask_area=prior.mask_area,
                mask_binary=prior.mask_binary, boundary=prior.boundary,
                o1_token_mass=token_mass.reshape(64, 64), o1_block=o1.reshape(16, 16),
                o2_block=o2.reshape(16, 16), spatial_coverage=prior.coverage.reshape(16, 16),
                spatial_distance=prior.distance.reshape(16, 16),
            )
            importance_row = {
                "case": name, "smr_policy": policy, "frame_id": frame, "layer_id": layer,
                "condition_attention_mass": float(scores["query_cond_mass"].mean()),
                "min_ablation_denominator": scores["min_ablation_denominator"],
                **importance_summary(prior, o1, o2, token_mass, prior.distance),
            }
            importance_rows.append(importance_row)
            sampled_blocks = np.random.default_rng(777).choice(NUM_BLOCKS, size=4, replace=False)
            for check in validate_ablation_identity(module, case, baseline_attn, sampled_blocks, o2):
                ablation_rows.append({"case": name, "smr_policy": policy, "frame_id": frame, "layer_id": layer, **check})

            full_blocks = np.arange(NUM_BLOCKS, dtype=np.int64)
            full_indices = indices_from_blocks(full_blocks)
            full_selection = make_result(
                inference_frame_id=frame, layer_id=layer, method="E0", block_budget=256,
                token_indices=full_indices, block_ids=full_blocks, block_scores=None,
                non_conditioning_tokens=int(case["k"].shape[2]) - 4096,
            )
            row = base_row(policy, frame, layer, full_selection, None, status)
            row = complete_row(row, full_selection, scores, probs, status, baseline_out, baseline_attn, baseline_out, baseline_attn, prior)
            row["o1_o2_spearman"] = importance_row["o1_o2_spearman"]
            rows.append(row)
            save_selection(name, full_selection)
            selection_lookup[(policy, frame, layer, "E0", 256, None)] = full_indices

            variants = [("R0", seed) for seed in (42, 123, 2026)]
            variants += [("S1", None), ("O1", None), ("O2", None), ("T0", None)]
            for budget in (192, 128, 64):
                o1_blocks = select_scores(o1, budget)
                o2_blocks = select_scores(o2, budget)
                s1_blocks = select_spatial(prior, budget)
                oracle_overlap = jaccard(o1_blocks, o2_blocks)
                s1_o1_recall = len(set(s1_blocks) & set(o1_blocks)) / budget
                s1_o2_recall = len(set(s1_blocks) & set(o2_blocks)) / budget
                for method, seed in variants:
                    if method == "R0":
                        blocks = select_random(budget, seed)
                        indices = indices_from_blocks(blocks)
                        block_scores = None
                    elif method == "S1":
                        blocks = s1_blocks
                        indices = indices_from_blocks(blocks)
                        block_scores = prior.coverage
                    elif method == "O1":
                        blocks = o1_blocks
                        indices = indices_from_blocks(blocks)
                        block_scores = o1
                    elif method == "O2":
                        blocks = o2_blocks
                        indices = indices_from_blocks(blocks)
                        block_scores = o2
                    else:
                        blocks = None
                        indices = select_token_mass(token_mass, budget * 16)
                        block_scores = None
                    selection = make_result(
                        inference_frame_id=frame, layer_id=layer, method=method,
                        block_budget=budget, token_indices=indices, block_ids=blocks,
                        block_scores=block_scores,
                        non_conditioning_tokens=int(case["k"].shape[2]) - 4096,
                    )
                    out, attn = replay_selection(module, case, indices)
                    row = base_row(policy, frame, layer, selection, seed, status)
                    row = complete_row(row, selection, scores, probs, status, baseline_out, baseline_attn, out, attn, prior)
                    row.update({
                        "o1_o2_spearman": importance_row["o1_o2_spearman"],
                        "o1_o2_topk_overlap": oracle_overlap,
                        "s1_o1_block_recall": s1_o1_recall,
                        "s1_o2_block_recall": s1_o2_recall,
                        "t0_minus_block_relative_l2": None,
                    })
                    rows.append(row)
                    save_selection(name, selection, seed)
                    selection_lookup[(policy, frame, layer, method, budget, seed)] = indices
                # Equal-budget T0 minus each structured method is derived after all rows exist.
                t0_row = next(r for r in reversed(rows) if r["selector_method"] == "T0" and r["block_budget"] == budget and r["frame_id"] == frame and r["layer_id"] == layer and r["smr_policy"] == policy)
                for row in reversed(rows):
                    if row["smr_policy"] == policy and row["frame_id"] == frame and row["layer_id"] == layer and row["block_budget"] == budget and row["selector_method"] in ("S1", "O1", "O2"):
                        row["t0_minus_block_relative_l2"] = t0_row["relative_l2"] - row["relative_l2"]
            write_csv(RAW / "phase_b_cases.csv", rows)
            write_csv(RAW / "ablation_identity_checks.csv", ablation_rows)
            write_csv(LOCALITY / "importance_summary.csv", importance_rows)
            print(
                f"[{case_index}/24] {name} cond_mass={importance_row['condition_attention_mass']:.5f} "
                f"O1/O2 rho={importance_row['o1_o2_spearman']:.4f} rows={len(rows)}", flush=True,
            )
            del case, baseline_out, baseline_attn, probs, scores
            torch.cuda.empty_cache()

    cross_layer = []
    for policy in ("topk", "mtp"):
        for frame in (7, 12, 17):
            for method in ("E0", "R0", "S1", "O1", "O2", "T0"):
                seeds = (42, 123, 2026) if method == "R0" else (None,)
                for seed in seeds:
                    for budget in ((256,) if method == "E0" else (192, 128, 64)):
                        sets = [selection_lookup[(policy, frame, layer, method, budget, seed)] for layer in range(4)]
                        pairs = [jaccard(sets[a], sets[b]) for a in range(4) for b in range(a + 1, 4)]
                        union = len(set().union(*(set(x.tolist()) for x in sets)))
                        cross_layer.append({
                            "smr_policy": policy, "frame_id": frame, "selector_method": method,
                            "block_budget": budget, "seed": seed, "pairwise_jaccard_mean": np.mean(pairs),
                            "pairwise_jaccard_min": np.min(pairs), "union_token_count": union,
                            "union_ratio_to_four_budgets": union / (4 * budget * 16),
                        })
    write_csv(LOCALITY / "cross_layer_overlap.csv", cross_layer)

    temporal = []
    for policy in ("topk", "mtp"):
        for layer in range(4):
            for method in ("R0", "S1", "O1", "O2", "T0"):
                seeds = (42, 123, 2026) if method == "R0" else (None,)
                for seed in seeds:
                    for budget in (192, 128, 64):
                        for left, right in ((7, 12), (12, 17), (7, 17)):
                            a = selection_lookup[(policy, left, layer, method, budget, seed)]
                            b = selection_lookup[(policy, right, layer, method, budget, seed)]
                            temporal.append({
                                "smr_policy": policy, "layer_id": layer, "selector_method": method,
                                "block_budget": budget, "seed": seed, "frame_left": left, "frame_right": right,
                                "frame_gap": right - left, "jaccard": jaccard(a, b),
                                "new_token_count": len(set(b.tolist()) - set(a.tolist())),
                                "evicted_token_count": len(set(a.tolist()) - set(b.tolist())),
                                "scope": "NONADJACENT_DESCRIPTIVE_NOT_TEMPORAL_LOCALITY_PROOF",
                            })
    write_csv(LOCALITY / "temporal_nonadjacent.csv", temporal)
    summary_rows = aggregate(rows)
    write_csv(SUMMARY / "phase_b_summary.csv", summary_rows)
    identity_pass = all(r["absolute_difference"] <= 1e-4 + 1e-4 * r["direct_rms"] for r in ablation_rows)
    valid = (
        len(rows) == 528 and identity_pass and
        all(r["budget_error"] == 0 and r["nan_count"] == 0 and r["inf_count"] == 0 for r in rows) and
        all(r["nk_selected"] < r["nk_base"] for r in rows if r["selector_method"] != "E0")
    )
    validation = {
        "phase": "B", "status": "PASS" if valid else "FAIL", "case_count": 24,
        "row_count": len(rows), "candidate_replay_count": len(rows) - 24,
        "ablation_identity_checks": len(ablation_rows), "ablation_identity_pass": identity_pass,
        "ablation_max_absolute_difference": max(r["absolute_difference"] for r in ablation_rows),
        "all_budgets_exact": all(r["budget_error"] == 0 for r in rows),
        "all_outputs_finite": all(r["nan_count"] == 0 and r["inf_count"] == 0 for r in rows),
        "adjacent_temporal_locality": "NOT EXECUTED: frames 7/12/17 are nonadjacent",
        "environment": environment(), "wall_time_s": time.time() - started,
    }
    (HERE / "validation_summary.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    print(f"PHASE B {validation['status']} rows={len(rows)} wall={validation['wall_time_s']:.1f}s", flush=True)
    if not valid:
        raise SystemExit("Phase B execution/correctness gate failed")


if __name__ == "__main__":
    main()
