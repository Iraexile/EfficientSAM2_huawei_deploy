"""Validate pure/sampled O1 against all 24 historical frozen cases.

Only this equivalence test calls the historical full-output/O2 implementation.
The production selector never imports or calls it.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
SM = ROOT.parent
VENDOR = WORKSPACE / "pc" / "vendor" / "Efficient-SAM2"
for path in (VENDOR, SM, WORKSPACE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from v3_layer_sensitivity.src.assets import CASES, case_name, environment  # noqa: E402
from v3_layer_sensitivity.src.block_selection import select_scores  # noqa: E402
from v3_layer_sensitivity.src.replay import explicit_attention, load_frozen_case, oracle_scores  # noqa: E402
from v3_layer_sensitivity.src.runtime import p0  # noqa: E402
from io_utils import sha256_file, write_csv, write_json  # noqa: E402
from sampled_o1 import (  # noqa: E402
    QUERY_INDICES,
    attention_mass_scores,
    select_block_ids,
    validate_sampling_contract,
)

OUT = ROOT / "results" / "phase_b" / "frozen_equivalence"


def main() -> None:
    started = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sampling = validate_sampling_contract()
    predictor = p0.build_predictor("topk")
    predictor.eval()
    case_rows, block_rows, coordinate_rows = [], [], []
    try:
        for method, ids in QUERY_INDICES.items():
            for ordinal, token in enumerate(ids):
                coordinate_rows.append({
                    "method": method, "ordinal": ordinal, "token_id": int(token),
                    "y": int(token // 64), "x": int(token % 64),
                })
        with torch.inference_mode():
            for index, (policy, frame, layer) in enumerate(CASES, 1):
                name = case_name(policy, frame, layer)
                print(f"FROZEN EQUIVALENCE {index}/24 {name}", flush=True)
                case = load_frozen_case(policy, frame, layer)
                module = predictor.memory_attention.layers[layer].cross_attn_image
                # Historical reference is confined to this test process.
                full_out, _, probabilities = explicit_attention(
                    module, case["q"], case["k"], case["v"], return_probs=True,
                )
                reference_bitwise = bool(torch.equal(full_out, case["reference"]))
                if not reference_bitwise:
                    raise RuntimeError(f"Historical frozen reference mismatch: {name}")
                legacy = oracle_scores(probabilities, case["v"])["o1"]
                legacy_np = legacy.detach().cpu().numpy()
                legacy_ids = select_scores(legacy_np, 128)
                for method in ("O1", "S256", "S64"):
                    result = attention_mass_scores(case["q"], case["k"], method=method)
                    actual_np = result.block_scores.detach().cpu().numpy()
                    actual_ids = select_block_ids(result.block_scores)
                    intersection = int(np.intersect1d(actual_ids, legacy_ids).size)
                    union = int(np.union1d(actual_ids, legacy_ids).size)
                    delta = actual_np.astype(np.float64) - legacy_np.astype(np.float64)
                    score_relative_l2 = float(
                        np.linalg.norm(delta) / (np.linalg.norm(legacy_np.astype(np.float64)) + 1e-12)
                    )
                    case_rows.append({
                        "case": name, "policy": policy, "frame": frame, "layer": layer,
                        "method": method, "query_count": result.query_count, "key_count": result.key_count,
                        "historical_full_output_bitwise": reference_bitwise,
                        "o1_score_bitwise_legacy": bool(np.array_equal(actual_np, legacy_np)) if method == "O1" else None,
                        "o1_top128_ids_exact": bool(np.array_equal(actual_ids, legacy_ids)) if method == "O1" else None,
                        "recall_at_128": intersection / 128.0,
                        "jaccard_at_128": intersection / union,
                        "score_max_absolute_error_vs_full_o1": float(np.abs(delta).max()),
                        "score_mean_absolute_error_vs_full_o1": float(np.abs(delta).mean()),
                        "score_rmse_vs_full_o1": float(np.sqrt(np.mean(delta ** 2))),
                        "score_relative_l2_vs_full_o1": score_relative_l2,
                        "score_qk_flops": result.score_qk_flops,
                        "softmax_flops": result.softmax_flops,
                        "block_reduction_flops": result.block_reduction_flops,
                        "topk_comparisons_upper_bound": result.topk_comparisons_upper_bound,
                    })
                    for block_id, (actual, expected) in enumerate(zip(actual_np, legacy_np)):
                        block_rows.append({
                            "case": name, "policy": policy, "frame": frame, "layer": layer,
                            "method": method, "block_id": block_id,
                            "candidate_score": float(actual), "full_o1_score": float(expected),
                            "signed_error": float(actual - expected),
                            "absolute_error": float(abs(actual - expected)),
                            "in_candidate_top128": int(block_id in set(actual_ids.tolist())),
                            "in_full_o1_top128": int(block_id in set(legacy_ids.tolist())),
                        })
                    del result
                del case, full_out, probabilities, legacy
                write_csv(OUT / "case_metrics.csv", case_rows)
                write_csv(OUT / "block_scores.csv", block_rows)
    finally:
        del predictor
        torch.cuda.empty_cache()
    o1_rows = [row for row in case_rows if row["method"] == "O1"]
    checks = {
        "all_24_cases": len(o1_rows) == 24 and len(case_rows) == 72,
        "all_historical_references_bitwise": all(row["historical_full_output_bitwise"] for row in case_rows),
        "all_o1_scores_bitwise": all(row["o1_score_bitwise_legacy"] for row in o1_rows),
        "all_o1_top128_ids_exact": all(row["o1_top128_ids_exact"] for row in o1_rows),
        "sampling_contract": sampling["status"] == "PASS",
        "no_nan_or_inf": all(np.isfinite([row["score_relative_l2_vs_full_o1"], row["recall_at_128"], row["jaccard_at_128"]]).all() for row in case_rows),
    }
    summary = {
        "stage": "MVP05-Phase-B-frozen-equivalence",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "sampling": sampling,
        "cases": len(o1_rows),
        "score_rows": len(block_rows),
        "maximum_o1_score_absolute_error": max(row["score_max_absolute_error_vs_full_o1"] for row in o1_rows),
        "method_summary": {
            method: {
                "recall_at_128_mean": float(np.mean([row["recall_at_128"] for row in case_rows if row["method"] == method])),
                "recall_at_128_min": float(np.min([row["recall_at_128"] for row in case_rows if row["method"] == method])),
                "jaccard_at_128_mean": float(np.mean([row["jaccard_at_128"] for row in case_rows if row["method"] == method])),
                "score_relative_l2_mean": float(np.mean([row["score_relative_l2_vs_full_o1"] for row in case_rows if row["method"] == method])),
                "score_qk_flops": int(next(row["score_qk_flops"] for row in case_rows if row["method"] == method)),
            } for method in ("O1", "S256", "S64")
        },
        "source_sha256": {
            "sampled_o1": sha256_file(HERE / "sampled_o1.py"),
            "validation": sha256_file(HERE / "validate_sampled_o1.py"),
            "historical_replay": sha256_file(SM / "v3_layer_sensitivity" / "src" / "replay.py"),
            "historical_block_selection": sha256_file(SM / "v3_layer_sensitivity" / "src" / "block_selection.py"),
            "protocol": sha256_file(ROOT / "configs" / "protocol.json"),
        },
        "environment": environment(),
        "wall_time_s_test_only_not_profiling": time.perf_counter() - started,
        "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    write_csv(OUT / "sample_coordinates.csv", coordinate_rows)
    write_csv(OUT / "case_metrics.csv", case_rows)
    write_csv(OUT / "block_scores.csv", block_rows)
    write_json(OUT / "validation.json", summary)
    print(json.dumps({"status": summary["status"], "checks": checks, "method_summary": summary["method_summary"]}, indent=2), flush=True)
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
