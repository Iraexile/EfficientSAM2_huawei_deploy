"""Phase B3b: pre-projection Gather -> Projection -> RoPE -> Attention validation.

Runs only the candidates selected for closed-loop follow-up: S1 B50 for both
policies and one O1 B50 Top-K diagnostic. Historical inputs remain read-only.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from src.assets import CASES, LAYER_IO_ROOT, case_name, environment, sha256_file  # noqa: E402
from src.block_selection import make_result  # noqa: E402
from src.replay import error_metrics, gather_condition, load_frozen_case, replay_selection  # noqa: E402
from src.runtime import condition_forward, p0  # noqa: E402

OUT = HERE / "results" / "correctness"
SELECTIONS = HERE / "results" / "raw" / "selections"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    started = time.time()
    predictor = p0.build_predictor("topk")
    predictor.eval()
    rows = []
    with torch.inference_mode():
        for policy, frame, layer in CASES:
            methods = ("S1", "O1") if policy == "topk" else ("S1",)
            for method in methods:
                name = case_name(policy, frame, layer)
                source_path = LAYER_IO_ROOT / policy / f"layerio_f{frame:03d}_l{layer}.npz"
                source = np.load(source_path, allow_pickle=False)
                saved_selection = np.load(
                    SELECTIONS / name / f"{method}_B50.npz", allow_pickle=False,
                )
                token_indices = saved_selection["original_token_indices"]
                block_ids = saved_selection["block_ids"]
                block_scores = saved_selection["block_scores"]
                q = torch.from_numpy(source["q"]).cuda()
                k = torch.from_numpy(source["k"]).cuda()
                v = torch.from_numpy(source["v"]).cuda()
                saved = torch.from_numpy(source["out"]).cuda()
                mask = torch.from_numpy(source["mem_mask"]).cuda()
                num_excl = int(source["num_k_exclude_rope"])
                module = predictor.memory_attention.layers[layer].cross_attn_image
                module.mem_info = {
                    "obj_idx": 0, "enable_mem_prune": True, "num_maskmem": 7,
                    "num_frame_to_prune": 0, "frame_delete_indices": [],
                    "mem_masks": {0: [mask] * 4},
                }
                module.drop_ratio_log = []
                baseline, _ = module.forward(
                    q=q, k=k, v=v, num_k_exclude_rope=num_excl, layer_idx=layer,
                )
                selection = make_result(
                    inference_frame_id=frame, layer_id=layer, method=method,
                    block_budget=128, token_indices=token_indices, block_ids=block_ids,
                    block_scores=block_scores,
                    non_conditioning_tokens=int(mask.sum()) + 4096 + num_excl,
                )
                actual, recent, details = condition_forward(
                    module, q, k, v, num_excl, layer, selection, capture_details=True,
                )
                frozen = load_frozen_case(policy, frame, layer)
                b3a, _ = replay_selection(module, frozen, token_indices)
                gathered_k, gathered_v = gather_condition(frozen["k"], frozen["v"], token_indices)
                metrics = error_metrics(actual, baseline)
                checks = {
                    "baseline_saved_bitwise": torch.equal(baseline, saved),
                    "b3b_b3a_output_bitwise": torch.equal(actual, b3a),
                    "q_post_rope_bitwise": torch.equal(details["q_post_rope"], frozen["q"]),
                    "selected_k_post_rope_bitwise": torch.equal(details["k_post_rope"], gathered_k),
                    "selected_v_bitwise": torch.equal(details["v_post_rope"], gathered_v),
                    "packed_kv_contiguous": bool(
                        details["k_packed_pre_projection"].is_contiguous()
                        and details["v_packed_pre_projection"].is_contiguous()
                    ),
                    "actual_nk_reduced": selection.actual_nk < int(mask.sum()) + 8192 + num_excl,
                    "recent_score_range_correct": (
                        details["recent_end"] - details["recent_start"] == 4096
                        and details["recent_start"] == selection.selected_token_count + int(mask.sum())
                    ),
                    "recent_values_compact": recent[1].shape[-2] == 4096,
                    "pointers_unchanged": torch.equal(
                        details["k_post_rope"][:, :, -num_excl:], gathered_k[:, :, -num_excl:],
                    ) and torch.equal(
                        details["v_post_rope"][:, :, -num_excl:], gathered_v[:, :, -num_excl:],
                    ),
                    "finite": bool(torch.isfinite(actual).all()),
                }
                row = {
                    "run_id": "V3B3B-MVP01", "case": name, "smr_policy": policy,
                    "frame_id": frame, "layer_id": layer, "selector_method": method,
                    "block_budget": 128, "n_cond": len(token_indices),
                    "nk_selected": selection.actual_nk,
                    "source_npz_sha256": sha256_file(source_path),
                    **metrics, **checks,
                }
                row["pass"] = all(checks.values())
                rows.append(row)
                print(
                    f"{name} {method} B50: pass={row['pass']} "
                    f"bitwise={checks['b3b_b3a_output_bitwise']} relL2={metrics['relative_l2']:.6f}",
                    flush=True,
                )
                del source, saved_selection, q, k, v, saved, frozen, details, actual, baseline, b3a
                torch.cuda.empty_cache()
    path = OUT / "phase_b3b_full_path.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    passed = all(row["pass"] for row in rows)
    summary = {
        "phase": "B3b", "status": "PASS" if passed else "FAIL",
        "row_count": len(rows), "expected_row_count": 36,
        "scope": "S1 B50 for Top-K/MTP; O1 B50 for Top-K only",
        "all_b3b_b3a_bitwise": all(row["b3b_b3a_output_bitwise"] for row in rows),
        "environment": environment(), "wall_time_s": time.time() - started,
    }
    (OUT / "phase_b3b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"PHASE B3b {summary['status']} rows={len(rows)}", flush=True)
    if not passed or len(rows) != 36:
        raise SystemExit("Phase B3b full-path gate failed")


if __name__ == "__main__":
    main()
