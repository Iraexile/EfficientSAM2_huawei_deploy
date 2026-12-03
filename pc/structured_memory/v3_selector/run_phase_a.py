"""Phase A: 24-case full-control reconstruction and 18-frame closed-loop parity."""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from src.assets import (  # noqa: E402
    CASES, CHECKPOINT, DYNAMIC_ROOT, LAYER_IO_ROOT, P0_ROOT, VIDEO,
    case_name, environment, sha256_array, sha256_file,
)
from src.block_selection import indices_from_blocks, make_result  # noqa: E402
from src.replay import load_frozen_case  # noqa: E402
from src.runtime import condition_forward, install_condition_selector, p0  # noqa: E402

OUT = HERE / "results" / "correctness"
RAW = HERE / "results" / "raw"
REPORTS = HERE / "reports"
for directory in (OUT, RAW, REPORTS):
    directory.mkdir(parents=True, exist_ok=True)


def maxabs(a, b) -> float:
    return float((a - b).abs().max())


def strict_violations(actual, reference) -> int:
    return int(((actual - reference).abs() > 1e-4 + 1e-4 * reference.abs()).sum())


def run_offline() -> list[dict]:
    print("PHASE A offline: build original WB predictor", flush=True)
    predictor = p0.build_predictor("topk")
    predictor.eval()
    rows = []
    with torch.inference_mode():
        for policy, frame, layer in CASES:
            name = case_name(policy, frame, layer)
            source_path = LAYER_IO_ROOT / policy / f"layerio_f{frame:03d}_l{layer}.npz"
            source = np.load(source_path, allow_pickle=False)
            status = json.loads((DYNAMIC_ROOT / name / "status.json").read_text(encoding="utf-8"))
            source_hash = sha256_file(source_path)
            if source_hash != status["source_npz_sha256"]:
                raise RuntimeError(f"Historical source hash mismatch: {source_path}")
            q = torch.from_numpy(source["q"]).cuda()
            k = torch.from_numpy(source["k"]).cuda()
            v = torch.from_numpy(source["v"]).cuda()
            saved = torch.from_numpy(source["out"]).cuda()
            mask = torch.from_numpy(source["mem_mask"]).cuda()
            num_excl = int(source["num_k_exclude_rope"])
            k_original = k.clone()
            v_original = v.clone()
            module = predictor.memory_attention.layers[layer].cross_attn_image
            module.mem_info = {
                "obj_idx": 0, "enable_mem_prune": True, "num_maskmem": 7,
                "num_frame_to_prune": 0, "frame_delete_indices": [],
                "mem_masks": {0: [mask] * 4},
            }
            module.drop_ratio_log = []
            original_out, original_recent = module.forward(
                q=q, k=k, v=v, num_k_exclude_rope=num_excl, layer_idx=layer,
            )
            non_conditioning = int(mask.sum()) + 4096 + num_excl
            full_blocks = np.arange(256, dtype=np.int64)
            selection = make_result(
                inference_frame_id=frame, layer_id=layer, method="E0-Block",
                block_budget=256, token_indices=indices_from_blocks(full_blocks),
                block_ids=full_blocks, block_scores=None,
                non_conditioning_tokens=non_conditioning,
            )
            block_out, block_recent, details = condition_forward(
                module, q, k, v, num_excl, layer, selection, capture_details=True,
            )
            frozen = load_frozen_case(policy, frame, layer)
            manual_k = torch.cat((
                k[:, :4096], k[:, 4096:24576][:, mask], k[:, 24576:]
            ), dim=1)
            manual_v = torch.cat((
                v[:, :4096], v[:, 4096:24576][:, mask], v[:, 24576:]
            ), dim=1)
            checks = {
                "source_hash_match": True,
                "condition_complete": np.array_equal(selection.original_token_indices, np.arange(4096)),
                "condition_unique_in_range": len(np.unique(selection.original_token_indices)) == 4096,
                "original_order": bool(np.all(selection.original_token_indices[1:] > selection.original_token_indices[:-1])),
                "packed_k_bitwise": torch.equal(details["k_packed_pre_projection"], manual_k),
                "packed_v_bitwise": torch.equal(details["v_packed_pre_projection"], manual_v),
                "noncondition_k_bitwise": torch.equal(details["k_packed_pre_projection"][:, 4096:], manual_k[:, 4096:]),
                "noncondition_v_bitwise": torch.equal(details["v_packed_pre_projection"][:, 4096:], manual_v[:, 4096:]),
                "frozen_q_bitwise": torch.equal(details["q_post_rope"], frozen["q"]),
                "frozen_k_bitwise": torch.equal(details["k_post_rope"], frozen["k"]),
                "frozen_v_bitwise": torch.equal(details["v_post_rope"], frozen["v"]),
                "pointers_unchanged": torch.equal(
                    details["k_post_rope"][:, :, -num_excl:], frozen["k"][:, :, -num_excl:]
                ) and torch.equal(details["v_post_rope"][:, :, -num_excl:], frozen["v"][:, :, -num_excl:]),
                "recent_range_correct": details["recent_start"] == 4096 + int(mask.sum()) and details["recent_end"] - details["recent_start"] == 4096,
                "recent_scores_bitwise": torch.equal(block_recent[0], original_recent[0]),
                "recent_values_bitwise": torch.equal(block_recent[1], original_recent[1]),
                "original_k_unmodified": torch.equal(k, k_original),
                "original_v_unmodified": torch.equal(v, v_original),
                "saved_original_reconstruction_bitwise": torch.equal(original_out, saved),
                "block_saved_bitwise": torch.equal(block_out, saved),
                "block_original_bitwise": torch.equal(block_out, original_out),
                "frozen_reference_bitwise": torch.equal(block_out, frozen["reference"]),
                "finite": bool(torch.isfinite(block_out).all()),
            }
            row = {
                "case": name, "smr_policy": policy, "frame_id": frame, "layer_id": layer,
                "conditioning_frame_id": 0, "nq": int(q.shape[1]),
                "nk_original_unpruned": int(k.shape[1]), "nk_e0": int(original_out.new_tensor(mask.sum()).item()) + 8192 + num_excl,
                "nk_e0_block": selection.actual_nk, "num_obj_ptr_tokens": num_excl,
                "source_npz_sha256": source_hash,
                "maxabs_vs_saved": maxabs(block_out, saved),
                "maxabs_vs_original": maxabs(block_out, original_out),
                "strict_tolerance_violations": strict_violations(block_out, saved),
                **checks,
            }
            row["pass"] = all(checks.values()) and row["strict_tolerance_violations"] == 0
            rows.append(row)
            print(
                f"{name}: pass={row['pass']} bitwise={checks['block_saved_bitwise']} "
                f"maxabs={row['maxabs_vs_saved']:.3e} Nk={selection.actual_nk}", flush=True,
            )
            del source, q, k, v, saved, frozen, details, original_out, block_out
            torch.cuda.empty_cache()
    return rows


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    intersection = int((a & b).sum())
    union = int((a | b).sum())
    if union == 0:
        return 1.0
    return intersection / union


def run_closed_loop(policy: str) -> dict:
    print(f"PHASE A closed-loop full control: {policy}", flush=True)
    predictor = p0.build_predictor(policy)
    events, fifo_checks = [], []
    frame_state = {"frame": -1}
    full_blocks = np.arange(256, dtype=np.int64)
    full_indices = indices_from_blocks(full_blocks)

    def selector(frame, layer, non_conditioning):
        return make_result(
            inference_frame_id=frame, layer_id=layer, method="E0-Block",
            block_budget=256, token_indices=full_indices, block_ids=full_blocks,
            block_scores=None, non_conditioning_tokens=non_conditioning,
        )

    with torch.inference_mode():
        state = predictor.init_state(video_path=str(VIDEO))
        predictor.add_new_points_or_box(
            inference_state=state, frame_idx=0, obj_id=p0.OBJ_ID, box=p0.BOX,
        )
        condition_memory_before = None
        restore = install_condition_selector(predictor, selector, events, frame_state)
        import sam2.modeling.sam2_base as sb
        original_track_step = sb.SAM2Base.track_step

        def tracked_step(self, frame_idx, *args, **kwargs):
            frame_state["frame"] = frame_idx
            output = original_track_step(self, frame_idx, *args, **kwargs)
            historical = P0_ROOT / policy / "masks" / f"gen_f{frame_idx:03d}_o0.npz"
            if historical.exists():
                expected = np.load(historical)
                stack = self.mem_info["mem_masks_stack"][0]
                for layer in range(4):
                    actual = stack[-1][layer].detach().cpu().numpy()
                    fifo_checks.append({
                        "frame_id": frame_idx, "layer_id": layer,
                        "generated_mask_bitwise": np.array_equal(actual, expected[f"layer{layer}"]),
                        "stack_length": len(stack),
                    })
            return output

        sb.SAM2Base.track_step = tracked_step
        masks = []
        try:
            for frame_idx, _, video_res_masks in predictor.propagate_in_video_wj(
                state, max_frame_num_to_track=17,
            ):
                masks.append((video_res_masks[0, 0] > 0).detach().cpu().numpy())
                if frame_idx == 0:
                    cond_out = state["output_dict_per_obj"][0]["cond_frame_outputs"][0]
                    condition_memory_before = cond_out["maskmem_features"].detach().cpu().contiguous().view(torch.uint16).numpy().copy()
                print(f"{policy} E0-Block frame {frame_idx}", flush=True)
        finally:
            sb.SAM2Base.track_step = original_track_step
            restore()
        if condition_memory_before is None:
            raise RuntimeError("Conditioning memory was not produced at frame 0")
        condition_memory_after = cond_out["maskmem_features"].detach().cpu().contiguous().view(torch.uint16).numpy().copy()
    masks_array = np.stack(masks)
    reference = np.load(P0_ROOT / policy / "video_res_masks.npz")["masks"]
    consumed_checks = []
    for event in events:
        path = P0_ROOT / policy / "masks" / f"consume_f{event['frame']:03d}_o0_l{event['layer']}.npy"
        expected = np.load(path)
        digest = __import__("hashlib").sha256(expected.tobytes(order="C")).hexdigest()
        consumed_checks.append({
            "frame_id": event["frame"], "layer_id": event["layer"],
            "consumed_mask_bitwise": digest == event["smr_mask_sha256"],
        })
    ious = [mask_iou(masks_array[i], reference[i]) for i in range(18)]
    summary = {
        "policy": policy,
        "frames": len(masks),
        "selector_frames": list(range(7, 18)),
        "mask_bitwise": bool(np.array_equal(masks_array, reference)),
        "mask_iou_min": min(ious),
        "mask_iou_mean": float(np.mean(ious)),
        "condition_memory_sha256_before": sha256_array(condition_memory_before),
        "condition_memory_sha256_after": sha256_array(condition_memory_after),
        "condition_memory_unmodified": np.array_equal(condition_memory_before, condition_memory_after),
        "fifo_checks": fifo_checks,
        "fifo_all_bitwise": all(row["generated_mask_bitwise"] for row in fifo_checks) and len(fifo_checks) == 64,
        "consumed_checks": consumed_checks,
        "consumed_all_bitwise": all(row["consumed_mask_bitwise"] for row in consumed_checks) and len(consumed_checks) == 44,
        "events": events,
    }
    summary["pass"] = (
        summary["mask_bitwise"] and summary["condition_memory_unmodified"] and
        summary["fifo_all_bitwise"] and summary["consumed_all_bitwise"] and len(events) == 44
    )
    target = OUT / f"closed_{policy}"
    target.mkdir(parents=True, exist_ok=True)
    np.savez(target / "video_res_masks.npz", masks=masks_array)
    (target / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"{policy} closed pass={summary['pass']}", flush=True)
    return summary


def write_report(rows, closed) -> None:
    bitwise = sum(row["block_saved_bitwise"] for row in rows)
    max_error = max(row["maxabs_vs_saved"] for row in rows)
    text = f"""# V3-A Baseline and Selector Invariants

## Verdict

- Offline full controls: **{sum(r['pass'] for r in rows)}/{len(rows)} PASS**.
- Saved-output bitwise equality: **{bitwise}/{len(rows)}**; maximum absolute error **{max_error:.3e}**.
- Closed-loop Top-K: **{'PASS' if closed['topk']['pass'] else 'FAIL'}**.
- Closed-loop MTP: **{'PASS' if closed['mtp']['pass'] else 'FAIL'}**.

## Audited path

The only prompt creates conditioning frame 0. `SAM2Base` concatenates selected conditioning outputs first, followed by five SMR-controlled historical frames, the latest frame, and object pointers. For Frames 7/12/17, original unpruned lengths are respectively 28700/28720/28736, including 28/48/64 pointer tokens. The original SMR path gathers 64-dimensional K/V before the 64→256 projections. The V3 wrapper performs the additional conditioning gather at that same pre-projection point.

The original `apply_rotary_enc_prune` receives a combined condition/history mask, so every retained token uses its original 64×64 coordinate. Pointer tokens remain outside RoPE. Latest-frame scores are sliced from the last 4096 RoPE-eligible keys, and the original `track_step` still performs softmax, query averaging, Top-K/MTP generation, and FIFO updates.

## Full-control checks

Every case checks complete unique ascending condition IDs; exact non-condition K/V; frozen post-RoPE Q/K/V; pointer exclusion; latest-frame score/value equality; original input immutability; finite outputs; and the strict tolerance `1e-4 + 1e-4*abs(reference)`. Raw rows are in `results/correctness/phase_a_offline.csv`.

Both closed loops run all 18 frames with the selector active only on the original SMR interval 7–17. They compare final masks, all generated FIFO masks, all consumed masks, and conditioning-memory hashes against read-only P0 assets. No future mask or memory is injected.

## Decision

Phase B is permitted only when both offline and closed-loop controls pass. These controls establish integration correctness only; they do not establish approximation quality or speedup.
"""
    (REPORTS / "V3A_BASELINE_REPORT.md").write_text(text, encoding="utf-8")


def main():
    started = time.time()
    rows = run_offline()
    keys = list(rows[0])
    with (OUT / "phase_a_offline.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    if not all(row["pass"] for row in rows):
        summary = {"phase": "A", "status": "FAIL", "reason": "offline full-control failure"}
        (HERE / "validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        raise SystemExit("Phase A offline failed; dependent experiments stopped")
    closed = {policy: run_closed_loop(policy) for policy in ("topk", "mtp")}
    passed = all(item["pass"] for item in closed.values())
    write_report(rows, closed)
    summary = {
        "phase": "A", "status": "PASS" if passed else "FAIL",
        "offline_cases": len(rows), "offline_pass": sum(r["pass"] for r in rows),
        "offline_bitwise": sum(r["block_saved_bitwise"] for r in rows),
        "closed": {k: {"pass": v["pass"], "mask_bitwise": v["mask_bitwise"], "fifo_all_bitwise": v["fifo_all_bitwise"]} for k, v in closed.items()},
        "environment": environment(), "wall_time_s": time.time() - started,
    }
    (HERE / "validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (HERE / "environment.txt").write_text(json.dumps(environment(), indent=2), encoding="utf-8")
    print(f"PHASE A {summary['status']} in {summary['wall_time_s']:.1f}s", flush=True)
    if not passed:
        raise SystemExit("Phase A closed-loop failed; dependent experiments stopped")


if __name__ == "__main__":
    main()
