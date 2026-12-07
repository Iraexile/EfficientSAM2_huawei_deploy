"""Run the single frozen U75-S64 P0 candidate on DAVIS Val."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
SOURCE = Path(os.environ["ROUTER_ASSET_ROOT"]).resolve()
sys.path.insert(0, str(WORKSPACE))
from pc.structured_memory.v3_practical_u50.src import davis_runtime
sampled_runtime = sys.modules["sampled_runtime"]
from pc.structured_memory.v3_practical_u50.src.run_closed_loop import hash_predictions, manifests

DAVIS = SOURCE / "pc/outputs/davis2017/DAVIS"
ARCHIVED_E0 = SOURCE / "pc/structured_memory/v3_practical_u50/results/phase_b/predictions/val/E0"
OUT = HERE / "private/predictions/val/U75-S64"
RAW = HERE / "private/raw/val/U75-S64"

def run_one(row, *, max_frame_num_to_track=None):
    sequence = row["sequence"]
    prediction_root = HERE / "private/smoke/U75-S64" if max_frame_num_to_track is not None else OUT.parent
    prediction_dir = prediction_root / "U75-S64" / sequence if max_frame_num_to_track is None else prediction_root / sequence
    if max_frame_num_to_track is None:
        prediction_root = OUT
        prediction_dir = OUT / sequence
    original_budget = sampled_runtime.BLOCK_BUDGET
    original_mapping = davis_runtime.CONFIG_METHOD.get("U75-S64")
    sampled_runtime.BLOCK_BUDGET = 192
    davis_runtime.CONFIG_METHOD["U75-S64"] = "S64"
    try:
        result = davis_runtime.run_video(
            config_id="U75-S64", subset="val", sequence=sequence,
            davis_root=DAVIS, prediction_root=prediction_root,
            max_frame_num_to_track=max_frame_num_to_track,
        )
    finally:
        sampled_runtime.BLOCK_BUDGET = original_budget
        if original_mapping is None:
            del davis_runtime.CONFIG_METHOD["U75-S64"]
        else:
            davis_runtime.CONFIG_METHOD["U75-S64"] = original_mapping
    frames = len(result["frame_names"])
    early_equal = True
    for frame in range(min(frames, 7)):
        name = f"{frame:05d}.png"
        current = np.asarray(Image.open(prediction_dir / name))
        archived = np.asarray(Image.open(ARCHIVED_E0 / sequence / name))
        early_equal &= bool(np.array_equal(current, archived))
    events = result["events"]
    expected_events = max(0, frames - 7) * len(result["object_ids"]) * 4
    checks = {
        "frames": frames == (min(int(row["frame_count"]), max_frame_num_to_track + 1) if max_frame_num_to_track is not None else int(row["frame_count"])),
        "object_ids": result["object_ids"] == [int(x) for x in row["first_frame_object_ids"].split(";")],
        "f0_f6_equal_e0": early_equal,
        "condition_memory_unmodified": result["condition_memory_unmodified"],
        "finite_logits": bool(np.isfinite(result["logits"]).all()),
        "event_count": len(events) == expected_events,
        "budget_192": all(int(e["block_budget"]) == 192 and int(e["selected_condition_tokens"]) == 3072 for e in events),
        "s64_64_queries": all(int(e["selector_query_count"]) == 64 for e in events),
        "no_score_v": all(int(e["score_full_v_projection_count"]) == 0 and int(e["score_attention_output_count"]) == 0 for e in events),
        "p0_k_projection": all(bool(e["formal_compact_k_projection_repeated"]) for e in events),
    }
    names = [f"{i:05d}" for i in range(frames)]
    published = hash_predictions(prediction_dir, names)
    checks["prediction_hash_valid"] = bool(published.get("valid") and published.get("file_count") == frames)
    summary = {
        "sequence": sequence, "config_id": "U75-S64", "status": "PASS" if all(checks.values()) else "FAIL",
        "frames": frames, "object_ids": result["object_ids"], "checks": checks,
        "prediction": published, "budgets": [192] * 4, "projection": "P0",
        "selector_events": len(events), "wall_time_s_quality_only_not_profiling": result["wall_time_s_quality_only_not_profiling"],
        "costs": {key: int(sum(int(e[key]) for e in events)) for key in ("main_qk_flops","main_pv_flops","selector_qk_flops","selector_softmax_flops","selector_block_reduction_flops","score_k_projection_flops","main_k_projection_flops","main_v_projection_flops")},
    }
    if max_frame_num_to_track is None:
        target = RAW / sequence
        target.mkdir(parents=True, exist_ok=True)
        (target / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if summary["status"] != "PASS":
        raise RuntimeError(f"U75 runtime gate FAIL: {sequence}: {checks}")
    return summary

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    rows = manifests("val")
    if args.smoke:
        rows = [next(row for row in rows if row["sequence"] == "bike-packing")]
    summaries = []
    for row in rows:
        seq = row["sequence"]
        print(f"START U75-S64 val/{seq}", flush=True)
        summary_path = RAW / seq / "run_summary.json"
        if not args.smoke and summary_path.exists():
            previous = json.loads(summary_path.read_text(encoding="utf-8"))
            names = [f"{i:05d}" for i in range(int(row["frame_count"]))]
            published = hash_predictions(OUT / seq, names)
            if previous["status"] == "PASS" and previous["prediction"] == published:
                summaries.append(previous)
                print(f"SKIP validated {seq}", flush=True)
                continue
        summaries.append(run_one(row, max_frame_num_to_track=8 if args.smoke else None))
        print(f"PASS {seq}: {summaries[-1]['frames']} frames, {len(summaries[-1]['object_ids'])} objects", flush=True)
        torch.cuda.empty_cache()
    if not args.smoke:
        total = {
            "status": "PASS", "videos": len(summaries), "objects": sum(len(s["object_ids"]) for s in summaries),
            "frames": sum(s["frames"] for s in summaries), "events": sum(s["selector_events"] for s in summaries),
            "checkpoint_sha256": hashlib.sha256((SOURCE/"pc/checkpoints/sam2.1_hiera_tiny.pt").read_bytes()).hexdigest(),
            "dataset_manifest_sha256": hashlib.sha256((WORKSPACE/"pc/structured_memory/v3_feasibility_first/manifests/dataset_manifest.json").read_bytes()).hexdigest(),
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch": torch.__version__, "cuda": torch.cuda.get_device_name(0),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "results": summaries,
        }
        assert total["videos"] == 30 and total["objects"] == 61 and total["frames"] == 1999
        (HERE/"u75_run_manifest.json").write_text(json.dumps(total, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        print(json.dumps({k:v for k,v in total.items() if k != "results"}), flush=True)

if __name__ == "__main__":
    main()
