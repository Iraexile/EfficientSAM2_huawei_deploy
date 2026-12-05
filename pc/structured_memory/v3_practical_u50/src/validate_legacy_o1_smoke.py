"""F0--F7 legacy/new O1 equivalence gate before the Train matrix."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from davis_runtime import run_video  # noqa: E402
from io_utils import sha256_file, write_csv, write_json  # noqa: E402

OUT = ROOT / "results" / "phase_b" / "legacy_o1_smoke"


def active_events(result):
    rows = [event for event in result["events"] if int(event["frame"]) == 7]
    rows.sort(key=lambda event: int(event["layer"]))
    return rows


def main() -> None:
    parser_root = ROOT.parents[1] / "outputs" / "davis2017" / "DAVIS"
    davis_root = parser_root.resolve()
    started = time.perf_counter()
    if OUT.exists():
        shutil.rmtree(OUT)
    prediction_root = OUT / "predictions"
    common = dict(
        subset="train", sequence="dog-agility", davis_root=davis_root,
        prediction_root=prediction_root, max_frame_num_to_track=7,
    )
    legacy = run_video(config_id="LEGACY-O1", **common)
    actual = run_video(config_id="U50-O1", diagnostic_frames={7}, **common)
    legacy_events, actual_events = active_events(legacy), active_events(actual)
    rows = []
    for old, new in zip(legacy_events, actual_events):
        old_recent_start = int(old["actual_nk"] - old["num_obj_ptr_tokens"] - 4096)
        rows.append({
            "frame": 7,
            "layer": int(old["layer"]),
            "block_ids_exact": old["block_ids"] == new["block_ids"],
            "smr_mask_sha256_exact": old["smr_mask_sha256"] == new["smr_mask_sha256"],
            "actual_nk_exact": int(old["actual_nk"]) == int(new["actual_nk"]),
            "recent_start_legacy": old_recent_start,
            "recent_start_new": int(new["recent_score_start"]),
            "recent_start_exact": old_recent_start == int(new["recent_score_start"]),
            "recent_length_legacy": 4096,
            "recent_length_new": int(new["recent_score_length"]),
            "recent_length_exact": int(new["recent_score_length"]) == 4096,
            "object_pointer_tokens_exact": int(old["num_obj_ptr_tokens"]) == int(new["num_obj_ptr_tokens"]),
            "new_score_full_v_projection_count": int(new["score_full_v_projection_count"]),
            "new_score_attention_output_count": int(new["score_attention_output_count"]),
            "new_score_pv_flops": int(new["score_pv_flops"]),
            "new_formal_compact_k_projection_repeated": bool(new["formal_compact_k_projection_repeated"]),
        })
    logits_delta = actual["logits"].astype(np.float64) - legacy["logits"].astype(np.float64)
    memory_rows = []
    for frame in range(8):
        for obj_idx in actual["object_ids"]:
            obj = obj_idx - 1
            delta = actual["memory"][frame][obj].astype(np.float64) - legacy["memory"][frame][obj].astype(np.float64)
            memory_rows.append({
                "frame": frame, "obj_idx": obj,
                "bitwise": bool(np.array_equal(actual["memory"][frame][obj], legacy["memory"][frame][obj])),
                "max_absolute_error": float(np.abs(delta).max()),
            })
    generated_keys_equal = set(actual["generated"]) == set(legacy["generated"])
    consumed_keys_equal = set(actual["consumed"]) == set(legacy["consumed"])
    generated_bitwise = generated_keys_equal and all(
        np.array_equal(actual["generated"][key], legacy["generated"][key]) for key in actual["generated"]
    )
    consumed_bitwise = consumed_keys_equal and all(
        np.array_equal(actual["consumed"][key], legacy["consumed"][key]) for key in actual["consumed"]
    )
    diagnostics = actual["diagnostics"]
    checks = {
        "frame_and_object_identity": actual["frame_names"] == legacy["frame_names"] and actual["object_ids"] == legacy["object_ids"],
        "four_f7_events_each": len(legacy_events) == len(actual_events) == 4,
        "f7_block_ids_exact": all(row["block_ids_exact"] for row in rows),
        "f7_smr_masks_exact": all(row["smr_mask_sha256_exact"] for row in rows),
        "recent_layout_exact": all(row["recent_start_exact"] and row["recent_length_exact"] and row["object_pointer_tokens_exact"] for row in rows),
        "masks_bitwise": bool(np.array_equal(actual["masks"], legacy["masks"])),
        "logits_bitwise": bool(np.array_equal(actual["logits"], legacy["logits"])),
        "memory_bitwise": all(row["bitwise"] for row in memory_rows),
        "generated_fifo_bitwise": generated_bitwise,
        "consumed_fifo_bitwise": consumed_bitwise,
        "condition_memory_unmodified": actual["condition_memory_unmodified"] and legacy["condition_memory_unmodified"],
        "twelve_diagnostic_rows": len(diagnostics) == 12,
        "diagnostic_methods_complete": all(sum(row["layer"] == layer and row["method"] == method for row in diagnostics) == 1 for layer in range(4) for method in ("O1", "S256", "S64")),
        "new_formal_score_has_no_v_or_output": all(row["new_score_full_v_projection_count"] == 0 and row["new_score_attention_output_count"] == 0 and row["new_score_pv_flops"] == 0 for row in rows),
        "compact_k_projection_explicit": all(row["new_formal_compact_k_projection_repeated"] for row in rows),
    }
    summary = {
        "stage": "MVP05-Phase-B-legacy-O1-F0-F7-gate",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "sequence": "dog-agility", "frames": [0, 7],
        "logits_max_absolute_error": float(np.abs(logits_delta).max()),
        "diagnostic_rows": len(diagnostics),
        "source_sha256": {
            "sampled_o1": sha256_file(HERE / "sampled_o1.py"),
            "sampled_runtime": sha256_file(HERE / "sampled_runtime.py"),
            "davis_runtime": sha256_file(HERE / "davis_runtime.py"),
            "legacy_closed_loop": sha256_file(ROOT.parent / "v3_layer_sensitivity" / "src" / "closed_loop.py"),
            "protocol": sha256_file(ROOT / "configs" / "protocol.json"),
        },
        "wall_time_s_test_only_not_profiling": time.perf_counter() - started,
        "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    write_csv(OUT / "layer_equivalence.csv", rows)
    write_csv(OUT / "memory_equivalence.csv", memory_rows)
    write_csv(OUT / "diagnostics.csv", diagnostics)
    write_json(OUT / "validation.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
