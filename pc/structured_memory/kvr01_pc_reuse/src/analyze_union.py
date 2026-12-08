"""Frozen KVR-01 P0 cumulative-union analysis and two-video selection rule."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics as st
import struct

VIDEOS = ("dog", "bike-packing", "drift-straight", "kite-surf", "goat", "soapbox")
FRAMES = tuple(range(7, 18))
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
K_GFLOPS = 0.536870912
V_GFLOPS = 0.268435456


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def components(ids: list[int]) -> tuple[int, int]:
    unseen = set(ids)
    largest = 0
    count = 0
    while unseen:
        count += 1
        stack = [unseen.pop()]
        size = 0
        while stack:
            block = stack.pop()
            size += 1
            row, col = divmod(block, 16)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = row + dr, col + dc
                other = rr * 16 + cc
                if 0 <= rr < 16 and 0 <= cc < 16 and other in unseen:
                    unseen.remove(other)
                    stack.append(other)
        largest = max(largest, size)
    return count, largest


def row_runs(ids: list[int]) -> int:
    total = 0
    for row in range(16):
        cols = sorted(block % 16 for block in ids if block // 16 == row)
        total += bool(cols) + sum(b != a + 1 for a, b in zip(cols, cols[1:]))
    return total


def load_events(source: Path, video: str) -> tuple[dict, dict]:
    folder = source / video
    task = json.loads((folder / "task.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "run_summary.json").read_text(encoding="utf-8"))
    events = json.loads((folder / "selection_events.json").read_text(encoding="utf-8"))
    assert task["config_id"] == "U50-S64" and task["subset"] == "val" and task["sequence"] == video
    assert task == summary["task"] and summary["status"] == "PASS" and all(summary["checks"].values())
    assert 1 in task["object_ids"]
    observed = {}
    for event in events:
        if int(event["object_id"]) != 1:
            continue
        key = (int(event["frame"]), int(event["layer"]))
        ids = event["block_ids"]
        assert len(ids) == 128 and ids == sorted(set(ids))
        assert sha(struct.pack("<128q", *ids)) == event["block_ids_sha256"]
        assert event["method"] == "S64" and event["formal_compact_k_projection_repeated"] is True
        observed[key] = ids
    expected = {(frame, layer) for frame in range(7, task["frame_count"]) for layer in range(4)}
    assert observed.keys() == expected
    provenance = {
        "sequence": video,
        "source_config": "Phase-B PC PyTorch U50-S64 P0; repeated compact K projection; not complete SCMA P1+B2 evidence",
        "source_commit": "0da23b3c886de4014e0b6e1ada7734b9c429d5b4",
        "cat00_commit": "ef3b0755dd73475fe58a8f9646f7cbaa2aaedf7a",
        "selection_events_sha256": sha((folder / "selection_events.json").read_bytes()),
        "task_sha256": sha((folder / "task.json").read_bytes()),
        "frame_count": task["frame_count"],
    }
    return observed, provenance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="Existing Phase-B Val U50-S64 directory")
    args = parser.parse_args()
    rows = []
    summaries = []
    provenance = []
    for video in VIDEOS:
        events, source = load_events(args.source, video)
        provenance.append(source)
        video_rows = []
        full_unions = {layer: set() for layer in range(4)}
        for layer in range(4):
            union = set()
            for frame in range(7, source["frame_count"]):
                ids = events[(frame, layer)]
                previous = set(union)
                union.update(ids)
                full_unions[layer] = set(union)
                if frame not in FRAMES:
                    continue
                n = frame - 6
                new_blocks = len(union - previous)
                comp4, largest4 = components(ids)
                row = {
                    "sequence": video, "object_id": 1, "layer": layer, "frame": frame, "online_N": n,
                    "selected_blocks": 128, "new_blocks_vs_cumulative": new_blocks,
                    "cache_hit_rate": 1.0 - new_blocks / 128.0,
                    "cumulative_union_blocks": len(union), "cumulative_union_tokens": len(union) * 16,
                    "cumulative_union_ratio": len(union) / 256.0,
                    "selected_components4": comp4, "selected_largest4_share": largest4 / 128.0,
                    "selected_row_runs": row_runs(ids),
                    "r4_cumulative_projection_GFLOPs": K_GFLOPS / 4.0 + len(union) * 16 * 32768 / 1e9,
                    "p0_provenance": True,
                }
                rows.append(row)
                video_rows.append(row)
        n11 = [row for row in video_rows if row["online_N"] == 11]
        steady = [row for row in video_rows if row["online_N"] >= 2]
        summaries.append({
            "sequence": video, "object_id": 1,
            "mean_union_ratio_N11": st.mean(row["cumulative_union_ratio"] for row in n11),
            "min_layer_union_ratio_N11": min(row["cumulative_union_ratio"] for row in n11),
            "max_layer_union_ratio_N11": max(row["cumulative_union_ratio"] for row in n11),
            "mean_new_blocks_after_first_per_event": st.mean(row["new_blocks_vs_cumulative"] for row in steady),
            "mean_cache_hit_rate_after_first": st.mean(row["cache_hit_rate"] for row in steady),
            "mean_largest4_share_N11": st.mean(row["selected_largest4_share"] for row in n11),
            "mean_row_runs_N11": st.mean(row["selected_row_runs"] for row in n11),
            "mean_full_sequence_union_ratio": st.mean(len(full_unions[layer]) / 256.0 for layer in range(4)),
            "r4_total_N11_GFLOPs": sum(row["r4_cumulative_projection_GFLOPs"] for row in n11),
            "r0_total_N11_GFLOPs": 11 * (K_GFLOPS + V_GFLOPS),
        })
    ordered = sorted(summaries, key=lambda row: (row["mean_union_ratio_N11"], row["mean_cache_hit_rate_after_first"], row["sequence"]))
    selected = [ordered[0], ordered[-1]]
    assert selected[0]["sequence"] != selected[1]["sequence"]
    write_csv(OUT / "p0_cumulative_union_by_frame.csv", rows)
    write_csv(OUT / "p0_video_union_summary.csv", summaries)
    write_json(OUT / "sample_selection.json", {
        "schema": "kvr01-sample-selection/v1",
        "status": "PASS",
        "frozen_before_performance": True,
        "rule": "Object 1, F7-F17, four layers. Rank six CAT-00 videos by mean cumulative union ratio at N=11; choose minimum and maximum. Ties: mean post-first-frame hit rate, then video name. Topology is reported, not used for performance-based selection.",
        "selected": selected,
        "all_videos": summaries,
        "provenance": provenance,
        "p0_not_actual_scma_online_ids": True,
        "performance_results_used_for_selection": False,
        "future_ground_truth_used": False,
    })
    print(json.dumps({"status": "PASS", "rows": len(rows), "selected": [row["sequence"] for row in selected], "summaries": summaries}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
