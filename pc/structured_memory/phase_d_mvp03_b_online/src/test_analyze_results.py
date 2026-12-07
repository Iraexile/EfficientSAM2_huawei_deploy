"""Synthetic regression test for pairing and percentile logic; never touches real results."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil

import analyze_results as analyze


def main():
    test_root = analyze.ROOT / "artifacts/test_analyze_results"
    if test_root.exists():
        shutil.rmtree(test_root)
    raw = test_root / "raw"
    out = test_root / "profile"
    out.mkdir(parents=True)
    jobs = []
    for round_id in (1, 2, 3):
        for letter, repetition, variant, b2 in (
            ("a1", 1, "B0", False), ("b1", 1, "B2", True),
            ("b2", 2, "B2", True), ("a2", 2, "B0", False),
        ):
            suite = f"profile_r{round_id}_{letter}_{variant.lower()}"
            job = {"suite": suite, "variant": variant, "round": round_id,
                   "repetition": repetition, "letter": letter, "b2_enabled": b2}
            jobs.append(job)
            directory = raw / suite
            directory.mkdir(parents=True)
            factor = 0.90 if variant == "B2" else 1.0
            frame_wall = (100.0 + round_id + repetition) * factor
            rows = []
            for frame in range(18):
                rows.append({
                    "frame": frame, "encoder_predict_ms": 10,
                    "build_memory_ms": 10 * factor if frame >= 1 else 0,
                    "build_memory_l0_ms": 0, "build_memory_l1_ms": 0,
                    "build_memory_l2_ms": 0, "build_memory_l3_ms": 0,
                    "ma_graph_load_ms": 2, "ma_or_prompt_predict_ms": 10,
                    "ma_module_ms": 50 * factor if frame >= 1 else 0,
                    "track_predict_ms": 10, "memory_encoder_predict_ms": 10,
                    "model_predict_ms": 40, "frame_wall_ms": frame_wall,
                })
            with (directory / "samples.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            frames_wall = 18 * frame_wall
            online_wall = 11 * frame_wall
            initialization = 1000.0
            report = (
                f"CONFIG b2_enabled={int(b2)} write_diagnostics=0 reference_checks=0\n"
                "PHASE_C2_VIDEO_PASS frames=18 diagnostic_failures=0 reference_injection=0\n"
                f"TIMING_SUMMARY initialization_ms={initialization} frames_wall_ms={frames_wall} "
                f"online_frames_wall_ms={online_wall} clip_wall_ms={initialization + frames_wall}\n"
            )
            (directory / "video_report.txt").write_text(report, encoding="utf-8")
            (directory / "probe.txt").write_text("PHASE_C2_VIDEO_PASS\nMVP05_PHASE_C_VIDEO_EXIT=0\n", encoding="utf-8")
    plan = {"mode": "profile", "jobs": jobs, "source_manifest_sha256": "0" * 64,
            "sequence": "synthetic", "frames": "F0-F17", "online_frames": "F7-F17",
            "backend": "test", "threads": 4}
    (out / "run_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    original_raw, original_out = analyze.RAW, analyze.OUT
    try:
        analyze.RAW, analyze.OUT = raw, out
        analyze.main()
    finally:
        analyze.RAW, analyze.OUT = original_raw, original_out
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["run_count"] == 12 and summary["frame_row_count"] == 216
    assert summary["paired_summary"]["online_frames_wall_ms"]["stable_positive_net_gain"]
    assert len(list((out / "raw").glob("*.csv"))) == 12
    print("synthetic_abba_analysis=PASS runs=12 frame_rows=216")


if __name__ == "__main__":
    main()
