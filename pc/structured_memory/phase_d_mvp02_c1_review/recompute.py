"""Recount published C.1 CSV blobs without running inference or a device.

The source is the fixed experiment commit, so a later review checkout cannot
silently change the measured input. This script checks arithmetic and recorded
hash stability; hashes do not prove bytewise equality of different outputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

SOURCE_COMMIT = "1f789ada975d6c6f1f8dc36535f374df3b7c0459"
BASE = "pc/structured_memory/phase_d_mvp02_c1_method_fix/results/device/"
PAIRS = ("A0_A1", "A0_A2")
BATCH_CANDIDATES = (1, 2, 4, 8, 16, 32, 64)
LAYER_COLUMNS = tuple(f"layer{i}_checksum" for i in range(4))
T_DF2_975 = math.sqrt(2) * 0.95 / math.sqrt(1 - 0.95**2)


def blob(path: str) -> bytes:
    return subprocess.check_output(["git", "show", f"{SOURCE_COMMIT}:{path}"])


def csv_rows(data: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low, high = math.floor(index), math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def stats(values: list[float]) -> dict:
    assert len(values) == 60
    return {"n": 60, "mean_ns": statistics.mean(values),
            "p50_ns": quantile(values, .5), "p90_ns": quantile(values, .9),
            "sd_ns": statistics.stdev(values)}


def same(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=0, abs_tol=1e-6)


def recount() -> dict:
    manifest = json.loads(blob(BASE + "evidence_manifest.json"))
    evidence = {item["path"]: item for item in manifest["files"]}
    reported = json.loads(blob(BASE + "statistics.json"))["pairs"]
    output = {"schema": "phase-d-mvp02-c1-independent-recount/v1",
              "source_commit": SOURCE_COMMIT, "formal_full_read_samples": 0,
              "scope": "published CSV arithmetic and hash stability only", "pairs": {}}
    for pair in PAIRS:
        baseline, candidate = pair.split("_")
        raw_name = pair + "_raw.csv"
        raw = blob(BASE + raw_name)
        raw_sha = hashlib.sha256(raw).hexdigest()
        assert (len(raw), raw_sha) == (evidence[raw_name]["bytes"],
                                       evidence[raw_name]["sha256"])
        pilot_name = pair + "_pilot.csv"
        pilot_raw = blob(BASE + pilot_name)
        pilot_sha = hashlib.sha256(pilot_raw).hexdigest()
        assert (len(pilot_raw), pilot_sha) == (evidence[pilot_name]["bytes"],
                                               evidence[pilot_name]["sha256"])
        rows = csv_rows(raw)
        pilot = csv_rows(pilot_raw)
        run = json.loads(blob(BASE + pair + "_run.json"))
        batch = int(run["batch"])
        assert batch in BATCH_CANDIDATES
        assert {int(row["batch"]) for row in rows} == {batch}
        assert all(row["status"] == "PASS" for row in rows)
        keys = [(r["round"], r["segment"], r["sample_kind"], r["sample_index"],
                 r["variant"], r["phase"]) for r in rows]
        assert len(keys) == len(set(keys)), f"duplicate raw row: {pair}"
        formal = [r for r in rows if r["sample_kind"] == "formal"]
        warmup = [r for r in rows if r["sample_kind"] == "warmup"]
        assert (len(formal), len(warmup)) == ((540, 270) if pair == "A0_A1"
                                               else (480, 240))
        for round_id in range(1, 4):
            for position, variant in enumerate((baseline, candidate, candidate, baseline)):
                segment = (round_id - 1) * 4 + position + 1
                for kind, count in (("warmup", 5), ("formal", 10)):
                    selected = [r for r in rows if int(r["round"]) == round_id
                                and int(r["segment"]) == segment and r["sample_kind"] == kind
                                and r["phase"] == "full_read"]
                    assert len(selected) == count
                    assert {r["variant"] for r in selected} == {variant}
                    assert {r["sample_index"] for r in selected} == set(map(str, range(count)))

        by_batch = defaultdict(lambda: defaultdict(list))
        for row in pilot:
            if row["sample_kind"] == "pilot":
                by_batch[int(row["batch"])][row["variant"]].append(int(row["elapsed_ns"]))
        visited = sorted(by_batch)
        assert visited == list(BATCH_CANDIDATES[:len(visited)])
        for value in visited:
            for variant in (baseline, candidate):
                assert len(by_batch[value][variant]) == 5
                assert sum(r["sample_kind"] == "warmup" and int(r["batch"]) == value
                           and r["variant"] == variant for r in pilot) == 5
        first = next((value for value in visited if all(
            statistics.mean(by_batch[value][variant]) >= 200_000
            for variant in (baseline, candidate))), 64)
        assert first == batch

        full = [r for r in formal if r["phase"] == "full_read"]
        assert len(full) == 120
        output["formal_full_read_samples"] += len(full)
        values = {}
        checks = {}
        for variant in (baseline, candidate):
            selected = [r for r in full if r["variant"] == variant]
            assert len(selected) == 60
            values[variant] = [int(r["elapsed_ns"]) / batch for r in selected]
            checks[variant] = {}
            for column in ("output_checksum", *LAYER_COLUMNS):
                hashes = {r[column] for r in selected}
                assert len(hashes) == 1 and "" not in hashes
                checks[variant][column] = next(iter(hashes))
        if pair == "A0_A1":
            assert checks[baseline] == checks[candidate]

        differences = []
        for round_id in range(1, 4):
            means = {variant: statistics.mean(int(r["elapsed_ns"]) / batch for r in full
                     if int(r["round"]) == round_id and r["variant"] == variant)
                     for variant in (baseline, candidate)}
            differences.append(means[baseline] - means[candidate])
        overall = statistics.mean(values[baseline]) - statistics.mean(values[candidate])
        diff_mean = statistics.mean(differences)
        half = T_DF2_975 * statistics.stdev(differences) / math.sqrt(3)
        ci = [diff_mean - half, diff_mean + half]
        writes = {variant: statistics.mean(int(r["elapsed_ns"]) / batch for r in formal
                  if r["variant"] == variant and r["phase"] == "write")
                  for variant in (baseline, candidate)}
        write_delta = writes[candidate] - writes[baseline]
        prior = reported[pair]
        for variant in (baseline, candidate):
            for key in ("mean_ns", "p50_ns", "p90_ns", "sd_ns"):
                assert same(stats(values[variant])[key], prior["phases"][variant]["full_read"][key])
        assert all(same(a, b["difference_ns"]) for a, b in zip(differences, prior["rounds"]))
        assert same(overall, prior["overall_full_read_difference_ns"])
        assert all(same(a, b) for a, b in zip(ci, prior["round_difference_t95_ci_ns"]))
        assert same(write_delta, prior["single_write_cost_delta_ns"])
        screen = all(x > 0 for x in differences) and overall > 0
        assert screen == prior["preregistered_main_screen_pass"]
        assert prior["write_break_even_four_layer_read_cycles"] is None if overall <= 0 else True
        output["pairs"][pair] = {
            "raw_csv_sha256": raw_sha, "pilot_csv_sha256": pilot_sha,
            "raw_rows": len(rows), "formal_rows_all_phases": len(formal),
            "warmup_rows_all_phases": len(warmup), "formal_full_read_samples": len(full),
            "abba_rounds": 3, "batch": batch, "pilot_batches": visited,
            "full_read": {v: stats(values[v]) for v in (baseline, candidate)},
            "round_difference_ns": differences, "overall_difference_ns": overall,
            "round_difference_t95_ci_ns": ci, "single_write_delta_ns": write_delta,
            "main_screen_pass": screen, "stable_layer_hashes": True,
            "a0_a1_layer_hashes_equal": (checks[baseline] == checks[candidate]
                                          if pair == "A0_A1" else None),
            "output_bytewise_comparison_in_runner": (pair == "A0_A2"),
            "reported_statistics_match": True,
        }
    assert output["formal_full_read_samples"] == 240
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(recount(), indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8", newline="\n")
    print(rendered, end="")


if __name__ == "__main__":
    main()
