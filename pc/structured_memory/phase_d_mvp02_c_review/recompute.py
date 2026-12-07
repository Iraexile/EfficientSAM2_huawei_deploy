"""Read-only, standard-library recount of the fixed MVP-02-C Git blobs.

This never runs the device runner or reads unpublished tensor assets. It checks
the four CSV byte hashes, pilot, ABBA rows, and complete-read statistics.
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

SOURCE_COMMIT = "f67d650cbd83ff48d3208addb0b8e7aeaacb131d"
BASE = "pc/structured_memory/phase_d_mvp02_c_serial/results/device/"
PAIRS = ("A0_A1", "A0_A2", "B0_B1", "B0_B2")
BATCH_CANDIDATES = (1, 2, 4, 8, 16, 32, 64)
# For Student t with df=2, CDF(t)=1/2+t/(2*sqrt(t*t+2)).
T_DF2_975 = math.sqrt(2) * 0.95 / math.sqrt(1 - 0.95**2)


def blob(path: str) -> bytes:
    return subprocess.check_output(["git", "show", f"{SOURCE_COMMIT}:{path}"])


def rows(data: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def quantile_linear(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summary(values: list[float]) -> dict:
    assert len(values) == 60
    return {
        "n": len(values),
        "mean_ns": statistics.mean(values),
        "p50_ns": quantile_linear(values, 0.5),
        "p90_ns": quantile_linear(values, 0.9),
        "sd_ns": statistics.stdev(values),
    }


def recompute() -> dict:
    manifest = json.loads(blob(BASE + "evidence_manifest.json"))
    expected = {item["path"]: item for item in manifest["files"]}
    result = {"schema": "phase-d-mvp02-c-independent-recount/v1",
              "source_commit": SOURCE_COMMIT, "formal_full_read_samples": 0, "pairs": {}}
    for pair in PAIRS:
        baseline, candidate = pair.split("_")
        name = pair + "_raw.csv"
        raw = blob(BASE + name)
        digest = hashlib.sha256(raw).hexdigest()
        assert len(raw) == expected[name]["bytes"]
        assert digest == expected[name]["sha256"], f"raw hash: {name}"
        data = rows(raw)
        pilot = rows(blob(BASE + pair + "_pilot.csv"))
        run = json.loads(blob(BASE + pair + "_run.json"))
        batch = int(run["batch"])
        assert batch in BATCH_CANDIDATES
        assert {int(row["batch"]) for row in data} == {batch}
        assert all(row["status"] == "PASS" for row in data)

        by_batch = defaultdict(lambda: defaultdict(list))
        for row in pilot:
            if row["sample_kind"] == "pilot":
                by_batch[int(row["batch"])][row["variant"]].append(int(row["elapsed_ns"]))
        visited = sorted(by_batch)
        assert visited == list(BATCH_CANDIDATES[:len(visited)])
        for value in visited:
            for variant in (baseline, candidate):
                assert len(by_batch[value][variant]) == 5
                assert sum(1 for row in pilot if row["sample_kind"] == "warmup"
                           and int(row["batch"]) == value and row["variant"] == variant) == 5
        first = next((value for value in visited if all(
            statistics.mean(by_batch[value][variant]) >= 200_000
            for variant in (baseline, candidate))), BATCH_CANDIDATES[-1])
        assert first == batch, f"pilot selection: {pair}"

        formal = [row for row in data if row["sample_kind"] == "formal"]
        warmup = [row for row in data if row["sample_kind"] == "warmup"]
        assert len(formal) == (540 if pair == "A0_A1" else 480)
        assert len(warmup) == (270 if pair == "A0_A1" else 240)
        for round_id in range(1, 4):
            for position, variant in enumerate((baseline, candidate, candidate, baseline)):
                segment = (round_id - 1) * 4 + position + 1
                for kind, count in (("formal", 10), ("warmup", 5)):
                    selected = [row for row in data if int(row["round"]) == round_id
                                and int(row["segment"]) == segment
                                and row["sample_kind"] == kind and row["phase"] == "full_read"]
                    assert len(selected) == count
                    assert {row["sample_index"] for row in selected} == set(map(str, range(count)))
                    assert {row["variant"] for row in selected} == {variant}

        full = [row for row in formal if row["phase"] == "full_read"]
        assert len(full) == 120
        result["formal_full_read_samples"] += len(full)
        values = {}
        checksums = {}
        for variant in (baseline, candidate):
            selected = [row for row in full if row["variant"] == variant]
            assert len(selected) == 60
            checksums[variant] = {row["output_checksum"] for row in selected}
            assert len(checksums[variant]) == 1 and "" not in checksums[variant]
            values[variant] = [int(row["elapsed_ns"]) / batch for row in selected]
        if pair != "A0_A2":
            assert checksums[baseline] == checksums[candidate]
        differences = []
        for round_id in range(1, 4):
            means = {}
            for variant in (baseline, candidate):
                means[variant] = statistics.mean(
                    int(row["elapsed_ns"]) / batch for row in full
                    if int(row["round"]) == round_id and row["variant"] == variant)
            differences.append(means[baseline] - means[candidate])
        overall = statistics.mean(values[baseline]) - statistics.mean(values[candidate])
        diff_mean = statistics.mean(differences)
        half_width = T_DF2_975 * statistics.stdev(differences) / math.sqrt(3)
        result["pairs"][pair] = {
            "raw_csv_sha256": digest,
            "raw_rows": len(data), "formal_rows_all_phases": len(formal),
            "warmup_rows_all_phases": len(warmup), "formal_full_read_samples": len(full),
            "abba_rounds": 3, "batch": batch, "pilot_batches": visited,
            "full_read": {variant: summary(values[variant]) for variant in (baseline, candidate)},
            "round_difference_ns": differences,
            "overall_difference_ns": overall,
            "round_difference_t95_ci_ns": [diff_mean - half_width, diff_mean + half_width],
            "main_screen_pass": all(value > 0 for value in differences) and overall > 0,
            "stable_nonempty_checksum": True,
        }
    assert result["formal_full_read_samples"] == 480
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(recompute(), indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8", newline="\n")
    print(rendered, end="")


if __name__ == "__main__":
    main()
