"""Strict B0/B2 same-input full-video byte gate, including F8-F17 FIFO sliding."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import struct

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = ROOT / "results/raw"
OUT = ROOT / "results/precheck"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def memory_tokens(frame):
    spatial = frame * 4096 if frame <= 6 else 4096 + 5 * 204 + 4096
    return spatial + 4 * min(frame, 16)


def expected_bytes(name):
    match = re.match(
        r"diag_F(\d\d)_(memory_encoder|memory_bank|mask_logits|object_score|raw_obj_ptr|bank_entry_ptr|build_memory|memory_pos|smr_token_ids|smr_mass|block_ids|block_scores)([0-3])?\.bin$",
        name,
    )
    frame, kind, layer = int(match.group(1)), match.group(2), match.group(3)
    if kind in {"build_memory", "memory_pos"}:
        return memory_tokens(frame) * 64 * 4
    if kind in {"memory_encoder", "memory_bank"}:
        return 4096 * 64 * 4
    if kind == "mask_logits":
        return 1024 * 1024 * 4
    if kind == "object_score":
        return 4
    if kind in {"raw_obj_ptr", "bank_entry_ptr"}:
        return 256 * 4
    if kind == "smr_token_ids":
        return 204 * 8
    if kind == "smr_mass":
        return 4096 * 4
    if kind == "block_ids":
        return 128 * 8
    if kind == "block_scores":
        return 256 * 4
    raise RuntimeError(name)


def names():
    result = []
    for frame in range(18):
        fn = f"F{frame:02d}"
        result += [(f"diag_{fn}_{kind}.bin", kind, frame, None) for kind in
                   ("memory_encoder", "memory_bank", "mask_logits", "object_score", "raw_obj_ptr", "bank_entry_ptr")]
        if frame >= 1:
            for layer in range(4):
                for kind in ("build_memory", "memory_pos"):
                    result.append((f"diag_{fn}_{kind}{layer}.bin", kind, frame, layer))
        if frame >= 2:
            for layer in range(4):
                for kind in ("smr_token_ids", "smr_mass"):
                    result.append((f"diag_{fn}_{kind}{layer}.bin", kind, frame, layer))
        if frame >= 7:
            for layer in range(4):
                for kind in ("block_ids", "block_scores"):
                    result.append((f"diag_{fn}_{kind}{layer}.bin", kind, frame, layer))
    return result


def compare_bytes(left, right):
    if len(left) != len(right):
        return len(left) + len(right), -1
    if left == right:
        return 0, len(left)
    count = sum(a != b for a, b in zip(left, right))
    first = next(i for i, (a, b) in enumerate(zip(left, right)) if a != b)
    return count, first


def validate_run(variant, b2):
    directory = RAW / f"precheck_{variant.lower()}"
    probe = (directory / "probe.txt").read_text(encoding="utf-8", errors="replace")
    report = (directory / "video_report.txt").read_text(encoding="utf-8", errors="replace")
    assert "MVP05_PHASE_C_VIDEO_EXIT=0" in probe and "PHASE_C2_VIDEO_PASS" in probe
    assert f"b2_enabled={b2}" in report and "write_diagnostics=1" in report and "reference_checks=1" in report
    assert "reference_injection=0" in report and "REFERENCE_INJECTION" not in report
    for frame in range(18):
        expected_fifo = max(0, min(5, frame - 2))
        assert f"FRAME F{frame:02d} bank={frame} fifo={expected_fifo}" in report
    finals = re.findall(r"PHASE_C2_VIDEO_PASS frames=18 diagnostic_failures=(\d+)", report)
    assert len(finals) == 1
    return {"diagnostic_failures_preserved": int(finals[0]), "native_structural_pass": True,
            "reference_injection": False, "b2_enabled": bool(b2), "f8_f17_fifo_contract_pass": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-bundle", type=Path, required=True)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    b0, b2 = RAW / "precheck_b0", RAW / "precheck_b2"
    metadata = {"B0": validate_run("B0", 0), "B2": validate_run("B2", 1)}
    no_obj = (args.source_bundle / "models/no_obj_ptr.bin").read_bytes()
    rows = []
    for name, kind, frame, layer in names():
        left = (b0 / name).read_bytes()
        right = (b2 / name).read_bytes()
        size = expected_bytes(name)
        assert len(left) == len(right) == size, (name, len(left), len(right), size)
        different, first = compare_bytes(left, right)
        rows.append({"name": name, "category": kind, "frame": frame, "layer": layer,
                     "bytes": size, "different_bytes": different, "first_different_byte": first,
                     "b0_sha256": digest(left), "b2_sha256": digest(right), "pass": different == 0})
        if kind in {"smr_token_ids", "block_ids"}:
            count = 204 if kind == "smr_token_ids" else 128
            maximum = 4095 if kind == "smr_token_ids" else 255
            for data in (left, right):
                values = struct.unpack(f"<{count}q", data)
                assert all(0 <= value <= maximum for value in values)
                assert all(values[i] < values[i + 1] for i in range(count - 1))
        if kind == "object_score":
            for run_dir, pointer_kind in ((b0, "B0"), (b2, "B2")):
                score = struct.unpack("<f", (run_dir / name).read_bytes())[0]
                raw = (run_dir / f"diag_F{frame:02d}_raw_obj_ptr.bin").read_bytes()
                effective = (run_dir / f"diag_F{frame:02d}_bank_entry_ptr.bin").read_bytes()
                assert effective == (raw if score > 0 else no_obj), (pointer_kind, frame, score)
    with (OUT / "paired_byte_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    failures = [row for row in rows if not row["pass"]]
    sliding = [row for row in rows if row["frame"] >= 8 and row["category"] in
               {"build_memory", "memory_pos", "smr_token_ids", "block_ids", "memory_bank", "mask_logits"}]
    summary = {
        "schema": "phase-d-mvp03-b-precheck/v1", "frames": "F0-F17", "sequence": "dog-agility",
        "comparison_count": len(rows), "comparison_failures": len(failures),
        "all_b0_b2_actual_outputs_byte_equal": not failures,
        "f8_f17_sliding_comparisons": len(sliding),
        "f8_f17_all_byte_equal": all(row["pass"] for row in sliding),
        "pointer_semantics_pass": True, "integer_id_contract_pass": True,
        "run_metadata": metadata,
        "historical_reference_diagnostic_failures_used_as_equivalence_gate": False,
        "performance_authorized": not failures,
    }
    (OUT / "validation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    gate = "PERFORMANCE_GATE_PASS.json" if not failures else "PERFORMANCE_GATE_FAIL.json"
    (OUT / gate).write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
