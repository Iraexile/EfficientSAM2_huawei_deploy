"""KVR-01.1 wrapper: reuse frozen KVR-01 Replay and add recent-SMR evidence."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
LEGACY_PATH = ROOT.parent / "kvr01_pc_reuse" / "src" / "run_replay.py"
SPEC = importlib.util.spec_from_file_location("kvr01_frozen_replay", LEGACY_PATH)
legacy = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(legacy)
# The frozen implementation resolves these globals at call time. Redirect only
# asset/result locations; its algorithm, tolerances and timing loop stay intact.
legacy.ROOT = ROOT
legacy.OUT = OUT

ALL_SEQUENCES = ("dog", "bike-packing", "drift-straight", "kite-surf", "goat", "soapbox")
NEW_SEQUENCES = ("dog", "kite-surf", "goat", "soapbox")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def smr(detail: dict):
    mass, ranked, ascending, gap = legacy_recent_smr(detail["recent_scores"])
    return {"mass": mass, "ranked": ranked, "ascending": ascending, "gap": gap}


def legacy_recent_smr(recent_scores: torch.Tensor):
    mass = torch.softmax(recent_scores, dim=-1).mean(dim=0)
    ranked = torch.topk(mass, 204, largest=True, sorted=True).indices
    ascending = torch.sort(ranked).values
    ordered = torch.sort(mass, descending=True).values
    return mass, ranked, ascending, ordered[203] - ordered[204]


def smr_row(sequence: str, frame: int, layer: int, variant: str,
            candidate: dict, reference: dict, same_backend: bool) -> dict:
    candidate_order = candidate["ranked"].detach().cpu().numpy().astype(np.int64)
    reference_order = reference["ranked"].detach().cpu().numpy().astype(np.int64)
    candidate_set = set(candidate_order.tolist())
    reference_set = set(reference_order.tolist())
    intersection = len(candidate_set & reference_set)
    union = len(candidate_set | reference_set)
    mass_metrics = legacy.metrics(candidate["mass"], reference["mass"])
    return {
        "sequence": sequence, "frame": frame, "layer": layer, "variant": variant,
        "reference_scope": "same-CPU-backend" if same_backend else "cross-backend-acquisition-diagnostic",
        "exact_order": bool(np.array_equal(candidate_order, reference_order)),
        "exact_set": candidate_set == reference_set,
        "recall_at_204": intersection / 204.0,
        "jaccard_at_204": intersection / union,
        "candidate_boundary_gap": float(candidate["gap"].detach().float().cpu()),
        "reference_boundary_gap": float(reference["gap"].detach().float().cpu()),
        "mass_max_absolute_error": mass_metrics["max_absolute_error"],
        "mass_relative_l2": mass_metrics["relative_l2"],
        "mass_violations": mass_metrics["violations"],
        "mass_nonfinite": mass_metrics["nonfinite"],
        "mass_byte_equal": mass_metrics["byte_equal"],
        "mass_pass": mass_metrics["pass"],
        "semantics": "softmax(recent_scores,-1).mean(4096 queries); topk(204,largest=True,sorted=True)",
    }


def recent_smr_diagnostics(runner, sequence: str) -> None:
    frames = list(range(7, 18))
    banks = {}
    first = runner.load_frame(sequence, frames[0])
    for variant in legacy.VARIANTS:
        banks[variant] = runner.replay.initialize(
            variant, first["memory"][:4096], first["memory_pos"][:4096], first["condition_version"])
    rows = []
    for frame_id in frames:
        frame = runner.load_frame(sequence, frame_id)
        _, reference = runner.replay.forward(frame, "R0", banks["R0"], diagnostic=True)
        reference_smr = [smr(detail) for detail in reference]
        folder = ROOT / "artifacts" / sequence / f"F{frame_id:02d}"
        for layer in range(4):
            captured = {
                "mass": torch.from_numpy(np.load(folder / f"recent_smr_mass_l{layer}.npy", allow_pickle=False)),
                "ranked": torch.from_numpy(np.load(folder / f"recent_smr_top204_order_l{layer}.npy", allow_pickle=False)),
            }
            captured["ascending"] = torch.sort(captured["ranked"]).values
            captured["gap"] = torch.sort(captured["mass"], descending=True).values[203] - torch.sort(captured["mass"], descending=True).values[204]
            rows.append(smr_row(sequence, frame_id, layer, "CPU-R0-vs-captured-P1",
                                reference_smr[layer], captured, same_backend=False))
        for variant in legacy.VARIANTS[1:]:
            _, details = runner.replay.forward(frame, variant, banks[variant], diagnostic=True)
            for layer in range(4):
                rows.append(smr_row(sequence, frame_id, layer, variant,
                                    smr(details[layer]), reference_smr[layer], same_backend=True))
        print(f"SMR {sequence} F{frame_id} complete", flush=True)
    prefix = OUT / sequence
    write_csv(prefix.with_suffix(".smr_diagnostics.csv"), rows)
    same_backend = [row for row in rows if row["reference_scope"] == "same-CPU-backend"]
    cross_backend = [row for row in rows if row["reference_scope"] != "same-CPU-backend"]
    passed = all(row["mass_pass"] and row["exact_order"] and row["exact_set"] for row in same_backend)
    write_json(prefix.with_suffix(".smr_summary.json"), {
        "schema": "kvr011-recent-smr-summary/v1", "sequence": sequence,
        "status": "PASS" if passed else "FAIL", "frames": frames,
        "same_backend_comparisons": len(same_backend),
        "same_backend_exact_order": sum(row["exact_order"] for row in same_backend),
        "same_backend_exact_set": sum(row["exact_set"] for row in same_backend),
        "same_backend_mass_violations": sum(row["mass_violations"] for row in same_backend),
        "cross_backend_comparisons": len(cross_backend),
        "cross_backend_exact_order": sum(row["exact_order"] for row in cross_backend),
        "cross_backend_exact_set": sum(row["exact_set"] for row in cross_backend),
        "cross_backend_is_not_same_backend_gate": True,
        "minimum_boundary_gap_same_backend": min(row["candidate_boundary_gap"] for row in same_backend),
        "raw_recent_scores_saved": False, "atol": legacy.ATOL, "rtol": legacy.RTOL,
    })
    if not passed:
        raise RuntimeError(f"Same-backend recent SMR gate failed for {sequence}")


def system_snapshot() -> dict:
    """Best-effort Windows monitoring without adding a package dependency."""
    import ctypes
    import subprocess
    result = {"unix_time": time.time(), "cpu_temperature": "UNKNOWN"}
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("memory_load", ctypes.c_ulong),
                        ("total_physical", ctypes.c_ulonglong), ("available_physical", ctypes.c_ulonglong),
                        ("total_page_file", ctypes.c_ulonglong), ("available_page_file", ctypes.c_ulonglong),
                        ("total_virtual", ctypes.c_ulonglong), ("available_virtual", ctypes.c_ulonglong),
                        ("available_extended_virtual", ctypes.c_ulonglong)]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            result.update({
                "memory_load_percent": status.memory_load,
                "virtual_memory_bytes": status.total_physical,
                "virtual_memory_available_bytes": status.available_physical,
            })
        command = ("Get-CimInstance Win32_Processor | Select-Object LoadPercentage,CurrentClockSpeed "
                   "| ConvertTo-Json -Compress")
        try:
            completed = subprocess.run(["powershell", "-NoProfile", "-Command", command],
                                       check=True, capture_output=True, text=True, timeout=15)
            payload = json.loads(completed.stdout)
            first = payload[0] if isinstance(payload, list) else payload
            result["cpu_percent"] = first.get("LoadPercentage")
            result["cpu_frequency_mhz"] = first.get("CurrentClockSpeed")
        except Exception as error:
            result["cpu_load_frequency"] = f"UNKNOWN: {type(error).__name__}"
    else:
        result["cpu_load_frequency"] = "UNKNOWN on this monitoring path"
    result["logical_cpu_count"] = os.cpu_count()
    return result


def performance_preflight() -> dict:
    import subprocess
    other_python = []
    # The project Windows launcher appears as a small python.exe parent of the
    # actual interpreter. It is part of this experiment, not a concurrent job.
    own_processes = {os.getpid(), os.getppid()}
    if os.name == "nt":
        completed = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], check=True,
                                   capture_output=True, text=True, timeout=15)
        for row in csv.reader(completed.stdout.splitlines()):
            if len(row) >= 2 and row[0].lower() in {"python.exe", "python", "python3", "python3.exe"}:
                pid = int(row[1])
                if pid not in own_processes:
                    other_python.append({"pid": pid, "name": row[0]})
    return {
        "status": "PASS" if not other_python else "BLOCKED",
        "other_python_processes": other_python,
        "own_and_launcher_pids_excluded": sorted(own_processes),
        "snapshot": system_snapshot(),
        "mate80_used": False,
    }


def augment_environment(sequence: str, before: dict, after: dict) -> None:
    path = OUT / f"{sequence}_performance_environment.json"
    environment = json.loads(path.read_text(encoding="utf-8"))
    environment.update({
        "mkl_available": torch.backends.mkl.is_available(),
        "mkldnn_available": torch.backends.mkldnn.is_available(),
        "system_before_sequence": before,
        "system_after_sequence": after,
        "physical_memory_or_cache_traffic": "UNKNOWN",
        "timing_coordination": "Preflight rejects concurrent Python experiments; no Mate 80 use",
    })
    write_json(path, environment)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-workspace", type=Path, required=True)
    parser.add_argument("--sequence", choices=(*ALL_SEQUENCES, "new4", "all"), default="new4")
    parser.add_argument("--mode", choices=("validate", "numerical", "smr", "performance"), required=True)
    parser.add_argument("--frames", type=int, nargs="+", default=list(range(7, 18)))
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    runner = legacy.Runner(args)
    sequences = NEW_SEQUENCES if args.sequence == "new4" else ALL_SEQUENCES if args.sequence == "all" else (args.sequence,)
    for sequence in sequences:
        runner.validate_capture(sequence)
        if args.mode == "validate":
            runner.validate_invalidation(sequence)
        elif args.mode == "numerical":
            runner.numerical(sequence, args.frames)
            recent_smr_diagnostics(runner, sequence)
        elif args.mode == "smr":
            recent_smr_diagnostics(runner, sequence)
        elif args.mode == "performance":
            if args.frames != list(range(7, 18)):
                raise ValueError("Formal performance requires complete F7-F17")
            preflight = performance_preflight()
            write_json(OUT / f"{sequence}_performance_preflight.json", preflight)
            if preflight["status"] != "PASS":
                raise RuntimeError(f"Concurrent Python experiment detected; postpone formal timing for {sequence}")
            runner.performance(sequence, args.rounds)
            augment_environment(sequence, preflight["snapshot"], system_snapshot())


if __name__ == "__main__":
    main()
