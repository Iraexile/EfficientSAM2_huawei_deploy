"""Run one Phase C.1 native video suite and preserve PASS or FAIL evidence."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import time

import run_phase_c_video_device as legacy


RESULTS = legacy.RESULTS


def complete_result(directory: Path) -> tuple[bool, str]:
    probe_path = directory / "probe.txt"
    report_path = directory / "video_report.txt"
    samples_path = directory / "samples.csv"
    if not (probe_path.is_file() and report_path.is_file() and samples_path.is_file()):
        return False, ""
    if (directory / "app_error.txt").exists():
        return False, ""
    probe = probe_path.read_text(encoding="utf-8", errors="replace")
    report = report_path.read_text(encoding="utf-8", errors="replace")
    finals = re.findall(r"^PHASE_C_VIDEO_SMOKE_(PASS|FAIL) frames=8 .*$", report, re.MULTILINE)
    if not finals:
        return False, ""
    status = finals[-1]
    expected_exit = "0" if status == "PASS" else "1"
    if (f"PHASE_C_VIDEO_SMOKE_{status}" not in probe or
            f"MVP05_PHASE_C_VIDEO_EXIT={expected_exit}" not in probe):
        return False, ""
    # The application uploads these after the report. Do not rotate the queue
    # until every core diagnostic has arrived.
    names = [f"diag_F{frame:02d}_memory_encoder.bin" for frame in range(8)]
    names += [f"diag_F07_smr_mass{layer}.bin" for layer in range(4)]
    names += [f"diag_F07_smr_token_ids{layer}.bin" for layer in range(4)]
    if "_c2_" in directory.name:
        names += [f"diag_F07_block_ids{layer}.bin" for layer in range(4)]
    if directory.name.endswith("_frozen_memory_inputs"):
        names += [f"diag_F{frame:02d}_frozen_memory_encoder.bin" for frame in range(8)]
        names += ["diag_F00_causal_pix_feat.bin", "diag_F00_causal_mask.bin", "diag_F00_causal_score.bin"]
    if not all((directory / name).is_file() for name in names):
        return False, ""
    return True, finals[-1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True)
    parser.add_argument("--seconds", type=int, default=7200)
    parser.add_argument("--attach", action="store_true")
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    if not args.suite.startswith("video_c1_"):
        raise SystemExit("Phase C.1 suite name required")
    legacy.SUITE = args.suite
    directory = RESULTS / args.suite
    complete, status = complete_result(directory)
    if complete:
        if args.attach or args.retry:
            print(f"PHASE_C1_ALREADY_COMPLETE status={status}", flush=True)
            return
        raise RuntimeError(f"Completed evidence exists at {directory}; refusing to overwrite it")
    if directory.exists() and any(directory.iterdir()):
        if not args.retry:
            raise RuntimeError(f"Prior evidence exists at {directory}; inspect it and use --retry to preserve it")
        legacy.preserve_failed_result(directory)
    device = legacy.target()
    if not args.attach:
        legacy.launch(device)
    deadline = time.monotonic() + args.seconds
    while time.monotonic() < deadline:
        error = directory / "app_error.txt"
        print(f"PHASE_C1_PROGRESS complete={complete_result(directory)[0]} app_error={error.is_file()}", flush=True)
        if error.is_file():
            raise RuntimeError(error.read_text(encoding="utf-8", errors="replace"))
        complete, status = complete_result(directory)
        if complete:
            print(f"PHASE_C1_DEVICE_COMPLETE status={status} suite={args.suite}", flush=True)
            return
        time.sleep(10)
    raise RuntimeError(f"Timed out waiting for complete Phase C.1 evidence: {directory}")


if __name__ == "__main__":
    main()
