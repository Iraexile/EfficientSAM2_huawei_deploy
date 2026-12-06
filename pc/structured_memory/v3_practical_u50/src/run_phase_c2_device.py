"""Run and preserve one complete Phase C.2 native causal suite."""
from __future__ import annotations

import argparse
import re
import time

import run_phase_c_video_device as legacy


def required_names(run_id: str):
    names = []
    for frame in range(18):
        fn = f"F{frame:02d}"
        names += [f"diag_{fn}_{kind}.bin" for kind in
                  ("memory_encoder", "memory_bank", "mask_logits", "object_score")]
        if frame >= 2:
            for layer in range(4):
                names += [f"diag_{fn}_smr_token_ids{layer}.bin", f"diag_{fn}_smr_mass{layer}.bin"]
        if run_id == "M2" and frame >= 7:
            for layer in range(4):
                names += [f"diag_{fn}_block_ids{layer}.bin", f"diag_{fn}_block_scores{layer}.bin"]
    return names


def complete_result(directory: Path, run_id: str):
    paths = [directory / name for name in ("probe.txt", "samples.csv", "video_report.txt")]
    if not all(path.is_file() for path in paths) or (directory / "app_error.txt").exists():
        return False, ""
    probe = paths[0].read_text(encoding="utf-8", errors="replace")
    report = paths[2].read_text(encoding="utf-8", errors="replace")
    finals = re.findall(r"^PHASE_C2_VIDEO_(PASS|FAIL) frames=18 diagnostic_failures=(\d+).*reference_injection=0$",
                        report, re.MULTILINE)
    if not finals:
        return False, ""
    status = finals[-1][0]
    expected_exit = "0" if status == "PASS" else "1"
    if f"PHASE_C2_VIDEO_{status}" not in probe or f"MVP05_PHASE_C_VIDEO_EXIT={expected_exit}" not in probe:
        return False, ""
    if not all((directory / name).is_file() for name in required_names(run_id)):
        return False, ""
    return True, status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True)
    parser.add_argument("--run", required=True, choices=["M0", "M2"])
    parser.add_argument("--seconds", type=int, default=7200)
    parser.add_argument("--attach", action="store_true")
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    if not args.suite.startswith("video_c2_"):
        raise SystemExit("Phase C.2 suite name required")
    legacy.SUITE = args.suite
    directory = legacy.RESULTS / args.suite
    complete, status = complete_result(directory, args.run)
    if complete:
        if args.attach or args.retry:
            print(f"PHASE_C2_ALREADY_COMPLETE status={status}", flush=True)
            return
        raise RuntimeError(f"Completed evidence exists at {directory}; refusing to overwrite")
    if directory.exists() and any(directory.iterdir()):
        if not args.retry:
            raise RuntimeError(f"Prior evidence exists at {directory}; inspect and use --retry to preserve")
        legacy.preserve_failed_result(directory)
    device = legacy.target()
    if not args.attach:
        legacy.launch(device)
    deadline = time.monotonic() + args.seconds
    while time.monotonic() < deadline:
        error = directory / "app_error.txt"
        print(f"PHASE_C2_PROGRESS complete={complete_result(directory, args.run)[0]} app_error={error.is_file()}", flush=True)
        if error.is_file():
            raise RuntimeError(error.read_text(encoding="utf-8", errors="replace"))
        complete, status = complete_result(directory, args.run)
        if complete:
            print(f"PHASE_C2_DEVICE_COMPLETE status={status} suite={args.suite}", flush=True)
            if status != "PASS":
                raise SystemExit(1)
            return
        time.sleep(10)
    raise RuntimeError(f"Timed out waiting for complete C.2 evidence: {directory}")


if __name__ == "__main__":
    main()
