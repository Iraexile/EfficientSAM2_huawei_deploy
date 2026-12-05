"""Run and strictly validate one signed-app NPU smoke or ABBA queue."""
from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results/raw/track_b/npu"
MODELS = ROOT / "artifacts/track_b/models"
HDC = Path("D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--pair", action="store_true")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warm", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=2400)
    args = parser.parse_args()
    command = [sys.executable, str(HERE / "prepare_npu_queue.py"), "--cases", args.cases,
               "--rounds", str(args.rounds), "--warm", str(args.warm), "--tag", args.tag]
    if args.smoke: command.append("--smoke")
    if args.pair: command.append("--pair")
    subprocess.run(command, check=True)
    queue = ROOT / "artifacts/track_b/npu_queue"
    jobs = sorted(p.name for p in queue.iterdir() if p.is_dir())
    if any((RESULTS / name).exists() for name in jobs): raise RuntimeError("Refusing to overwrite NPU results")
    targets = subprocess.run([str(HDC), "list targets"], text=True, capture_output=True, check=True)
    identifiers = [line.strip() for line in targets.stdout.splitlines() if line.strip() and line.strip() != "[Empty]"]
    if len(identifiers) != 1: raise RuntimeError(f"Expected exactly one USB target, got {len(identifiers)}")
    hdc_command = [str(HDC), "-t", identifiers[0], "shell",
                   "aa force-stop com.example.efficientsam2; aa start -a NpuCannSuiteAbility -b com.example.efficientsam2"]
    started = subprocess.run(hdc_command, text=True, capture_output=True)
    print(started.stdout + started.stderr, flush=True)
    if started.returncode != 0 or "start ability successfully" not in started.stdout:
        raise RuntimeError("NpuCannSuiteAbility did not start successfully")
    deadline = time.monotonic() + args.timeout
    def settled(name: str) -> bool:
        directory = RESULTS / name
        probe_path = directory / "probe.txt"
        if not probe_path.is_file():
            return False
        if (directory / "output_0.bin").is_file() or (directory / "app_error.txt").is_file():
            return True
        probe = probe_path.read_text(encoding="utf-8", errors="replace")
        return "CANN_PROBE_EXIT=" in probe and "CANN_PROBE_EXIT=0" not in probe

    while time.monotonic() < deadline:
        # The app uploads probe.txt before output_0.bin. Wait for the output on
        # successful probes, but settle immediately on a terminal native/app failure.
        if all(settled(name) for name in jobs): break
        time.sleep(5)
    failures = []
    for name in jobs:
        directory = RESULTS / name
        probe_path = directory / "probe.txt"
        if not probe_path.is_file(): failures.append(f"{name}/missing_probe"); continue
        probe = probe_path.read_text(encoding="utf-8", errors="replace")
        expected_warm = 1 if args.smoke else args.warm
        if "CANN_PROBE_EXIT=0" not in probe or "FALLBACK_DISABLED rc=0" not in probe or probe.count("WARM iter=") != expected_warm:
            failures.append(f"{name}/runtime")
        case = next((case for case in args.cases.split(",") if name.endswith(case)), None)
        output = directory / "output_0.bin"; reference = MODELS / case / "ref_output_0.bin" if case else None
        if not output.is_file() or reference is None or not reference.is_file(): failures.append(f"{name}/missing_output"); continue
        got = np.fromfile(output, dtype=np.float32); ref = np.fromfile(reference, dtype=np.float32)
        if got.shape != ref.shape or got.size != 1048576: failures.append(f"{name}/shape"); continue
        delta = np.abs(got-ref); violations = int(np.count_nonzero(delta > 1e-4 + 1e-4*np.abs(ref)))
        nonfinite = int(np.count_nonzero(~np.isfinite(got)))
        if violations or nonfinite: failures.append(f"{name}/compare_{violations}_{nonfinite}")
    if failures: raise RuntimeError(f"Strict NPU validation failed: {failures}")
    print(f"NPU_QUEUE_PASS tag={args.tag} jobs={len(jobs)}", flush=True)


if __name__ == "__main__": main()
