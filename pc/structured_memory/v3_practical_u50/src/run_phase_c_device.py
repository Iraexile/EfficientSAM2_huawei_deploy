"""Launch and monitor Phase C main ABBA suites or fresh-process memory suites."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
QUEUE = ROOT / "artifacts/phase_c_queue"
RESULTS = ROOT / "results/raw/phase_c/cpu"
HDC = Path("D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe")
CASES = ["bike_f07_o0", "blackswan_f25_o0", "dogsjump_f33_o2", "cows_f52_o0"]
MODES = ["c0", "c1", "c2"]


def target() -> str:
    targets = subprocess.run([str(HDC), "list targets"], capture_output=True, text=True, check=True).stdout.splitlines()
    targets = [value.strip() for value in targets if value.strip() and value.strip() != "[Empty]"]
    if len(targets) != 1:
        raise RuntimeError(targets)
    return targets[0]


def launch(device: str):
    command = [str(HDC), "-t", device, "shell",
               "aa force-stop com.example.efficientsam2; aa start -a Mvp05B1Ability -b com.example.efficientsam2"]
    result = subprocess.run(command, capture_output=True, text=True)
    print(result.stdout + result.stderr, flush=True)
    if result.returncode or "start ability successfully" not in result.stdout:
        raise RuntimeError("Phase C ability start failed")


def wait_for(jobs: list[str], seconds: int, device: str, attach: bool = False):
    if not attach:
        launch(device)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        done = {name for name in jobs if (RESULTS / name / "probe.txt").is_file()}
        errors = {name for name in jobs if (RESULTS / name / "app_error.txt").is_file()}
        print(f"PHASE_C_PROGRESS complete={len(done)}/{len(jobs)} errors={len(errors)} missing={sorted(set(jobs) - done)}", flush=True)
        if len(done) == len(jobs):
            break
        time.sleep(10)
    missing = [name for name in jobs if not (RESULTS / name / "probe.txt").is_file()]
    if missing:
        raise RuntimeError(f"Missing suites: {missing}")
    failed = []
    for name in jobs:
        probe = (RESULTS / name / "probe.txt").read_text(encoding="utf-8", errors="replace")
        if "MVP05_B1_EXIT=0" not in probe or (RESULTS / name / "app_error.txt").exists():
            failed.append(name)
        if "violations=0" not in probe and "COMPARE_INT" not in probe:
            failed.append(name + "/no_validation")
    if failed:
        raise RuntimeError(f"Failed suites: {failed}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("seconds", type=int, nargs="?", default=7200)
    parser.add_argument("--attach", action="store_true")
    parser.add_argument("--memory", action="store_true")
    args = parser.parse_args()
    device = target()
    if not args.memory:
        jobs = [f"{kind}_{case}" for case in CASES for kind in ("smoke", "abba")]
        wait_for(jobs, args.seconds, device, args.attach)
        return
    for case in CASES:
        for mode in MODES:
            name = f"memory_{case}_{mode}"
            if (RESULTS / name / "probe.txt").is_file():
                continue
            subprocess.run([sys.executable, str(HERE / "prepare_phase_c_queue.py"),
                            "--group", "memory", "--memory-suite", name], check=True)
            old_probe = RESULTS / name / "probe.txt"
            if old_probe.exists():
                old_probe.unlink()
            wait_for([name], args.seconds, device)
            probe = (RESULTS / name / "probe.txt").read_text(encoding="utf-8", errors="replace")
            if probe.count("PID stage=") == 0:
                raise RuntimeError(f"Missing PID evidence: {name}")
    subprocess.run([sys.executable, str(HERE / "prepare_phase_c_queue.py"), "--group", "main"], check=True)


if __name__ == "__main__":
    main()
