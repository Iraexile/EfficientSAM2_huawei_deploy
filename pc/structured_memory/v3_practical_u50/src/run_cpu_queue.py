"""Run and strictly validate one signed-app MVP05 smoke or ABBA queue."""
from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results/raw/phase_a/cpu"
HDC = Path("D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    parser.add_argument("--tag", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--pair", action="store_true")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()
    command = [sys.executable, str(HERE / "prepare_cpu_queue.py"), "--cases", args.cases,
               "--rounds", str(args.rounds), "--samples", str(args.samples),
               "--warmup", str(args.warmup), "--tag", args.tag, "--smoke" if args.smoke else "--pair"]
    subprocess.run(command, check=True)
    queue = ROOT / "artifacts/cpu_queue"
    jobs = sorted(p.name for p in queue.iterdir() if p.is_dir())
    expected_jobs = len(args.cases.split(",")) if args.smoke else 4 * args.rounds
    if len(jobs) != expected_jobs:
        raise RuntimeError(f"Unexpected job count: {len(jobs)} != {expected_jobs}")
    existing = [name for name in jobs if (RESULTS / name).exists()]
    if existing:
        raise RuntimeError(f"Refusing to overwrite result directories: {existing}")
    targets = subprocess.run([str(HDC), "list targets"], text=True, capture_output=True, check=True)
    identifiers = [line.strip() for line in targets.stdout.splitlines() if line.strip() and line.strip() != "[Empty]"]
    if len(identifiers) != 1:
        raise RuntimeError(f"Expected exactly one USB target, got {len(identifiers)}")
    started = subprocess.run([str(HDC), "-t", identifiers[0], "shell",
                              "aa force-stop com.example.efficientsam2; aa start -a Mvp05CpuAbility -b com.example.efficientsam2"],
                             text=True, capture_output=True)
    print(started.stdout + started.stderr, flush=True)
    if started.returncode != 0 or "start ability successfully" not in started.stdout:
        raise RuntimeError("Mvp05CpuAbility did not start successfully")
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        completed = {name for name in jobs if (RESULTS / name / "probe.txt").is_file()}
        if len(completed) == len(jobs):
            break
        time.sleep(5)
    missing = sorted(set(jobs) - completed)
    if missing:
        raise RuntimeError(f"Device queue timed out; missing={missing}")
    failures = []
    for name in jobs:
        probe_path = RESULTS / name / "probe.txt"
        probe = probe_path.read_text(encoding="utf-8", errors="replace")
        expected_iteration = 0 if args.smoke else args.samples - 1
        expected = f"phase=formal iteration={expected_iteration}"
        required = ["MVP05_CPU_EXIT=0", "violations=0", "nonfinite=0", expected,
                    "BUILD backend=CPU fp16=false threads=4 status=0", "HARDWARE_EXECUTION backend=CPU"]
        if any(token not in probe for token in required):
            failures.append(name)
        if "__A3" in name and "DYNAMIC_ID_CHECK same_build=1 sequence=primary_alternate_primary primary_alternate_output_different=1 restored_primary_pass=1" not in probe:
            failures.append(name + "/dynamic_ids")
        for artifact in ("samples.csv", "output_0.bin"):
            if not (RESULTS / name / artifact).is_file():
                failures.append(f"{name}/{artifact}")
        if (RESULTS / name / "app_error.txt").exists():
            failures.append(name + "/app_error")
    if failures:
        raise RuntimeError(f"Strict device validation failed: {failures}")
    print(f"MVP05_CPU_QUEUE_PASS tag={args.tag} jobs={len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
