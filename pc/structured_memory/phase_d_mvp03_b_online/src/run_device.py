"""Launch and monitor the independent MVP-03-B precheck or ABBA queue."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = ROOT / "results/raw"
HDC = Path("D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe")


def target():
    values = subprocess.run([str(HDC), "list targets"], capture_output=True, text=True, check=True).stdout.splitlines()
    values = [value.strip() for value in values if value.strip() and value.strip() != "[Empty]"]
    if len(values) != 1:
        raise RuntimeError(values)
    return values[0]


def launch(device):
    result = subprocess.run([str(HDC), "-t", device, "shell",
                             "aa force-stop com.example.efficientsam2; aa start -a Mvp03BAbility -b com.example.efficientsam2"],
                            capture_output=True, text=True)
    print(result.stdout + result.stderr, flush=True)
    if result.returncode or "start ability successfully" not in result.stdout:
        raise RuntimeError("MVP-03-B ability start failed")


def diagnostic_names():
    names = []
    for frame in range(18):
        fn = f"F{frame:02d}"
        names += [f"diag_{fn}_{kind}.bin" for kind in
                  ("memory_encoder", "memory_bank", "mask_logits", "object_score", "raw_obj_ptr", "bank_entry_ptr")]
        if frame >= 1:
            for layer in range(4):
                names += [f"diag_{fn}_build_memory{layer}.bin", f"diag_{fn}_memory_pos{layer}.bin"]
        if frame >= 2:
            for layer in range(4):
                names += [f"diag_{fn}_smr_token_ids{layer}.bin", f"diag_{fn}_smr_mass{layer}.bin"]
        if frame >= 7:
            for layer in range(4):
                names += [f"diag_{fn}_block_ids{layer}.bin", f"diag_{fn}_block_scores{layer}.bin"]
    return names


PREcheckNames = diagnostic_names()


def complete(job, mode):
    directory = RAW / job["suite"]
    if (directory / "app_error.txt").exists():
        raise RuntimeError((directory / "app_error.txt").read_text(encoding="utf-8", errors="replace"))
    paths = [directory / name for name in ("probe.txt", "samples.csv", "video_report.txt")]
    if not all(path.is_file() for path in paths):
        return False
    probe = paths[0].read_text(encoding="utf-8", errors="replace")
    report = paths[2].read_text(encoding="utf-8", errors="replace")
    expected_b2 = 1 if job["b2_enabled"] else 0
    expected_diag = 1 if mode == "precheck" else 0
    if ("MVP05_PHASE_C_VIDEO_EXIT=0" not in probe or "PHASE_C2_VIDEO_PASS" not in probe
            or "PHASE_C2_VIDEO_PASS frames=18" not in report
            or f"b2_enabled={expected_b2}" not in report
            or f"write_diagnostics={expected_diag}" not in report
            or f"reference_checks={expected_diag}" not in report
            or "reference_injection=0" not in report):
        return False
    rows = paths[1].read_text(encoding="utf-8", errors="replace").splitlines()
    if len(rows) != 19:
        return False
    if mode == "precheck" and not all((directory / name).is_file() for name in PREcheckNames):
        return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["precheck", "profile"])
    parser.add_argument("--seconds", type=int, default=14400)
    parser.add_argument("--attach", action="store_true")
    args = parser.parse_args()
    plan = json.loads((ROOT / "results" / args.mode / "run_plan.json").read_text(encoding="utf-8"))
    jobs = plan["jobs"]
    if not args.attach:
        for job in jobs:
            directory = RAW / job["suite"]
            if directory.exists() and any(directory.iterdir()):
                raise RuntimeError(f"Refusing to overwrite existing evidence: {directory}")
        launch(target())
    deadline = time.monotonic() + args.seconds
    while time.monotonic() < deadline:
        states = []
        for job in jobs:
            try:
                states.append(complete(job, args.mode))
            except RuntimeError:
                raise
            except Exception:
                states.append(False)
        print(f"MVP03B_PROGRESS mode={args.mode} complete={sum(states)}/{len(states)} "
              + ",".join(f"{job['suite']}={int(state)}" for job, state in zip(jobs, states)), flush=True)
        if all(states):
            print(f"MVP03B_{args.mode.upper()}_RUNS_COMPLETE jobs={len(jobs)}", flush=True)
            return
        time.sleep(10)
    raise RuntimeError(f"Timed out waiting for {args.mode} jobs")


if __name__ == "__main__":
    main()
