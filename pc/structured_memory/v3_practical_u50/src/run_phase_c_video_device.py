"""Launch and validate the preregistered Phase C native causal-video smoke."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results/raw/phase_c/cpu"
SUITE = "video_dogagility_f00_f07"
HDC = Path("D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe")


def target() -> str:
    targets = subprocess.run([str(HDC), "list targets"], capture_output=True, text=True, check=True).stdout.splitlines()
    targets = [value.strip() for value in targets if value.strip() and value.strip() != "[Empty]"]
    if len(targets) != 1:
        raise RuntimeError(targets)
    return targets[0]


def launch(device: str) -> None:
    command = [str(HDC), "-t", device, "shell",
               "aa force-stop com.example.efficientsam2; aa start -a Mvp05PhaseCAbility -b com.example.efficientsam2"]
    result = subprocess.run(command, capture_output=True, text=True)
    print(result.stdout + result.stderr, flush=True)
    if result.returncode or "start ability successfully" not in result.stdout:
        raise RuntimeError("Phase C video ability start failed")


def valid_result(directory: Path) -> bool:
    probe_path = directory / "probe.txt"
    report_path = directory / "video_report.txt"
    samples_path = directory / "samples.csv"
    if not probe_path.is_file() or not report_path.is_file() or not samples_path.is_file():
        return False
    if (directory / "app_error.txt").exists():
        return False
    probe = probe_path.read_text(encoding="utf-8", errors="replace")
    report = report_path.read_text(encoding="utf-8", errors="replace")
    return ("MVP05_PHASE_C_VIDEO_EXIT=0" in probe and "PHASE_C_VIDEO_SMOKE_PASS" in probe
            and "PHASE_C_VIDEO_SMOKE_PASS" in report and "violations=0" in report
            and "PHASE_C_VIDEO_SMOKE_FAIL" not in report)


def preserve_failed_result(directory: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    archive = RESULTS / "video_attempts" / f"{SUITE}_{stamp}"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        raise RuntimeError(f"Archive already exists: {archive}")
    shutil.move(str(directory), str(archive))
    print(f"PHASE_C_VIDEO_PRIOR_ATTEMPT_PRESERVED {archive}", flush=True)
    return archive


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("seconds", type=int, nargs="?", default=7200)
    parser.add_argument("--attach", action="store_true", help="Monitor an already-running ability")
    parser.add_argument("--retry", action="store_true", help="Archive a prior non-PASS result before a new run")
    args = parser.parse_args()
    directory = RESULTS / SUITE
    if valid_result(directory):
        if args.attach or args.retry:
            print("PHASE_C_VIDEO_ALREADY_PASS", flush=True)
            return
        raise RuntimeError("A PASS result already exists; refusing to overwrite it")
    if directory.exists() and any(directory.iterdir()):
        if not args.retry:
            raise RuntimeError(f"Prior evidence exists at {directory}; inspect it and use --retry to preserve it")
        preserve_failed_result(directory)
    device = target()
    if not args.attach:
        launch(device)
    deadline = time.monotonic() + args.seconds
    while time.monotonic() < deadline:
        probe = directory / "probe.txt"
        error = directory / "app_error.txt"
        print(f"PHASE_C_VIDEO_PROGRESS probe={probe.is_file()} app_error={error.is_file()}", flush=True)
        if probe.is_file() or error.is_file():
            break
        time.sleep(10)
    if (directory / "app_error.txt").exists():
        raise RuntimeError((directory / "app_error.txt").read_text(encoding="utf-8", errors="replace"))
    probe_path = directory / "probe.txt"
    if not probe_path.is_file():
        raise RuntimeError("Timed out waiting for Phase C video probe")
    # The application uploads probe.txt first, then samples.csv and video_report.txt.
    upload_deadline = time.monotonic() + 120
    while time.monotonic() < upload_deadline:
        if (directory / "samples.csv").is_file() and (directory / "video_report.txt").is_file():
            break
        if "MVP05_PHASE_C_VIDEO_EXIT=0" not in probe_path.read_text(encoding="utf-8", errors="replace"):
            break
        time.sleep(2)
    if not valid_result(directory):
        probe = probe_path.read_text(encoding="utf-8", errors="replace")
        report_path = directory / "video_report.txt"
        report = report_path.read_text(encoding="utf-8", errors="replace") if report_path.is_file() else "MISSING video_report.txt"
        raise RuntimeError(f"Phase C video validation failed\nPROBE:\n{probe}\nREPORT:\n{report}")
    report = (directory / "video_report.txt").read_text(encoding="utf-8", errors="replace")
    final = [line for line in report.splitlines() if line.startswith("PHASE_C_VIDEO_SMOKE_PASS")]
    print("PHASE_C_VIDEO_DEVICE_PASS " + (final[-1] if final else ""), flush=True)


if __name__ == "__main__":
    main()
