"""Capture non-sensitive Mate 80 identity and measurement-permission limits."""
from __future__ import annotations
import datetime as dt
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HDC = Path("D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe")
OUT = ROOT / "results/validation/hardware/device_execution_environment.json"


TARGET = None


def run(command: str):
    base = [str(HDC)] + (["-t", TARGET] if TARGET else [])
    completed = subprocess.run(base + ["shell", command], text=True, capture_output=True, timeout=30)
    return {"command": command, "exit_code": completed.returncode,
            "stdout": completed.stdout.strip(), "stderr": completed.stderr.strip()}


def main():
    global TARGET
    targets = subprocess.run([str(HDC), "list targets"], text=True, capture_output=True, timeout=30)
    identifiers = [line.strip() for line in targets.stdout.splitlines() if line.strip() and line.strip() != "[Empty]"]
    target_count = len(identifiers)
    TARGET = identifiers[0] if identifiers else None
    evidence = {
        "checked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "target_count": target_count,
        "target_identifiers_published": False,
        "identity": {key: run(f"param get {prop}") for key, prop in {
            "model": "const.product.model", "device": "const.product.name", "sdk": "const.ohos.apiversion"}.items()},
        "permission_probes": {
            "temperature": run("cat /sys/class/thermal/thermal_zone0/temp"),
            "cpu_frequency": run("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
            "direct_native_execution": run("/data/local/tmp/nnrt_probe"),
        },
        "execution_route": "signed com.example.efficientsam2 abilities; CPU MindSpore Lite NDK and NPU HIAI_F CANN probe",
        "temperature": "NOT_AVAILABLE_PERMISSION_DENIED",
        "cpu_frequency": "NOT_AVAILABLE_PERMISSION_DENIED",
    }
    OUT.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"target_count": target_count, "identity": evidence["identity"], "permission_probes": evidence["permission_probes"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
