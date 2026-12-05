"""Capture non-sensitive Mate 80 identity and measurement-permission limits."""
from __future__ import annotations
import datetime as dt
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HDC = Path("D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe")
OUT = ROOT / "results/device_execution_environment.json"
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
    TARGET = identifiers[0] if len(identifiers) == 1 else None
    evidence = {
        "checked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "target_count": len(identifiers), "target_identifiers_published": False,
        "identity": {key: run(f"param get {prop}") for key, prop in {
            "model": "const.product.model", "device": "const.product.name", "sdk": "const.ohos.apiversion"}.items()},
        "permission_probes": {
            "temperature": run("cat /sys/class/thermal/thermal_zone0/temp"),
            "cpu_frequency": run("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
        },
        "execution_route": "signed com.example.efficientsam2 Mvp05CpuAbility; MindSpore Lite CPU NDK, FP32, four threads",
        "temperature": "NOT_AVAILABLE_PERMISSION_DENIED",
        "cpu_frequency": "NOT_AVAILABLE_PERMISSION_DENIED",
        "frequency_lock_claimed": False,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"target_count": len(identifiers), "identity": evidence["identity"],
                      "permission_probes": evidence["permission_probes"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
