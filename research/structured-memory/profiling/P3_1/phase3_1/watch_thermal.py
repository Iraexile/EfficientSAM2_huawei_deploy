"""Capture actual thermal/battery dumps only when a between-round marker appears."""
from pathlib import Path
import datetime, json, subprocess, time
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "device_results/p3_1_controlled_20261127"
OUT = HERE / "device_results/thermal_actual"; OUT.mkdir(parents=True, exist_ok=True)
HDC = r"D:\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe"
seen = set(RESULTS.glob("*/ROUND_COMPLETE.txt"))  # Do not backdate already completed rounds.

def capture(label):
    rec = {"label": label, "pc_time": datetime.datetime.now().astimezone().isoformat(), "queries": {}}
    for name, args in {"thermal_zones": ["shell", "hidumper", "-s", "ThermalService", "-a", "-t"],
                       "thermal_level": ["shell", "hidumper", "-s", "ThermalService", "-a", "-l"],
                       "battery": ["shell", "hidumper", "-s", "BatteryService", "-a", "-i"]}.items():
        try:
            p = subprocess.run([HDC] + args, capture_output=True, text=True, timeout=20)
            rec["queries"][name] = {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
        except Exception as e: rec["queries"][name] = {"error": repr(e)}
    (OUT / (label + ".json")).write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")

while not (RESULTS / "SUITE_COMPLETE.txt").exists():
    for p in RESULTS.glob("*/ROUND_COMPLETE.txt"):
        if p not in seen: seen.add(p); capture(p.parent.name)
    time.sleep(2)
capture("suite_after_actual")
print("THERMAL_WATCH_COMPLETE", flush=True)
