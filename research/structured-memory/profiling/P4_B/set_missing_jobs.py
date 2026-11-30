"""Prepare only incomplete baseline/GEMM matrix cases in a fresh device run."""
from pathlib import Path
import csv
import datetime
import json

H = Path(__file__).resolve().parent
OLD_RUN = "c2-20261129-224319-all"
rows = {row["name"]: row for row in json.loads((H / "asset_index.json").read_text())}
jobs = []
audit = []
for name, row in rows.items():
    result_dir = H / "device_results" / OLD_RUN / ("c2_" + name)
    sample_file = result_dir / "fine_calibration_samples.csv"
    samples = list(csv.DictReader(sample_file.open(newline="", encoding="utf-8"))) if sample_file.exists() else []
    checks_file = result_dir / "fine_calibration_checks.csv"
    checks = list(csv.DictReader(checks_file.open(newline="", encoding="utf-8"))) if checks_file.exists() else []
    counts = {v: sum(r["variant"] == str(v) for r in samples) for v in (0, 2)}
    passed = {r["variant"] for r in checks if r.get("pass") == "1"}
    complete = counts == {0: 12, 2: 12} and passed >= {"0", "2"}
    audit.append({"name": name, "samples_v0": counts[0], "samples_v2": counts[2], "checks": sorted(passed), "complete": complete})
    if not complete:
        jobs.append({"name": "c2fill_" + name, "source": str(H / "assets" / name), "files": row["files"]})
run = "c2-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-fill"
cfg = {"run": run, "jobs": jobs}
(H / "jobs.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
(H / f"jobs_{run}.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
with (H / "analysis" / f"missing_audit_{run}.json").open("w", encoding="utf-8") as f:
    json.dump(audit, f, indent=2)
print(run, len(jobs))
for job in jobs:
    print(job["name"])
