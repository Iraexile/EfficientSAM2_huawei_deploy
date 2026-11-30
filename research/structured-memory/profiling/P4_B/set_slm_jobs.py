"""Prepare a fresh-device-directory SLM A/B subset; never overwrite earlier runs."""
from pathlib import Path
import datetime
import json

H = Path(__file__).resolve().parent
rows = {row["name"]: row for row in json.loads((H / "asset_index.json").read_text())}
selected = [
    "dynamic_topk_f007_l0_qk", "dynamic_topk_f007_l0_pv",
    "shape_m4096_n8192_k256_t1", "shape_m4096_n256_k8192_t0",
]
jobs = []
for name in selected:
    row = rows[name]
    source = H / "assets" / name
    flag = source / "allow_slm.flag"
    flag.write_text("Independent Pipeline option only; original shader and inputs unchanged\n", encoding="utf-8")
    files = list(dict.fromkeys(row["files"] + [flag.name]))
    jobs.append({"name": "c2slm_" + name, "source": str(source), "files": files})
cfg = {"run": "c2-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-slm", "jobs": jobs}
(H / "jobs.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
(H / f"jobs_{cfg['run']}.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
print(cfg["run"], len(jobs))
