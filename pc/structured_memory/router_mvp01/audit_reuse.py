"""Audit historical Phase B assets before Router MVP-01 reuse."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
sys.path.insert(0, str(WORKSPACE))
from pc.structured_memory.v3_practical_u50.src.run_closed_loop import hash_predictions, manifests

SOURCE = Path(os.environ["ROUTER_ASSET_ROOT"]).resolve()
REL = Path("pc/structured_memory/v3_practical_u50")
ROOT = SOURCE / REL / "results/phase_b"
ARCHIVE = "0da23b3c"
SNAPSHOT = {
    "adapter": "pc/structured_memory/v3_practical_u50/src/davis_runtime.py",
    "sampled_runtime": "pc/structured_memory/v3_practical_u50/src/sampled_runtime.py",
}
LIVE = {
    "protocol": "pc/structured_memory/v3_practical_u50/configs/protocol.json",
    "runner": "pc/structured_memory/v3_practical_u50/src/run_closed_loop.py",
    "sampled_o1": "pc/structured_memory/v3_practical_u50/src/sampled_o1.py",
    "historical_block_selection": "pc/structured_memory/v3_layer_sensitivity/src/block_selection.py",
    "historical_runtime": "pc/structured_memory/v3_layer_sensitivity/src/runtime.py",
    "historical_closed_loop": "pc/structured_memory/v3_layer_sensitivity/src/closed_loop.py",
    "historical_replay": "pc/structured_memory/v3_layer_sensitivity/src/replay.py",
}
sha = lambda data: hashlib.sha256(data).hexdigest()
expected_sources = {k: sha((WORKSPACE / v).read_bytes()) for k, v in LIVE.items()}
expected_sources.update({k: sha(subprocess.check_output(["git", "show", f"{ARCHIVE}:{v}"], cwd=SOURCE)) for k, v in SNAPSHOT.items()})
manifest_sha = sha((WORKSPACE / "pc/structured_memory/v3_feasibility_first/manifests/dataset_manifest.json").read_bytes())
rows = manifests("val")
checks = []
object_total = 0
frame_total = 0
for row in rows:
    seq = row["sequence"]
    object_total += int(row["object_count"])
    frame_total += int(row["frame_count"])
    record = {}
    for config in ("E0", "U50-S64"):
        task_file = ROOT / "raw/val" / config / seq / "task.json"
        summary_file = task_file.with_name("run_summary.json")
        task = json.loads(task_file.read_text(encoding="utf-8"))
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        pred = ROOT / "predictions/val" / config / seq
        frames = int(row["frame_count"])
        names = [f"{i:05d}" for i in range(frames)]
        published = hash_predictions(pred, names)
        record[config] = {
            "status_pass": summary["status"] == "PASS" and all(summary["checks"].values()),
            "task_same": summary["task"] == task,
            "source_same": task["source_sha256"] == expected_sources,
            "manifest_same": task["input_manifest_sha256"] == manifest_sha,
            "frames_same": summary["frames"] == frames,
            "objects_same": len(summary["object_ids"]) == int(row["object_count"]),
            "prediction_hash_same": published.get("valid") and summary["prediction"]["sha256"] == published["sha256"],
            "prediction_files": published.get("file_count"),
            "prediction_sha256": published.get("sha256"),
        }
    equal = True
    for frame in range(min(7, int(row["frame_count"]))):
        name = f"{frame:05d}.png"
        a = np.asarray(Image.open(ROOT / "predictions/val/E0" / seq / name))
        b = np.asarray(Image.open(ROOT / "predictions/val/U50-S64" / seq / name))
        equal &= bool(np.array_equal(a, b))
    record["f0_f6_masks_equal"] = equal
    checks.append({"sequence": seq, "objects": int(row["object_count"]), "frames": int(row["frame_count"]), **record})
dataset = json.loads((WORKSPACE / "pc/structured_memory/v3_feasibility_first/manifests/dataset_manifest.json").read_text(encoding="utf-8"))
davis = SOURCE / "pc/outputs/davis2017/DAVIS"
data_failures = []
data_files_checked = 0
for video in dataset["videos"]:
    if video["subset"] != "val":
        continue
    val_list = davis / video["official_list_path"]
    if sha(val_list.read_bytes()) != video["official_list_sha256"]:
        data_failures.append(video["official_list_path"])
    for frame in video["frames"]:
        for kind in ("image","annotation"):
            path = davis / frame[f"{kind}_path"]
            payload = path.read_bytes()
            data_files_checked += 1
            if len(payload) != int(frame[f"{kind}_bytes"]) or sha(payload) != frame[f"{kind}_sha256"]:
                data_failures.append(frame[f"{kind}_path"])
quality = {}
for config in ("E0", "U50-S64"):
    folder = ROOT / "raw/val/quality" / config
    quality[config] = {}
    for filename in ("frame_metrics.csv", "object_metrics.csv", "video_metrics.csv", "official_per_sequence.csv"):
        with (folder / filename).open(newline="", encoding="utf-8") as f:
            quality[config][filename] = sum(1 for _ in csv.DictReader(f))
result = {
    "source_commit": ARCHIVE,
    "source_base": "f90cda717d4eafdda9bf111e836a4f9cdbd51a59",
    "videos": len(rows),
    "objects": object_total,
    "frames": frame_total,
    "all_checks_pass": all(all(v for k,v in item[config].items() if k not in ("prediction_files","prediction_sha256")) and item["f0_f6_masks_equal"] for item in checks for config in ("E0","U50-S64")),
    "source_sha256": expected_sources,
    "manifest_sha256": manifest_sha,
    "quality_row_counts": quality,
    "data_files_checked": data_files_checked,
    "data_byte_verified": data_files_checked == 3998 and not data_failures,
    "data_failures": data_failures,
    "videos_detail": checks,
}
out = HERE / "reuse_audit.json"
out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k:v for k,v in result.items() if k not in ("source_sha256","videos_detail")}, ensure_ascii=False))
if not result["all_checks_pass"] or not result["data_byte_verified"] or len(rows) != 30 or object_total != 61:
    raise SystemExit("Reuse audit FAIL")
