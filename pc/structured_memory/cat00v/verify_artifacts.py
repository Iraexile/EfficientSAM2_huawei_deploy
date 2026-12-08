"""Verify CAT-00V artifact completeness and hash every published file."""
import csv
import hashlib
import json
from pathlib import Path
from PIL import Image

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
sha = lambda b: hashlib.sha256(b).hexdigest()

audit = json.loads((EVIDENCE / "source_audit.json").read_text(encoding="utf-8"))
assert audit["status"] == "PASS" and audit["events"] == 14228
assert audit["pixel_verification"]["grid_centers_checked"] == 14228 * 256
with (EVIDENCE / "event_index.csv").open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 14228
assert len({(r["sequence"], r["frame"], r["object_id"], r["layer"]) for r in rows}) == 14228
for r in rows:
    for key in ("contact_sheet", "animation", "heatmap"):
        assert (HERE / r[key]).is_file(), (key, r[key])
nav = json.loads((EVIDENCE / "navigation.json").read_text(encoding="utf-8"))
assert len(nav["animations"]) == 61 and len(nav["heatmaps"]) == 244
assert sum(len(p["frames"]) * 4 for p in nav["pages"]) == 14228
for item in nav["animations"]:
    with Image.open(HERE / item["path"]) as im:
        assert im.n_frames == len(item["frames"]), (item["path"], im.n_frames, len(item["frames"]))

files = []
for path in sorted(p for p in HERE.rglob("*") if p.is_file() and p.name != "artifact_manifest.json"):
    raw = path.read_bytes()
    files.append({"path": path.relative_to(HERE).as_posix(), "bytes": len(raw), "sha256": sha(raw)})
manifest = {"status": "PASS", "files": len(files), "bytes": sum(x["bytes"] for x in files),
            "events": len(rows), "animations": len(nav["animations"]), "heatmaps": len(nav["heatmaps"]),
            "contact_sheets": len(nav["pages"]), "artifacts": files}
(EVIDENCE / "artifact_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                                                  encoding="utf-8", newline="\n")
print(json.dumps({k: v for k, v in manifest.items() if k != "artifacts"}, ensure_ascii=False))
