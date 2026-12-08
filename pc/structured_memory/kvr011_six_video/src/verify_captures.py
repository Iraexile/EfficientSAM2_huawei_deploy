"""Read back accepted private capture hashes and emit only public summaries."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
SEQUENCES = ("dog", "kite-surf", "goat", "soapbox")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    result = {"schema": "kvr011-capture-readback/v1", "status": "PASS", "sequences": {}}
    for sequence in SEQUENCES:
        folder = ROOT / "artifacts" / sequence
        manifest_path = folder / "capture_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["status"] == "PASS" and manifest["event_count"] == 44
        assert manifest["p0_id_exact_matches"] == manifest["recent_smr_capture_fifo_set_exact"] == 44
        assert manifest["actual_first_frame_object_ids"][0] == 1
        assert manifest["large_recent_tensors_saved"] is False
        total_bytes = 0
        for item in manifest["source_files"]:
            path = folder / item["path"]
            assert path.stat().st_size == item["bytes"]
            assert sha(path) == item["sha256"], f"Capture hash mismatch: {sequence}/{item['path']}"
            total_bytes += item["bytes"]
        events = json.loads((folder / "selection_events.json").read_text(encoding="utf-8"))
        assert len(events) == 44 and all(event["obj_idx"] == 0 and event["object_id"] == 1 for event in events)
        smr = rows(folder / "recent_smr_capture.csv")
        p0 = rows(folder / "p0_p1_id_comparison.csv")
        recent = rows(folder / "reference_recent_hashes.csv")
        assert len(smr) == 44 and all(row["capture_vs_fifo_set_exact"] == "True" for row in smr)
        assert len(p0) == 44 and all(row["exact_id_match"] == "True" for row in p0)
        assert len(recent) == 88 and all(row["raw_tensor_saved"] == "False" for row in recent)
        result["sequences"][sequence] = {
            "status": "PASS", "object_id": 1, "actual_first_frame_object_ids": manifest["actual_first_frame_object_ids"],
            "npy_files_sha256_verified": len(manifest["source_files"]), "npy_bytes_sha256_verified": total_bytes,
            "selection_events": len(events), "p0_p1_exact": 44, "recent_smr_fifo_set_exact": 44,
            "recent_scores_and_v_hashes": len(recent), "large_recent_tensors_saved": False,
            "capture_manifest_sha256": sha(manifest_path), "raw_assets_published": False,
        }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "capture_asset_verification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
