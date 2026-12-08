"""Build the public KVR-01 evidence manifest without private Replay assets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = ROOT / "EVIDENCE_MANIFEST.json"


def main() -> None:
    files = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path == TARGET or "artifacts" in path.parts or "__pycache__" in path.parts:
            continue
        data = path.read_bytes()
        files.append({
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    manifest = {
        "schema": "kvr01-public-evidence-manifest/v1",
        "file_count": len(files),
        "files": files,
        "raw_tensors_models_dataset_predictions_or_credentials_included": False,
    }
    TARGET.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"file_count": len(files), "manifest": TARGET.name}, indent=2))


if __name__ == "__main__":
    main()
