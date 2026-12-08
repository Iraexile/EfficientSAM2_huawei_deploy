"""Build a deterministic hash manifest for public KVR-00 deliverables."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "EVIDENCE_MANIFEST.json"


def main() -> None:
    files = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path == OUTPUT or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        data = path.read_bytes()
        files.append({
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    payload = {
        "schema": "kvr00-public-evidence-manifest/v1",
        "file_count": len(files),
        "files": files,
        "raw_tensors_models_dataset_or_credentials_included": False,
    }
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"file_count": len(files), "manifest": OUTPUT.name}, indent=2))


if __name__ == "__main__":
    main()
