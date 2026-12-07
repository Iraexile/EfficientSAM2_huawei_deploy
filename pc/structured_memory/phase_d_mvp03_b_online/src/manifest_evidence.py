"""Hash only the public evidence files; private assets and raw tensors stay excluded."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = ROOT / "EVIDENCE_MANIFEST.json"
EXCLUDED_PARTS = {"artifacts", "local", "__pycache__"}
ALLOWED_SUFFIXES = {".md", ".py", ".cpp", ".hpp", ".ets", ".json", ".csv", ".txt", ".gitignore"}


def included(path):
    relative = path.relative_to(ROOT)
    if path == OUTPUT or any(part in EXCLUDED_PARTS for part in relative.parts):
        return False
    # results/profile/raw contains public numeric CSV, unlike results/raw.
    if relative.parts[:2] == ("results", "raw"):
        return False
    return path.name == ".gitignore" or path.suffix in ALLOWED_SUFFIXES


def main():
    entries = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or not included(path):
            continue
        data = path.read_bytes()
        normalized = data.replace(b"\r\n", b"\n")
        if normalized != data:
            path.write_bytes(normalized)
            data = normalized
        entries.append({
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    manifest = {
        "schema": "phase-d-mvp03-b-public-evidence/v1",
        "scope": "Public source, report, protocol, numeric timing and precheck comparison only",
        "excluded": "Models, datasets, original tensors, HAP/SO, credentials, device serial and private absolute paths",
        "file_count": len(entries),
        "total_bytes": sum(entry["bytes"] for entry in entries),
        "files": entries,
    }
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"file_count": len(entries), "total_bytes": manifest["total_bytes"]}, indent=2))


if __name__ == "__main__":
    main()
