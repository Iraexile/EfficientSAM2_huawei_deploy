"""Deterministically gzip verbose selection-event JSON for Git delivery.

Original JSON remains on disk for direct inspection. Each archive is verified by
decompression and SHA-256 before being listed in the delivery manifest.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from io_utils import sha256_file, write_json


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    sources = set(ROOT.glob("results/raw/track_a/*/*/selection_events.json"))
    sources.update(ROOT.glob("results/validation/*/selection_events*.json"))
    records = []
    for source in sorted(sources):
        payload = source.read_bytes()
        target = source.with_name(source.name + ".gz")
        with target.open("wb") as raw_handle:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_handle, compresslevel=9, mtime=0) as handle:
                handle.write(payload)
        decompressed = gzip.decompress(target.read_bytes())
        verified = decompressed == payload
        if not verified:
            raise RuntimeError(f"Gzip verification failed: {source}")
        records.append({
            "source": str(source.relative_to(ROOT)),
            "archive": str(target.relative_to(ROOT)),
            "source_bytes": len(payload), "archive_bytes": target.stat().st_size,
            "source_sha256": sha256_bytes(payload), "archive_sha256": sha256_file(target),
            "decompression_verified": verified,
        })
        print(f"{source.relative_to(ROOT)}: {len(payload)} -> {target.stat().st_size} bytes", flush=True)
    write_json(ROOT / "manifests" / "evidence_compression.json", {
        "compression": "gzip, compresslevel=9, mtime=0, empty original filename",
        "original_files_retained_locally": True,
        "original_files_ignored_by_git": True,
        "archive_count": len(records),
        "source_bytes": sum(row["source_bytes"] for row in records),
        "archive_bytes": sum(row["archive_bytes"] for row in records),
        "all_decompression_verified": all(row["decompression_verified"] for row in records),
        "files": records,
    })
    print(f"Verified {len(records)} deterministic evidence archives", flush=True)


if __name__ == "__main__":
    main()
