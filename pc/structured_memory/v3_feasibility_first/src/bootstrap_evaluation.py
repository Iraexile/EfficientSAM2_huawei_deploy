"""Restore and verify the pinned official DAVIS 2017 evaluator.

Only source files needed for semi-supervised evaluation and its tests are
restored. GitHub Contents API base64 payloads preserve the exact Git blobs;
every file is checked against the blob SHA reported at the pinned commit.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from io_utils import write_json

REPOSITORY = "https://github.com/davisvideochallenge/davis2017-evaluation"
COMMIT = "ac7c43fca936f9722837b7fbd337d284ba37004b"
TREE = "6f20a51f2d1aaa74ac0eaa60fb7e36cf1f54dea5"
EXPECTED_BLOBS = {
    ".gitignore": "4b13de594809f11ad73b64ff7d842c243eb4ed56",
    "LICENSE": "4d78d712384dfa446e09ad7247cb339efcae3779",
    "README.md": "1543d030cfa78c1b8a5cc43527342cd4f2cc58f4",
    "setup.py": "20372515078189d930d22d0fbfc9a74b30658582",
    "setup.cfg": "b70416f8a70b87842f0b43982381d1c9b688a0f1",
    "evaluation_method.py": "04f67d17c0c9dc5f19de93787c113ab9f4031c65",
    "evaluation_codalab.py": "694bf9b2a1dc0f395ab05cfc04457cf07e8cbb89",
    "davis2017/__init__.py": "2fb263ea94c650a6ac55ef374f2cea1b8c96a1a5",
    "davis2017/davis.py": "d831be61d5ce240374c099405cbbc62fb1249f3d",
    "davis2017/evaluation.py": "7bfb80f86ada4b217995058852b23649c4e87efb",
    "davis2017/metrics.py": "2bb2724177cc21de5470233b29bb0360d848a823",
    "davis2017/results.py": "9d2ba2fb1b4d3ffd237af9cf2f81c5f99d4af9fc",
    "davis2017/utils.py": "b0978bebd89b2895df398d4c9da1d43a9b19a5e7",
    "pytest/test_evaluation.py": "b3b2d5cc42f3932efbd4202a5da06a03d8c118d1",
}


def git_blob_sha1(payload: bytes) -> str:
    """Return the repository's SHA-1 Git blob identifier."""
    header = f"blob {len(payload)}\0".encode("ascii")
    return hashlib.sha1(header + payload).hexdigest()


def fetch_exact_source(relative: str, timeout: int = 60, attempts: int = 3) -> tuple[bytes, str]:
    quoted_path = "/".join(urllib.parse.quote(part) for part in relative.split("/"))
    url = (
        "https://api.github.com/repos/davisvideochallenge/davis2017-evaluation/"
        f"contents/{quoted_path}?ref={COMMIT}"
    )
    error = None
    for attempt in range(1, attempts + 1):
        try:
            request = urllib.request.Request(
                url,
                headers={
                    "Accept": "application/vnd.github+json",
                    "User-Agent": "EfficientSAM2-feasibility-first/1.0",
                    "X-GitHub-Api-Version": "2022-11-28",
                },
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status}: {url}")
                metadata = json.loads(response.read())
            if metadata.get("encoding") != "base64":
                raise RuntimeError(f"Unexpected encoding for {relative}: {metadata.get('encoding')}")
            # GitHub inserts newlines into base64 content; they are transport padding.
            payload = base64.b64decode(metadata["content"], validate=False)
            if metadata.get("sha") != EXPECTED_BLOBS[relative]:
                raise RuntimeError(f"API blob SHA mismatch for {relative}")
            return payload, url
        except Exception as exc:
            error = exc
            if attempt < attempts:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError(f"Unable to fetch {url} after {attempts} attempts") from error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--destination",
        type=Path,
        default=ROOT.parents[1] / "vendor" / "davis2017-evaluation",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "manifests" / "evaluation_source.json",
    )
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    destination = args.destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)

    records = []
    for relative, expected_blob in EXPECTED_BLOBS.items():
        target = destination / relative
        url = (
            "https://api.github.com/repos/davisvideochallenge/davis2017-evaluation/"
            f"contents/{relative}?ref={COMMIT}"
        )
        if args.verify_only:
            payload = target.read_bytes()
        elif target.is_file() and git_blob_sha1(target.read_bytes()) == expected_blob:
            payload = target.read_bytes()
            print(f"{relative}: existing blob already matches; download skipped", flush=True)
        else:
            payload, url = fetch_exact_source(relative)
        actual_blob = git_blob_sha1(payload)
        if actual_blob != expected_blob:
            raise RuntimeError(
                f"Git blob mismatch for {relative}: expected {expected_blob}, got {actual_blob}"
            )
        digest = hashlib.sha256(payload).hexdigest()
        target = destination / relative
        if not args.verify_only:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".download")
            temporary.write_bytes(payload)
            os.replace(temporary, target)
        records.append(
            {
                "path": relative,
                "url": url,
                "bytes": len(payload),
                "sha256": digest,
                "git_blob_sha1": actual_blob,
                "verified": True,
            }
        )
        print(f"{relative}: {len(payload)} bytes, git_blob={actual_blob}", flush=True)

    write_json(
        args.manifest,
        {
            "repository": REPOSITORY,
            "commit": COMMIT,
            "tree": TREE,
            "retrieval_method": "GitHub Contents API pinned-commit base64 source; no clone or codeload archive",
            "verify_only": args.verify_only,
            "retrieved_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "destination": str(destination),
            "files": records,
        },
    )
    print(f"Verified {len(records)} pinned files in {destination}")


if __name__ == "__main__":
    main()
