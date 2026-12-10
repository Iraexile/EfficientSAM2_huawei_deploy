"""Public-boundary checks and reproducible SHA-256 manifest generation."""
import argparse
import hashlib
import json
from pathlib import Path
import re

FORBIDDEN_SUFFIXES = {".npy", ".npz", ".pt", ".pth", ".ckpt", ".onnx", ".pyc"}
PRIVATE = re.compile(r"(?:[A-Za-z]:[\\/]|/Users/|/home/|/mnt/|ghp_[A-Za-z0-9]+|github_pat_[A-Za-z0-9_]+)")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    public, private = [], []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if rel.parts[0] == "private":
            if path.suffix == ".npz":
                private.append(dict(path=rel.as_posix(), bytes=path.stat().st_size, sha256=sha(path), visibility="private_local_only"))
            continue
        if "__pycache__" in rel.parts or path.name == "EVIDENCE_MANIFEST.json":
            continue
        assert path.suffix not in FORBIDDEN_SUFFIXES, f"forbidden public artifact: {rel}"
        if path.suffix in (".py", ".md", ".json", ".csv", ".txt") and path.name != "validate_artifact.py":
            text = path.read_text(encoding="utf-8-sig")
            match = PRIVATE.search(text)
            assert not match, f"private path or credential in {rel}: {match.group(0)}"
        public.append(dict(path=rel.as_posix(), bytes=path.stat().st_size, sha256=sha(path), visibility="public"))
    manifest = dict(schema="cfa021-evidence-manifest/v1", task="Issue #24 / CFA-02.1 corrected revision",
        public_files=public, private_files=private,
        notes=["Private NPZ hashes support local verification; tensors and plans are not uploaded.",
               "bike-packing and drift-straight original P1 captures are MISSING.",
               "No predictions, model weights, datasets, credentials or absolute local paths are public."])
    (root / "EVIDENCE_MANIFEST.json").write_bytes((json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    print(f"PASS public={len(public)} private_hashed={len(private)}")


if __name__ == "__main__":
    main()
