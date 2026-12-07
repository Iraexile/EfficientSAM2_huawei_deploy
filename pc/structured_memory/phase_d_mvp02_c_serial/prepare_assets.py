#!/usr/bin/env python3
"""Copy only local private fixtures and verify the frozen A/B input identities."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WORKTREE = ROOT.parents[2]
A_DIR = WORKTREE / "pc/structured_memory/v3_practical_u50/mvp02_a_cpp"
B_DIR = WORKTREE / "pc/structured_memory/phase_d_mvp02_b_smr_runner"
EXPECTED_A = {
    "F00/memory_encoder_fp32.npy": "68040fa861377d2add7e7997cd6621b264a212d476d76d11aff33132314d60c2",
    "F00_memory_encoder_o0.npy": "1a307e99ca5106ac2f81030760b0c6c0c4f2c58b45d26a5cb9c861f8219b23a3",
    "events.json": "11eafe252c5a1e376ccc76f8d8914392495ae5e4d175a0fb733564db2fabf7bd",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a-reference", type=Path, required=True)
    parser.add_argument("--b-raw", type=Path, required=True)
    parser.add_argument("--b-models", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / ".assets")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        shutil.rmtree(out)
    (out / "a").mkdir(parents=True)
    (out / "b/raw").mkdir(parents=True)
    (out / "b/models").mkdir(parents=True)

    records = []
    for relative, expected in EXPECTED_A.items():
        path = args.a_reference / relative
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"A input identity mismatch: {relative}")
        records.append({"suite": "A_R2", "path": relative, "bytes": path.stat().st_size,
                        "sha256": actual})
    source = np.load(args.a_reference / "F00/memory_encoder_fp32.npy", allow_pickle=False)
    stored = np.load(args.a_reference / "F00_memory_encoder_o0.npy", allow_pickle=False)
    if source.shape != (1, 64, 64, 64) or stored.shape != source.shape:
        raise RuntimeError("A input shape mismatch")
    if source.dtype != np.float32 or stored.dtype != np.float32:
        raise RuntimeError("A input dtype mismatch")
    events = json.loads((args.a_reference / "events.json").read_text(encoding="utf-8"))
    selections = {int(event["layer"]): event["block_ids"] for event in events
                  if int(event.get("frame", -1)) == 7}
    ids = np.asarray([selections[layer] for layer in range(4)], dtype="<i4")
    if ids.shape != (4, 128):
        raise RuntimeError("A Block ID shape mismatch")
    np.asarray(source, dtype="<f4", order="C").tofile(out / "a/source.bin")
    np.asarray(stored, dtype="<f4", order="C").tofile(out / "a/stored.bin")
    ids.tofile(out / "a/blocks.bin")

    expected_b = json.loads((B_DIR / "results/input_manifest.json").read_text(encoding="utf-8"))
    for record in expected_b["files"]:
        relative = record["path"]
        source_path = (args.b_raw / Path(relative).name if relative.startswith("raw/")
                       else args.b_models / Path(relative).name)
        if sha256(source_path) != record["sha256"] or source_path.stat().st_size != record["bytes"]:
            raise RuntimeError(f"B input identity mismatch: {relative}")
        target = out / "b" / relative
        shutil.copyfile(source_path, target)
        records.append({"suite": "B_M2", **record})
    if len(records) != 32:
        raise RuntimeError("input manifest cardinality")

    manifest = {
        "schema": "phase-d-mvp02-c-input-manifest/v1",
        "task_id": "urn:uuid:9d07a23e-e70a-45e9-8493-c1d7e2d85bd5",
        "a_commit": "a3f741cf1b903a383fb35b832ddfdb3e5c8abd80",
        "b_commit": "e153320130240282d46ab741c92f9b5805c1d35b",
        "a_source": "existing R2 dog-agility F0/F7",
        "b_source": "existing M2 dog-agility history assets",
        "cross_suite_speedup_forbidden": True,
        "tensor_payload_published": False,
        "files": records,
    }
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "input_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    suite = []
    for path in sorted(out.rglob("*")):
        if path.is_file():
            suite.append({"name": str(path.relative_to(out)).replace("\\", "/"),
                          "bytes": path.stat().st_size, "sha256": sha256(path)})
    (ROOT / ".build").mkdir(exist_ok=True)
    (ROOT / ".build/suite.json").write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
    print(f"MVP02C_ASSETS_PASS files={len(records)} private_fixture_files={len(suite)}")


if __name__ == "__main__":
    main()
