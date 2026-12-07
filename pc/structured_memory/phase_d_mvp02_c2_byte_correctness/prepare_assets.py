#!/usr/bin/env python3
"""Prepare only the frozen private R2 A fixtures and verify their identities."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

ROOT = Path(__file__).resolve().parent
EXPECTED_A = {
    "F00/memory_encoder_fp32.npy": "68040fa861377d2add7e7997cd6621b264a212d476d76d11aff33132314d60c2",
    "F00_memory_encoder_o0.npy": "1a307e99ca5106ac2f81030760b0c6c0c4f2c58b45d26a5cb9c861f8219b23a3",
    "events.json": "11eafe252c5a1e376ccc76f8d8914392495ae5e4d175a0fb733564db2fabf7bd",
}
EXPECTED_FIXTURES = {
    "a/source.bin": "02759f82fd2f9416439abdde4576ab97778e96c4d9fb4d4e379759e5540f1933",
    "a/stored.bin": "f10679a751071c540d91a1762967f90afb1c654b3fdf7df337d6065734ed8142",
    "a/blocks.bin": "8cdfd675951bb37327ee26fa39d1daf0ff7a64c736f7334724ed57a280ca946b",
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
    parser.add_argument("--output", type=Path, default=ROOT / ".assets")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        shutil.rmtree(out)
    (out / "a").mkdir(parents=True)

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

    manifest = {
        "schema": "phase-d-mvp02-c2-input-manifest/v1",
        "task_id": "urn:uuid:9d07a23e-e70a-45e9-8493-c1d7e2d85bd5",
        "definition_sha256": "fb401c40251582e8624a24c2b022840bebbe02da661076e009a8cca09ef31cd9",
        "base_commit": "1f789ada975d6c6f1f8dc36535f374df3b7c0459",
        "codex_review_commit": "bd884da5c4302541848142ccc078c3f1ec9c9acb",
        "a_commit": "a3f741cf1b903a383fb35b832ddfdb3e5c8abd80",
        "a_source": "unchanged R2 dog-agility F0/F7",
        "b_assets_used": False,
        "tensor_payload_published": False,
        "files": records,
        "generated_private_fixtures": [],
    }
    for relative, expected in EXPECTED_FIXTURES.items():
        path = out / relative
        actual = sha256(path)
        if actual != expected:
            raise RuntimeError(f"generated fixture identity mismatch: {relative}")
        manifest["generated_private_fixtures"].append({
            "name": relative, "bytes": path.stat().st_size, "sha256": actual})
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "input_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    suite = manifest["generated_private_fixtures"]
    (ROOT / ".build").mkdir(exist_ok=True)
    (ROOT / ".build/suite.json").write_text(json.dumps(suite, indent=2) + "\n", encoding="utf-8")
    print(f"MVP02C2_ASSETS_PASS A_source_files={len(records)} private_fixture_files={len(suite)} B=NOT_USED")


if __name__ == "__main__":
    main()
