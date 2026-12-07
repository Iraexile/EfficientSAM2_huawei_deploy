#!/usr/bin/env python3
"""Create a new-run F0-F7 hardlinked bundle from the frozen private M2 assets."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
BASE_COMMIT = "f90cda717d4eafdda9bf111e836a4f9cdbd51a59"
TASK_ID = "urn:uuid:ce341dc8-6192-4c78-a995-b1c2a2e7c04d"
DEFINITION_SHA256 = "2d69a445bd7f08cf0a608de66ff5ba315921c56aab9415901b6714ccb3e48411"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def link(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-bundle", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if not args.run_id.startswith("MVP03A1_") or not args.run_id.replace("_", "").replace("-", "").isalnum():
        raise RuntimeError("Invalid new capture Run ID")
    source = args.source_bundle.resolve()
    old = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if old.get("run_id") != "M2" or old.get("sequence") != "dog-agility" or old.get("reference_injection") is not False:
        raise RuntimeError("Source bundle is not the frozen reference-free dog-agility M2 bundle")
    if (ROOT / ".assets").exists() or (ROOT / ".build/suites.json").exists():
        raise RuntimeError("Capture assets already exist; refusing to overwrite")
    suite = args.run_id.lower()
    output = ROOT / ".assets" / suite
    records = []

    def add(relative: str) -> None:
        src = source / relative
        if not src.is_file():
            raise RuntimeError(f"Missing frozen input: {relative}")
        if "inject_" in src.name or "frozen_" in src.name:
            raise RuntimeError(f"Reference injection is forbidden: {relative}")
        dst = output / relative
        link(src, dst)
        records.append({"path": relative, "bytes": src.stat().st_size, "sha256": sha256(src)})

    for frame in range(8):
        fn = f"F{frame:02d}"
        for path in sorted((source / "inputs" / fn).glob("*")):
            if path.is_file():
                add(str(path.relative_to(source)).replace("\\", "/"))
    shared = ["image_encoder.ms", "samheads_track.ms", "memenc_binarize.ms", "memenc_sigmoid.ms",
              "mask_prompt.ms", "no_obj_ptr.bin", "const_maskmem_tpos_enc.bin",
              "const_obj_ptr_tpos_proj_w.bin", "const_obj_ptr_tpos_proj_b.bin", "maskmem_pos_enc.bin"]
    for name in shared:
        add("models/" + name)
    for frame in range(1, 8):
        fn = f"F{frame:02d}"
        add(f"models/{fn}.ms")
        for path in sorted((source / "models" / fn).glob("*")):
            if path.is_file():
                add(str(path.relative_to(source)).replace("\\", "/"))
    for name, value in [("native_mode.txt", "C2\n"), ("native_frames.txt", "8\n"),
                        ("native_online_start.txt", "7\n"),
                        ("mvp03_a1_capture.txt", "phase-d-mvp03-a1-same-run-capture-v1\n")]:
        path = output / "models" / name
        path.write_text(value, encoding="ascii", newline="\n")
        records.append({"path": f"models/{name}", "bytes": path.stat().st_size, "sha256": sha256(path)})
    created = datetime.now(timezone.utc).isoformat()
    manifest = {
        "schema": "phase-d-mvp03-a1-capture-input/v1", "task_id": TASK_ID,
        "definition_sha256": DEFINITION_SHA256, "base_commit": BASE_COMMIT,
        "run_id": args.run_id, "suite": suite, "created_at": created,
        "sequence": "dog-agility", "frames": "F0-F7", "frame_count": 8,
        "online_start_frame": 7, "mode": "C2", "algorithm": "U50-S64-P1",
        "threads": 4, "backend": "MindSpore Lite CPU FP32", "b2_enabled": False,
        "reference_injection": False, "reference_writeback": False,
        "frozen_block_ids": False, "frozen_followup_memory": False,
        "source_bundle_run_id": "M2", "source_bundle_manifest_sha256": sha256(source / "manifest.json"),
        "source_role": "frozen model/input/diagnostic-golden provenance only; no old output Tensor imported as new evidence",
        "new_run_outputs_required": True, "files": records,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    cache_tag = sha256(output / "manifest.json")
    build = ROOT / ".build"
    build.mkdir(parents=True, exist_ok=True)
    (build / "run.json").write_text(json.dumps({"run_id": args.run_id, "suite": suite,
        "created_at": created, "cache_tag": cache_tag}, indent=2) + "\n", encoding="utf-8", newline="\n")
    job = {"suite": suite, "kind": "mvp03_a1_capture", "threads": 4, "cache_tag": cache_tag,
           "files": [{"path": item["path"], "bytes": item["bytes"]} for item in records]}
    (build / "suites.json").write_text(json.dumps([job], indent=2) + "\n", encoding="utf-8", newline="\n")
    public = {key: value for key, value in manifest.items() if key != "files"}
    public["input_file_count"] = len(records)
    public["input_bytes"] = sum(item["bytes"] for item in records)
    public["input_files_sha256"] = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "input_provenance.json").write_text(json.dumps(public, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"MVP03_A1_ASSETS_PASS run_id={args.run_id} files={len(records)} bytes={public['input_bytes']}")


if __name__ == "__main__":
    main()
