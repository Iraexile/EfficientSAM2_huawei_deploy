"""Read existing Phase C.2 R2 assets and feed ephemeral binary fixtures to C++ tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def run(executable: Path, reference: Path) -> dict:
    source_path = reference / "F00" / "memory_encoder_fp32.npy"
    stored_path = reference / "F00_memory_encoder_o0.npy"
    events_path = reference / "events.json"
    source = np.load(source_path, allow_pickle=False)
    stored = np.load(stored_path, allow_pickle=False)
    if source.shape != (1, 64, 64, 64) or stored.shape != source.shape:
        raise ValueError("expected matching [1,64,64,64] F0 arrays")
    if source.dtype != np.float32 or stored.dtype != np.float32:
        raise ValueError("expected FP32 F0 arrays")
    events = json.loads(events_path.read_text(encoding="utf-8"))
    selections = {int(e["layer"]): e["block_ids"] for e in events
                  if int(e.get("frame", -1)) == 7}
    if set(selections) != set(range(4)):
        raise ValueError("expected F7 Block IDs for four layers")
    ids = np.asarray([selections[layer] for layer in range(4)], dtype="<i4")
    if ids.shape != (4, 128):
        raise ValueError("expected 4x128 Block IDs")

    synthetic = subprocess.run([str(executable)], capture_output=True, text=True, check=True)
    with tempfile.TemporaryDirectory(prefix="mvp02a_pc_") as temp:
        fixture = Path(temp)
        np.asarray(source, dtype="<f4", order="C").tofile(fixture / "source.bin")
        np.asarray(stored, dtype="<f4", order="C").tofile(fixture / "stored.bin")
        ids.tofile(fixture / "blocks.bin")
        actual = subprocess.run([str(executable), str(fixture)],
                                capture_output=True, text=True, check=True)
    synthetic_result = json.loads(synthetic.stdout)
    actual_result = json.loads(actual.stdout)
    if synthetic_result["status"] != "PASS" or actual_result["status"] != "PASS":
        raise AssertionError("C++ validation did not pass")
    return {
        "status": "PASS",
        "scope": "PC-only F0 storage and existing R2 F7 selections",
        "baseline_commit": "f90cda717d4eafdda9bf111e836a4f9cdbd51a59",
        "mvp01_reference_commit": "7fe3fccdd50cd5f504d3cc366c280a61313df01b",
        "reference_sha256": {
            "F00/memory_encoder_fp32.npy": digest(source_path),
            "F00_memory_encoder_o0.npy": digest(stored_path),
            "events.json": digest(events_path),
        },
        "source_shape": list(source.shape),
        "source_dtype": str(source.dtype),
        "selection_shape": list(ids.shape),
        "synthetic": synthetic_result,
        "real_f7": actual_result,
        "device_run": False,
        "model_inference": False,
        "performance_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.executable.resolve(), args.reference_dir.resolve())
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
