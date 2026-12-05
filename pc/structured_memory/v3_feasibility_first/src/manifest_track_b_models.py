"""Create a reusable manifest for the large, non-Git Track B model assets."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "artifacts/track_b/models"
OUT = ROOT / "results/validation/hardware/track_b_model_manifest.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""): digest.update(chunk)
    return digest.hexdigest()


def main():
    rows = []
    for case in sorted(p for p in MODELS.iterdir() if p.is_dir()):
        tensors = []
        for line in (case / "case.txt").read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if fields and fields[0] == "tensor":
                tensors.append({"key": fields[1], "dtype": fields[2], "shape": [int(v) for v in fields[4:4+int(fields[3])]], "file": fields[4+int(fields[3])]})
        row = {"case_id": case.name, "tensors_json": json.dumps(tensors, separators=(",", ":")),
               "input_names_sha256": sha256(case / "input_names.json"), "reference_sha256": sha256(case / "ref_output_0.bin")}
        for kind, name in (("onnx", "model.onnx"), ("mindspore", "model.ms"), ("npu_omc", "model_npu.omc")):
            path = case / name
            row[f"{kind}_bytes"] = path.stat().st_size if path.is_file() else 0
            row[f"{kind}_sha256"] = sha256(path) if path.is_file() else "NOT_AVAILABLE"
        rows.append(row)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n"); writer.writeheader(); writer.writerows(rows)
    export_manifest = MODELS / "manifest.json"
    if export_manifest.is_file():
        OUT.with_name("track_b_export_manifest.json").write_bytes(export_manifest.read_bytes())
    print(f"Manifested {len(rows)} cases: {OUT}")


if __name__ == "__main__": main()
