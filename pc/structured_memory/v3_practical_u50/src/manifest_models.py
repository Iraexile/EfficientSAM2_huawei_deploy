"""Hash converted real-replay models and exact binary inputs without committing large tensors."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "artifacts/models"
OUT = ROOT / "results/model_manifest.csv"
CASES = ["development_dogagility_f07_o0", "bike_f07_o0", "blackswan_f25_o0", "dogsjump_f33_o2", "cows_f52_o0"]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def aggregate(paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode()); digest.update(b"\0"); digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


rows = []
for case in CASES:
    export_path = MODELS / case / "export_manifest.json"
    export = json.loads(export_path.read_text(encoding="utf-8"))
    if export["status"] != "PASS":
        raise RuntimeError(f"Export not PASS: {case}")
    for mode in ("A0", "A1", "A2", "A3"):
        directory = MODELS / case / mode
        inputs = sorted(directory.glob("input_*.bin"), key=lambda p: int(p.stem.split("_")[1]))
        alternate = sorted(directory.glob("alternate_input_*.bin"), key=lambda p: int(p.stem.split("_")[2]))
        conversion_log = ROOT / "artifacts/conversion_logs" / f"{case}_{mode}_model.log"
        rows.append({"case_id": case, "mode": mode,
                     "onnx_bytes": directory.joinpath("model.onnx").stat().st_size,
                     "onnx_sha256": sha256(directory / "model.onnx"),
                     "ms_bytes": directory.joinpath("model.ms").stat().st_size,
                     "ms_sha256": sha256(directory / "model.ms"),
                     "input_count": len(inputs), "input_aggregate_sha256": aggregate(inputs),
                     "reference_sha256": sha256(directory / "ref_output_0.bin"),
                     "case_sha256": sha256(directory / "case.txt"),
                     "alternate_input_count": len(alternate),
                     "alternate_input_aggregate_sha256": aggregate(alternate) if alternate else "",
                     "alternate_reference_sha256": sha256(directory / "alternate_ref_output_0.bin") if alternate else "",
                     "conversion_log_sha256": sha256(conversion_log),
                     "export_manifest_sha256": sha256(export_path)})
fields = list(rows[0])
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n"); writer.writeheader(); writer.writerows(rows)
print(f"MODEL_MANIFEST_PASS rows={len(rows)} output={OUT}")
