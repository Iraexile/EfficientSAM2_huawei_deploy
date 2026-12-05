"""Independent ONNX Runtime FP32 validation of every exported Track B graph."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "artifacts/track_b/models"
OUTPUT = ROOT / "results/validation/hardware/onnx_validation.csv"


def main():
    rows = []
    for case in sorted(MODELS.iterdir()):
        if not (case / "model.onnx").is_file(): continue
        names = json.loads((case / "input_names.json").read_text(encoding="utf-8"))
        session = ort.InferenceSession(str(case / "model.onnx"), providers=["CPUExecutionProvider"])
        inputs = {}
        for index, name in enumerate(names):
            meta = session.get_inputs()[index]
            shape = [int(v) for v in meta.shape]
            inputs[name] = np.fromfile(case / f"input_{index}.bin", dtype=np.float32).reshape(shape)
        got = session.run(None, inputs)[0]
        ref = np.fromfile(case / "ref_output_0.bin", dtype=np.float32).reshape(got.shape)
        delta = np.abs(got - ref)
        violations = int(np.count_nonzero(delta > 1e-4 + 1e-4 * np.abs(ref)))
        row = {"case_id": case.name, "provider": "CPUExecutionProvider", "precision": "FP32",
               "shape": json.dumps(list(got.shape), separators=(",", ":")),
               "max_abs": float(delta.max()), "relative_l2": float(np.linalg.norm(got-ref)/(np.linalg.norm(ref)+1e-30)),
               "violations": violations, "elements": ref.size, "nonfinite": int(np.count_nonzero(~np.isfinite(got))),
               "status": "PASS" if violations == 0 and np.isfinite(got).all() else "FAIL"}
        rows.append(row); print(row, flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n"); writer.writeheader(); writer.writerows(rows)


if __name__ == "__main__": main()
