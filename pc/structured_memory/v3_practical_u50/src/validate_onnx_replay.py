"""Independent ONNX Runtime validation, including same-session dynamic IDs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "artifacts" / "models"
OUTPUT = ROOT / "results" / "onnx_validation"
ATOL = RTOL = 1e-4


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metrics(got: np.ndarray, ref: np.ndarray) -> dict:
    if got.shape != ref.shape:
        raise RuntimeError(f"Output Shape changed: {got.shape} != {ref.shape}")
    delta = np.abs(got - ref)
    violations = int(np.count_nonzero(delta > ATOL + RTOL * np.abs(ref)))
    nonfinite = int(np.count_nonzero(~np.isfinite(got)))
    return {
        "shape": json.dumps(list(got.shape), separators=(",", ":")),
        "max_absolute_error": float(delta.max()),
        "relative_l2": float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-30)),
        "violations": violations,
        "elements": ref.size,
        "nonfinite": nonfinite,
        "status": "PASS" if violations == 0 and nonfinite == 0 else "FAIL",
        "output_sha256": sha256_array(got),
        "reference_sha256": sha256_array(ref),
    }


def load_inputs(case: Path, meta: dict, alternate: bool = False) -> dict[str, np.ndarray]:
    prefix = "alternate_" if alternate else ""
    inputs = {}
    for index, name in enumerate(meta["input_names"]):
        path = case / f"{prefix}input_{index}.bin"
        array = np.fromfile(path, dtype=np.dtype(meta["input_dtypes"][name]))
        expected_size = int(np.prod(meta["input_shapes"][name])) if "input_shapes" in meta else None
        if expected_size is not None and array.size != expected_size:
            raise RuntimeError(f"Input size mismatch: {path}")
        inputs[name] = array
    session_shapes = meta.get("input_shapes")
    if session_shapes is not None:
        for name, shape in session_shapes.items():
            inputs[name] = inputs[name].reshape(shape)
    return inputs


def enrich_input_shapes(case: Path, record: dict, meta: dict) -> None:
    # Export manifest owns the immutable static Shape contract.
    meta["input_shapes"] = record["input_shapes"]


def validate_case(case_id: str) -> list[dict]:
    case_root = MODELS / case_id
    manifest = json.loads((case_root / "export_manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "PASS":
        raise RuntimeError(f"Export is not PASS: {case_id}")
    rows = []
    for record in manifest["records"]:
        case = case_root / record["mode"]
        meta = json.loads((case / "model_inputs.json").read_text(encoding="utf-8"))
        enrich_input_shapes(case, record, meta)
        if sha256_file(case / "model.onnx") != record["onnx_sha256"]:
            raise RuntimeError(f"ONNX hash mismatch: {case_id} {record['mode']}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(case / "model.onnx"), sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        inputs = load_inputs(case, meta)
        got = session.run(["output"], inputs)[0]
        ref = np.fromfile(case / "ref_output_0.bin", dtype=np.float32).reshape(got.shape)
        row = {
            "case_id": case_id, "mode": record["mode"], "graph": "model.onnx",
            "output": "output", "run": "primary", "provider": "CPUExecutionProvider",
            "precision": "FP32", "atol": ATOL, "rtol": RTOL,
            "same_session_as_primary": True,
            **metrics(got, ref),
        }
        rows.append(row)
        if record["mode"] == "A3":
            alternate = load_inputs(case, meta, alternate=True)
            alternate_got = session.run(["output"], alternate)[0]
            alternate_ref = np.fromfile(case / "alternate_ref_output_0.bin", dtype=np.float32).reshape(got.shape)
            alt_row = {
                "case_id": case_id, "mode": "A3", "graph": "model.onnx",
                "output": "output", "run": "alternate_legal_ids",
                "provider": "CPUExecutionProvider", "precision": "FP32",
                "atol": ATOL, "rtol": RTOL, "same_session_as_primary": True,
                "primary_and_alternate_outputs_differ": bool(not np.array_equal(got, alternate_got)),
                **metrics(alternate_got, alternate_ref),
            }
            rows.append(alt_row)
        diagnostic_path = case / "diagnostic.onnx"
        if diagnostic_path.is_file():
            diagnostic_session = ort.InferenceSession(
                str(diagnostic_path), sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            diagnostic_meta = json.loads((case / "diagnostic_manifest.json").read_text(encoding="utf-8"))
            outputs = diagnostic_session.run(None, inputs)
            if len(outputs) != len(diagnostic_meta["output_names"]):
                raise RuntimeError(f"Diagnostic output count mismatch: {case_id} {record['mode']}")
            for index, (name, output) in enumerate(zip(diagnostic_meta["output_names"], outputs)):
                reference = np.fromfile(case / f"diagnostic_ref_{index}.bin", dtype=np.float32).reshape(output.shape)
                rows.append({
                    "case_id": case_id, "mode": record["mode"], "graph": "diagnostic.onnx",
                    "output": name, "run": "primary", "provider": "CPUExecutionProvider",
                    "precision": "FP32", "atol": ATOL, "rtol": RTOL,
                    "same_session_as_primary": True,
                    **metrics(output, reference),
                })
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    args = parser.parse_args()
    rows = []
    for case_id in args.cases.split(","):
        rows.extend(validate_case(case_id))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "onnx_metrics.csv", rows)
    failures = [row for row in rows if row["status"] != "PASS"]
    dynamic_failures = [
        row for row in rows if row.get("run") == "alternate_legal_ids"
        and not row.get("primary_and_alternate_outputs_differ", False)
    ]
    summary = {
        "status": "PASS" if not failures and not dynamic_failures else "FAIL",
        "cases": args.cases.split(","),
        "rows": len(rows),
        "failures": failures,
        "dynamic_identity_failures": dynamic_failures,
        "max_absolute_error": max(row["max_absolute_error"] for row in rows),
        "max_relative_l2": max(row["relative_l2"] for row in rows),
        "strict_atol": ATOL,
        "strict_rtol": RTOL,
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
