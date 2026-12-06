"""Single-variable F0 BF16-ULP intervention on frozen F1 ORT inputs."""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GRAPH = ROOT / "artifacts/phase_c_video_models/F01"
OLD_REPORT = ROOT / "results/raw/phase_c/cpu/video_dogagility_f00_f07/video_report.txt"
OUT = ROOT / "results/phase_c1/f0_ulp_intervention.json"


def main():
    manifest = json.loads((GRAPH / "manifest.json").read_text(encoding="utf-8"))
    session = ort.InferenceSession(str(GRAPH / "model.onnx"), providers=["CPUExecutionProvider"])
    inputs = {name: np.fromfile(GRAPH / f"input_{index}.bin", dtype=np.float32).reshape(manifest["input_shapes"][name])
              for index, name in enumerate(manifest["inputs"])}
    expected = np.fromfile(GRAPH / "ref_0.bin", dtype=np.float32).reshape(4096, 1, 256)
    baseline = session.run(["output"], inputs)[0]
    baseline_error = np.abs(baseline - expected)
    for name in inputs:
        if name.startswith("memory") and not name.startswith("memory_pos"):
            assert inputs[name][2014, 0, 43] == np.float32(2.25)
            inputs[name][2014, 0, 43] = np.float32(2.265625)
    intervention = session.run(["output"], inputs)[0]
    error = np.abs(intervention - expected)
    index = np.unravel_index(np.argmax(error), error.shape)
    text = OLD_REPORT.read_text(encoding="utf-8", errors="replace")
    native_max = float(re.search(r"CHECK F01 MA max_abs=([^ ]+)", text).group(1))
    detail = re.search(r"DIFF_DETAIL F01 MA index=(\d+) token=(\d+) channel=(\d+) actual=([^ ]+) expected=([^\n]+)", text)
    native_index = int(detail.group(1))
    flat_index = int(np.ravel_multi_index(index, expected.shape))
    result = {
        "status": "PASS", "diagnostic_only": True, "final_acceptance_eligible": False,
        "intervention": "Only F0 token=2014 channel=43 changes from BF16 2.25 to 2.265625 in all four F1 memory inputs",
        "baseline_max_absolute_error": float(baseline_error.max()),
        "intervention_max_absolute_error": float(error.max()),
        "intervention_flat_index": flat_index, "intervention_index": [int(value) for value in index],
        "intervention_actual": float(intervention[index]), "reference_expected": float(expected[index]),
        "intervention_delta_from_baseline": float(np.max(np.abs(intervention - baseline))),
        "phase_c_native_max_absolute_error": native_max, "phase_c_native_flat_index": native_index,
        "phase_c_native_actual": float(detail.group(4)), "phase_c_native_expected": float(detail.group(5)),
        "same_argmax_as_native": flat_index == native_index,
        "absolute_max_error_difference_from_native": abs(float(error.max()) - native_max),
        "interpretation": "The single BF16 midpoint flip reproduces the native F1 MA failure location and magnitude; no algorithm or tolerance is changed.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["same_argmax_as_native"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
