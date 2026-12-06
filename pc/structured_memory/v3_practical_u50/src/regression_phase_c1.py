"""Offline regression checks for Phase C.1 diagnostic-only changes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from analyze_phase_c1 import bf16_round, midpoint_distance, midpoint_value
from phase_c_video_graph import canonical_ascending, video_output_names

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def main():
    value = np.array([2.2578022480010986], dtype=np.float32)
    midpoint = float(midpoint_value(value)[0])
    signed = float(np.abs(value.astype(np.float64))[0] - midpoint_value(value)[0])
    checks = {
        "bf16_rne_below_midpoint": float(bf16_round(value)[0]) == 2.25,
        "bf16_midpoint_value": np.isclose(midpoint, 2.2578125),
        "signed_midpoint_distance": np.isclose(signed, -1.0251998901367188e-05),
        "absolute_midpoint_distance": np.isclose(float(midpoint_distance(value)[0]), abs(signed)),
        "c0_default_output_contract": video_output_names("C0", True) ==
                                      ["output"] + [f"smr_token_ids{layer}" for layer in range(4)],
        "c2_default_output_contract": video_output_names("C2", True) ==
                                      ["output"] + [f"block_ids{layer}" for layer in range(4)] +
                                      [f"smr_token_ids{layer}" for layer in range(4)],
        "mass_outputs_are_opt_in": video_output_names("C2", True, False) != video_output_names("C2", True, True),
        "canonical_ids_ascending": torch.equal(canonical_ascending(torch.tensor([9, 2, 5, 1])),
                                               torch.tensor([1, 2, 5, 9])),
    }
    protocol = json.loads((ROOT / "configs/phase_c1_protocol.json").read_text(encoding="utf-8"))
    checks["diagnostic_injection_forbidden_in_final_acceptance"] = \
        protocol["controls"]["diagnostic_injection_forbidden_in_final_acceptance"]
    checks["frozen_tolerance"] = protocol["float_atol"] == protocol["float_rtol"] == 1e-4
    checks = {key: bool(value) for key, value in checks.items()}
    result = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
              "formal_phase_c_graph_modified": False,
              "note": "Only the separate video diagnostic graph has optional mass outputs; default output contracts remain unchanged."}
    output = ROOT / "results/phase_c1/regression_checks.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
