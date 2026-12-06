"""Audit the frozen all-E0 versus Phase C causal reference stages."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / "artifacts/phase_c_video/reference"
E0 = ROOT / "artifacts/phase_c1_video/e0_reference"
OUT = ROOT / "results/phase_c1/reference_consistency.json"


def compare(path_a, path_b):
    a = np.load(path_a, allow_pickle=False)
    b = np.load(path_b, allow_pickle=False)
    return {"shape": list(a.shape), "bitwise_equal": bool(np.array_equal(a, b)),
            "max_absolute_error": float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))}


def main():
    records = []
    for frame in range(8):
        fn = f"F{frame:02d}"
        names = ["mask_logits.npy", "object_score_logits.npy", "memory_encoder_fp32.npy"]
        if frame:
            names += ["curr.npy", "curr_pos.npy", "memory.npy", "memory_pos.npy", "output.npy"]
        tensors = {}
        for name in names:
            a = E0 / fn / name
            b = OLD / fn / name
            if a.is_file() and b.is_file():
                tensors[name] = compare(a, b)
        causal = compare(E0 / f"{fn}_memory_encoder_o0.npy", OLD / f"{fn}_memory_encoder_o0.npy")
        records.append({"frame": frame, "tensors": tensors, "causal_bf16_bank": causal})
    events = json.loads((E0 / "events.json").read_text(encoding="utf-8"))
    common_ok = all(row["causal_bf16_bank"]["bitwise_equal"] for row in records[:7])
    common_ok = common_ok and all(item["bitwise_equal"] for row in records[:7] for item in row["tensors"].values())
    f7_pre_ma_ok = all(records[7]["tensors"][name]["bitwise_equal"]
                       for name in ("curr.npy", "curr_pos.npy", "memory.npy", "memory_pos.npy"))
    result = {
        "status": "PASS" if common_ok and f7_pre_ma_ok and all(event.get("original_path") is True for event in events) else "FAIL",
        "frames": records, "f0_f6_all_common_tensors_bitwise_equal": common_ok,
        "f7_pre_ma_inputs_bitwise_equal": f7_pre_ma_ok,
        "f7_ma_and_downstream_expected_to_differ": True,
        "e0_event_count": len(events), "e0_all_events_original_path": all(event.get("original_path") is True for event in events),
        "interpretation": "F1-F6 are the same E0 causal stages in both references; F7 C0 is the required original-path control.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "frames"}, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
