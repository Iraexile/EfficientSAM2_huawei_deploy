"""Compare PyTorch, ORT and MSL Memory Encoder on identical frozen inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from analyze_phase_c1 import bf16_round, float_stats, midpoint_distance, midpoint_value
from export_b1 import sha256

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]


def bits(value):
    return f"{int(np.asarray(value, dtype=np.float32).view(np.uint32)):08x}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="video_c1_c0_frozen_memory_inputs")
    args = parser.parse_args()
    raw_dir = ROOT / "results/raw/phase_c/cpu" / args.suite
    bundle = ROOT / "artifacts/phase_c1_bundles" / args.suite
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if manifest["diagnostic_injection"] != "frozen-memory-inputs" or manifest["final_acceptance_eligible"]:
        raise RuntimeError("This analysis requires the non-acceptance frozen-input diagnostic suite")
    ref = ROOT / ("artifacts/phase_c1_video/e0_reference" if manifest["mode"] == "C0"
                  else "artifacts/phase_c_video/reference")
    records = []
    for frame in range(8):
        fn = f"F{frame:02d}"
        source = ref / fn
        expected = np.load(source / "memory_encoder_fp32.npy", allow_pickle=False)
        mask = np.load(source / "mask_logits.npy", allow_pickle=False)
        score = np.load(source / "object_score_logits.npy", allow_pickle=False)
        inputs_dir = bundle / "inputs" / fn
        pix = np.fromfile(inputs_dir / "diag_pix_feat.bin", dtype=np.float32).reshape(1, 256, 64, 64)
        diag_mask = np.fromfile(inputs_dir / "diag_mask.bin", dtype=np.float32).reshape(mask.shape)
        diag_score = np.fromfile(inputs_dir / "diag_score.bin", dtype=np.float32).reshape(score.shape)
        if not (np.array_equal(diag_mask, mask) and np.array_equal(diag_score, score)):
            raise RuntimeError(f"{fn} diagnostic inputs differ from PyTorch reference inputs")
        if frame > 0:
            curr = np.load(source / "curr.npy", allow_pickle=False)
            reference_pix = np.ascontiguousarray(curr[:, 0, :].T.reshape(1, 256, 64, 64))
        else:
            reference_pix = np.load(source / "fpn2.npy", allow_pickle=False)
        if not np.array_equal(pix, reference_pix):
            raise RuntimeError(f"{fn} pix_feat differs from PyTorch reference input")
        model = WORKSPACE / f"pc/outputs/onnx/memenc_{'binarize' if frame == 0 else 'sigmoid'}.onnx"
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        ort_value = session.run(["maskmem_features"], {
            "pix_feat": pix, "pred_masks_high_res": diag_mask, "object_score_logits": diag_score,
        })[0]
        native = np.fromfile(raw_dir / f"diag_{fn}_frozen_memory_encoder.bin", dtype=np.float32).reshape(expected.shape)
        bank_expected = np.load(ref / f"{fn}_memory_encoder_o0.npy", allow_pickle=False)
        banks = {"pytorch": bf16_round(expected), "ort": bf16_round(ort_value), "mindspore_lite": bf16_round(native)}
        bit_differences = {
            "ort_vs_pytorch": int(np.count_nonzero(banks["ort"].view(np.uint32) != banks["pytorch"].view(np.uint32))),
            "msl_vs_pytorch": int(np.count_nonzero(banks["mindspore_lite"].view(np.uint32) != banks["pytorch"].view(np.uint32))),
            "msl_vs_ort": int(np.count_nonzero(banks["mindspore_lite"].view(np.uint32) != banks["ort"].view(np.uint32))),
        }
        records.append({
            "frame": frame, "identical_inputs_verified": True,
            "input_sha256": {name: sha256(inputs_dir / f"diag_{name}.bin")
                             for name in ("pix_feat", "mask", "score")},
            "onnx_sha256": sha256(model),
            "ort_vs_pytorch_fp32": float_stats(ort_value, expected),
            "msl_vs_pytorch_fp32": float_stats(native, expected),
            "msl_vs_ort_fp32": float_stats(native, ort_value),
            "msl_native_causal_vs_frozen_same_input": float_stats(
                np.fromfile(raw_dir / f"diag_{fn}_memory_encoder.bin", dtype=np.float32).reshape(expected.shape), native),
            "bank_bit_differences": bit_differences,
            "causal_bank_exact": {name: bool(np.array_equal(value, bank_expected)) for name, value in banks.items()},
        })
    special = None
    if (raw_dir / "diag_F00_frozen_memory_encoder.bin").is_file():
        expected = np.load(ref / "F00/memory_encoder_fp32.npy", allow_pickle=False)
        native = np.fromfile(raw_dir / "diag_F00_frozen_memory_encoder.bin", dtype=np.float32).reshape(expected.shape)
        ort_session = ort.InferenceSession(str(WORKSPACE / "pc/outputs/onnx/memenc_binarize.onnx"),
                                           providers=["CPUExecutionProvider"])
        pix = np.fromfile(bundle / "inputs/F00/diag_pix_feat.bin", dtype=np.float32).reshape(1, 256, 64, 64)
        mask = np.fromfile(bundle / "inputs/F00/diag_mask.bin", dtype=np.float32).reshape(1, 1, 1024, 1024)
        score_npy = np.load(ref / "F00/object_score_logits.npy", allow_pickle=False)
        score = np.fromfile(bundle / "inputs/F00/diag_score.bin", dtype=np.float32).reshape(score_npy.shape)
        ort_value = ort_session.run(["maskmem_features"], {
            "pix_feat": pix, "pred_masks_high_res": mask, "object_score_logits": score,
        })[0]
        index = (0, 43, 31, 30)
        causal_native = np.fromfile(raw_dir / "diag_F00_memory_encoder.bin", dtype=np.float32).reshape(expected.shape)
        causal_pix = np.fromfile(raw_dir / "diag_F00_causal_pix_feat.bin", dtype=np.float32).reshape(pix.shape)
        causal_mask = np.fromfile(raw_dir / "diag_F00_causal_mask.bin", dtype=np.float32).reshape(mask.shape)
        causal_score = np.fromfile(raw_dir / "diag_F00_causal_score.bin", dtype=np.float32).reshape(score.shape)
        ort_causal = ort_session.run(["maskmem_features"], {
            "pix_feat": causal_pix, "pred_masks_high_res": causal_mask, "object_score_logits": causal_score,
        })[0]
        special = {"index_nchw": list(index), "token": 2014, "channel": 43,
                   "absolute_midpoint_distance": float(midpoint_distance(expected)[index]),
                   "pytorch_signed_midpoint_distance": float(np.abs(expected.astype(np.float64))[index] - midpoint_value(expected)[index]),
                   "values": {name: {"raw": float(value[index]), "raw_bits": bits(value[index]),
                                     "bf16": float(bf16_round(value)[index]), "bf16_bits": bits(bf16_round(value)[index])}
                              for name, value in (("pytorch_frozen_input", expected), ("ort_frozen_input", ort_value),
                                                  ("msl_frozen_input", native), ("ort_native_causal_input", ort_causal),
                                                  ("msl_native_causal_input", causal_native))},
                   "native_causal_input_vs_frozen_reference": {
                       "pix_feat": float_stats(causal_pix, pix), "mask": float_stats(causal_mask, mask),
                       "score": float_stats(causal_score, score)},
                   "native_causal_msl_vs_ort_same_actual_input": float_stats(causal_native, ort_causal),
                   "native_causal_msl_vs_frozen_input_msl": float_stats(causal_native, native),
                   "native_causal_ort_vs_frozen_input_ort": float_stats(ort_causal, ort_value)}
    result = {"status": "PASS", "suite": args.suite, "diagnostic_only": True,
              "final_acceptance_eligible": False, "causal_state_modified": False,
              "records": records, "f0_midpoint_element": special}
    output = ROOT / "results/phase_c1/frozen_same_input_memory_encoder.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "output": str(output.relative_to(ROOT)),
                      "bank_differences": [row["bank_bit_differences"] for row in records],
                      "f0_midpoint_element": special}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
