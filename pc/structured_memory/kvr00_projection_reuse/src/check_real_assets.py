"""Small offline checks on existing native F1-F7 assets and a real PC replay trace."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from onnx_lite import load_graph, tensor_array

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ATOL = RTOL = 1e-4
CONDITION_TOKENS = 4096
CHANNELS = 64


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metrics(candidate: np.ndarray, reference: np.ndarray) -> dict:
    candidate = np.asarray(candidate, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    if candidate.shape != reference.shape:
        raise RuntimeError(f"Shape mismatch: {candidate.shape} != {reference.shape}")
    delta = np.abs(candidate - reference)
    tolerance = ATOL + RTOL * np.abs(reference)
    candidate_bytes = np.ascontiguousarray(candidate).tobytes()
    reference_bytes = np.ascontiguousarray(reference).tobytes()
    return {
        "shape": "x".join(map(str, candidate.shape)),
        "elements": int(candidate.size),
        "max_absolute_error": float(delta.max()) if delta.size else 0.0,
        "relative_l2": float(np.linalg.norm(candidate - reference) / (np.linalg.norm(reference) + 1e-30)),
        "violations": int(np.count_nonzero(delta > tolerance)),
        "nonfinite": int(np.count_nonzero(~np.isfinite(candidate))),
        "byte_equal": candidate_bytes == reference_bytes,
        "candidate_sha256": sha(candidate_bytes),
        "reference_sha256": sha(reference_bytes),
        "pass": bool(np.count_nonzero(delta > tolerance) == 0 and np.isfinite(candidate).all()),
    }


def rotate_real(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    pairs = x.astype(np.float32).reshape(*x.shape[:-1], -1, 2)
    x0, x1 = pairs[..., 0], pairs[..., 1]
    return np.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), axis=-1).reshape(x.shape).astype(np.float32)


def native_checks(native_dir: Path) -> tuple[list[dict], dict]:
    rows = []
    references = {}
    for kind, suffix in (("feature", "build_memory"), ("position", "build_memory_pos")):
        reference = None
        for frame in range(1, 8):
            for layer in range(4):
                path = native_dir / f"diag_F{frame:02d}_{suffix}{layer}.bin"
                data = path.read_bytes()[:CONDITION_TOKENS * CHANNELS * 4]
                if len(data) != CONDITION_TOKENS * CHANNELS * 4:
                    raise RuntimeError(f"Truncated conditioning region: {path.name}")
                if reference is None:
                    reference = data
                references[(kind, frame, layer)] = data
                rows.append({
                    "check": f"native_{kind}_condition_across_frames_layers",
                    "frame": frame, "layer": layer, "bytes": len(data),
                    "different_bytes": sum(a != b for a, b in zip(data, reference)),
                    "sha256": sha(data), "pass": data == reference,
                })
        references[f"{kind}_global"] = reference
    bank = np.fromfile(native_dir / "diag_F00_memory_bank.bin", dtype="<f4").reshape(1, 64, 64, 64)
    bank_tokens = np.ascontiguousarray(bank.transpose(0, 2, 3, 1).reshape(4096, 64)).tobytes()
    feature_reference = references["feature_global"]
    rows.append({
        "check": "native_f00_bank_nchw_equals_condition_feature_tokens",
        "frame": 0, "layer": "all", "bytes": len(bank_tokens),
        "different_bytes": sum(a != b for a, b in zip(bank_tokens, feature_reference)),
        "sha256": sha(bank_tokens), "pass": bank_tokens == feature_reference,
    })
    spatial = np.fromfile(native_dir / "diag_const_maskmem_pos_token.bin", dtype="<f4").reshape(4096, 64)
    temporal = np.fromfile(native_dir / "diag_const_maskmem_tpos_enc.bin", dtype="<f4").reshape(7, 64)
    position = np.ascontiguousarray(spatial + temporal[6]).tobytes()
    position_reference = references["position_global"]
    rows.append({
        "check": "native_spatial_plus_tpos6_equals_condition_position",
        "frame": "all", "layer": "all", "bytes": len(position),
        "different_bytes": sum(a != b for a, b in zip(position, position_reference)),
        "sha256": sha(position), "pass": position == position_reference,
    })
    return rows, {
        "native_frame_coverage": "F1-F7",
        "native_layer_coverage": 4,
        "native_checks": len(rows),
        "native_all_byte_equal": all(row["pass"] for row in rows),
        "condition_feature_sha256": sha(feature_reference),
        "condition_position_sha256": sha(position_reference),
    }


def rope_constants(graph: dict) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    candidates = []
    for node in graph["nodes"]:
        for constant in node["constants"]:
            tensor = constant["tensor"]
            if tensor["dims"] != [28672, 128] or tensor["data_type"] != 1:
                continue
            array = tensor_array(tensor)
            candidates.append((node["outputs"][0], array))
    if len(candidates) != 2:
        raise RuntimeError(f"Expected two full RoPE tables, found {len(candidates)}")
    cos_pair = next((item for item in candidates if item[1][0, 0] == 1.0 and item[1][0, 1] == 1.0), None)
    sin_pair = next((item for item in candidates if item[1][0, 0] == 0.0 and item[1][0, 1] == 0.0), None)
    if cos_pair is None or sin_pair is None or cos_pair[0] == sin_pair[0]:
        raise RuntimeError("Could not identify cosine/sine tables")
    identities = [
        {"role": "cos", "value_name": cos_pair[0], "shape": [28672, 128], "sha256": sha(cos_pair[1].tobytes())},
        {"role": "sin", "value_name": sin_pair[0], "shape": [28672, 128], "sha256": sha(sin_pair[1].tobytes())},
    ]
    return cos_pair[1], sin_pair[1], identities


def pc_checks(trace_dir: Path, onnx: Path) -> tuple[list[dict], dict]:
    graph = load_graph(onnx)
    cos, sin, rope_identities = rope_constants(graph)
    memory = np.load(trace_dir / "tensors/ma_input/memory.npy", allow_pickle=False).astype(np.float32)
    memory_pos = np.load(trace_dir / "tensors/ma_input/memory_pos.npy", allow_pickle=False).astype(np.float32)
    condition_v = memory[:4096, 0, :]
    condition_k = (memory[:4096] + memory_pos[:4096])[:, 0, :]
    rows = []
    for layer in range(4):
        prefix = f"ma.layers.{layer}.cross_attn_image"
        k_weight = tensor_array(graph["initializers"][f"{prefix}.k_proj.weight"])
        k_bias = tensor_array(graph["initializers"][f"{prefix}.k_proj.bias"])
        v_weight = tensor_array(graph["initializers"][f"{prefix}.v_proj.weight"])
        v_bias = tensor_array(graph["initializers"][f"{prefix}.v_proj.bias"])
        if k_weight.shape != (256, 64) or v_weight.shape != (256, 64):
            raise RuntimeError("Unexpected K/V projection shape")
        k_projected = (condition_k @ k_weight.T + k_bias).reshape(1, 1, 4096, 256).astype(np.float32)
        k_post = rotate_real(k_projected, cos[:4096], sin[:4096])
        v_projected = (condition_v @ v_weight.T + v_bias).reshape(1, 1, 4096, 256).astype(np.float32)
        layer_dir = trace_dir / f"tensors/layer{layer}"
        e0_k = np.load(layer_dir / "e0_k_post_rope.npy", allow_pickle=False)[:, :, :4096]
        e0_v = np.load(layer_dir / "e0_v_projected.npy", allow_pickle=False)[:, :, :4096]
        u50_k = np.load(layer_dir / "u50_k_post_rope.npy", allow_pickle=False)[:, :, :2048]
        u50_v = np.load(layer_dir / "u50_v_projected.npy", allow_pickle=False)[:, :, :2048]
        token_ids = np.load(layer_dir / "condition_token_ids.npy", allow_pickle=False).astype(np.int64)
        if token_ids.shape != (2048,):
            raise RuntimeError("U50 condition token contract mismatch")
        comparisons = (
            ("numpy_condition_cache_vs_real_e0_k_post_rope", k_post, e0_k),
            ("numpy_condition_cache_vs_real_e0_v_projected", v_projected, e0_v),
            ("real_e0_gather_vs_real_u50_k_post_rope", e0_k[:, :, token_ids], u50_k),
            ("real_e0_gather_vs_real_u50_v_projected", e0_v[:, :, token_ids], u50_v),
        )
        for check, candidate, reference in comparisons:
            rows.append({"check": check, "layer": layer, "atol": ATOL, "rtol": RTOL, **metrics(candidate, reference)})
    return rows, {
        "pc_case": "development_dogagility_f07_o0",
        "pc_checks": len(rows),
        "pc_all_within_existing_tolerance": all(row["pass"] for row in rows),
        "pc_all_byte_equal": all(row["byte_equal"] for row in rows),
        "pc_model_sha256": graph["model_sha256"],
        "rope_tables": rope_identities,
        "tolerance": {"atol": ATOL, "rtol": RTOL},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    native_rows, native_summary = native_checks(args.native_dir)
    pc_rows, pc_summary = pc_checks(args.trace_dir, args.onnx)
    write_csv(args.output / "native_condition_invariance.csv", native_rows)
    write_csv(args.output / "pc_projection_reuse_checks.csv", pc_rows)
    summary = {
        "schema": "kvr00-offline-real-asset-checks/v1",
        **native_summary,
        **pc_summary,
        "status": "PASS" if native_summary["native_all_byte_equal"] and pc_summary["pc_all_within_existing_tolerance"] else "FAIL",
        "new_video_or_device_execution": False,
        "raw_tensors_published": False,
        "note": "Byte equality and tolerance are reported separately; PC numerical equality is not claimed to be bitwise.",
    }
    (args.output / "offline_check_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
