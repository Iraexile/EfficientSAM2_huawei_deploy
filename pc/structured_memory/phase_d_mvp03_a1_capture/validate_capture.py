#!/usr/bin/env python3
"""Validate one new-run capture and publish only metadata, hashes and diagnostics."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE_COMMIT = "f90cda717d4eafdda9bf111e836a4f9cdbd51a59"
TASK_ID = "urn:uuid:ce341dc8-6192-4c78-a995-b1c2a2e7c04d"
DEFINITION_SHA256 = "2d69a445bd7f08cf0a608de66ff5ba315921c56aab9415901b6714ccb3e48411"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def expected_tokens(frame: int) -> int:
    feature = 4096
    if frame >= 2:
        feature += 4096  # recent frame
    if 3 <= frame <= 6:
        feature += (frame - 2) * 4096
    elif frame == 7:
        feature += 5 * 204
    return feature + 4 * frame  # object-pointer tokens


def main() -> None:
    run = json.loads((ROOT / ".build/run.json").read_text(encoding="utf-8"))
    suite = run["suite"]
    source = ROOT / ".assets" / suite
    result = ROOT / "results/local" / suite
    report = (result / "video_report.txt").read_text(encoding="utf-8", errors="replace")
    probe = (result / "probe.txt").read_text(encoding="utf-8", errors="replace")
    if (result / "app_error.txt").exists():
        raise RuntimeError((result / "app_error.txt").read_text(encoding="utf-8", errors="replace"))
    final = re.findall(r"PHASE_C2_VIDEO_PASS frames=8 diagnostic_failures=(\d+).*mode=C2 reference_injection=0 capture_a1=1 b2_enabled=0", report)
    if not final or "MVP03_A1_CAPTURE_EXIT=0" not in probe:
        raise RuntimeError("Native structural capture contract did not pass")
    frames = {}
    for match in re.finditer(r"^FRAME F(\d\d) bank=(\d+) fifo=(\d+)$", report, re.MULTILINE):
        frame, bank, fifo = map(int, match.groups())
        frames[frame] = {"bank": bank, "fifo": fifo}
    for frame in range(8):
        expected = {"bank": frame, "fifo": min(max(frame - 2, 0), 5)}
        if frames.get(frame) != expected:
            raise RuntimeError(f"Bank/FIFO mismatch F{frame:02d}: {frames.get(frame)} != {expected}")
    if frames[7] != {"bank": 7, "fifo": 5}:
        raise RuntimeError("F7 bank/FIFO gate failed")

    assets = []
    pointer_checks = []

    def add(name: str, shape: list[int], dtype: str, category: str, source_stage: str,
            frame: int | None = None, layer: int | None = None, finite: bool = True) -> Path:
        path = result / name
        if not path.is_file():
            raise RuntimeError(f"Missing new-run asset: {name}")
        item_size = np.dtype(dtype).itemsize
        count = int(np.prod(shape))
        expected_bytes = count * item_size
        if path.stat().st_size != expected_bytes:
            raise RuntimeError(f"Asset byte mismatch {name}: {path.stat().st_size} != {expected_bytes}")
        if finite and dtype == "float32":
            values = np.fromfile(path, dtype="<f4")
            bad = int(values.size - np.isfinite(values).sum())
            if bad:
                raise RuntimeError(f"Nonfinite new-run asset {name}: {bad}")
        assets.append({"path": "raw_assets/" + name, "run_id": run["run_id"],
                       "source": source_stage, "category": category, "frame": frame,
                       "layer": layer, "shape": shape, "dtype": dtype, "bytes": expected_bytes,
                       "sha256": sha256(path), "finite": finite if dtype == "float32" else None})
        return path

    for frame in range(8):
        fn = f"F{frame:02d}"
        add(f"diag_{fn}_memory_bank.bin", [1, 64, 64, 64], "float32", "actual_memory_bank",
            "new run MemoryEncoder maskmem_features followed by frozen BF16Round", frame)
        raw = add(f"diag_{fn}_raw_obj_ptr.bin", [1, 256], "float32", "raw_object_pointer",
                  "new run F00 maskPrompt.obj_ptr" if frame == 0 else "new run track.obj_ptr", frame)
        score = add(f"diag_{fn}_object_score.bin", [1], "float32", "object_score",
                    "new run F00 maskPrompt.object_score_logits" if frame == 0 else "new run track.object_score_logits", frame)
        effective = add(f"diag_{fn}_bank_entry_ptr.bin", [1, 256], "float32", "effective_bank_entry_pointer",
                        "new run BankEntry.ptr after frozen object-score fallback", frame)
        score_value = float(np.fromfile(score, dtype="<f4")[0])
        expected_path = raw if score_value > 0 else result / "diag_const_no_obj_ptr.bin"
        expected = np.fromfile(expected_path, dtype="<f4")
        actual = np.fromfile(effective, dtype="<f4")
        if actual.size != 256 or expected.size != 256 or not np.array_equal(actual.view(np.uint32), expected.view(np.uint32)):
            raise RuntimeError(f"Effective Pointer semantics mismatch at {fn}")
        pointer_checks.append({"frame": frame, "effective_asset": f"raw_assets/diag_{fn}_bank_entry_ptr.bin",
                       "selected_source": "raw_obj_ptr" if score_value > 0 else "no_obj_ptr",
                       "object_score": score_value, "bitwise_match": True})
    for frame in range(2, 8):
        fn = f"F{frame:02d}"
        for layer in range(4):
            path = add(f"diag_{fn}_smr_token_ids{layer}.bin", [204], "int64", "smr_ids",
                       "new run MemoryAttention smr_token_ids output", frame, layer, finite=False)
            ids = np.fromfile(path, dtype="<i8")
            if np.any(ids < 0) or np.any(ids > 4095) or np.any(ids[1:] <= ids[:-1]):
                raise RuntimeError(f"SMR ID contract failed {fn} layer={layer}")
    for layer in range(4):
        path = add(f"diag_F07_block_ids{layer}.bin", [128], "int64", "online_block_ids",
                   "new run online C2 block_ids output", 7, layer, finite=False)
        ids = np.fromfile(path, dtype="<i8")
        if np.any(ids < 0) or np.any(ids > 255) or np.any(ids[1:] <= ids[:-1]):
            raise RuntimeError(f"Block ID contract failed layer={layer}")
    for frame in range(1, 8):
        fn = f"F{frame:02d}"
        tokens = expected_tokens(frame)
        for layer in range(4):
            add(f"diag_{fn}_build_memory{layer}.bin", [tokens, 1, 64], "float32", "build_video_memory",
                "new run actual pre-injection BuildVideoMemory output", frame, layer)
            add(f"diag_{fn}_build_memory_pos{layer}.bin", [tokens, 1, 64], "float32", "build_video_memory_position",
                "new run actual BuildVideoMemory Memory Position output", frame, layer)
    constants = [
        ("diag_const_no_obj_ptr.bin", [256], "no_object_pointer"),
        ("diag_const_maskmem_tpos_enc.bin", [7, 64], "temporal_position"),
        ("diag_const_obj_ptr_tpos_proj_w.bin", [64, 256], "object_pointer_projection_weight"),
        ("diag_const_obj_ptr_tpos_proj_b.bin", [64], "object_pointer_projection_bias"),
        ("diag_const_maskmem_pos_nchw.bin", [64, 4096], "spatial_position_nchw"),
        ("diag_const_maskmem_pos_token.bin", [4096, 64], "spatial_position_token_major"),
    ]
    for name, shape, category in constants:
        add(name, shape, "float32", category, "constant loaded and copied by the same new run")

    spatial_nchw = np.fromfile(result / "diag_const_maskmem_pos_nchw.bin", dtype="<f4").reshape(64, 4096)
    spatial_token = np.fromfile(result / "diag_const_maskmem_pos_token.bin", dtype="<f4").reshape(4096, 64)
    if not np.array_equal(spatial_nchw.T.view(np.uint32), spatial_token.view(np.uint32)):
        raise RuntimeError("Spatial Position Token-major conversion mismatch")

    f00_raw = np.fromfile(result / "diag_F00_raw_obj_ptr.bin", dtype="<f4")
    f00_golden = np.fromfile(source / "inputs/F00/obj_ptr.bin", dtype="<f4")
    f00_diff = int(np.count_nonzero(f00_raw.view(np.uint32) != f00_golden.view(np.uint32)))
    bank_comparisons = []
    for frame in range(8):
        fn = f"F{frame:02d}"
        actual = np.fromfile(result / f"diag_{fn}_memory_bank.bin", dtype="<f4")
        golden = np.fromfile(source / f"inputs/{fn}/memory_bank.bin", dtype="<f4")
        bank_comparisons.append({"frame": frame,
            "bit_mismatch_count": int(np.count_nonzero(actual.view(np.uint32) != golden.view(np.uint32))),
            "max_abs": float(np.max(np.abs(actual.astype(np.float64) - golden.astype(np.float64)))),
            "reference_role": "old M2 diagnostic golden only; not imported as a new-run asset"})

    producer_rows = []
    for history in range(1, 6):
        producer = history + 1
        for layer in range(4):
            name = f"diag_F{producer:02d}_smr_token_ids{layer}.bin"
            producer_rows.append({"consumer_frame": 7, "history_frame": history,
                "producer_frame": producer, "layer": layer, "tpos": 7 - history - 1,
                "id_count": 204, "id_contract_pass": True, "asset_sha256": sha256(result / name)})
    with (ROOT / "results/f7_producer_consumer.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(producer_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(producer_rows)

    checks = []
    for line in report.splitlines():
        if line.startswith(("CHECK ", "CHECK_INT ", "CHECK_BANK ", "DIFF_DETAIL ", "ID_DETAIL ")):
            checks.append(line)
    (ROOT / "results/diagnostic_checks.txt").write_text("\n".join(checks) + "\n", encoding="utf-8", newline="\n")
    manifest = {"schema": "phase-d-mvp03-a1-asset-manifest/v1", "task_id": TASK_ID,
        "definition_sha256": DEFINITION_SHA256, "base_commit": BASE_COMMIT,
        "run_id": run["run_id"], "suite": suite, "sequence": "dog-agility", "frames": "F0-F7",
        "all_tensor_assets_from_single_new_native_run": True, "old_m2_or_r2_assets_used_as_new_outputs": False,
        "reference_injection": False, "b2_enabled": False, "raw_tensors_published": False,
        "raw_asset_location_for_authorized_local_review": "results/local/<suite>/ (local only; not a public absolute path)",
        "pointer_distinction": "raw_obj_ptr is the model output; bank_entry_ptr is the actual BankEntry.ptr after score<=0 no_obj_ptr fallback",
        "f00_build_video_memory": "NOT_APPLICABLE: frozen F00 prompt path does not call BuildVideoMemory",
        "build_video_memory_frames": "F1-F7", "asset_count": len(assets), "assets": assets,
        "pointer_semantics_checks": pointer_checks}
    (ROOT / "results/asset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    validation = {"schema": "phase-d-mvp03-a1-validation/v1", "status": "PASS",
        "run_id": run["run_id"], "native_structural_pass": True, "native_exit": 0,
        "diagnostic_failures_preserved": int(final[-1]), "diagnostic_failures_not_used_as_pass": True,
        "f7_bank": 7, "f7_fifo": 5, "f00_raw_pointer_golden_bit_mismatches": f00_diff,
        "f00_raw_pointer_golden_max_abs": float(np.max(np.abs(f00_raw.astype(np.float64) - f00_golden.astype(np.float64)))),
        "bank_diagnostic_comparisons": bank_comparisons, "pointer_semantics_pass": True,
        "smr_id_contract_pass": True, "block_id_contract_pass": True,
        "producer_consumer_pairs": len(producer_rows), "finite_assets_pass": True,
        "asset_count": len(assets), "build_memory_asset_count": 56,
        "abba_executed": False, "performance_conclusion": False}
    (ROOT / "results/validation.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"MVP03_A1_CAPTURE_VALIDATION_PASS run_id={run['run_id']} assets={len(assets)} diagnostic_failures={final[-1]} bank=7 fifo=5")


if __name__ == "__main__":
    main()
