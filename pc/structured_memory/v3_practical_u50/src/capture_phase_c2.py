"""Capture independent Phase C.2 R0/R2 causal references and original-size predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
sys.path.insert(0, str(HERE))
from davis_runtime import run_video  # noqa: E402

PROTOCOL = json.loads((ROOT / "configs/phase_c2_protocol.json").read_text(encoding="utf-8"))


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def bf16_round(value):
    value = np.asarray(value, dtype=np.float32)
    bits = value.view(np.uint32).copy()
    bits += np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    bits &= np.uint32(0xFFFF0000)
    return bits.view(np.float32)


def recover_inputs(sequence: str, frame_count: int, reference: Path, destination: Path):
    from sam2.utils.misc import load_video_frames_from_jpg_images
    video = WORKSPACE / "pc/outputs/davis2017/DAVIS/JPEGImages/480p" / sequence
    frames = sorted(video.glob("*.jpg"), key=lambda path: int(path.stem))[:frame_count]
    images, height, width = load_video_frames_from_jpg_images(
        str(video), 1024, offload_video_to_cpu=False, compute_device=torch.device("cuda"))
    images = images[:frame_count].float().cpu().numpy()
    checks = []
    for frame in range(1, frame_count):
        expected = np.load(reference / f"F{frame - 1:02d}/image.npy", allow_pickle=False)
        actual = images[frame:frame + 1]
        checks.append({"frame": frame, "source_jpeg": frames[frame].name,
                       "exact_equal": bool(np.array_equal(actual, expected)),
                       "max_absolute_error": float(np.max(np.abs(actual - expected)))})
    if not all(row["exact_equal"] for row in checks):
        raise RuntimeError(f"Shifted JPEG recovery mismatch: {checks}")
    records = []
    for frame in range(frame_count):
        target = destination / f"F{frame:02d}/image.npy"
        target.parent.mkdir(parents=True, exist_ok=False)
        np.save(target, images[frame:frame + 1])
        records.append({"frame": frame, "source_jpeg": frames[frame].name,
                        "source_jpeg_sha256": sha256(frames[frame]), "image_sha256": sha256(target)})
    return {"status": "PASS", "height": height, "width": width,
            "capture_image_label_shift": 1, "shifted_checks": checks, "inputs": records}


def common_pre_online_audit(r0: Path, r2: Path):
    rows = []
    for frame in range(7):
        names = sorted(path.name for path in (r0 / f"F{frame:02d}").glob("*.npy")
                       if path.name != "image.npy")
        for name in names:
            left_path, right_path = r0 / f"F{frame:02d}" / name, r2 / f"F{frame:02d}" / name
            if not right_path.is_file():
                raise RuntimeError(f"Missing common reference {right_path}")
            left, right = np.load(left_path, allow_pickle=False), np.load(right_path, allow_pickle=False)
            equal = bool(np.array_equal(left, right))
            rows.append({"frame": frame, "name": name, "exact_equal": equal,
                         "max_absolute_error": float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))})
    if not rows or not all(row["exact_equal"] for row in rows):
        raise RuntimeError("R0/R2 pre-online references diverged before F7")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", default="dog-agility", choices=["dog-agility", "blackswan", "cows"])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the original PyTorch and JPEG preprocessing paths")
    base = ROOT / "artifacts/phase_c2" / args.sequence
    recovered = base / "recovered_inputs"
    if base.exists() and any(base.iterdir()):
        raise RuntimeError(f"Refusing to overwrite existing C.2 capture: {base}")
    prediction_base = ROOT / "results/phase_c2/predictions" / args.sequence
    summaries, results = {}, {}
    for run_id, config in (("R0", "E0"), ("R2", "U50-S64-P1")):
        out = base / "reference" / run_id
        out.mkdir(parents=True, exist_ok=False)
        result = run_video(config_id=config, subset="train", sequence=args.sequence,
                           davis_root=WORKSPACE / "pc/outputs/davis2017/DAVIS",
                           prediction_root=prediction_base / run_id,
                           max_frame_num_to_track=17, capture_dir=out)
        results[run_id] = result
        np.save(out / "logits.npy", result["logits"])
        np.save(out / "masks.npy", result["masks"])
        raw_checks = []
        for frame, objects in result["memory"].items():
            for obj_idx, value in objects.items():
                np.save(out / f"F{frame:02d}_memory_encoder_o{obj_idx}.npy", value)
                raw = np.load(out / f"F{frame:02d}/memory_encoder_fp32.npy", allow_pickle=False)
                equal = bool(np.array_equal(bf16_round(raw), value))
                raw_checks.append({"frame": frame, "object": obj_idx, "bf16_exact": equal})
        if not all(row["bf16_exact"] for row in raw_checks):
            raise RuntimeError(f"FP32 capture/BF16 causal Bank mismatch: {raw_checks}")
        for (frame, obj_idx), masks in result["generated"].items():
            for layer, value in enumerate(masks):
                np.save(out / f"F{frame:02d}_generated_mask_o{obj_idx}_l{layer}.npy", value)
        (out / "events.json").write_text(json.dumps(result["events"], indent=2) + "\n", encoding="utf-8")
        (out / "shape_rows.json").write_text(json.dumps(result["shape_rows"], indent=2) + "\n", encoding="utf-8")
        online_frames = sorted({int(event["frame"]) for event in result["events"]
                                if event.get("method") == "S64"})
        if run_id == "R2" and online_frames != list(range(7, 18)):
            raise RuntimeError(f"R2 online frames are not F7-F17: {online_frames}")
        summaries[run_id] = {
            "status": "PASS", "run_id": run_id, "config": config, "sequence": args.sequence,
            "frames": "F0-F17", "frame_count": len(result["frame_names"]),
            "frame_names": result["frame_names"], "object_ids": result["object_ids"],
            "first_frame_ground_truth_only": True, "reference_injection": False,
            "condition_memory_unmodified": result["condition_memory_unmodified"],
            "online_selection_frames": online_frames,
            "online_event_count": len([event for event in result["events"] if event.get("method") == "S64"]),
            "wall_time_s_quality_only_not_profiling": result["wall_time_s_quality_only_not_profiling"],
            "raw_fp32_bf16_bank_checks": raw_checks,
            "logits_shape": list(result["logits"].shape), "mask_shape": list(result["masks"].shape),
        }
        (out / "manifest.json").write_text(json.dumps(summaries[run_id], indent=2) + "\n", encoding="utf-8")
        print(f"PHASE_C2_CAPTURE_PASS {args.sequence} {run_id} frames=18", flush=True)
    common = common_pre_online_audit(base / "reference/R0", base / "reference/R2")
    recovery = recover_inputs(args.sequence, 18, base / "reference/R0", recovered)
    manifest = {
        "status": "PASS", "protocol_sha256": sha256(ROOT / "configs/phase_c2_protocol.json"),
        "sequence": args.sequence, "runs": summaries,
        "r0_r2_f0_f6_common_tensor_count": len(common),
        "r0_r2_f0_f6_all_common_tensors_bitwise_equal": True,
        "common_pre_online_checks": common, "input_recovery": recovery,
        "prediction_roots": {run: str((prediction_base / run / args.sequence).relative_to(ROOT)).replace("\\", "/")
                             for run in ("R0", "R2")},
    }
    (base / "capture_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "sequence": args.sequence,
                      "common_pre_online_tensors": len(common), "frames": 18}, indent=2), flush=True)


if __name__ == "__main__":
    main()
