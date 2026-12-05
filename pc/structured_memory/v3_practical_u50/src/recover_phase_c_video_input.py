"""Rebuild all eight video inputs with the original batch JPEG preprocessing.

The capture hook labelled image tensors one frame behind. Original captures remain
 untouched; this routine writes a separate recovered_inputs tree and proves the
known shifted mapping on F1-F7 before any native bundle is created.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
VENDOR = WORKSPACE / "pc/vendor/Efficient-SAM2"
sys.path.insert(0, str(VENDOR))
from sam2.utils.misc import load_video_frames_from_jpg_images  # noqa: E402

REF = ROOT / "artifacts/phase_c_video/reference"
RECOVERED = ROOT / "artifacts/phase_c_video/recovered_inputs"
VIDEO = WORKSPACE / "pc/outputs/davis2017/DAVIS/JPEGImages/480p/dog-agility"
OUT = ROOT / "results/phase_c/video/input_recovery.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    if RECOVERED.exists():
        raise RuntimeError("Recovered inputs already exist; inspect them before any rebuild")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to reproduce the original normalization device")
    frames = sorted(VIDEO.glob("*.jpg"), key=lambda path: int(path.stem))
    if len(frames) < 8:
        raise RuntimeError("The preregistered F0-F7 frames are unavailable")
    images, height, width = load_video_frames_from_jpg_images(
        str(VIDEO), 1024, offload_video_to_cpu=False, compute_device=torch.device("cuda"))
    images = images[:8].float().cpu().numpy()
    checks = []
    for frame in range(1, 8):
        expected = np.load(REF / f"F{frame - 1:02d}/image.npy", allow_pickle=False)
        actual = images[frame:frame + 1]
        max_abs = float(np.max(np.abs(actual - expected)))
        exact = bool(np.array_equal(actual, expected))
        checks.append({"frame": frame, "captured_directory": f"F{frame - 1:02d}",
                       "source_jpeg": frames[frame].name, "exact_equal": exact,
                       "max_absolute_error": max_abs})
    if not all(item["exact_equal"] for item in checks):
        raise RuntimeError(f"Shifted-image recovery gate failed: {checks}")
    records = []
    for frame in range(8):
        target_dir = RECOVERED / f"F{frame:02d}"
        target_dir.mkdir(parents=True, exist_ok=False)
        target = target_dir / "image.npy"
        np.save(target, images[frame:frame + 1])
        records.append({"frame": frame, "source_jpeg": frames[frame].name,
                        "source_jpeg_sha256": sha256(frames[frame]), "path": str(target.relative_to(ROOT)),
                        "sha256": sha256(target), "shape": list(images[frame:frame + 1].shape)})
    manifest = {
        "status": "PASS", "kind": "original batch JPEG preprocessing only; no model or video inference rerun",
        "sequence": "dog-agility", "frames": "F0-F7", "video_height": height, "video_width": width,
        "capture_image_label_shift": 1, "original_capture_files_modified": False,
        "shifted_mapping_checks": checks, "all_seven_shifted_checks_exact": True,
        "recovered_inputs": records,
    }
    OUT.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "frames": 8, "exact_shifted_checks": len(checks),
                      "output": str(RECOVERED)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
