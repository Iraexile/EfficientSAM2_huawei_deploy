"""Capture an independent all-E0 PyTorch causal reference for Phase C.1."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
sys.path.insert(0, str(HERE))
from davis_runtime import run_video  # noqa: E402

OUT = ROOT / "artifacts/phase_c1_video/e0_reference"
PRED = ROOT / "results/phase_c1/video/e0_reference_predictions"


def sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if (OUT / "manifest.json").exists():
        raise RuntimeError(f"Refusing to overwrite frozen E0 reference: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    result = run_video(
        config_id="E0", subset="train", sequence="dog-agility",
        davis_root=WORKSPACE / "pc/outputs/davis2017/DAVIS",
        prediction_root=PRED, max_frame_num_to_track=7, capture_dir=OUT,
    )
    np.save(OUT / "logits.npy", result["logits"])
    np.save(OUT / "masks.npy", result["masks"])
    for frame, objects in result["memory"].items():
        for obj_idx, value in objects.items():
            np.save(OUT / f"F{frame:02d}_memory_encoder_o{obj_idx}.npy", value)
    for (frame, obj_idx), masks in result["generated"].items():
        for layer, value in enumerate(masks):
            np.save(OUT / f"F{frame:02d}_generated_mask_o{obj_idx}_l{layer}.npy", value)
    events_path = OUT / "events.json"
    events_path.write_text(json.dumps(result["events"], indent=2) + "\n", encoding="utf-8")
    (OUT / "shape_rows.json").write_text(json.dumps(result["shape_rows"], indent=2) + "\n", encoding="utf-8")
    manifest = {
        "status": "PASS", "config": "E0", "sequence": "dog-agility", "subset": "train",
        "frames": "F0-F7", "short_clip_not_complete_sequence": True,
        "first_frame_ground_truth_only": True, "object_ids": result["object_ids"],
        "condition_memory_unmodified": result["condition_memory_unmodified"],
        "wall_time_s_quality_only_not_profiling": result["wall_time_s_quality_only_not_profiling"],
        "events_sha256": sha256(events_path), "logits_shape": list(result["logits"].shape),
        "mask_shape": list(result["masks"].shape),
        "online_selection_frames": sorted({int(event["frame"]) for event in result["events"]}),
        "event_count": len(result["events"]),
        "protocol_sha256": sha256(ROOT / "configs/phase_c1_protocol.json"),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
