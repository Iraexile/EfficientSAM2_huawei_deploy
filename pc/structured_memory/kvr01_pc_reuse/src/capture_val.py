"""Minimal object-0 F0/F7-F17 Val P1 capture; diagnostic acquisition only, not profiling."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
CAPTURE_FRAMES = {0, *range(7, 18)}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def save(path: Path, value) -> None:
    array = value.detach().float().cpu().numpy().copy() if torch.is_tensor(value) else np.asarray(value).copy()
    if not np.isfinite(array).all():
        raise RuntimeError(f"Non-finite capture: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array, allow_pickle=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-workspace", type=Path, required=True)
    parser.add_argument("--davis-root", type=Path, required=True)
    parser.add_argument("--sequence", choices=("bike-packing", "drift-straight"), required=True)
    args = parser.parse_args()
    workspace = args.source_workspace.resolve()
    practical = workspace / "pc/structured_memory/v3_practical_u50"
    for path in (workspace, practical / "src", practical.parent, workspace / "pc/vendor/Efficient-SAM2"):
        sys.path.insert(0, str(path))
    import davis_runtime as dr
    import sampled_runtime as sr
    import sam2.modeling.sam2_base as sam2_base

    output = ROOT / "artifacts" / args.sequence
    if output.exists():
        raise RuntimeError(f"Capture already exists; review before replacing: {output}")
    output.mkdir(parents=True)
    state = {"frame": -1, "obj_idx": None}
    original_build = dr.p0.build_predictor
    original_track = sam2_base.SAM2Base.track_step
    original_scores = sr.attention_mass_scores
    handles = []
    ordinal = {}
    reference_hashes = []

    def capture_scores(*score_args, **score_kwargs):
        result = original_scores(*score_args, **score_kwargs)
        if state["obj_idx"] == 0 and 7 <= state["frame"] <= 17:
            save(output / f"F{state['frame']:02d}" / f"block_scores_l{state['layer']}.npy", result.block_scores)
        return result

    def tracked_step(self, frame_idx, *track_args, **track_kwargs):
        obj_idx = self.mem_info.get("obj_idx")
        if obj_idx is None:
            obj_idx = ordinal.get(frame_idx, 0)
            ordinal[frame_idx] = obj_idx + 1
        state["frame"] = int(frame_idx)
        state["obj_idx"] = int(obj_idx)
        return original_track(self, frame_idx, *track_args, **track_kwargs)

    def build(*build_args, **build_kwargs):
        predictor = original_build(*build_args, **build_kwargs)

        def ma_pre(module, args, kwargs):
            if state["obj_idx"] != 0 or state["frame"] not in CAPTURE_FRAMES:
                return
            values = {name: args[index] if len(args) > index else kwargs[name]
                      for index, name in enumerate(("curr", "memory", "curr_pos", "memory_pos"))}
            target = output / f"F{state['frame']:02d}"
            for name, value in values.items():
                if name in ("curr", "curr_pos"):
                    if not isinstance(value, list) or len(value) != 1:
                        raise RuntimeError(f"Expected one {name}")
                    value = value[0]
                save(target / f"{name}.npy", value)

        def ma_post(module, args, result):
            if state["obj_idx"] == 0 and state["frame"] in CAPTURE_FRAMES:
                save(output / f"F{state['frame']:02d}" / "reference_ma_output.npy", result)

        handles.append(predictor.memory_attention.register_forward_pre_hook(ma_pre, with_kwargs=True))
        handles.append(predictor.memory_attention.register_forward_hook(ma_post))
        for layer_id, layer in enumerate(predictor.memory_attention.layers):
            def cross_pre(module, args, kwargs, li=layer_id):
                if state["obj_idx"] != 0 or not 7 <= state["frame"] <= 17:
                    return
                state["layer"] = li
                masks = module.mem_info["mem_masks"].get(module.mem_info["obj_idx"])
                active = bool(module.mem_info["enable_mem_prune"] and masks is not None and len(masks) != 0)
                if not active:
                    raise RuntimeError("P1 capture requires active SMR")
                save(output / f"F{state['frame']:02d}" / f"history_mask{li}.npy", masks[li])

            def cross_post(module, args, result, li=layer_id):
                if state["obj_idx"] == 0 and 7 <= state["frame"] <= 17:
                    target = output / f"F{state['frame']:02d}"
                    save(target / f"reference_cross_output_l{li}.npy", result[0])
                    for name, value in (("recent_scores", result[1][0]), ("recent_v", result[1][1])):
                        array = value.detach().float().cpu().contiguous().numpy()
                        reference_hashes.append({
                            "frame": state["frame"], "layer": li, "tensor": name,
                            "shape": "x".join(map(str, array.shape)), "sha256": sha(array.tobytes()),
                            "raw_tensor_saved": False,
                        })

            handles.append(layer.cross_attn_image.register_forward_pre_hook(cross_pre, with_kwargs=True))
            handles.append(layer.cross_attn_image.register_forward_hook(cross_post))
        return predictor

    dr.p0.build_predictor = build
    sr.attention_mass_scores = capture_scores
    sam2_base.SAM2Base.track_step = tracked_step
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        result = dr.run_video(
            config_id="U50-S64-P1", subset="val", sequence=args.sequence,
            davis_root=args.davis_root.resolve(), prediction_root=output / "predictions",
            max_frame_num_to_track=17, capture_dir=None,
        )
    finally:
        dr.p0.build_predictor = original_build
        sr.attention_mass_scores = original_scores
        sam2_base.SAM2Base.track_step = original_track
        for handle in handles:
            handle.remove()

    events = [event for event in result["events"] if event.get("obj_idx") == 0 and 7 <= event["frame"] <= 17]
    assert len(events) == 44
    assert all(event["method"] == "S64" and event["projection_reuse"] is True for event in events)
    assert result["condition_memory_unmodified"] and len(result["frame_names"]) == 18
    write_json(output / "selection_events.json", events)
    p0_path = practical / "results/phase_b/raw/val/U50-S64" / args.sequence / "selection_events.json"
    p0_events = json.loads(p0_path.read_text(encoding="utf-8"))
    p0 = {(event["frame"], event["layer"]): event["block_ids"] for event in p0_events if event["object_id"] == 1 and 7 <= event["frame"] <= 17}
    comparisons = []
    for event in events:
        expected = p0[(event["frame"], event["layer"])]
        actual = event["block_ids"]
        intersection = len(set(actual) & set(expected))
        union = len(set(actual) | set(expected))
        comparisons.append({
            "sequence": args.sequence, "object_id": 1, "frame": event["frame"], "layer": event["layer"],
            "exact_id_match": actual == expected, "recall_at_128": intersection / 128.0,
            "jaccard_at_128": intersection / union,
            "p0_block_ids_sha256": hashlib.sha256(np.asarray(expected, dtype=np.int64).tobytes()).hexdigest(),
            "p1_block_ids_sha256": event["block_ids_sha256"],
        })
    with (output / "p0_p1_id_comparison.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
    with (output / "reference_recent_hashes.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(reference_hashes[0]))
        writer.writeheader()
        writer.writerows(reference_hashes)
    files = []
    for path in sorted(output.rglob("*.npy")):
        files.append({"path": path.relative_to(output).as_posix(), "bytes": path.stat().st_size, "sha256": sha(path.read_bytes())})
    source_files = {
        "adapter": practical / "src/davis_runtime.py",
        "sampled_runtime": practical / "src/sampled_runtime.py",
        "sampled_o1": practical / "src/sampled_o1.py",
        "checkpoint": Path(dr.p0.CKPT),
        "capture_script": Path(__file__).resolve(),
    }
    write_json(output / "capture_manifest.json", {
        "schema": "kvr01-val-p1-capture/v1", "status": "PASS",
        "sequence": args.sequence, "subset": "val", "object_id": 1, "obj_idx": 0,
        "frames": [0, *range(7, 18)], "online_frames": list(range(7, 18)),
        "config_id": "U50-S64-P1", "event_count": len(events),
        "p0_id_exact_matches": sum(row["exact_id_match"] for row in comparisons),
        "condition_memory_unmodified": result["condition_memory_unmodified"],
        "condition_memory_sha256_before": result["condition_memory_sha256_before"],
        "condition_memory_sha256_after": result["condition_memory_sha256_after"],
        "source_sha256": {name: sha(path.read_bytes()) for name, path in source_files.items()},
        "source_files": files,
        "environment": {"python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda,
                        "gpu_acquisition_only": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                        "tf32_matmul": False, "tf32_cudnn": False},
        "future_ground_truth_used": False, "performance_measurement": False,
        "raw_assets_git_policy": "Local-only; do not publish tensors, predictions, model or dataset",
    })
    print(json.dumps({"status": "PASS", "sequence": args.sequence, "events": len(events),
                      "p0_exact": sum(row["exact_id_match"] for row in comparisons),
                      "tensor_files": len(files), "output": str(output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
