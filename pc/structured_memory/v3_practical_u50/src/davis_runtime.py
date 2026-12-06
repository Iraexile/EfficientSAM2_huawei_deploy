"""Native multi-object DAVIS adapter for MVP05 sampled-selector closed loops."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
SM = ROOT.parent
VENDOR = WORKSPACE / "pc" / "vendor" / "Efficient-SAM2"
for path in (VENDOR, SM, WORKSPACE, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from v3_layer_sensitivity.src.runtime import p0  # noqa: E402
from v3_layer_sensitivity.src.closed_loop import install_phase_d_selector  # noqa: E402
from sampled_runtime import install_sampled_selector  # noqa: E402

CONFIG_METHOD = {
    "E0": "E0",
    "U50-O1": "O1",
    "U50-S256": "S256",
    "U50-S64": "S64",
    "U50-S64-P1": "S64",
    "LEGACY-O1": "O1",
}


def sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def fallback_palette() -> list[int]:
    return [channel for index in range(256) for channel in (index, index, index)]


def save_indexed_png(path: Path, labels: np.ndarray, palette=None) -> None:
    if labels.dtype != np.uint8 or labels.ndim != 2:
        raise ValueError(f"Expected a uint8 HxW mask, got {labels.dtype} {labels.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(labels)
    image.putpalette(list(palette) if palette is not None else fallback_palette())
    image.save(path)


def labels_from_object_masks(object_ids, masks: np.ndarray) -> np.ndarray:
    if masks.ndim != 3 or masks.shape[0] != len(object_ids):
        raise ValueError("Object mask shape and IDs disagree")
    labels = np.zeros(masks.shape[-2:], dtype=np.uint8)
    for object_id in sorted(map(int, object_ids), reverse=True):
        index = list(map(int, object_ids)).index(object_id)
        labels[masks[index]] = object_id
    return labels


def _memory_bytes(tensor) -> np.ndarray:
    return tensor.detach().cpu().contiguous().view(torch.uint16).numpy().copy()


def run_video(
    *,
    config_id: str,
    subset: str,
    sequence: str,
    davis_root: Path,
    prediction_root: Path,
    max_frame_num_to_track: int | None = None,
    diagnostic_frames: set[int] | None = None,
    capture_dir: Path | None = None,
) -> dict:
    """Run one fresh causal predictor; only the first annotation is opened."""
    started = time.perf_counter()
    if config_id not in CONFIG_METHOD:
        raise ValueError(config_id)
    video_path = davis_root / "JPEGImages" / "480p" / sequence
    frame_names = sorted((path.stem for path in video_path.glob("*.jpg")), key=int)
    if not frame_names:
        raise RuntimeError(f"No frames found in {video_path}")
    annotation_path = davis_root / "Annotations" / "480p" / sequence / f"{frame_names[0]}.png"
    with Image.open(annotation_path) as image:
        first_mask = np.asarray(image).copy()
        palette = image.getpalette()
    object_ids = sorted(int(value) for value in np.unique(first_mask) if int(value) not in (0, 255))
    if not object_ids or max(object_ids) > 255:
        raise RuntimeError(f"Invalid first-frame objects for {sequence}: {object_ids}")

    predictor = p0.build_predictor("topk")
    predictor.eval()
    predictor.non_overlap_masks = True
    frame_state = {"frame": -1, "obj_idx": None}
    events, diagnostics, shape_rows = [], [], []
    consumed_probe, consumed, generated, selection_probe = {}, {}, {}, {}
    handles = []
    active_frames = set(range(7, len(frame_names)))
    if config_id == "LEGACY-O1":
        restore_selector = install_phase_d_selector(
            predictor, [128, 128, 128, 128], events, frame_state,
            active_frames, consumed_probe,
        )
    else:
        restore_selector = install_sampled_selector(
            predictor,
            method=CONFIG_METHOD[config_id],
            events=events,
            frame_state=frame_state,
            active_frames=active_frames,
            consumed_sink=consumed_probe,
            diagnostic_frames=diagnostic_frames or set(),
            diagnostic_sink=diagnostics,
            selection_sink=selection_probe if capture_dir is not None else None,
            projection_reuse=(config_id == "U50-S64-P1"),
        )

    for layer_id, layer in enumerate(predictor.memory_attention.layers):
        def shape_hook(module, args, kwargs, li=layer_id):
            k = args[1] if len(args) > 1 else kwargs["k"]
            num_excl = args[3] if len(args) > 3 else kwargs.get("num_k_exclude_rope", 0)
            frame = int(frame_state["frame"])
            shape_rows.append({
                "frame": frame, "obj_idx": frame_state["obj_idx"], "layer": li,
                "pre_smr_input_nk": int(k.shape[1]), "num_obj_ptr_tokens": int(num_excl),
            })
            if capture_dir is not None:
                masks = module.mem_info["mem_masks"].get(module.mem_info["obj_idx"])
                active = bool(module.mem_info["enable_mem_prune"] and masks is not None and len(masks) != 0)
                mask = masks[li] if active else torch.ones(20480, dtype=torch.bool, device=k.device)
                target = capture_dir / f"F{frame:02d}"
                target.mkdir(parents=True, exist_ok=True)
                np.save(target / f"history_mask{li}.npy", mask.detach().cpu().numpy().copy())
        handles.append(layer.cross_attn_image.register_forward_pre_hook(shape_hook, with_kwargs=True))

    if capture_dir is not None:
        def ma_pre(module, args, kwargs):
            frame = int(frame_state["frame"])
            target = capture_dir / f"F{frame:02d}"
            target.mkdir(parents=True, exist_ok=True)
            values = {name: args[index] if len(args) > index else kwargs[name]
                      for index, name in enumerate(("curr", "memory", "curr_pos", "memory_pos"))}
            for name, value in values.items():
                if name in ("curr", "curr_pos"):
                    if not isinstance(value, list) or len(value) != 1:
                        raise RuntimeError(f"Expected one {name} entry")
                    value = value[0]
                np.save(target / f"{name}.npy", value.detach().float().cpu().numpy().copy())

        def ma_post(module, args, output):
            target = capture_dir / f"F{int(frame_state['frame']):02d}"
            np.save(target / "output.npy", output.detach().float().cpu().numpy().copy())

        handles.append(predictor.memory_attention.register_forward_pre_hook(ma_pre, with_kwargs=True))
        handles.append(predictor.memory_attention.register_forward_hook(ma_post))

    original_encode_new_memory = predictor._encode_new_memory
    if capture_dir is not None:
        def image_pre(module, args):
            frame = int(frame_state["frame"])
            if frame >= 0:
                target = capture_dir / f"F{frame:02d}"
                target.mkdir(parents=True, exist_ok=True)
                np.save(target / "image.npy", args[0].detach().float().cpu().numpy().copy())

        def capturing_encode_new_memory(*args, **kwargs):
            frame = int(frame_state["frame"])
            target = capture_dir / f"F{frame:02d}"
            target.mkdir(parents=True, exist_ok=True)
            masks = args[2] if len(args) > 2 else kwargs["pred_masks_high_res"]
            scores = args[3] if len(args) > 3 else kwargs["object_score_logits"]
            np.save(target / "mask_logits.npy", masks.detach().float().cpu().numpy().copy())
            np.save(target / "object_score_logits.npy", scores.detach().float().cpu().numpy().copy())
            output = original_encode_new_memory(*args, **kwargs)
            # Capture the actual FP32 return value before the caller rounds the
            # stored causal memory to BF16. This is diagnostic-only and the
            # original tuple is returned unchanged.
            np.save(target / "memory_encoder_fp32.npy",
                    output[0].detach().float().cpu().numpy().copy())
            return output

        handles.append(predictor.image_encoder.register_forward_pre_hook(image_pre))
        predictor._encode_new_memory = capturing_encode_new_memory

    import sam2.modeling.sam2_base as sam2_base
    original_track_step = sam2_base.SAM2Base.track_step
    ordinal_per_frame = {}
    state = None

    def tracked_step(self, frame_idx, *args, **kwargs):
        obj_idx = self.mem_info.get("obj_idx")
        if obj_idx is None:
            obj_idx = ordinal_per_frame.get(frame_idx, 0)
            ordinal_per_frame[frame_idx] = obj_idx + 1
        # Rebuild the current object's five-entry FIFO before its own track step.
        stack = self.mem_info.get("mem_masks_stack", {}).get(obj_idx, [])
        if len(stack) == 5:
            self.mem_info["mem_masks"][obj_idx] = [
                torch.cat([entry[layer] for entry in stack], dim=0) for layer in range(4)
            ]
        else:
            self.mem_info["mem_masks"][obj_idx] = []
        frame_state["frame"] = int(frame_idx)
        frame_state["obj_idx"] = int(obj_idx)
        event_start = len(events)
        diagnostic_start = len(diagnostics)
        output = original_track_step(self, frame_idx, *args, **kwargs)
        object_id = int(state["obj_idx_to_id"][obj_idx]) if state is not None else int(obj_idx + 1)
        for event in events[event_start:]:
            event["obj_idx"] = int(obj_idx)
            event["object_id"] = object_id
        for row in diagnostics[diagnostic_start:]:
            row["obj_idx"] = int(obj_idx)
            row["object_id"] = object_id
            row["sequence"] = sequence
            row["subset"] = subset
        for (frame, layer), value in list(consumed_probe.items()):
            if frame == frame_idx:
                consumed[(int(frame), int(obj_idx), int(layer))] = value.copy()
        if capture_dir is not None:
            for (frame, layer), value in list(selection_probe.items()):
                if frame == frame_idx and int(obj_idx) == 0 and "block_scores" in value:
                    np.save(capture_dir / f"F{frame:02d}/block_scores_l{layer}.npy",
                            value["block_scores"])
        stack = self.mem_info.get("mem_masks_stack", {}).get(obj_idx, [])
        if stack:
            generated[(int(frame_idx), int(obj_idx))] = [
                mask.detach().cpu().numpy().copy() for mask in stack[-1]
            ]
        return output

    sam2_base.SAM2Base.track_step = tracked_step
    logits, masks, memory = [], [], {}
    condition_before, condition_hashes_before, condition_hashes_after = {}, {}, {}
    try:
        with torch.inference_mode():
            state = predictor.init_state(video_path=str(video_path), async_loading_frames=False)
            for object_id in object_ids:
                predictor.add_new_mask(
                    inference_state=state, frame_idx=0, obj_id=object_id,
                    mask=first_mask == object_id,
                )
            iterator = predictor.propagate_in_video_wj(state, max_frame_num_to_track=max_frame_num_to_track)
            for frame_idx, output_object_ids, video_res_masks in iterator:
                if list(map(int, output_object_ids)) != list(map(int, object_ids)):
                    raise RuntimeError(f"Object order mismatch at {sequence} F{frame_idx}")
                current = video_res_masks[:, 0].detach().float().cpu().numpy().copy()
                if not np.isfinite(current).all():
                    raise RuntimeError(f"Non-finite logits at {sequence} F{frame_idx}")
                current_masks = current > 0
                logits.append(current)
                masks.append(current_masks)
                memory[frame_idx] = {}
                for obj_idx, object_id in enumerate(object_ids):
                    obj_output = state["output_dict_per_obj"][obj_idx]
                    current_output = obj_output["cond_frame_outputs"].get(
                        frame_idx, obj_output["non_cond_frame_outputs"].get(frame_idx),
                    )
                    if current_output is None or current_output.get("maskmem_features") is None:
                        raise RuntimeError(f"Missing memory F{frame_idx} object {object_id}")
                    memory[frame_idx][obj_idx] = current_output["maskmem_features"].detach().float().cpu().numpy().copy()
                    if capture_dir is not None and obj_idx == 0 and current_output.get("obj_ptr") is not None:
                        np.save(capture_dir / f"F{frame_idx:02d}/obj_ptr.npy",
                                current_output["obj_ptr"].detach().float().cpu().numpy().copy())
                    if frame_idx == 0:
                        condition_before[obj_idx] = _memory_bytes(current_output["maskmem_features"])
                        condition_hashes_before[obj_idx] = sha256_array(condition_before[obj_idx])
                output = labels_from_object_masks(output_object_ids, current_masks)
                save_indexed_png(prediction_root / sequence / f"{frame_names[frame_idx]}.png", output, palette)
                print(f"{config_id} {subset}/{sequence} F{frame_idx} objects={len(object_ids)}", flush=True)
            for obj_idx in condition_before:
                output = state["output_dict_per_obj"][obj_idx]["cond_frame_outputs"][0]
                condition_hashes_after[obj_idx] = sha256_array(_memory_bytes(output["maskmem_features"]))
    finally:
        sam2_base.SAM2Base.track_step = original_track_step
        predictor._encode_new_memory = original_encode_new_memory
        for handle in handles:
            handle.remove()
        restore_selector()

    expected_frames = len(frame_names) if max_frame_num_to_track is None else min(len(frame_names), max_frame_num_to_track + 1)
    if len(logits) != expected_frames:
        raise RuntimeError(f"Expected {expected_frames} output frames, got {len(logits)}")
    condition_unmodified = condition_hashes_before == condition_hashes_after and bool(condition_hashes_before)
    if not condition_unmodified:
        raise RuntimeError(f"Conditioning memory changed for {sequence}")
    result = {
        "config_id": config_id,
        "budgets": [128, 128, 128, 128],
        "subset": subset,
        "sequence": sequence,
        "frame_names": frame_names[:len(logits)],
        "object_ids": list(map(int, object_ids)),
        "logits": np.stack(logits),
        "masks": np.stack(masks),
        "memory": memory,
        "events": events,
        "diagnostics": diagnostics,
        "shape_rows": shape_rows,
        "generated": generated,
        "consumed": consumed,
        "condition_memory_unmodified": condition_unmodified,
        "condition_memory_sha256_before": condition_hashes_before,
        "condition_memory_sha256_after": condition_hashes_after,
        "non_overlap_masks": bool(predictor.non_overlap_masks),
        "wall_time_s_quality_only_not_profiling": time.perf_counter() - started,
    }
    del predictor, state
    torch.cuda.empty_cache()
    return result
