"""Minimal native multi-object DAVIS adapter for the validated V3 runtime.

Only the first annotation is read. Top-K runs use the original native
``propagate_in_video_wj`` path, which sets ``mem_info['obj_idx']`` before each
object's tracking step. G0 uses the pristine full-memory predictor.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
HISTORICAL_ROOT = ROOT.parent / "v3_layer_sensitivity"


def _load_historical_package():
    alias = "v3_feasibility_historical"
    if alias not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            alias,
            HISTORICAL_ROOT / "src" / "__init__.py",
            submodule_search_locations=[str(HISTORICAL_ROOT / "src")],
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[alias] = module
        spec.loader.exec_module(module)
    return importlib.import_module(alias)


_history = _load_historical_package()
_closed_loop = importlib.import_module(f"{_history.__name__}.closed_loop")
_runtime = importlib.import_module(f"{_history.__name__}.runtime")
p0 = _runtime.p0
install_phase_d_selector = _closed_loop.install_phase_d_selector


def sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def fallback_palette() -> list[int]:
    palette = []
    for index in range(256):
        palette.extend((index, index, index))
    return palette


def save_indexed_png(path: Path, labels: np.ndarray, palette=None) -> None:
    if labels.dtype != np.uint8 or labels.ndim != 2:
        raise ValueError(f"Expected a uint8 HxW mask, got {labels.dtype} {labels.shape}")
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(labels)
    image.putpalette(list(palette) if palette is not None else fallback_palette())
    image.save(path)


def labels_from_object_masks(object_ids, masks: np.ndarray) -> np.ndarray:
    """Use the same deterministic overlap composition as the vendor VOS tool."""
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
    budgets: list[int],
    subset: str,
    sequence: str,
    davis_root: Path,
    prediction_root: Path,
    regression_video: Path | None = None,
    regression_box: np.ndarray | None = None,
    max_frame_num_to_track: int | None = None,
) -> dict:
    """Run one fresh predictor and write all output frames as indexed PNGs."""
    started = time.perf_counter()
    is_regression = regression_video is not None
    if is_regression:
        video_path = Path(regression_video)
        frame_names = sorted((path.stem for path in video_path.glob("*.jpg")), key=int)
        first_mask = None
        palette = None
        object_ids = [p0.OBJ_ID]
        if regression_box is None:
            regression_box = p0.BOX
        subset = "bedroom18"
        sequence = "bedroom18"
    else:
        video_path = davis_root / "JPEGImages" / "480p" / sequence
        frame_names = sorted((path.stem for path in video_path.glob("*.jpg")), key=int)
        annotation_path = davis_root / "Annotations" / "480p" / sequence / f"{frame_names[0]}.png"
        with Image.open(annotation_path) as image:
            first_mask = np.asarray(image).copy()
            palette = image.getpalette()
        # 255 is void, never an object. No later annotation is opened.
        object_ids = sorted(int(value) for value in np.unique(first_mask) if int(value) not in (0, 255))
        if not object_ids:
            raise RuntimeError(f"No first-frame objects for {sequence}")
        if max(object_ids) > 255:
            raise RuntimeError(f"Object ID exceeds indexed-PNG range for {sequence}")

    if not frame_names:
        raise RuntimeError(f"No frames found in {video_path}")
    path_kind = "full" if config_id == "G0" else "topk"
    predictor = p0.build_predictor(path_kind)
    predictor.eval()
    # The vendor VOS CLI sets this through Hydra for packed multi-object PNGs;
    # p0.build_predictor leaves the model default unchanged (False here).
    predictor.non_overlap_masks = True
    frame_state = {"frame": -1, "obj_idx": None}
    events = []
    consumed_probe = {}
    consumed = {}
    generated = {}
    shape_rows = []
    restore_selector = None
    handles = []
    if path_kind == "topk":
        restore_selector = install_phase_d_selector(
            predictor,
            budgets,
            events,
            frame_state,
            set(range(7, len(frame_names))),
            consumed_probe,
        )

    for layer_id, layer in enumerate(predictor.memory_attention.layers):
        def shape_hook(module, args, kwargs, li=layer_id):
            k = args[1] if len(args) > 1 else kwargs["k"]
            num_excl = args[3] if len(args) > 3 else kwargs.get("num_k_exclude_rope", 0)
            shape_rows.append({
                "frame": int(frame_state["frame"]),
                "obj_idx": frame_state["obj_idx"],
                "layer": li,
                "pre_smr_input_nk": int(k.shape[1]),
                "num_obj_ptr_tokens": int(num_excl),
            })
        handles.append(layer.cross_attn_image.register_forward_pre_hook(shape_hook, with_kwargs=True))

    import sam2.modeling.sam2_base as sam2_base
    original_track_step = sam2_base.SAM2Base.track_step
    ordinal_per_frame = {}
    state = None

    def tracked_step(self, frame_idx, *args, **kwargs):
        obj_idx = self.mem_info.get("obj_idx")
        if obj_idx is None:
            obj_idx = ordinal_per_frame.get(frame_idx, 0)
            ordinal_per_frame[frame_idx] = obj_idx + 1
        if path_kind == "topk":
            # Native propagate_in_video_wj rebuilds mem_masks only for the final
            # object after the per-object loop. Rebuild the current object's
            # concatenated five-entry FIFO before its own tracking step instead.
            stack = self.mem_info.get("mem_masks_stack", {}).get(obj_idx, [])
            if len(stack) == 5:
                self.mem_info["mem_masks"][obj_idx] = [
                    torch.cat([entry[layer] for entry in stack], dim=0)
                    for layer in range(4)
                ]
            else:
                self.mem_info["mem_masks"][obj_idx] = []
        frame_state["frame"] = int(frame_idx)
        frame_state["obj_idx"] = int(obj_idx)
        event_start = len(events)
        output = original_track_step(self, frame_idx, *args, **kwargs)
        object_id = int(state["obj_idx_to_id"][obj_idx]) if state is not None else int(obj_idx + 1)
        for event in events[event_start:]:
            event["obj_idx"] = int(obj_idx)
            event["object_id"] = object_id
        for (frame, layer), value in list(consumed_probe.items()):
            if frame == frame_idx:
                consumed[(int(frame), int(obj_idx), int(layer))] = value.copy()
        stack = self.mem_info.get("mem_masks_stack", {}).get(obj_idx, [])
        if stack:
            generated[(int(frame_idx), int(obj_idx))] = [
                mask.detach().cpu().numpy().copy() for mask in stack[-1]
            ]
        return output

    sam2_base.SAM2Base.track_step = tracked_step
    logits = []
    masks = []
    memory = {}
    condition_before = {}
    condition_hashes_before = {}
    condition_hashes_after = {}
    try:
        with torch.inference_mode():
            state = predictor.init_state(video_path=str(video_path), async_loading_frames=False)
            if is_regression:
                predictor.add_new_points_or_box(
                    inference_state=state,
                    frame_idx=0,
                    obj_id=p0.OBJ_ID,
                    box=regression_box,
                )
            else:
                for object_id in object_ids:
                    predictor.add_new_mask(
                        inference_state=state,
                        frame_idx=0,
                        obj_id=object_id,
                        mask=first_mask == object_id,
                    )
            propagate = predictor.propagate_in_video if path_kind == "full" else predictor.propagate_in_video_wj
            iterator = propagate(state, max_frame_num_to_track=max_frame_num_to_track)
            for frame_idx, output_object_ids, video_res_masks in iterator:
                if list(map(int, output_object_ids)) != list(map(int, object_ids)):
                    raise RuntimeError(f"Object order mismatch at {sequence} F{frame_idx}: {output_object_ids}")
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
                        frame_idx,
                        obj_output["non_cond_frame_outputs"].get(frame_idx),
                    )
                    if current_output is None or current_output.get("maskmem_features") is None:
                        raise RuntimeError(f"Missing memory F{frame_idx} object {object_id}")
                    memory[frame_idx][obj_idx] = current_output["maskmem_features"].detach().float().cpu().numpy().copy()
                    if frame_idx == 0:
                        condition_before[obj_idx] = _memory_bytes(current_output["maskmem_features"])
                        condition_hashes_before[obj_idx] = sha256_array(condition_before[obj_idx])
                output = labels_from_object_masks(output_object_ids, current_masks)
                save_indexed_png(
                    prediction_root / sequence / f"{frame_names[frame_idx]}.png",
                    output,
                    palette,
                )
                print(f"{config_id} {sequence} F{frame_idx} objects={len(object_ids)}", flush=True)
            for obj_idx in condition_before:
                output = state["output_dict_per_obj"][obj_idx]["cond_frame_outputs"][0]
                condition_hashes_after[obj_idx] = sha256_array(_memory_bytes(output["maskmem_features"]))
    finally:
        sam2_base.SAM2Base.track_step = original_track_step
        for handle in handles:
            handle.remove()
        if restore_selector is not None:
            restore_selector()

    expected_frames = len(frame_names) if max_frame_num_to_track is None else min(len(frame_names), max_frame_num_to_track + 1)
    if len(logits) != expected_frames:
        raise RuntimeError(f"Expected {expected_frames} output frames, got {len(logits)}")
    condition_unmodified = condition_hashes_before == condition_hashes_after and bool(condition_hashes_before)
    if not condition_unmodified:
        raise RuntimeError(f"Conditioning memory changed for {sequence}")
    result = {
        "config_id": config_id,
        "budgets": list(map(int, budgets)),
        "subset": subset,
        "sequence": sequence,
        "frame_names": frame_names[: len(logits)],
        "object_ids": list(map(int, object_ids)),
        "logits": np.stack(logits),
        "masks": np.stack(masks),
        "memory": memory,
        "events": events,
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
