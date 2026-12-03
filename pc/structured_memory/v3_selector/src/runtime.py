"""Independent monkey-patch integration for conditioning-frame block selection.

Only the active original SMR path is re-expressed. Early frames and all non-SMR
modules call the original vendor implementation unchanged. RoPE uses the original
apply_rotary_enc_prune helper with a combined condition/history position mask.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .assets import SM_ROOT
from .block_selection import (
    NUM_TOKENS, SelectionResult, indices_from_blocks, make_result, select_scores,
)
from .replay import explicit_attention, oracle_scores

import sys
sys.path.insert(0, str(SM_ROOT))
import p0_smr_trace as p0  # noqa: E402
from build_model.window_bypass import apply_rotary_enc_prune  # noqa: E402


def full_condition_indices() -> np.ndarray:
    return np.arange(NUM_TOKENS, dtype=np.int64)


def condition_forward(
    module, q, k, v, num_k_exclude_rope, layer_idx, selection: SelectionResult,
    capture_details: bool = False,
):
    """Run original SMR plus a real conditioning-token Gather before projection."""
    if layer_idx is None:
        raise ValueError("layer_idx is required")
    mem_masks = module.mem_info["mem_masks"].get(module.mem_info["obj_idx"])
    if not (module.mem_info["enable_mem_prune"] and mem_masks is not None and len(mem_masks) != 0):
        raise RuntimeError("condition_forward requires the active original SMR path")
    if module.mem_info.get("frame_delete_indices"):
        raise RuntimeError("Whole-frame deletion is outside V3-MVP01 scope")
    if module.mem_info["num_maskmem"] != 7 or module.mem_info["num_frame_to_prune"] != 0:
        raise RuntimeError("V3-MVP01 requires num_maskmem=7 and num_frame_to_prune=0")
    mem_mask = mem_masks[layer_idx]
    batch, original_nk, channels = k.shape
    original_start, original_end = 4096, 24576
    if original_end - original_start != mem_mask.numel():
        raise RuntimeError("Original SMR mask length mismatch")
    if original_nk != 28672 + num_k_exclude_rope:
        raise RuntimeError("Unexpected original memory/frame/pointer layout")
    token_indices = torch.from_numpy(selection.original_token_indices).to(k.device)
    condition_mask = torch.zeros(NUM_TOKENS, dtype=torch.bool, device=k.device)
    condition_mask[token_indices] = True
    if int(condition_mask.sum()) != selection.selected_token_count:
        raise RuntimeError("Duplicate conditioning token IDs")
    expected_nk = selection.selected_token_count + int(mem_mask.sum()) + 4096 + num_k_exclude_rope
    if selection.actual_nk != expected_nk:
        raise RuntimeError(f"Selection contract Nk mismatch: {selection.actual_nk} != {expected_nk}")

    # Original K/V are read-only. Gather and concat happen before K/V projection.
    k_condition = k[:, :original_start, :].index_select(1, token_indices)
    v_condition = v[:, :original_start, :].index_select(1, token_indices)
    k_history = k[:, original_start:original_end, :][:, mem_mask, :]
    v_history = v[:, original_start:original_end, :][:, mem_mask, :]
    k_tail = k[:, original_end:, :]
    v_tail = v[:, original_end:, :]
    k_packed = torch.cat((k_condition, k_history, k_tail), dim=1)
    v_packed = torch.cat((v_condition, v_history, v_tail), dim=1)
    if not k_packed.is_contiguous() or not v_packed.is_contiguous():
        raise RuntimeError("Packed K/V must be contiguous")
    module.drop_ratio_log.append(1 - selection.actual_nk / original_nk)

    q_projected = module.q_proj(q)
    k_projected = module.k_proj(k_packed)
    v_projected = module.v_proj(v_packed)
    q_heads = module._separate_heads(q_projected, module.num_heads)
    k_heads = module._separate_heads(k_projected, module.num_heads)
    v_heads = module._separate_heads(v_projected, module.num_heads)
    module.freqs_cis = module.freqs_cis.to(q.device)
    if module.freqs_cis.shape[0] != q_heads.shape[-2]:
        module.freqs_cis = module.compute_cis(end_x=64, end_y=64).to(q.device)
    num_k_rope = selection.actual_nk - num_k_exclude_rope
    # Reuse the original RoPE helper. Combined mask covers condition + five SMR frames;
    # recent-frame positions remain ones and object pointers are excluded by slicing.
    combined_position_mask = torch.cat((condition_mask, mem_mask), dim=0)
    q_heads, k_heads[:, :, :num_k_rope] = apply_rotary_enc_prune(
        q_heads,
        k_heads[:, :, :num_k_rope],
        freqs_cis=module.freqs_cis,
        repeat_freqs_k=module.rope_k_repeat,
        prune_mask=combined_position_mask,
        N_k=original_nk,
        MTP_id_st=0,
        MTP_id_ed=original_end,
    )
    dropout_p = module.dropout_p if module.training else 0.0
    scale_factor = 1 / math.sqrt(q_heads.size(-1))
    scores = q_heads @ k_heads.transpose(-2, -1) * scale_factor
    probabilities = torch.softmax(scores, dim=-1)
    probabilities = torch.dropout(probabilities, dropout_p, train=module.training)
    attn = probabilities @ v_heads
    out = module.out_proj(module._recombine_heads(attn))
    recent_start = num_k_rope - 4096
    recent_scores = scores[0, 0, :, recent_start:num_k_rope]
    recent_values = v_heads[:, :, recent_start:num_k_rope, :]
    details = None
    if capture_details:
        details = {
            "k_packed_pre_projection": k_packed,
            "v_packed_pre_projection": v_packed,
            "k_post_rope": k_heads,
            "v_post_rope": v_heads,
            "q_post_rope": q_heads,
            "recent_start": recent_start,
            "recent_end": num_k_rope,
            "num_obj_ptr_tokens": int(num_k_exclude_rope),
            "condition_mask": condition_mask,
            "combined_position_mask": combined_position_mask,
            "probabilities": probabilities,
        }
    return out, (recent_scores, recent_values), details


def install_condition_selector(
    predictor, selector: Optional[Callable[[int, int, int], SelectionResult]], events: list,
    frame_state: dict, *, oracle_method: Optional[str] = None, output_sink: Optional[list] = None,
    capture_block_ids: bool = False,
):
    """Install independent wrappers; return a restore callback.

    If oracle_method is O1/O2, scores are computed from a full attention probe of
    the candidate's own current q/k/v. The selected compact path is then executed
    normally. No reference-run state is read. Oracle probe cost is not a low-cost
    selector measurement and must never be omitted from any future timing claim.
    """
    if oracle_method not in (None, "O1", "O2"):
        raise ValueError(f"Unsupported online oracle: {oracle_method}")
    if oracle_method is None and selector is None:
        raise ValueError("A selector is required when oracle_method is not set")
    originals = []

    for layer_id, layer in enumerate(predictor.memory_attention.layers):
        module = layer.cross_attn_image
        original_forward = module.forward
        originals.append((module, original_forward))

        def make_wrapper(mod, original, li):
            def wrapper(*args, **kwargs):
                mem_masks = mod.mem_info["mem_masks"].get(mod.mem_info["obj_idx"])
                active = bool(mod.mem_info["enable_mem_prune"]) and mem_masks is not None and len(mem_masks) != 0
                if not active:
                    return original(*args, **kwargs)
                q = args[0] if len(args) > 0 else kwargs["q"]
                k = args[1] if len(args) > 1 else kwargs["k"]
                v = args[2] if len(args) > 2 else kwargs["v"]
                num_excl = args[3] if len(args) > 3 else kwargs.get("num_k_exclude_rope", 0)
                layer_idx = args[4] if len(args) > 4 else kwargs.get("layer_idx", li)
                frame = int(frame_state["frame"])
                non_conditioning = int(mem_masks[layer_idx].sum()) + 4096 + int(num_excl)
                probe_out = None
                probe_condition_mass = None
                if oracle_method is None:
                    selection = selector(frame, li, non_conditioning)
                else:
                    full_blocks = np.arange(256, dtype=np.int64)
                    full_selection = make_result(
                        inference_frame_id=frame, layer_id=li, method="Oracle-Full-Probe",
                        block_budget=256, token_indices=indices_from_blocks(full_blocks),
                        block_ids=full_blocks, block_scores=None,
                        non_conditioning_tokens=non_conditioning,
                    )
                    probe_out, _, details = condition_forward(
                        mod, q, k, v, num_excl, layer_idx, full_selection, capture_details=True,
                    )
                    scores = oracle_scores(details["probabilities"], details["v_post_rope"])
                    block_scores = scores[oracle_method.lower()].detach().cpu().numpy()
                    blocks = select_scores(block_scores, 128)
                    probe_condition_mass = float(scores["query_cond_mass"].mean())
                    selection = make_result(
                        inference_frame_id=frame, layer_id=li, method=oracle_method,
                        block_budget=128, token_indices=indices_from_blocks(blocks),
                        block_ids=blocks, block_scores=block_scores,
                        non_conditioning_tokens=non_conditioning,
                    )
                    del details, scores
                if selection.actual_nk != selection.selected_token_count + int(mem_masks[layer_idx].sum()) + 4096 + num_excl:
                    raise RuntimeError("Selector actual_nk does not match frozen non-condition memory")
                out, recent, _ = condition_forward(mod, q, k, v, num_excl, layer_idx, selection)
                event = {
                    "event": "condition_select",
                    "frame": frame,
                    "layer": li,
                    "method": selection.method,
                    "block_budget": selection.block_budget,
                    "selected_token_count": selection.selected_token_count,
                    "actual_nk": selection.actual_nk,
                    "recent_score_start": selection.selected_token_count + int(mem_masks[layer_idx].sum()),
                    "recent_score_length": 4096,
                    "num_obj_ptr_tokens": int(num_excl),
                    "block_ids_sha256": __import__("hashlib").sha256(
                        selection.original_token_indices.tobytes()
                    ).hexdigest(),
                    "smr_mask_sha256": __import__("hashlib").sha256(
                        mem_masks[layer_idx].detach().cpu().numpy().tobytes(order="C")
                    ).hexdigest(),
                }
                if capture_block_ids and selection.block_ids is not None:
                    event["block_ids"] = selection.block_ids.tolist()
                if probe_out is not None:
                    event["oracle_uses_candidate_current_state"] = True
                    event["oracle_full_attention_probes"] = 1
                    event["oracle_condition_attention_mass"] = probe_condition_mass
                    event["oracle_probe_relative_l2"] = float(
                        torch.linalg.vector_norm(out - probe_out)
                        / (torch.linalg.vector_norm(probe_out) + 1e-12)
                    )
                events.append(event)
                if output_sink is not None:
                    output_sink.append({
                        "frame": frame, "layer": li,
                        "output": out.detach().float().cpu().numpy().copy(),
                    })
                return out, recent
            return wrapper

        module.forward = make_wrapper(module, original_forward, layer_id)

    def restore():
        for module, original in originals:
            module.forward = original

    return restore
