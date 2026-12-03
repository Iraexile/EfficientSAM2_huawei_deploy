"""Independent per-layer conditioning-budget runtime for V3-MVP02.

Full-budget layers call the original vendor forward directly. Approximate layers
use candidate-current-state O1/O2 probes or an explicit selector, then execute a
real pre-projection Gather with original coordinates and recent-frame semantics.
"""
from __future__ import annotations

import hashlib
import math
import sys
from typing import Callable, Optional, Sequence

import numpy as np
import torch

from .assets import SM_ROOT
from .block_selection import (
    NUM_TOKENS, SelectionResult, indices_from_blocks, make_result, select_scores,
)
from .replay import oracle_scores

sys.path.insert(0, str(SM_ROOT))
import p0_smr_trace as p0  # noqa: E402
from build_model.window_bypass import apply_rotary_enc_prune  # noqa: E402

EPS = 1e-12


def validate_budgets(budgets: Sequence[int]) -> tuple[int, int, int, int]:
    values = tuple(int(v) for v in budgets)
    if len(values) != 4 or any(not 1 <= v <= 256 for v in values):
        raise ValueError(f"condition_block_budget must contain four values in [1,256]: {values}")
    return values


def condition_forward(
    module, q, k, v, num_k_exclude_rope, layer_idx, selection: SelectionResult,
    capture_details: bool = False,
):
    """Run original SMR with a real conditioning Gather before K/V projection."""
    if layer_idx is None:
        raise ValueError("layer_idx is required")
    mem_masks = module.mem_info["mem_masks"].get(module.mem_info["obj_idx"])
    if not (module.mem_info["enable_mem_prune"] and mem_masks is not None and len(mem_masks) != 0):
        raise RuntimeError("condition_forward requires the active original SMR path")
    if module.mem_info.get("frame_delete_indices"):
        raise RuntimeError("Whole-frame deletion is outside V3-MVP02 scope")
    if module.mem_info["num_maskmem"] != 7 or module.mem_info["num_frame_to_prune"] != 0:
        raise RuntimeError("V3-MVP02 requires num_maskmem=7 and num_frame_to_prune=0")
    mem_mask = mem_masks[layer_idx]
    _, original_nk, _ = k.shape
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
        raise RuntimeError(f"Selection Nk mismatch: {selection.actual_nk} != {expected_nk}")

    k_condition = k[:, :original_start, :].index_select(1, token_indices)
    v_condition = v[:, :original_start, :].index_select(1, token_indices)
    k_history = k[:, original_start:original_end, :][:, mem_mask, :]
    v_history = v[:, original_start:original_end, :][:, mem_mask, :]
    k_packed = torch.cat((k_condition, k_history, k[:, original_end:, :]), dim=1)
    v_packed = torch.cat((v_condition, v_history, v[:, original_end:, :]), dim=1)
    if not k_packed.is_contiguous() or not v_packed.is_contiguous():
        raise RuntimeError("Packed K/V must be contiguous")
    module.drop_ratio_log.append(1 - selection.actual_nk / original_nk)

    q_heads = module._separate_heads(module.q_proj(q), module.num_heads)
    k_heads = module._separate_heads(module.k_proj(k_packed), module.num_heads)
    v_heads = module._separate_heads(module.v_proj(v_packed), module.num_heads)
    module.freqs_cis = module.freqs_cis.to(q.device)
    if module.freqs_cis.shape[0] != q_heads.shape[-2]:
        module.freqs_cis = module.compute_cis(end_x=64, end_y=64).to(q.device)
    num_k_rope = selection.actual_nk - num_k_exclude_rope
    combined_position_mask = torch.cat((condition_mask, mem_mask), dim=0)
    q_heads, k_heads[:, :, :num_k_rope] = apply_rotary_enc_prune(
        q_heads, k_heads[:, :, :num_k_rope], freqs_cis=module.freqs_cis,
        repeat_freqs_k=module.rope_k_repeat, prune_mask=combined_position_mask,
        N_k=original_nk, MTP_id_st=0, MTP_id_ed=original_end,
    )
    dropout_p = module.dropout_p if module.training else 0.0
    scores = q_heads @ k_heads.transpose(-2, -1) / math.sqrt(q_heads.size(-1))
    probabilities = torch.softmax(scores, dim=-1)
    probabilities = torch.dropout(probabilities, dropout_p, train=module.training)
    attn = probabilities @ v_heads
    out = module.out_proj(module._recombine_heads(attn))
    recent_start = num_k_rope - 4096
    recent = (scores[0, 0, :, recent_start:num_k_rope], v_heads[:, :, recent_start:num_k_rope, :])
    details = None
    if capture_details:
        details = {
            "probabilities": probabilities, "v_post_rope": v_heads,
            "q_post_rope": q_heads, "k_post_rope": k_heads,
            "k_packed_pre_projection": k_packed, "v_packed_pre_projection": v_packed,
            "recent_start": recent_start, "recent_end": num_k_rope,
            "condition_mask": condition_mask,
        }
    return out, recent, details


def install_layer_budget_selector(
    predictor, budgets: Sequence[int], events: list, frame_state: dict, *,
    selector: Optional[Callable[[int, int, int, int], SelectionResult]] = None,
    oracle_method: Optional[str] = None, active_frames: Optional[set[int]] = None,
    output_sink: Optional[list] = None, capture_block_ids: bool = False,
):
    """Install independent wrappers and return a restore callback.

    ``condition_block_budget=[B0,B1,B2,B3]`` is represented by ``budgets``.
    A 256-block layer always follows the untouched original path and never pays
    an Oracle probe. Non-full Oracle selection uses only the candidate's own
    current q/k/v; no P0 or future-run state is read.
    """
    budgets = validate_budgets(budgets)
    if oracle_method not in (None, "O1", "O2"):
        raise ValueError(f"Unsupported online oracle: {oracle_method}")
    if oracle_method is None and selector is None and any(v < 256 for v in budgets):
        raise ValueError("A selector is required for non-full budgets")
    originals = []

    for layer_id, layer in enumerate(predictor.memory_attention.layers):
        module = layer.cross_attn_image
        original_forward = module.forward
        originals.append((module, original_forward))

        def make_wrapper(mod, original, li):
            def wrapper(*args, **kwargs):
                mem_masks = mod.mem_info["mem_masks"].get(mod.mem_info["obj_idx"])
                smr_active = bool(mod.mem_info["enable_mem_prune"]) and mem_masks is not None and len(mem_masks) != 0
                frame = int(frame_state["frame"])
                selected_frame = active_frames is None or frame in active_frames
                q = args[0] if len(args) > 0 else kwargs["q"]
                k = args[1] if len(args) > 1 else kwargs["k"]
                v = args[2] if len(args) > 2 else kwargs["v"]
                num_excl = args[3] if len(args) > 3 else kwargs.get("num_k_exclude_rope", 0)
                layer_idx = args[4] if len(args) > 4 else kwargs.get("layer_idx", li)
                budget = budgets[li]
                if not smr_active or not selected_frame:
                    return original(*args, **kwargs)

                non_conditioning = int(mem_masks[layer_idx].sum()) + 4096 + int(num_excl)
                probe_out = None
                probe_condition_mass = None
                if budget == 256:
                    # Mandatory original-path fast path; instrumentation is read-only.
                    out, recent = original(*args, **kwargs)
                    selection = None
                else:
                    if oracle_method is None:
                        selection = selector(frame, li, non_conditioning, budget)
                        if selection.block_budget != budget:
                            raise RuntimeError("Selector returned the wrong per-layer budget")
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
                        blocks = select_scores(block_scores, budget)
                        probe_condition_mass = float(scores["query_cond_mass"].mean())
                        selection = make_result(
                            inference_frame_id=frame, layer_id=li, method=oracle_method,
                            block_budget=budget, token_indices=indices_from_blocks(blocks),
                            block_ids=blocks, block_scores=block_scores,
                            non_conditioning_tokens=non_conditioning,
                        )
                        del details, scores
                    out, recent, _ = condition_forward(mod, q, k, v, num_excl, layer_idx, selection)

                actual_nk = budget * 16 + non_conditioning
                event = {
                    "event": "condition_select", "frame": frame, "layer": li,
                    "method": "E0" if selection is None else selection.method,
                    "block_budget": budget, "selected_token_count": budget * 16,
                    "actual_nk": actual_nk, "original_path": budget == 256,
                    "history_token_count": int(mem_masks[layer_idx].sum()),
                    "non_conditioning_tokens": non_conditioning,
                    "pre_smr_input_nk": int(k.shape[1]),
                    "recent_score_start": budget * 16 + int(mem_masks[layer_idx].sum()),
                    "recent_score_length": 4096, "num_obj_ptr_tokens": int(num_excl),
                    "smr_mask_sha256": hashlib.sha256(
                        mem_masks[layer_idx].detach().cpu().numpy().tobytes(order="C")
                    ).hexdigest(),
                }
                if selection is not None:
                    event["block_ids_sha256"] = hashlib.sha256(
                        selection.original_token_indices.tobytes()
                    ).hexdigest()
                    if capture_block_ids:
                        event["block_ids"] = selection.block_ids.tolist()
                if probe_out is not None:
                    event.update({
                        "oracle_uses_candidate_current_state": True,
                        "oracle_full_attention_probes": 1,
                        "oracle_condition_attention_mass": probe_condition_mass,
                        "oracle_probe_relative_l2": float(
                            torch.linalg.vector_norm(out - probe_out)
                            / (torch.linalg.vector_norm(probe_out) + EPS)
                        ),
                    })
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
