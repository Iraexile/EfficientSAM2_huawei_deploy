"""MVP05 online sampled-O1 runtime with explicit projection/FLOPs accounting."""
from __future__ import annotations

import hashlib
import math
from typing import Optional

import numpy as np
import torch

from pc.structured_memory.v3_layer_sensitivity.src.block_selection import (
    NUM_TOKENS,
    indices_from_blocks,
)
from pc.structured_memory.v3_practical_u50.src.sampled_o1 import (
    SELECTOR_QUERY_COUNTS,
    attention_mass_scores,
    select_block_ids,
    selector_accounting,
)

EPS = 1e-12
NQ = 4096
D_MODEL = 256
HEAD_DIM = 256
BLOCK_BUDGET = 128
HISTORY_START = 4096
HISTORY_END = 24576


def _linear_flops(tokens: int) -> int:
    return 2 * int(tokens) * D_MODEL * D_MODEL


def _attention_flops(nq: int, nk: int) -> tuple[int, int]:
    return 2 * int(nq) * int(nk) * HEAD_DIM, 2 * int(nq) * int(nk) * HEAD_DIM


def _validate_layout(module, k, num_excl: int, layer_idx: int, mem_mask) -> None:
    if module.mem_info.get("frame_delete_indices"):
        raise RuntimeError("Whole-frame deletion is outside MVP05 scope")
    if module.mem_info["num_maskmem"] != 7 or module.mem_info["num_frame_to_prune"] != 0:
        raise RuntimeError("MVP05 requires num_maskmem=7 and num_frame_to_prune=0")
    if HISTORY_END - HISTORY_START != mem_mask.numel():
        raise RuntimeError("Original SMR mask length mismatch")
    if int(k.shape[1]) != 28672 + int(num_excl):
        raise RuntimeError("Unexpected original memory/frame/pointer layout")
    if layer_idx not in range(4):
        raise RuntimeError(f"Invalid layer index: {layer_idx}")


def _pack(k, v, token_indices: torch.Tensor, mem_mask: torch.Tensor):
    k_condition = k[:, :HISTORY_START, :].index_select(1, token_indices)
    v_condition = v[:, :HISTORY_START, :].index_select(1, token_indices)
    k_history = k[:, HISTORY_START:HISTORY_END, :][:, mem_mask, :]
    v_history = v[:, HISTORY_START:HISTORY_END, :][:, mem_mask, :]
    k_packed = torch.cat((k_condition, k_history, k[:, HISTORY_END:, :]), dim=1)
    v_packed = torch.cat((v_condition, v_history, v[:, HISTORY_END:, :]), dim=1)
    if not k_packed.is_contiguous() or not v_packed.is_contiguous():
        raise RuntimeError("Packed K/V must be contiguous")
    return k_packed, v_packed


def _position_mask(token_indices: torch.Tensor, mem_mask: torch.Tensor) -> torch.Tensor:
    condition_mask = torch.zeros(NUM_TOKENS, dtype=torch.bool, device=mem_mask.device)
    condition_mask[token_indices] = True
    if int(condition_mask.sum()) != len(token_indices):
        raise RuntimeError("Duplicate conditioning Token IDs")
    return torch.cat((condition_mask, mem_mask), dim=0)


def _rotate(module, q_heads, k_heads, *, original_nk: int, combined_mask: torch.Tensor, num_excl: int):
    # Imported lazily so the pure frozen-score module remains independent of SAM2.
    from build_model.window_bypass import apply_rotary_enc_prune

    module.freqs_cis = module.freqs_cis.to(q_heads.device)
    if module.freqs_cis.shape[0] != q_heads.shape[-2]:
        module.freqs_cis = module.compute_cis(end_x=64, end_y=64).to(q_heads.device)
    num_k_rope = int(k_heads.shape[-2]) - int(num_excl)
    q_out, k_rope = apply_rotary_enc_prune(
        q_heads,
        k_heads[:, :, :num_k_rope],
        freqs_cis=module.freqs_cis,
        repeat_freqs_k=module.rope_k_repeat,
        prune_mask=combined_mask,
        N_k=original_nk,
        MTP_id_st=0,
        MTP_id_ed=HISTORY_END,
    )
    if num_excl:
        # Object Pointers bypass RoPE and remain at the original K tail.
        k_out = torch.cat((k_rope, k_heads[:, :, num_k_rope:]), dim=2)
    else:
        k_out = k_rope
    return q_out, k_out


def _attention_output(module, q_heads, k_heads, v_heads):
    dropout_p = module.dropout_p if module.training else 0.0
    scores = q_heads @ k_heads.transpose(-2, -1) / math.sqrt(HEAD_DIM)
    probabilities = torch.softmax(scores, dim=-1)
    probabilities = torch.dropout(probabilities, dropout_p, train=module.training)
    attn = probabilities @ v_heads
    return module.out_proj(module._recombine_heads(attn)), scores, v_heads


def _relative_l2(candidate, reference) -> float:
    return float(
        torch.linalg.vector_norm(candidate.detach() - reference.detach())
        / (torch.linalg.vector_norm(reference.detach()) + EPS)
    )


def sampled_condition_forward(
    module,
    q,
    k,
    v,
    num_k_exclude_rope: int,
    layer_idx: int,
    *,
    method: str,
    frame: int,
    diagnostic: bool = False,
    projection_reuse: bool = False,
):
    """Run sampled selection and real compact Attention with P0 or P1 K handling.

    Q Projection is executed once. Scoring K Projection uses full post-SMR K.
    The default P0 path deliberately repeats compact K Projection/RoPE. The
    opt-in P1 path gathers scoring post-RoPE K without changing selection, V,
    formal Attention, Recent Score or SMR semantics.
    """
    if method not in SELECTOR_QUERY_COUNTS:
        raise ValueError(method)
    mem_masks = module.mem_info["mem_masks"].get(module.mem_info["obj_idx"])
    if not (module.mem_info["enable_mem_prune"] and mem_masks is not None and len(mem_masks) != 0):
        raise RuntimeError("sampled_condition_forward requires active original SMR")
    mem_mask = mem_masks[layer_idx]
    _validate_layout(module, k, num_k_exclude_rope, layer_idx, mem_mask)
    original_nk = int(k.shape[1])
    history_count = int(mem_mask.sum())
    non_conditioning = history_count + NQ + int(num_k_exclude_rope)
    full_nk = NUM_TOKENS + non_conditioning
    actual_nk = BLOCK_BUDGET * 16 + non_conditioning
    all_tokens = torch.arange(NUM_TOKENS, dtype=torch.long, device=k.device)
    full_k_packed, full_v_packed = _pack(k, v, all_tokens, mem_mask)
    full_position_mask = torch.cat((torch.ones(NUM_TOKENS, dtype=torch.bool, device=k.device), mem_mask))

    # One Q Projection serves both scoring and formal compact Attention.
    q_projected = module._separate_heads(module.q_proj(q), module.num_heads)
    score_k_projected = module._separate_heads(module.k_proj(full_k_packed), module.num_heads)
    q_score, k_score = _rotate(
        module, q_projected, score_k_projected,
        original_nk=original_nk, combined_mask=full_position_mask, num_excl=num_k_exclude_rope,
    )
    score_result = attention_mass_scores(q_score, k_score, method=method)
    block_ids = select_block_ids(score_result.block_scores, BLOCK_BUDGET)
    token_np = indices_from_blocks(block_ids)
    token_indices = torch.from_numpy(token_np).to(k.device)

    k_packed, v_packed = _pack(k, v, token_indices, mem_mask)
    v_main = module._separate_heads(module.v_proj(v_packed), module.num_heads)
    if projection_reuse:
        # P1: full scoring K and compact formal K have identical original RoPE IDs.
        q_main = q_score
        k_main = torch.cat((
            k_score[:, :, :HISTORY_START].index_select(2, token_indices),
            k_score[:, :, HISTORY_START:],
        ), dim=2).contiguous()
    else:
        # P0: preserve the historical repeated compact Projection/RoPE path.
        position_mask = _position_mask(token_indices, mem_mask)
        main_k_projected = module._separate_heads(module.k_proj(k_packed), module.num_heads)
        q_main, k_main = _rotate(
            module, q_projected, main_k_projected,
            original_nk=original_nk, combined_mask=position_mask, num_excl=num_k_exclude_rope,
        )
    out, main_scores, v_main = _attention_output(module, q_main, k_main, v_main)
    num_k_rope = actual_nk - int(num_k_exclude_rope)
    recent_start = num_k_rope - NQ
    recent = (main_scores[0, 0, :, recent_start:num_k_rope], v_main[:, :, recent_start:num_k_rope, :])
    module.drop_ratio_log.append(1 - actual_nk / original_nk)

    main_qk, main_pv = _attention_flops(NQ, actual_nk)
    costs = {
        "selector_nk": full_nk,
        **selector_accounting(method, full_nk),
        "q_projection_tokens": NQ,
        "q_projection_flops": _linear_flops(NQ),
        "score_k_projection_tokens": full_nk,
        "score_k_projection_flops": _linear_flops(full_nk),
        "main_k_projection_tokens": 0 if projection_reuse else actual_nk,
        "main_k_projection_flops": 0 if projection_reuse else _linear_flops(actual_nk),
        "main_v_projection_tokens": actual_nk,
        "main_v_projection_flops": _linear_flops(actual_nk),
        "out_projection_tokens": NQ,
        "out_projection_flops": _linear_flops(NQ),
        "main_qk_flops": main_qk,
        "main_pv_flops": main_pv,
        "score_full_v_projection_count": 0,
        "score_attention_output_count": 0,
        "score_pv_flops": 0,
        "formal_compact_k_projection_repeated": not projection_reuse,
        "projection_reuse": bool(projection_reuse),
        "diagnostic_cost_in_formal_accounting": False,
    }
    selection = {
        "block_ids": block_ids,
        "token_indices": token_np,
        "block_scores": score_result.block_scores.detach().float().cpu().numpy().copy(),
        "actual_nk": actual_nk,
        "full_nk": full_nk,
        "history_count": history_count,
        "non_conditioning": non_conditioning,
    }
    diagnostic_rows = []
    if diagnostic:
        if method != "O1":
            raise ValueError("Frozen diagnostics are registered only on the O1 run")
        # Diagnostic-only full probabilities measure true full-Query mass retention
        # for every selected set. They are not part of formal selector accounting.
        full_probabilities = torch.softmax(q_score @ k_score.transpose(-2, -1) / math.sqrt(HEAD_DIM), dim=-1)
        condition_per_query = full_probabilities[0, 0, :, :NUM_TOKENS].sum(dim=1)
        full_condition_mass = float(condition_per_query.mean())
        full_v = module._separate_heads(module.v_proj(full_v_packed), module.num_heads)
        e0_out, _, _ = _attention_output(module, q_score, k_score, full_v)
        o1_out = out
        o1_scores = score_result.block_scores
        o1_ids = block_ids
        for candidate_method in ("O1", "S256", "S64"):
            if candidate_method == "O1":
                candidate_result = score_result
                candidate_ids = o1_ids
                candidate_tokens = token_np
                candidate_out = o1_out
            else:
                candidate_result = attention_mass_scores(q_score, k_score, method=candidate_method)
                candidate_ids = select_block_ids(candidate_result.block_scores, BLOCK_BUDGET)
                candidate_tokens = indices_from_blocks(candidate_ids)
                candidate_token_tensor = torch.from_numpy(candidate_tokens).to(k.device)
                candidate_k_packed, candidate_v_packed = _pack(k, v, candidate_token_tensor, mem_mask)
                candidate_mask = _position_mask(candidate_token_tensor, mem_mask)
                candidate_k_projected = module._separate_heads(module.k_proj(candidate_k_packed), module.num_heads)
                candidate_v = module._separate_heads(module.v_proj(candidate_v_packed), module.num_heads)
                candidate_q, candidate_k = _rotate(
                    module, q_projected, candidate_k_projected,
                    original_nk=original_nk, combined_mask=candidate_mask, num_excl=num_k_exclude_rope,
                )
                candidate_out, _, _ = _attention_output(module, candidate_q, candidate_k, candidate_v)
            candidate_score_np = candidate_result.block_scores.detach().float().cpu().numpy()
            o1_score_np = o1_scores.detach().float().cpu().numpy()
            score_delta = candidate_score_np.astype(np.float64) - o1_score_np.astype(np.float64)
            intersection = int(np.intersect1d(candidate_ids, o1_ids).size)
            union = int(np.union1d(candidate_ids, o1_ids).size)
            selected_tensor = torch.from_numpy(candidate_tokens).to(k.device)
            selected_per_query = full_probabilities[0, 0].index_select(1, selected_tensor).sum(dim=1)
            retained_mass = float(selected_per_query.mean())
            query_loss = (condition_per_query - selected_per_query).detach().float().cpu().numpy()
            diagnostic_rows.append({
                "frame": int(frame), "layer": int(layer_idx), "method": candidate_method,
                "query_count": SELECTOR_QUERY_COUNTS[candidate_method],
                "recall_at_128": intersection / BLOCK_BUDGET,
                "jaccard_at_128": intersection / union,
                "score_max_absolute_error_vs_o1": float(np.abs(score_delta).max()),
                "score_mean_absolute_error_vs_o1": float(np.abs(score_delta).mean()),
                "score_rmse_vs_o1": float(np.sqrt(np.mean(score_delta ** 2))),
                "score_relative_l2_vs_o1": float(np.linalg.norm(score_delta) / (np.linalg.norm(o1_score_np.astype(np.float64)) + EPS)),
                "full_condition_attention_mass": full_condition_mass,
                "retained_condition_attention_mass": retained_mass,
                "condition_mass_retention": retained_mass / (full_condition_mass + EPS),
                "excluded_global_attention_mass": full_condition_mass - retained_mass,
                "query_mass_loss_p90": float(np.quantile(query_loss, 0.9, method="linear")),
                "query_mass_loss_p99": float(np.quantile(query_loss, 0.99, method="linear")),
                "query_mass_loss_max": float(query_loss.max()),
                "compact_output_relative_l2_vs_full_e0": _relative_l2(candidate_out, e0_out),
                "compact_output_relative_l2_vs_o1": _relative_l2(candidate_out, o1_out),
                "diagnostic_only_not_formal_cost": True,
                "block_ids_sha256": hashlib.sha256(np.asarray(candidate_ids, dtype=np.int64).tobytes(order="C")).hexdigest(),
            })
        del full_probabilities, full_v, e0_out
    return out, recent, selection, costs, diagnostic_rows


def install_sampled_selector(
    predictor,
    *,
    method: str,
    events: list,
    frame_state: dict,
    active_frames: set[int],
    consumed_sink: dict,
    diagnostic_frames: Optional[set[int]] = None,
    diagnostic_sink: Optional[list] = None,
    selection_sink: Optional[dict] = None,
    projection_reuse: bool = False,
):
    """Install per-layer E0/O1/S256/S64 wrappers and return a restore callback."""
    if method not in ("E0", *SELECTOR_QUERY_COUNTS):
        raise ValueError(method)
    diagnostic_frames = diagnostic_frames or set()
    originals = []
    for layer_id, layer in enumerate(predictor.memory_attention.layers):
        module = layer.cross_attn_image
        original_forward = module.forward
        originals.append((module, original_forward))

        def make_wrapper(mod, original, li):
            def wrapper(*args, **kwargs):
                mem_masks = mod.mem_info["mem_masks"].get(mod.mem_info["obj_idx"])
                smr_active = bool(mod.mem_info["enable_mem_prune"] and mem_masks is not None and len(mem_masks) != 0)
                frame = int(frame_state["frame"])
                if not smr_active or frame not in active_frames:
                    return original(*args, **kwargs)
                q = args[0] if len(args) > 0 else kwargs["q"]
                k = args[1] if len(args) > 1 else kwargs["k"]
                v = args[2] if len(args) > 2 else kwargs["v"]
                num_excl = int(args[3] if len(args) > 3 else kwargs.get("num_k_exclude_rope", 0))
                layer_idx = int(args[4] if len(args) > 4 else kwargs.get("layer_idx", li))
                mem_mask = mem_masks[layer_idx]
                history_count = int(mem_mask.sum())
                non_conditioning = history_count + NQ + num_excl
                full_nk = NUM_TOKENS + non_conditioning
                consumed_sink[(frame, li)] = mem_mask.detach().cpu().numpy().copy()
                if method == "E0":
                    out, recent = original(*args, **kwargs)
                    actual_nk = full_nk
                    block_ids = np.arange(256, dtype=np.int64)
                    token_np = indices_from_blocks(block_ids)
                    main_qk, main_pv = _attention_flops(NQ, actual_nk)
                    costs = {
                        **selector_accounting("S64", 0),
                        "selector_query_count": 0,
                        "selector_nk": 0,
                        "q_projection_tokens": NQ,
                        "q_projection_flops": _linear_flops(NQ),
                        "score_k_projection_tokens": 0,
                        "score_k_projection_flops": 0,
                        "main_k_projection_tokens": actual_nk,
                        "main_k_projection_flops": _linear_flops(actual_nk),
                        "main_v_projection_tokens": actual_nk,
                        "main_v_projection_flops": _linear_flops(actual_nk),
                        "out_projection_tokens": NQ,
                        "out_projection_flops": _linear_flops(NQ),
                        "main_qk_flops": main_qk,
                        "main_pv_flops": main_pv,
                        "score_full_v_projection_count": 0,
                        "score_attention_output_count": 0,
                        "score_pv_flops": 0,
                        "formal_compact_k_projection_repeated": False,
                        "diagnostic_cost_in_formal_accounting": False,
                    }
                    for key in ("selector_qk_flops", "selector_softmax_flops", "selector_block_reduction_flops", "selector_topk_comparisons_upper_bound"):
                        costs[key] = 0
                else:
                    run_diagnostic = frame in diagnostic_frames
                    out, recent, selection, costs, rows = sampled_condition_forward(
                        mod, q, k, v, num_excl, layer_idx,
                        method=method, frame=frame, diagnostic=run_diagnostic,
                        projection_reuse=projection_reuse,
                    )
                    actual_nk = selection["actual_nk"]
                    block_ids = selection["block_ids"]
                    token_np = selection["token_indices"]
                    if selection_sink is not None:
                        selection_sink[(frame, li)] = selection
                    if diagnostic_sink is not None:
                        diagnostic_sink.extend(rows)
                event = {
                    "event": "condition_select", "frame": frame, "layer": li,
                    "method": method, "block_budget": 256 if method == "E0" else BLOCK_BUDGET,
                    "block_ids": block_ids.tolist(),
                    "block_ids_sha256": hashlib.sha256(np.asarray(block_ids, dtype=np.int64).tobytes(order="C")).hexdigest(),
                    "token_ids_sha256": hashlib.sha256(token_np.tobytes(order="C")).hexdigest(),
                    "selected_condition_tokens": len(token_np),
                    "actual_nk": int(actual_nk),
                    "full_post_smr_nk": int(full_nk),
                    "pre_smr_input_nk": int(k.shape[1]),
                    "history_token_count": history_count,
                    "non_conditioning_tokens": non_conditioning,
                    "recent_score_start": int(actual_nk - num_excl - NQ),
                    "recent_score_length": NQ,
                    "num_obj_ptr_tokens": num_excl,
                    "original_path": method == "E0",
                    "candidate_current_state": True,
                    "diagnostic_frame": bool(frame in diagnostic_frames and method == "O1"),
                    "smr_mask_sha256": hashlib.sha256(mem_mask.detach().cpu().numpy().tobytes(order="C")).hexdigest(),
                    **costs,
                }
                events.append(event)
                return out, recent
            return wrapper

        module.forward = make_wrapper(module, original_forward, layer_id)

    def restore():
        for module, original in originals:
            module.forward = original

    return restore
