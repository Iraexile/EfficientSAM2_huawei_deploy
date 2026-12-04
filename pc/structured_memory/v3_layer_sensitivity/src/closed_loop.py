"""Phase D closed-loop instrumentation without changing the A/B/C runtime."""
from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np
import torch

from .block_selection import indices_from_blocks, make_result, select_scores
from .replay import oracle_scores
from .runtime import condition_forward, validate_budgets

EPS = 1e-12
NQ = 4096
D_MODEL = 256


def attention_flops(nk: int) -> dict:
    return {
        "qk_flops": int(2 * NQ * int(nk) * D_MODEL),
        "pv_flops": int(2 * NQ * int(nk) * D_MODEL),
    }


def install_phase_d_trace(predictor, frame_state: dict, active_frames: set[int], sink: dict):
    """Read-only hooks for CA, layer output, and final Memory Attention output."""
    handles = []

    def active():
        return int(frame_state["frame"]) in active_frames

    for layer_id, layer in enumerate(predictor.memory_attention.layers):
        def layer_hook(module, args, kwargs, output, li=layer_id):
            if active():
                sink[(int(frame_state["frame"]), li, "layer_output")] = (
                    output.detach().float().cpu().numpy().copy()
                )

        def ca_hook(module, args, output, li=layer_id):
            if active():
                sink[(int(frame_state["frame"]), li, "ca_output")] = (
                    output[0].detach().float().cpu().numpy().copy()
                )

        handles.append(layer.register_forward_hook(layer_hook, with_kwargs=True))
        handles.append(layer.cross_attn_image.register_forward_hook(ca_hook))

    def final_hook(module, args, output):
        if active():
            sink[(int(frame_state["frame"]), -1, "memory_attention_output")] = (
                output.detach().float().cpu().numpy().copy()
            )

    handles.append(predictor.memory_attention.register_forward_hook(final_hook))

    def restore():
        for handle in handles:
            handle.remove()

    return restore


def install_phase_d_selector(
    predictor, budgets: Sequence[int], events: list, frame_state: dict,
    active_frames: set[int], consumed_sink: dict,
):
    """Top-K O1 per-layer budgets with explicit mass and QK/PV accounting.

    A 256-block layer calls the untouched original module and never runs an
    additional probe. Its local compression error and mass loss are zero by
    construction; full condition mass is deliberately not re-probed. Overall
    drift versus E0 is measured separately by the read-only trace hooks.
    """
    budgets = validate_budgets(budgets)
    originals = []

    for layer_id, layer in enumerate(predictor.memory_attention.layers):
        module = layer.cross_attn_image
        original_forward = module.forward
        originals.append((module, original_forward))

        def make_wrapper(mod, original, li):
            def wrapper(*args, **kwargs):
                mem_masks = mod.mem_info["mem_masks"].get(mod.mem_info["obj_idx"])
                smr_active = bool(
                    mod.mem_info["enable_mem_prune"] and mem_masks is not None and len(mem_masks) != 0
                )
                frame = int(frame_state["frame"])
                if not smr_active or frame not in active_frames:
                    return original(*args, **kwargs)
                q = args[0] if len(args) > 0 else kwargs["q"]
                k = args[1] if len(args) > 1 else kwargs["k"]
                v = args[2] if len(args) > 2 else kwargs["v"]
                num_excl = args[3] if len(args) > 3 else kwargs.get("num_k_exclude_rope", 0)
                layer_idx = args[4] if len(args) > 4 else kwargs.get("layer_idx", li)
                budget = int(budgets[li])
                mem_mask = mem_masks[layer_idx]
                non_conditioning = int(mem_mask.sum()) + 4096 + int(num_excl)
                consumed_sink[(frame, li)] = mem_mask.detach().cpu().numpy().copy()
                full_blocks = np.arange(256, dtype=np.int64)
                probe_out = None
                full_mass = retained_mass = None
                query_loss_p50 = query_loss_p90 = query_loss_p99 = query_loss_max = 0.0
                excluded_mass = 0.0
                retention = 1.0
                probe_nk = 0
                if budget == 256:
                    out, recent = original(*args, **kwargs)
                    blocks = full_blocks
                    actual_nk = non_conditioning + 4096
                    method = "E0"
                    local_error = 0.0
                    mass_basis = "full original path; no extra probe; complete mass not separately measured"
                else:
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
                    block_scores = scores["o1"].detach().cpu().numpy()
                    blocks = select_scores(block_scores, budget)
                    selection = make_result(
                        inference_frame_id=frame, layer_id=li, method="O1",
                        block_budget=budget, token_indices=indices_from_blocks(blocks),
                        block_ids=blocks, block_scores=block_scores,
                        non_conditioning_tokens=non_conditioning,
                    )
                    probabilities = details["probabilities"][0, 0]
                    selected_indices = torch.from_numpy(selection.original_token_indices).to(probabilities.device)
                    selected_per_query = probabilities.index_select(1, selected_indices).sum(dim=1)
                    condition_per_query = scores["query_cond_mass"]
                    query_loss = (condition_per_query - selected_per_query).detach().float().cpu().numpy()
                    full_mass = float(condition_per_query.mean())
                    retained_mass = float(selected_per_query.mean())
                    excluded_mass = float(query_loss.mean())
                    retention = float(retained_mass / (full_mass + EPS))
                    query_loss_p50, query_loss_p90, query_loss_p99 = [
                        float(x) for x in np.quantile(query_loss, [0.5, 0.9, 0.99], method="linear")
                    ]
                    query_loss_max = float(query_loss.max())
                    probe_nk = int(full_selection.actual_nk)
                    out, recent, _ = condition_forward(
                        mod, q, k, v, num_excl, layer_idx, selection,
                    )
                    actual_nk = int(selection.actual_nk)
                    method = "O1"
                    local_error = float(
                        torch.linalg.vector_norm(out - probe_out)
                        / (torch.linalg.vector_norm(probe_out) + EPS)
                    )
                    mass_basis = "candidate-current-state full O1 attention probe"
                    del details, scores, probabilities, selected_per_query, condition_per_query, query_loss
                main_flops = attention_flops(actual_nk)
                probe_flops = attention_flops(probe_nk) if probe_nk else {"qk_flops": 0, "pv_flops": 0}
                event = {
                    "event": "condition_select", "frame": frame, "layer": li,
                    "method": method, "block_budget": budget,
                    "block_ids": blocks.tolist(),
                    "block_ids_sha256": hashlib.sha256(
                        indices_from_blocks(blocks).tobytes(order="C")
                    ).hexdigest(),
                    "selected_condition_tokens": budget * 16,
                    "condition_compression_rate": budget / 256.0,
                    "actual_nk": int(actual_nk), "probe_nk": int(probe_nk),
                    "pre_smr_input_nk": int(k.shape[1]),
                    "history_token_count": int(mem_mask.sum()),
                    "non_conditioning_tokens": int(non_conditioning),
                    "num_obj_ptr_tokens": int(num_excl),
                    "original_path": budget == 256,
                    "oracle_full_attention_probes": int(budget != 256),
                    "oracle_uses_candidate_current_state": budget != 256,
                    "full_condition_attention_mass": full_mass,
                    "retained_condition_mass": retained_mass,
                    "condition_mass_retention": retention,
                    "excluded_global_mass": excluded_mass,
                    "query_mass_loss_p50": query_loss_p50,
                    "query_mass_loss_p90": query_loss_p90,
                    "query_mass_loss_p99": query_loss_p99,
                    "query_mass_loss_max": query_loss_max,
                    "local_ca_relative_l2": local_error,
                    "mass_basis": mass_basis,
                    "main_qk_flops": main_flops["qk_flops"],
                    "main_pv_flops": main_flops["pv_flops"],
                    "probe_qk_flops": probe_flops["qk_flops"],
                    "probe_pv_flops": probe_flops["pv_flops"],
                    "total_qk_flops_including_probe": main_flops["qk_flops"] + probe_flops["qk_flops"],
                    "total_pv_flops_including_probe": main_flops["pv_flops"] + probe_flops["pv_flops"],
                    "smr_mask_sha256": hashlib.sha256(
                        mem_mask.detach().cpu().numpy().tobytes(order="C")
                    ).hexdigest(),
                }
                events.append(event)
                return out, recent
            return wrapper

        module.forward = make_wrapper(module, original_forward, layer_id)

    def restore():
        for module, original in originals:
            module.forward = original

    return restore
