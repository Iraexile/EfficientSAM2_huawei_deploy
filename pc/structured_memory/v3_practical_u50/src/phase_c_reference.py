"""Independent PyTorch Runtime references for Phase C online serial graphs."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
SM = WORKSPACE / "pc" / "structured_memory"
for path in (HERE, SM, WORKSPACE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from export_replay import Trace, configure_original_mem_info, original_replay  # noqa: E402
from phase_c_graph import PHASE_C_LAYER_OUTPUTS  # noqa: E402
from pc.structured_memory.v3_practical_u50.src.sampled_runtime import (  # noqa: E402
    HISTORY_END, HISTORY_START, NQ, _attention_output, _pack, _position_mask, _rotate,
    install_sampled_selector,
)
from pc.structured_memory.v3_practical_u50.src.sampled_o1 import QUERY_INDICES  # noqa: E402


def dense_reference(predictor, trace: Trace) -> dict[str, np.ndarray]:
    return original_replay(predictor, trace, [np.arange(256, dtype=np.int64) for _ in range(4)], full=True)


def online_reference(predictor, trace: Trace, mode: str, diagnostic: bool = False):
    """Run the real four-layer PyTorch S64 Runtime; never inject online IDs."""
    if mode not in ("C1", "C2"):
        raise ValueError(mode)
    device = next(predictor.parameters()).device
    pointer_values = [int(event["num_obj_ptr_tokens"]) for event in trace.manifest["target_events"]]
    if len(set(pointer_values)) != 1:
        raise RuntimeError("Pointer count differs across layers")
    num_ptr = pointer_values[0]
    curr = trace.load("ma_input/curr", device)
    curr_pos = trace.load("ma_input/curr_pos", device)
    memory = trace.load("ma_input/memory", device)
    memory_pos = trace.load("ma_input/memory_pos", device)
    masks = [trace.load(f"layer{layer}/history_mask", device).bool() for layer in range(4)]
    configure_original_mem_info(predictor, masks)
    events, selections, outputs, captured = [], {}, {}, {}
    handles = []
    restore = install_sampled_selector(
        predictor, method="S64", events=events, frame_state={"frame": 7},
        active_frames={7}, consumed_sink={}, selection_sink=selections,
        projection_reuse=(mode == "C2"),
    )

    def final_hook(module, args, output):
        outputs["output"] = output.detach().float().cpu().numpy().copy()

    handles.append(predictor.memory_attention.register_forward_hook(final_hook))
    for layer_id, layer in enumerate(predictor.memory_attention.layers):
        def pre_hook(module, args, kwargs, li=layer_id):
            if diagnostic:
                values = [args[index] if len(args) > index else kwargs[name]
                          for index, name in enumerate(("q", "k", "v"))]
                captured[li] = tuple(value.detach().cpu() for value in values)

        def ca_hook(module, args, output, li=layer_id):
            outputs[f"ca{li}"] = output[0].detach().float().cpu().numpy().copy()
            outputs[f"recent_scores{li}"] = output[1][0].detach().float().cpu().numpy().copy()
            outputs[f"recent_v{li}"] = output[1][1].detach().float().cpu().numpy().copy()

        def layer_hook(module, args, output, li=layer_id):
            outputs[f"layer{li}"] = output.detach().float().cpu().numpy().copy()

        if diagnostic:
            handles.append(layer.cross_attn_image.register_forward_pre_hook(pre_hook, with_kwargs=True))
        handles.append(layer.cross_attn_image.register_forward_hook(ca_hook))
        handles.append(layer.register_forward_hook(layer_hook))
    try:
        with torch.inference_mode():
            predictor.memory_attention(
                curr=curr, memory=memory, curr_pos=curr_pos, memory_pos=memory_pos,
                num_obj_ptr_tokens=num_ptr,
            )
    finally:
        for handle in handles:
            handle.remove()
        restore()
    if len(events) != 4 or len(selections) != 4:
        raise RuntimeError(f"Online Runtime did not execute four S64 selections: {len(events)}")
    for layer in range(4):
        selection = selections[(7, layer)]
        outputs[f"block_ids{layer}"] = np.asarray(selection["block_ids"], dtype=np.int64)
        outputs[f"block_scores{layer}"] = np.asarray(selection["block_scores"], dtype=np.float32)
        token_ids = np.asarray(selection["token_indices"], dtype=np.int64)
        history_ids = 4096 + np.nonzero(trace.numpy(f"layer{layer}/history_mask").astype(bool))[0].astype(np.int64)
        outputs[f"position_ids{layer}"] = np.concatenate((
            token_ids, history_ids, np.arange(24576, 28672, dtype=np.int64),
        )).astype(np.int64)
    if diagnostic:
        outputs.update(_reconstruct_online_intermediates(predictor, trace, mode, selections, captured, num_ptr))
    return outputs, events


def _reconstruct_online_intermediates(predictor, trace: Trace, mode: str, selections: dict,
                                      captured: dict, num_ptr: int) -> dict[str, np.ndarray]:
    """Recompute tensor-level references from captured real Runtime Q/K/V inputs.

    This is reference-only work after the serial Runtime has finished. No tensor
    is inserted into any downstream layer or used to replace online selection.
    """
    result = {}
    for layer, base in enumerate(predictor.memory_attention.layers):
        module = base.cross_attn_image
        q, k, v = (value.to(next(predictor.parameters()).device) for value in captured[layer])
        mem_mask = trace.load(f"layer{layer}/history_mask", q.device).bool()
        original_nk = int(k.shape[1])
        all_tokens = torch.arange(4096, dtype=torch.long, device=q.device)
        full_k, _ = _pack(k, v, all_tokens, mem_mask)
        full_mask = torch.cat((torch.ones(4096, dtype=torch.bool, device=q.device), mem_mask))
        q_projected = module._separate_heads(module.q_proj(q), module.num_heads)
        score_k_projected = module._separate_heads(module.k_proj(full_k), module.num_heads)
        q_post, score_k = _rotate(
            module, q_projected, score_k_projected, original_nk=original_nk,
            combined_mask=full_mask, num_excl=num_ptr,
        )
        sampled_q = q_post.index_select(2, torch.from_numpy(QUERY_INDICES["S64"]).to(q.device))
        s64_scores = sampled_q @ score_k.transpose(-2, -1) / math.sqrt(256)
        token_ids = torch.from_numpy(selections[(7, layer)]["token_indices"]).to(q.device)
        k_packed, v_packed = _pack(k, v, token_ids, mem_mask)
        if mode == "C1":
            position_mask = _position_mask(token_ids, mem_mask)
            main_k_projected = module._separate_heads(module.k_proj(k_packed), module.num_heads)
            _, k_main = _rotate(
                module, q_projected, main_k_projected, original_nk=original_nk,
                combined_mask=position_mask, num_excl=num_ptr,
            )
        else:
            k_main = torch.cat((
                score_k[:, :, :HISTORY_START].index_select(2, token_ids),
                score_k[:, :, HISTORY_START:],
            ), dim=2).contiguous()
        v_main = module._separate_heads(module.v_proj(v_packed), module.num_heads)
        tensors = {
            "s64_scores": s64_scores,
            "q_post_rope": q_post,
            "k_packed_pre_projection": k_packed,
            "v_packed_pre_projection": v_packed,
            "k_packed_post_rope": k_main,
            "v_projected": v_main,
        }
        for name, value in tensors.items():
            result[f"{name}{layer}"] = value.detach().float().cpu().numpy().copy()
    return result


def expected_output_names(mode: str, diagnostic: bool) -> list[str]:
    if mode == "C0":
        from replay_graph import DIAGNOSTIC_OUTPUTS
        return DIAGNOSTIC_OUTPUTS if diagnostic else ["output"]
    names = ["output"] + ([f"{kind}{layer}" for layer in range(4) for kind in PHASE_C_LAYER_OUTPUTS]
                          if diagnostic else [f"block_ids{layer}" for layer in range(4)])
    return names
