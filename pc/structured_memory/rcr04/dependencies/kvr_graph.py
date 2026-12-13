"""KVR-02 online four-layer graphs: R0/R1/R4 with runtime tail positions.

All three variants share the frozen U50-S64-P1 algorithm. The only difference
is the materialization of the condition (F0) K/V: R0 recomputes condition
K Projection + RoPE every frame; R1 consumes a cross-frame cached merged
Post-RoPE condition K; R4 additionally gathers a lazily built Projected V
cache and computes v_proj only for miss tokens inside the graph (dynamic
NonZero path).

tail_positions is a graph input instead of a baked buffer so that one graph
covers every video/frame with the same memory length. The values and ops are
identical to the frozen C2 semantics; only the constant boundary changed.

ONNX-export safety rules: no Python branches on tensor-derived values, no
int() casts of runtime tensors, no data-dependent static shapes. num_ptr is
an int64 scalar input and drives dynamic slicing.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
SM = WORKSPACE / "pc" / "structured_memory"
V3SRC = SM / "v3_practical_u50" / "src"
for path in (HERE, SM, V3SRC, WORKSPACE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from replay_graph import rotate_real  # noqa: E402
from b1_graphs import canonical_topk  # noqa: E402
from phase_c_graph import OnlineSerialGraph  # noqa: E402
from pc.structured_memory.v3_practical_u50.src.sampled_o1 import QUERY_INDICES  # noqa: E402

KVR_MODES = ("R0", "R1", "R4")
KVR_OUTPUTS = ["output", *[f"block_ids{l}" for l in range(4)],
               *[f"smr_token_ids{l}" for l in range(4)],
               *[f"smr_boundary_gap{l}" for l in range(4)]]
KVR_R4_EXTRA_OUTPUTS = [*[f"v_miss_flags{l}" for l in range(4)],
                        *[f"v_miss_values{l}" for l in range(4)]]
KVR_DIAGNOSTIC_OUTPUTS = [*[f"block_scores{l}" for l in range(4)],
                          *[f"smr_mass{l}" for l in range(4)]]


def canonical_ascending(ids: torch.Tensor) -> torch.Tensor:
    count = ids.numel()
    ranks = (ids.unsqueeze(0) < ids.unsqueeze(1)).sum(dim=1)
    one_hot = torch.nn.functional.one_hot(ranks, count).to(ids.dtype)
    return (one_hot * ids.unsqueeze(1)).sum(dim=0)


def kvr_output_names(mode: str, diagnostic: bool = False) -> list[str]:
    names = list(KVR_OUTPUTS)
    if mode == "R4":
        names += list(KVR_R4_EXTRA_OUTPUTS)
    if diagnostic:
        names += list(KVR_DIAGNOSTIC_OUTPUTS)
    return names


def layer_input_names(mode: str) -> list[str]:
    """Per-layer input names in forward order (layer 0..3 concatenated)."""
    names = []
    for layer in range(4):
        names.append(f"cond_raw{layer}")
        if mode == "R0":
            names.append(f"cond_pos{layer}")
        if mode in ("R1", "R4"):
            names.append(f"cond_k{layer}")
        if mode == "R4":
            names.extend((f"cond_v{layer}", f"v_valid{layer}"))
        names.extend((f"tail_raw{layer}", f"tail_pos{layer}", f"tail_pos_ids{layer}"))
    return names


def kvr_input_names(mode: str) -> list[str]:
    return ["curr", "curr_pos", *layer_input_names(mode)]


class KvrOnlineGraph(OnlineSerialGraph):
    """Online U50-S64-P1 serial graph with runtime tail positions and
    optional cross-frame condition K/V caches (R1/R4)."""

    def __init__(self, memory_attention, mode: str, num_ptr: int, diagnostic: bool = False):
        if mode not in KVR_MODES:
            raise ValueError(mode)
        # The C2 base call wires shared weights, RoPE tables and buffers. Its
        # baked tail-position buffers are deleted below and replaced by graph
        # inputs; the dense token-selection path is never used here.
        super().__init__(
            memory_attention, "C2",
            [np.ones(20480, dtype=bool) for _ in range(4)], 2,
            diagnostic=diagnostic,
        )
        self.kvr_mode = mode
        self.num_ptr = int(num_ptr)
        # persistent=False buffers are inlined as one Constant node per use
        # site by the legacy exporter (~160MB of duplicated RoPE tables).
        # Flipping them to persistent keeps each buffer as a single shared
        # initializer; values and ops are unchanged.
        self._non_persistent_buffers_set = set()
        for layer in range(4):
            for name in (f"tail_positions_{layer}", f"selected_tokens_{layer}",
                         f"fixed_block_ids_{layer}"):
                delattr(self, name)

    def separate(self, module, merged: torch.Tensor) -> torch.Tensor:
        return module._separate_heads(merged, module.num_heads)

    def project_rope_part(self, module, k_pre: torch.Tensor,
                          positions: torch.Tensor, num_ptr: int) -> torch.Tensor:
        """K Projection + RoPE for a token block whose last num_ptr tokens are
        Object Pointers (no RoPE). num_ptr is a static per-shape constant."""
        heads = module._separate_heads(module.k_proj(k_pre), module.num_heads)
        nrope = k_pre.shape[1] - num_ptr
        rope = rotate_real(
            heads[:, :, :nrope], self.all_cos.index_select(0, positions[:nrope]),
            self.all_sin.index_select(0, positions[:nrope]),
        )
        return torch.cat((rope, heads[:, :, nrope:]), dim=-2)

    def online_cross_attention(self, base, layer: int, tgt: torch.Tensor,
                               query_pos: torch.Tensor, layer_inputs: dict):
        module = base.cross_attn_image
        tail_pos_ids = layer_inputs[f"tail_pos_ids{layer}"]
        num_ptr = self.num_ptr
        tgt2 = base.norm2(tgt)
        q = tgt2 + query_pos if base.pos_enc_at_cross_attn_queries else tgt2
        q_heads = module._separate_heads(module.q_proj(q), module.num_heads)
        q_post = rotate_real(q_heads, self.query_cos, self.query_sin)

        tail_raw = layer_inputs[f"tail_raw{layer}"].transpose(0, 1)
        tail_pos = layer_inputs[f"tail_pos{layer}"].transpose(0, 1)
        k_pre_tail = tail_raw + tail_pos if base.pos_enc_at_cross_attn_keys else tail_raw
        score_k_tail = self.project_rope_part(module, k_pre_tail, tail_pos_ids, num_ptr)
        cond_raw = layer_inputs[f"cond_raw{layer}"].transpose(0, 1)
        if self.kvr_mode == "R0":
            cond_pos = layer_inputs[f"cond_pos{layer}"].transpose(0, 1)
            k_pre_cond = cond_raw + cond_pos if base.pos_enc_at_cross_attn_keys else cond_raw
            score_k_cond = self.project_rope_part(
                module, k_pre_cond, self.full_condition_positions, 0)
            condition_k_tokens = 4096
        else:
            cond_k = layer_inputs[f"cond_k{layer}"].unsqueeze(0)
            score_k_cond = self.separate(module, cond_k)
            condition_k_tokens = 0
        score_k = torch.cat((score_k_cond, score_k_tail), dim=2)

        sampled_q = q_post.index_select(2, self.query_ids)
        s64_scores = sampled_q @ score_k.transpose(-2, -1) / math.sqrt(q_post.shape[-1])
        probabilities = torch.softmax(s64_scores, dim=-1)
        block_scores = probabilities[0, 0, :, :4096].mean(dim=0)[self.block_tokens].sum(dim=1)
        block_ids = canonical_topk(block_scores)
        token_ids = torch.sort(self.block_tokens.index_select(0, block_ids).reshape(-1)).values

        k_heads = torch.cat((
            score_k[:, :, :4096].index_select(2, token_ids), score_k[:, :, 4096:],
        ), dim=2).contiguous()

        v_miss_flags_out = None
        v_miss_values_out = None
        if self.kvr_mode == "R4":
            cond_v = layer_inputs[f"cond_v{layer}"].unsqueeze(0)
            v_valid = layer_inputs[f"v_valid{layer}"]
            hit_v = self.separate(module, cond_v).index_select(2, token_ids)
            hit_flags = v_valid.index_select(0, token_ids)
            v_miss_flags_out = (hit_flags == 0).to(cond_raw.dtype)
            # Positions of the miss rows inside the selected 2048-token block.
            # Pad to at least one row so the dynamic v_proj path never sees an
            # empty tensor: ONNX Runtime / MS Lite reject zero-dimension
            # reshape. The padded row recomputes the first selected token;
            # writing it back is numerically identical for a hit row because
            # cond_v was produced by the same v_proj on identical inputs, and
            # is the correct value for a miss row. Duplicate scatter on row 0
            # writes the same value twice, which is safe.
            miss_rows_raw = torch.nonzero(v_miss_flags_out > 0, as_tuple=False).flatten()
            pad_row = torch.zeros(1, dtype=miss_rows_raw.dtype, device=miss_rows_raw.device)
            miss_rows = torch.cat((miss_rows_raw, pad_row))
            miss_token_ids = token_ids.index_select(0, miss_rows)
            raw_miss = cond_raw.index_select(1, miss_token_ids)
            proj_miss = self.separate(module, module.v_proj(raw_miss))
            # index_put -> ONNX Scatter.
            v_compact_cond = hit_v.clone()
            v_compact_cond[:, :, miss_rows] = proj_miss
            v_compact_cond = v_compact_cond.contiguous()
            merged_proj = module._recombine_heads(proj_miss)[0]  # [n, internal_dim]
            v_miss_values_out = torch.zeros(
                (token_ids.numel(), module.internal_dim), dtype=cond_raw.dtype,
                device=cond_raw.device)
            v_miss_values_out[miss_rows] = merged_proj.to(v_miss_values_out.dtype)
            condition_v_miss_tokens = int(miss_rows_raw.numel())
        else:
            v_compact_cond = self.separate(
                module, module.v_proj(cond_raw.index_select(1, token_ids)))
            condition_v_miss_tokens = 0
        v_heads_tail = self.separate(module, module.v_proj(tail_raw))
        v_main = torch.cat((v_compact_cond, v_heads_tail), dim=2).contiguous()

        main_scores = q_post @ k_heads.transpose(-2, -1) / math.sqrt(q_post.shape[-1])
        main_probabilities = torch.softmax(main_scores, dim=-1)
        attn = main_probabilities @ v_main
        ca = module.out_proj(module._recombine_heads(attn))
        num_k_rope = k_heads.shape[-2] - num_ptr
        recent_start = num_k_rope - 4096
        recent_scores = main_scores[0, 0, :, recent_start:num_k_rope]
        recent_v = v_main[:, :, recent_start:num_k_rope]

        self.last_details[f"layer{layer}"] = {
            "block_ids": block_ids, "block_scores": block_scores,
            "condition_token_ids": token_ids, "s64_scores": s64_scores,
            "q_post_rope": q_post, "score_k_post_rope": score_k,
            "k_packed_post_rope": k_heads, "v_projected": v_main,
            "recent_scores": recent_scores, "recent_v": recent_v,
            "ca": ca,
            "condition_k_projection_tokens": condition_k_tokens,
            "condition_v_miss_tokens": condition_v_miss_tokens,
            "v_miss_flags_out": v_miss_flags_out,
            "v_miss_values_out": v_miss_values_out,
        }
        return ca, recent_scores, recent_v

    def forward(self, curr, curr_pos, *inputs):
        self.last_details = {}
        values = dict(zip(layer_input_names(self.kvr_mode), inputs))
        output = curr + 0.1 * curr_pos if self.ma.pos_enc_at_input else curr
        output = output.transpose(0, 1)
        query_pos = curr_pos.transpose(0, 1)
        result_block_ids = []
        result_smr_ids = []
        result_smr_gaps = []
        result_miss_flags = []
        result_miss_values = []
        result_block_scores = []
        result_smr_mass = []
        for layer, base in enumerate(self.ma.layers):
            layer_inputs = {
                key: values[key] for key in values if key.endswith(str(layer))
            }
            tgt = self.self_attention(base, output, query_pos)
            ca, recent_scores, recent_v = self.online_cross_attention(
                base, layer, tgt, query_pos, layer_inputs,
            )
            tgt = tgt + base.dropout2(ca)
            tgt2 = base.norm3(tgt)
            tgt2 = base.linear2(base.dropout(base.activation(base.linear1(tgt2))))
            output = tgt + base.dropout3(tgt2)
            detail = self.last_details[f"layer{layer}"]
            result_block_ids.append(detail["block_ids"])
            # Exact original SMR: softmax over the 4096 recent-frame keys,
            # mean over 4096 Queries, canonical ascending Top-204.
            mass = torch.softmax(recent_scores, dim=-1).mean(dim=0)
            ranked = torch.topk(mass, 204, largest=True, sorted=True).indices
            result_smr_ids.append(canonical_ascending(ranked))
            ordered = torch.sort(mass, descending=True).values
            result_smr_gaps.append(ordered[203] - ordered[204])
            result_block_scores.append(detail["block_scores"])
            result_smr_mass.append(mass)
            if self.kvr_mode == "R4":
                result_miss_flags.append(detail["v_miss_flags_out"])
                result_miss_values.append(detail["v_miss_values_out"])
        normed = self.ma.norm(output).transpose(0, 1)
        result = [normed, *result_block_ids, *result_smr_ids, *result_smr_gaps]
        if self.kvr_mode == "R4":
            result.extend(result_miss_flags)
            result.extend(result_miss_values)
        if self.diagnostic:
            result.extend(result_block_scores)
            result.extend(result_smr_mass)
        return tuple(result)


class CondKInitGraph(nn.Module):
    """One-time per-object per-round builder: four-layer merged Post-RoPE
    condition K [4096, internal_dim] from raw condition memory and positions."""

    def __init__(self, memory_attention):
        super().__init__()
        self.ma = memory_attention.eval()
        cross = self.ma.layers[0].cross_attn_image
        dim = cross.internal_dim // cross.num_heads
        from sam2.modeling.position_encoding import compute_axial_cis
        freqs = compute_axial_cis(dim=dim, end_x=64, end_y=64, theta=10000.0)
        angles = torch.view_as_real(freqs)
        self.register_buffer("cos", angles[..., 0].contiguous(), persistent=False)
        self.register_buffer("sin", angles[..., 1].contiguous(), persistent=False)
        self._non_persistent_buffers_set = set()

    def forward(self, cond_raw, cond_pos):
        memory = cond_raw.transpose(0, 1)
        pos = cond_pos.transpose(0, 1)
        outputs = []
        for base in self.ma.layers:
            module = base.cross_attn_image
            k_pre = memory + pos if base.pos_enc_at_cross_attn_keys else memory
            heads = module._separate_heads(module.k_proj(k_pre), module.num_heads)
            rope = rotate_real(heads, self.cos, self.sin)
            outputs.append(module._recombine_heads(rope)[0])
        return tuple(outputs)
