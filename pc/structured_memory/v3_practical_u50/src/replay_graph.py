"""Real-input serial four-layer Memory Attention replay graphs for MVP05."""
from __future__ import annotations

import copy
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
VENDOR = WORKSPACE / "pc" / "vendor" / "Efficient-SAM2"
sys.path.insert(0, str(SM))
sys.path.insert(0, str(VENDOR))

from v3_layer_sensitivity.src.block_selection import BLOCK_TOKENS, indices_from_blocks  # noqa: E402
from sam2.modeling.position_encoding import compute_axial_cis  # noqa: E402

MODES = ("A0", "A1", "A2", "A3")
DIAGNOSTIC_OUTPUTS = ["output"] + [
    f"{kind}{layer}"
    for layer in range(4)
    for kind in ("ca", "layer", "recent_scores", "recent_v")
]


def rotate_real(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    pairs = x.float().reshape(*x.shape[:-1], -1, 2)
    x0, x1 = pairs[..., 0], pairs[..., 1]
    return torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).flatten(-2).type_as(x)


class RealReplayGraph(nn.Module):
    """Original weights with real-valued RoPE and optional runtime Block IDs.

    A0/A2/A3 consume the same post-SMR full-conditioning memory. A1 consumes
    the corresponding prepared compact memory. The non-conditioning tail and
    Object Pointers are never selected or reordered.
    """

    def __init__(
        self,
        memory_attention: nn.Module,
        mode: str,
        block_ids: list[np.ndarray],
        history_masks: list[np.ndarray],
        num_obj_ptr_tokens: int,
        diagnostic: bool = False,
        truncate_rope_positions: bool = False,
    ):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        if len(block_ids) != 4 or len(history_masks) != 4:
            raise ValueError("Exactly four layers are required")
        self.mode = mode
        self.diagnostic = diagnostic
        self.truncate_rope_positions = truncate_rope_positions
        self.num_obj_ptr_tokens = int(num_obj_ptr_tokens)
        self.ma = copy.deepcopy(memory_attention).eval()
        self.last_details = {}
        cross_module = self.ma.layers[0].cross_attn_image
        cross_dim = cross_module.internal_dim // cross_module.num_heads
        freqs = compute_axial_cis(dim=cross_dim, end_x=64, end_y=64, theta=10000.0)
        angles = torch.view_as_real(freqs)
        # torch.polar produces (cos, sin) as the two real components.
        cos, sin = angles[..., 0].contiguous(), angles[..., 1].contiguous()
        self.register_buffer("query_cos", cos, persistent=False)
        self.register_buffer("query_sin", sin, persistent=False)
        self.register_buffer("all_cos", cos.repeat(7, 1), persistent=False)
        self.register_buffer("all_sin", sin.repeat(7, 1), persistent=False)
        self_module = self.ma.layers[0].self_attn
        self_dim = self_module.internal_dim // self_module.num_heads
        self_freqs = compute_axial_cis(dim=self_dim, end_x=64, end_y=64, theta=10000.0)
        self_angles = torch.view_as_real(self_freqs)
        self.register_buffer("self_query_cos", self_angles[..., 0].contiguous(), persistent=False)
        self.register_buffer("self_query_sin", self_angles[..., 1].contiguous(), persistent=False)
        self.register_buffer("block_tokens", torch.from_numpy(BLOCK_TOKENS.copy()), persistent=False)
        self.register_buffer("full_condition_positions", torch.arange(4096, dtype=torch.int64), persistent=False)
        for layer in range(4):
            mask = np.asarray(history_masks[layer], dtype=bool)
            if mask.shape != (20480,):
                raise ValueError(f"Bad history mask at L{layer}: {mask.shape}")
            history_ids = 4096 + np.nonzero(mask)[0].astype(np.int64)
            tail_ids = np.concatenate((history_ids, np.arange(24576, 28672, dtype=np.int64)))
            self.register_buffer(f"tail_positions_{layer}", torch.from_numpy(tail_ids), persistent=False)
            ids = np.asarray(block_ids[layer], dtype=np.int64)
            token_ids = indices_from_blocks(ids)
            self.register_buffer(f"selected_tokens_{layer}", torch.from_numpy(token_ids), persistent=False)
            self.register_buffer(f"fixed_block_ids_{layer}", torch.from_numpy(ids.copy()), persistent=False)

    def token_ids(self, layer: int, runtime_ids: list[torch.Tensor] | None) -> torch.Tensor:
        if self.mode == "A0":
            return self.full_condition_positions
        if self.mode == "A1":
            return getattr(self, f"selected_tokens_{layer}")
        ids = getattr(self, f"fixed_block_ids_{layer}") if self.mode == "A2" else runtime_ids[layer]
        # Direct graph equivalent of the one authoritative indices_from_blocks().
        tokens = self.block_tokens.index_select(0, ids).reshape(-1)
        # A3 gathers K/V and original RoPE IDs in the same dynamic block order.
        # Attention is invariant to this synchronous key/value permutation.
        return torch.sort(tokens).values if self.mode == "A2" else tokens

    def self_attention(self, base: nn.Module, tgt: torch.Tensor, query_pos: torch.Tensor) -> torch.Tensor:
        module = base.self_attn
        tgt2 = base.norm1(tgt)
        q = k = tgt2 + query_pos if base.pos_enc_at_attn else tgt2
        q_projection = module.q_proj(q)
        k_projection = module.k_proj(k)
        v_projection = module.v_proj(tgt2)
        q_heads = module._separate_heads(q_projection, module.num_heads)
        k_heads = module._separate_heads(k_projection, module.num_heads)
        v_heads = module._separate_heads(v_projection, module.num_heads)
        q_heads = rotate_real(q_heads, self.self_query_cos, self.self_query_sin)
        k_heads = rotate_real(k_heads, self.self_query_cos, self.self_query_sin)
        probabilities = torch.softmax(
            q_heads @ k_heads.transpose(-2, -1) / math.sqrt(q_heads.shape[-1]), dim=-1
        )
        out = module.out_proj(module._recombine_heads(probabilities @ v_heads))
        return tgt + base.dropout1(out)

    def cross_attention(
        self, base: nn.Module, layer: int, tgt: torch.Tensor,
        memory: torch.Tensor, memory_pos: torch.Tensor, query_pos: torch.Tensor,
        runtime_ids: list[torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        module = base.cross_attn_image
        token_ids = self.token_ids(layer, runtime_ids)
        if self.mode in ("A2", "A3"):
            memory = torch.cat((
                memory[:, :4096].index_select(1, token_ids),
                memory[:, 4096:],
            ), dim=1)
            memory_pos = torch.cat((
                memory_pos[:, :4096].index_select(1, token_ids),
                memory_pos[:, 4096:],
            ), dim=1)
        memory = memory.contiguous()
        memory_pos = memory_pos.contiguous()
        tgt2 = base.norm2(tgt)
        q = tgt2 + query_pos if base.pos_enc_at_cross_attn_queries else tgt2
        k = memory + memory_pos if base.pos_enc_at_cross_attn_keys else memory
        v = memory
        q_projection = module.q_proj(q)
        k_projection = module.k_proj(k)
        v_projection = module.v_proj(v)
        q_heads = module._separate_heads(q_projection, module.num_heads)
        k_heads = module._separate_heads(k_projection, module.num_heads)
        v_heads = module._separate_heads(v_projection, module.num_heads)
        q_heads = rotate_real(q_heads, self.query_cos, self.query_sin)
        if self.mode == "A0":
            condition_positions = self.full_condition_positions
        elif self.mode == "A1":
            condition_positions = getattr(self, f"selected_tokens_{layer}")
        else:
            condition_positions = token_ids
        positions = torch.cat((condition_positions, getattr(self, f"tail_positions_{layer}")))
        num_k_rope = k_heads.shape[-2] - self.num_obj_ptr_tokens
        if self.truncate_rope_positions:
            # Video C0 has no separate recent-frame slot before F7. The common
            # tail table still reserves 4096 recent positions, so select only
            # positions for keys that actually exist. Default replay is unchanged.
            positions = positions[:num_k_rope]
        cos_k = self.all_cos.index_select(0, positions)
        sin_k = self.all_sin.index_select(0, positions)
        k_rope = rotate_real(k_heads[:, :, :num_k_rope], cos_k, sin_k)
        k_heads = torch.cat((k_rope, k_heads[:, :, num_k_rope:]), dim=-2)
        scores = q_heads @ k_heads.transpose(-2, -1) / math.sqrt(q_heads.shape[-1])
        probabilities = torch.softmax(scores, dim=-1)
        attn = probabilities @ v_heads
        out = module.out_proj(module._recombine_heads(attn))
        recent_start = num_k_rope - 4096
        recent = (scores[0, 0, :, recent_start:num_k_rope], v_heads[:, :, recent_start:num_k_rope])
        self.last_details[f"layer{layer}"] = {
            "condition_token_ids": token_ids,
            "k_packed_pre_projection": k,
            "v_packed_pre_projection": v,
            "q_projection": q_projection,
            "k_projection": k_projection,
            "v_projection": v_projection,
            "q_post_rope": q_heads,
            "k_post_rope": k_heads,
            "v_projected": v_heads,
            "probabilities": probabilities,
        }
        return out, recent

    def _forward(self, curr, curr_pos, memories, runtime_ids):
        self.last_details = {}
        output = curr + 0.1 * curr_pos if self.ma.pos_enc_at_input else curr
        output = output.transpose(0, 1)
        query_pos = curr_pos.transpose(0, 1)
        diagnostics = []
        for layer, base in enumerate(self.ma.layers):
            memory = memories[2 * layer].transpose(0, 1)
            memory_pos = memories[2 * layer + 1].transpose(0, 1)
            tgt = self.self_attention(base, output, query_pos)
            ca, recent = self.cross_attention(
                base, layer, tgt, memory, memory_pos, query_pos, runtime_ids,
            )
            tgt = tgt + base.dropout2(ca)
            tgt2 = base.norm3(tgt)
            tgt2 = base.linear2(base.dropout(base.activation(base.linear1(tgt2))))
            output = tgt + base.dropout3(tgt2)
            diagnostics.extend((ca, output, recent[0], recent[1]))
        normed = self.ma.norm(output).transpose(0, 1)
        if self.diagnostic:
            return (normed, *diagnostics)
        return normed

    def forward(self, curr, curr_pos, *inputs):
        if self.mode == "A3":
            if len(inputs) != 12:
                raise ValueError("A3 expects eight memory tensors and four runtime Block-ID tensors")
            memories, runtime_ids = inputs[:8], inputs[8:]
        else:
            if len(inputs) != 8:
                raise ValueError(f"{self.mode} expects eight memory tensors")
            memories, runtime_ids = inputs, None
        return self._forward(curr, curr_pos, memories, runtime_ids)
