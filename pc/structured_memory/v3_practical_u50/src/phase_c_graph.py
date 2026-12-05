"""Phase C complete serial four-layer E0 and online U50-S64-P0/P1 graphs."""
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

from replay_graph import RealReplayGraph, rotate_real  # noqa: E402
from b1_graphs import canonical_topk  # noqa: E402
from v3_layer_sensitivity.src.block_selection import indices_from_blocks  # noqa: E402
from pc.structured_memory.v3_practical_u50.src.sampled_o1 import QUERY_INDICES  # noqa: E402

PHASE_C_MODES = ("C0", "C1", "C2")
PHASE_C_LAYER_OUTPUTS = (
    "block_ids", "block_scores", "position_ids", "s64_scores", "q_post_rope",
    "k_packed_pre_projection", "v_packed_pre_projection", "k_packed_post_rope",
    "v_projected", "ca", "layer", "recent_scores", "recent_v",
)
PHASE_C_DIAGNOSTIC_OUTPUTS = ["output"] + [
    f"{kind}{layer}" for layer in range(4) for kind in PHASE_C_LAYER_OUTPUTS
]
PHASE_C_PERFORMANCE_OUTPUTS = ["output"] + [f"block_ids{layer}" for layer in range(4)]


def phase_c_output_names(mode: str, diagnostic: bool) -> list[str]:
    if mode == "C0":
        from replay_graph import DIAGNOSTIC_OUTPUTS
        return DIAGNOSTIC_OUTPUTS if diagnostic else ["output"]
    return PHASE_C_DIAGNOSTIC_OUTPUTS if diagnostic else PHASE_C_PERFORMANCE_OUTPUTS


class OnlineSerialGraph(RealReplayGraph):
    """Four real serial MA layers with online S64 selection at every layer.

    The only external inputs are current features/positions and each layer's
    post-SMR memory/positions. Block IDs, packed K/V and all downstream states
    are computed inside the graph. C1 repeats compact K Projection/RoPE; C2
    gathers the full scoring post-RoPE K. The next layer always consumes the
    current layer's actual output.
    """

    def __init__(self, memory_attention, mode: str, history_masks, num_obj_ptr_tokens: int,
                 diagnostic: bool = False):
        if mode not in ("C1", "C2"):
            raise ValueError(mode)
        # A0 supplies common weights, RoPE tables and history layout. Its dense
        # token-selection method is never called by this online subclass.
        super().__init__(
            memory_attention, "A0", [np.arange(256, dtype=np.int64) for _ in range(4)],
            history_masks, num_obj_ptr_tokens, diagnostic=diagnostic,
        )
        self.phase_c_mode = mode
        self.register_buffer("query_ids", torch.from_numpy(QUERY_INDICES["S64"].copy()), persistent=False)

    def project_rope(self, module, k_pre: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        heads = module._separate_heads(module.k_proj(k_pre), module.num_heads)
        nrope = k_pre.shape[1] - self.num_obj_ptr_tokens
        rope_positions = positions[:nrope]
        rope = rotate_real(
            heads[:, :, :nrope], self.all_cos.index_select(0, rope_positions),
            self.all_sin.index_select(0, rope_positions),
        )
        return torch.cat((rope, heads[:, :, nrope:]), dim=-2)

    def online_cross_attention(self, base, layer: int, tgt: torch.Tensor,
                               memory: torch.Tensor, memory_pos: torch.Tensor,
                               query_pos: torch.Tensor):
        module = base.cross_attn_image
        tgt2 = base.norm2(tgt)
        q = tgt2 + query_pos if base.pos_enc_at_cross_attn_queries else tgt2
        k_pre = memory + memory_pos if base.pos_enc_at_cross_attn_keys else memory
        v_pre = memory
        q_heads = module._separate_heads(module.q_proj(q), module.num_heads)
        q_post = rotate_real(q_heads, self.query_cos, self.query_sin)

        full_positions = torch.cat((self.full_condition_positions, getattr(self, f"tail_positions_{layer}")))
        score_k = self.project_rope(module, k_pre, full_positions)
        sampled_q = q_post.index_select(2, self.query_ids)
        s64_scores = sampled_q @ score_k.transpose(-2, -1) / math.sqrt(q_post.shape[-1])
        probabilities = torch.softmax(s64_scores, dim=-1)
        block_scores = probabilities[0, 0, :, :4096].mean(dim=0)[self.block_tokens].sum(dim=1)
        block_ids = canonical_topk(block_scores)
        token_ids = torch.sort(self.block_tokens.index_select(0, block_ids).reshape(-1)).values
        positions = torch.cat((token_ids, getattr(self, f"tail_positions_{layer}")))

        k_compact = torch.cat((
            k_pre[:, :4096].index_select(1, token_ids), k_pre[:, 4096:],
        ), dim=1).contiguous()
        v_compact = torch.cat((
            v_pre[:, :4096].index_select(1, token_ids), v_pre[:, 4096:],
        ), dim=1).contiguous()
        if self.phase_c_mode == "C1":
            k_heads = self.project_rope(module, k_compact, positions)
        else:
            k_heads = torch.cat((
                score_k[:, :, :4096].index_select(2, token_ids), score_k[:, :, 4096:],
            ), dim=2).contiguous()
        v_heads = module._separate_heads(module.v_proj(v_compact), module.num_heads)
        main_scores = q_post @ k_heads.transpose(-2, -1) / math.sqrt(q_post.shape[-1])
        main_probabilities = torch.softmax(main_scores, dim=-1)
        attn = main_probabilities @ v_heads
        ca = module.out_proj(module._recombine_heads(attn))
        num_k_rope = k_heads.shape[-2] - self.num_obj_ptr_tokens
        recent_start = num_k_rope - 4096
        recent_scores = main_scores[0, 0, :, recent_start:num_k_rope]
        recent_v = v_heads[:, :, recent_start:num_k_rope]
        self.last_details[f"layer{layer}"] = {
            "block_ids": block_ids,
            "block_scores": block_scores,
            "condition_token_ids": token_ids,
            "position_ids": positions,
            "s64_scores": s64_scores,
            "q_post_rope": q_post,
            "score_k_post_rope": score_k,
            "k_packed_pre_projection": k_compact,
            "v_packed_pre_projection": v_compact,
            "k_packed_post_rope": k_heads,
            "v_projected": v_heads,
            "recent_scores": recent_scores,
            "recent_v": recent_v,
        }
        return ca, recent_scores, recent_v

    def forward(self, curr, curr_pos, *memories):
        if len(memories) != 8:
            raise ValueError("C1/C2 expect eight post-SMR memory tensors and no Block-ID inputs")
        self.last_details = {}
        output = curr + 0.1 * curr_pos if self.ma.pos_enc_at_input else curr
        output = output.transpose(0, 1)
        query_pos = curr_pos.transpose(0, 1)
        diagnostics = []
        block_id_outputs = []
        for layer, base in enumerate(self.ma.layers):
            memory = memories[2 * layer].transpose(0, 1)
            memory_pos = memories[2 * layer + 1].transpose(0, 1)
            tgt = self.self_attention(base, output, query_pos)
            ca, recent_scores, recent_v = self.online_cross_attention(
                base, layer, tgt, memory, memory_pos, query_pos,
            )
            tgt = tgt + base.dropout2(ca)
            tgt2 = base.norm3(tgt)
            tgt2 = base.linear2(base.dropout(base.activation(base.linear1(tgt2))))
            output = tgt + base.dropout3(tgt2)
            details = self.last_details[f"layer{layer}"]
            block_id_outputs.append(details["block_ids"])
            diagnostics.extend((
                details["block_ids"], details["block_scores"], details["position_ids"],
                details["s64_scores"], details["q_post_rope"],
                details["k_packed_pre_projection"], details["v_packed_pre_projection"],
                details["k_packed_post_rope"], details["v_projected"], ca, output,
                recent_scores, recent_v,
            ))
        normed = self.ma.norm(output).transpose(0, 1)
        if self.diagnostic:
            return (normed, *diagnostics)
        return (normed, *block_id_outputs)


def make_phase_c_graph(memory_attention, mode: str, history_masks, num_obj_ptr_tokens: int,
                       diagnostic: bool = False, variable_memory_layout: bool = False):
    if mode == "C0":
        return RealReplayGraph(
            memory_attention, "A0", [np.arange(256, dtype=np.int64) for _ in range(4)],
            history_masks, num_obj_ptr_tokens, diagnostic=diagnostic,
            truncate_rope_positions=variable_memory_layout,
        ).eval()
    if mode in ("C1", "C2"):
        return OnlineSerialGraph(
            memory_attention, mode, history_masks, num_obj_ptr_tokens, diagnostic,
        ).eval()
    raise ValueError(mode)


def selected_tokens(block_ids: np.ndarray) -> np.ndarray:
    """Independent manifest/audit helper; never used as a graph input."""
    return indices_from_blocks(np.asarray(block_ids, dtype=np.int64))
