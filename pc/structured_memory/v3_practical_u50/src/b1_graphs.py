"""B.1 real-input S64 kernel, Selector, P0/P1 and MA submodule graphs."""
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
sys.path.insert(0, str(SM))
sys.path.insert(0, str(WORKSPACE))

from replay_graph import rotate_real  # noqa: E402
from v3_layer_sensitivity.src.block_selection import BLOCK_TOKENS, indices_from_blocks  # noqa: E402
from pc.structured_memory.v3_practical_u50.src.sampled_o1 import QUERY_INDICES  # noqa: E402

ATOL = RTOL = 1e-4


def np_metrics(got, ref, integer=False) -> dict:
    got, ref = np.asarray(got), np.asarray(ref)
    if got.shape != ref.shape:
        raise ValueError(f"Shape mismatch {got.shape} != {ref.shape}")
    if integer:
        return {"shape": list(got.shape), "exact_equal": bool(np.array_equal(got, ref)),
                "different_elements": int(np.count_nonzero(got != ref))}
    got, ref = got.astype(np.float32), ref.astype(np.float32)
    delta = np.abs(got.astype(np.float64) - ref.astype(np.float64))
    return {"shape": list(got.shape), "max_absolute_error": float(delta.max(initial=0)),
            "relative_l2": float(np.linalg.norm(got - ref) / (np.linalg.norm(ref) + 1e-30)),
            "violations": int(np.count_nonzero(delta > ATOL + RTOL * np.abs(ref))),
            "nonfinite": int(np.count_nonzero(~np.isfinite(got))),
            "pass": bool(np.all(delta <= ATOL + RTOL * np.abs(ref)) and np.all(np.isfinite(got)))}


def canonical_topk(block_scores: torch.Tensor) -> torch.Tensor:
    """Top-128 then explicit ascending rank, avoiding backend Sort/ascending-TopK ambiguity."""
    ids = torch.topk(block_scores, 128, dim=0, largest=True, sorted=True).indices
    ranks = (ids.unsqueeze(0) < ids.unsqueeze(1)).sum(dim=1)
    one_hot = torch.nn.functional.one_hot(ranks, 128).to(ids.dtype)
    return (one_hot * ids.unsqueeze(1)).sum(dim=0)


def select_s64_reference(q_post: torch.Tensor, k_post: torch.Tensor) -> tuple[np.ndarray, torch.Tensor]:
    ids = torch.from_numpy(QUERY_INDICES["S64"])
    q = q_post.index_select(2, ids)
    scores = q @ k_post.transpose(-2, -1) / math.sqrt(256)
    probabilities = torch.softmax(scores, dim=-1)
    # FP32 mobile equivalent of the frozen S64 score definition.
    token_mass = probabilities[0, 0, :, :4096].mean(dim=0)
    block_scores = token_mass[torch.from_numpy(BLOCK_TOKENS)].sum(dim=1)
    # Authoritative score descending / ID ascending tie rule, then canonical IDs.
    values = block_scores.detach().cpu().numpy()
    selected = np.lexsort((np.arange(256), -values))[:128].astype(np.int64)
    selected.sort()
    return selected, block_scores


class BaseGraph(nn.Module):
    def __init__(self, history_mask: np.ndarray, num_ptr: int):
        super().__init__()
        self.num_ptr = int(num_ptr)
        history_ids = 4096 + np.nonzero(history_mask)[0].astype(np.int64)
        tail = np.concatenate((history_ids, np.arange(24576, 28672, dtype=np.int64)))
        self.register_buffer("tail_positions", torch.from_numpy(tail), persistent=False)
        self.register_buffer("block_tokens", torch.from_numpy(BLOCK_TOKENS.copy()), persistent=False)
        self.register_buffer("query_ids", torch.from_numpy(QUERY_INDICES["S64"].copy()), persistent=False)


class QuerySampling(BaseGraph):
    def forward(self, q_post):
        return q_post.index_select(2, self.query_ids)


class ScoreKProjectionRoPE(BaseGraph):
    def __init__(self, module, cos, sin, history_mask, num_ptr):
        super().__init__(history_mask, num_ptr)
        self.k_proj = copy.deepcopy(module.k_proj)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.register_buffer("positions", torch.cat((torch.arange(4096), self.tail_positions)), persistent=False)

    def forward(self, k_pre):
        heads = self.k_proj(k_pre).reshape(1, 1, k_pre.shape[1], 256)
        nrope = k_pre.shape[1] - self.num_ptr
        pos = self.positions[:nrope]
        rope = rotate_real(heads[:, :, :nrope], self.cos.index_select(0, pos), self.sin.index_select(0, pos))
        return torch.cat((rope, heads[:, :, nrope:]), dim=2)


class S64QK(nn.Module):
    def forward(self, sampled_q, k_post):
        return sampled_q @ k_post.transpose(-2, -1) / math.sqrt(256)


class Softmax(nn.Module):
    def forward(self, scores):
        return torch.softmax(scores, dim=-1)


class BlockMassReduction(BaseGraph):
    def forward(self, probabilities):
        return probabilities[0, 0, :, :4096].mean(dim=0)[self.block_tokens].sum(dim=1)


class Top128(nn.Module):
    def forward(self, block_scores):
        return canonical_topk(block_scores)


class DynamicIDConversion(BaseGraph):
    def forward(self, block_ids):
        return self.block_tokens.index_select(0, block_ids).reshape(-1)


class GatherPack(BaseGraph):
    def forward(self, k_pre, v_pre, block_ids):
        tokens = self.block_tokens.index_select(0, block_ids).reshape(-1)
        return (torch.cat((k_pre[:, :4096].index_select(1, tokens), k_pre[:, 4096:]), dim=1).contiguous(),
                torch.cat((v_pre[:, :4096].index_select(1, tokens), v_pre[:, 4096:]), dim=1).contiguous())


class CompactCrossAttention(BaseGraph):
    """Dynamic-ID compact K/V projection, RoPE, Attention and out projection."""
    def __init__(self, module, cos, sin, history_mask, num_ptr):
        super().__init__(history_mask, num_ptr)
        self.k_proj = copy.deepcopy(module.k_proj)
        self.v_proj = copy.deepcopy(module.v_proj)
        self.out_proj = copy.deepcopy(module.out_proj)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def project_rope(self, k, positions):
        heads = self.k_proj(k).reshape(1, 1, k.shape[1], 256)
        nrope = k.shape[1] - self.num_ptr
        pos = positions[:nrope]
        rope = rotate_real(heads[:, :, :nrope], self.cos.index_select(0, pos), self.sin.index_select(0, pos))
        return torch.cat((rope, heads[:, :, nrope:]), dim=2)

    def compact(self, q_post, k_pre, v_pre, block_ids):
        tokens = self.block_tokens.index_select(0, block_ids).reshape(-1)
        k = torch.cat((k_pre[:, :4096].index_select(1, tokens), k_pre[:, 4096:]), dim=1).contiguous()
        v = torch.cat((v_pre[:, :4096].index_select(1, tokens), v_pre[:, 4096:]), dim=1).contiguous()
        positions = torch.cat((tokens, self.tail_positions))
        k_heads = self.project_rope(k, positions)
        v_heads = self.v_proj(v).reshape(1, 1, v.shape[1], 256)
        probabilities = torch.softmax(q_post @ k_heads.transpose(-2, -1) / math.sqrt(256), dim=-1)
        return self.out_proj((probabilities @ v_heads).reshape(1, q_post.shape[2], 256))

    def forward(self, q_post, k_pre, v_pre, block_ids):
        return self.compact(q_post, k_pre, v_pre, block_ids)


class SelectorCombined(CompactCrossAttention):
    """Actual online S64 score->TopK->dynamic K/V pack; no formal Attention."""
    def forward(self, q_post, k_pre, v_pre):
        sampled = q_post.index_select(2, self.query_ids)
        full_positions = torch.cat((torch.arange(4096, device=k_pre.device), self.tail_positions))
        score_k = self.project_rope(k_pre, full_positions)
        probabilities = torch.softmax(sampled @ score_k.transpose(-2, -1) / math.sqrt(256), dim=-1)
        block_scores = probabilities[0, 0, :, :4096].mean(dim=0)[self.block_tokens].sum(dim=1)
        ids = canonical_topk(block_scores)
        tokens = self.block_tokens.index_select(0, ids).reshape(-1)
        k = torch.cat((k_pre[:, :4096].index_select(1, tokens), k_pre[:, 4096:]), dim=1).contiguous()
        v = torch.cat((v_pre[:, :4096].index_select(1, tokens), v_pre[:, 4096:]), dim=1).contiguous()
        return ids, k, v


class ProjectionReuseCrossAttention(CompactCrossAttention):
    """P0 repeats compact K Projection/RoPE; P1 reuses scoring post-RoPE K."""
    def __init__(self, module, cos, sin, history_mask, num_ptr, mode):
        super().__init__(module, cos, sin, history_mask, num_ptr)
        if mode not in ("P0", "P1"):
            raise ValueError(mode)
        self.mode = mode

    def forward(self, q_post, k_pre, v_pre):
        sampled = q_post.index_select(2, self.query_ids)
        full_positions = torch.cat((torch.arange(4096, device=k_pre.device), self.tail_positions))
        score_k = self.project_rope(k_pre, full_positions)
        probabilities = torch.softmax(sampled @ score_k.transpose(-2, -1) / math.sqrt(256), dim=-1)
        block_scores = probabilities[0, 0, :, :4096].mean(dim=0)[self.block_tokens].sum(dim=1)
        ids = canonical_topk(block_scores)
        tokens = self.block_tokens.index_select(0, ids).reshape(-1)
        v = torch.cat((v_pre[:, :4096].index_select(1, tokens), v_pre[:, 4096:]), dim=1).contiguous()
        if self.mode == "P0":
            k_compact = torch.cat((k_pre[:, :4096].index_select(1, tokens), k_pre[:, 4096:]), dim=1).contiguous()
            positions = torch.cat((tokens, self.tail_positions))
            k_heads = self.project_rope(k_compact, positions)
        else:
            k_heads = torch.cat((score_k[:, :, :4096].index_select(2, tokens), score_k[:, :, 4096:]), dim=2).contiguous()
        v_heads = self.v_proj(v).reshape(1, 1, v.shape[1], 256)
        probabilities = torch.softmax(q_post @ k_heads.transpose(-2, -1) / math.sqrt(256), dim=-1)
        return self.out_proj((probabilities @ v_heads).reshape(1, q_post.shape[2], 256)), ids


class SelfAttentionGraph(nn.Module):
    def __init__(self, base, cos, sin):
        super().__init__()
        self.base = copy.deepcopy(base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, tgt, query_pos):
        base = self.base
        module = base.self_attn
        tgt2 = base.norm1(tgt)
        q = k = tgt2 + query_pos if base.pos_enc_at_attn else tgt2
        qh = module._separate_heads(module.q_proj(q), module.num_heads)
        kh = module._separate_heads(module.k_proj(k), module.num_heads)
        vh = module._separate_heads(module.v_proj(tgt2), module.num_heads)
        qh, kh = rotate_real(qh, self.cos, self.sin), rotate_real(kh, self.cos, self.sin)
        p = torch.softmax(qh @ kh.transpose(-2, -1) / math.sqrt(qh.shape[-1]), dim=-1)
        return tgt + base.dropout1(module.out_proj(module._recombine_heads(p @ vh)))


class FFNGraph(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = copy.deepcopy(base)

    def forward(self, tgt):
        tgt2 = self.base.norm3(tgt)
        tgt2 = self.base.linear2(self.base.dropout(self.base.activation(self.base.linear1(tgt2))))
        return tgt + self.base.dropout3(tgt2)
