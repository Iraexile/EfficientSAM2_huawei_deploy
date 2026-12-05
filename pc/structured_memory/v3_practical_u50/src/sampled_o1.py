"""Pure O1 attention-mass scoring and frozen spatial Query samples.

The selector consumes post-RoPE Q/K only. It never receives V and never computes
PV, out_proj, O2, Value Ablation, or an Attention output. The Softmax denominator
is the complete post-SMR K axis supplied by the caller.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from pc.structured_memory.v3_layer_sensitivity.src.block_selection import (
    BLOCK_TOKENS,
    NUM_BLOCKS,
    NUM_TOKENS,
    select_scores,
)

GRID = 64
HEAD_DIM = 256
D_MODEL = 256
BLOCK_BUDGET = 128
SELECTOR_QUERY_COUNTS = {"O1": 4096, "S256": 256, "S64": 64}


def spatial_sample(region: int, offset_yx: tuple[int, int]) -> np.ndarray:
    """Return row-major Query IDs, one fixed offset per square spatial region."""
    if GRID % region or not 0 <= offset_yx[0] < region or not 0 <= offset_yx[1] < region:
        raise ValueError(f"Invalid sampling grid: region={region}, offset={offset_yx}")
    side = GRID // region
    coordinates = []
    for region_y in range(side):
        for region_x in range(side):
            y = region * region_y + offset_yx[0]
            x = region * region_x + offset_yx[1]
            coordinates.append(y * GRID + x)
    return np.asarray(coordinates, dtype=np.int64)


QUERY_INDICES = {
    "O1": np.arange(NUM_TOKENS, dtype=np.int64),
    "S256": spatial_sample(4, (1, 1)),
    "S64": spatial_sample(8, (3, 3)),
}


@dataclass
class MassScoreResult:
    method: str
    query_count: int
    key_count: int
    block_scores: torch.Tensor
    sampled_condition_mass: torch.Tensor
    score_qk_flops: int
    softmax_flops: int
    block_reduction_flops: int
    topk_comparisons_upper_bound: int


def query_indices(method: str, device=None) -> torch.Tensor:
    if method not in QUERY_INDICES:
        raise ValueError(f"Unknown selector: {method}")
    return torch.as_tensor(QUERY_INDICES[method], dtype=torch.long, device=device)


def validate_sampling_contract() -> dict:
    rows = []
    for method, expected_count in SELECTOR_QUERY_COUNTS.items():
        ids = QUERY_INDICES[method]
        if ids.shape != (expected_count,) or len(np.unique(ids)) != expected_count:
            raise AssertionError(f"{method} Query IDs are not unique with the frozen count")
        if ids.min() < 0 or ids.max() >= NUM_TOKENS:
            raise AssertionError(f"{method} Query ID out of range")
        ys, xs = np.divmod(ids, GRID)
        rows.append({
            "method": method,
            "query_count": expected_count,
            "first_token": int(ids[0]),
            "last_token": int(ids[-1]),
            "first_y": int(ys[0]),
            "first_x": int(xs[0]),
            "last_y": int(ys[-1]),
            "last_x": int(xs[-1]),
            "unique": True,
        })
    expected_256 = np.asarray([
        (4 * ry + 1) * 64 + 4 * rx + 1 for ry in range(16) for rx in range(16)
    ], dtype=np.int64)
    expected_64 = np.asarray([
        (8 * ry + 3) * 64 + 8 * rx + 3 for ry in range(8) for rx in range(8)
    ], dtype=np.int64)
    if not np.array_equal(QUERY_INDICES["S256"], expected_256):
        raise AssertionError("S256 differs from frozen (1,1) per 4x4 region")
    if not np.array_equal(QUERY_INDICES["S64"], expected_64):
        raise AssertionError("S64 differs from frozen (3,3) per 8x8 region")
    return {"status": "PASS", "methods": rows}


def attention_mass_scores(
    q_post_rope: torch.Tensor,
    k_post_rope: torch.Tensor,
    *,
    method: str = "O1",
    query_chunk: int = 32,
) -> MassScoreResult:
    """Compute only Block Attention Mass using a complete-K Softmax denominator.

    O1 deliberately preserves the historical float64 accumulation and 32-Query
    chunk order. S256/S64 use the same operation on their frozen Query subsets.
    """
    if method not in QUERY_INDICES:
        raise ValueError(f"Unknown selector: {method}")
    if q_post_rope.ndim != 4 or k_post_rope.ndim != 4:
        raise ValueError("Expected B,H,N,D Q/K tensors")
    if q_post_rope.shape[:2] != (1, 1) or k_post_rope.shape[:2] != (1, 1):
        raise ValueError("MVP05 Cross-Attention is single-head with batch size one")
    if q_post_rope.shape[0] != k_post_rope.shape[0] or q_post_rope.shape[1] != k_post_rope.shape[1]:
        raise ValueError("Q/K batch or head dimensions differ")
    if q_post_rope.shape[-1] != HEAD_DIM or k_post_rope.shape[-1] != HEAD_DIM:
        raise ValueError(f"MVP05 requires head_dim={HEAD_DIM}")
    if q_post_rope.shape[2] != NUM_TOKENS or k_post_rope.shape[2] < NUM_TOKENS:
        raise ValueError("Expected 4096 Queries and a K axis containing 4096 conditioning Tokens")
    if query_chunk <= 0:
        raise ValueError("query_chunk must be positive")
    ids = query_indices(method, q_post_rope.device)
    q = q_post_rope if method == "O1" else q_post_rope.index_select(2, ids)
    k = k_post_rope
    nq = len(ids)
    nk = int(k.shape[2])
    # Keep O1's original full-Q GEMM/Softmax numerical path. Chunking below only
    # controls the historical mass accumulation; it does not create an output.
    scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(HEAD_DIM))
    probabilities = torch.softmax(scores, dim=-1)
    token_mass_sum = torch.zeros(NUM_TOKENS, dtype=torch.float64, device=q.device)
    condition_mass_parts = []
    block_tokens = torch.from_numpy(BLOCK_TOKENS).to(q.device)
    for start in range(0, nq, query_chunk):
        end = min(start + query_chunk, nq)
        p_cond = probabilities[0, 0, start:end, :NUM_TOKENS]
        token_mass_sum += p_cond.sum(dim=0).double()
        condition_mass_parts.append(p_cond.sum(dim=1))
    token_mass = token_mass_sum / nq
    block_scores = token_mass[block_tokens].sum(dim=1).float()
    sampled_condition_mass = torch.cat(condition_mass_parts)
    return MassScoreResult(
        method=method,
        query_count=nq,
        key_count=nk,
        block_scores=block_scores,
        sampled_condition_mass=sampled_condition_mass,
        score_qk_flops=2 * nq * nk * HEAD_DIM,
        # Max/subtract/exp/sum/divide: an explicit five-operation accounting model.
        softmax_flops=5 * nq * nk,
        # Fifteen additions per Query and 4x4 Block.
        block_reduction_flops=15 * nq * NUM_BLOCKS,
        topk_comparisons_upper_bound=nq * 0 + NUM_BLOCKS * (NUM_BLOCKS - 1) // 2,
    )


def select_block_ids(scores: torch.Tensor, block_budget: int = BLOCK_BUDGET) -> np.ndarray:
    """Apply the authoritative deterministic score/ID ordering on CPU float32."""
    values = scores.detach().float().cpu().numpy()
    return select_scores(values, block_budget)


def selector_accounting(method: str, nk: int) -> dict:
    if method not in SELECTOR_QUERY_COUNTS:
        raise ValueError(method)
    nq = SELECTOR_QUERY_COUNTS[method]
    return {
        "selector_query_count": nq,
        "selector_nk": int(nk),
        "selector_qk_flops": 2 * nq * int(nk) * HEAD_DIM,
        "selector_softmax_flops": 5 * nq * int(nk),
        "selector_block_reduction_flops": 15 * nq * NUM_BLOCKS,
        "selector_topk_comparisons_upper_bound": NUM_BLOCKS * (NUM_BLOCKS - 1) // 2,
    }
