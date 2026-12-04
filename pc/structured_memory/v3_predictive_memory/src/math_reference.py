"""Small, auditable numerical references for V3-MVP03.

The production experiments may use CUDA tensors. These NumPy routines define the
mathematical contracts independently and are intentionally not performance code.
"""
from __future__ import annotations

import numpy as np

GRID = 64
BLOCK = 4
BLOCKS_PER_SIDE = GRID // BLOCK
NUM_BLOCKS = BLOCKS_PER_SIDE**2
TOKENS_PER_BLOCK = BLOCK**2


def block_token_table() -> np.ndarray:
    """Return original row-major token IDs for each spatial 4x4 block."""
    grid = np.arange(GRID * GRID, dtype=np.int64).reshape(GRID, GRID)
    return grid.reshape(
        BLOCKS_PER_SIDE, BLOCK, BLOCKS_PER_SIDE, BLOCK
    ).transpose(0, 2, 1, 3).reshape(NUM_BLOCKS, TOKENS_PER_BLOCK).copy()


def tokens_from_blocks(block_ids: np.ndarray) -> np.ndarray:
    ids = np.asarray(block_ids, dtype=np.int64)
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids):
        raise ValueError("block_ids must be unique and one-dimensional")
    if len(ids) and (ids.min() < 0 or ids.max() >= NUM_BLOCKS):
        raise ValueError("block ID out of range")
    return np.sort(block_token_table()[ids].reshape(-1))


def full_svd_basis(calibration_queries: np.ndarray) -> np.ndarray:
    """Construct a complete D x D orthogonal RoPE-space basis from calibration Q."""
    q = np.asarray(calibration_queries, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] < 1 or not np.isfinite(q).all():
        raise ValueError("calibration_queries must be a finite [N,D] matrix")
    _, _, vt = np.linalg.svd(q, full_matrices=True)
    basis = vt.T
    if basis.shape != (q.shape[1], q.shape[1]):
        raise AssertionError("SVD did not return a complete square basis")
    return basis


def joint_qk_saliency(queries: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Project-specific s_j = ||Q_:j||_2 ||K_:j||_2, not InfiniGen's formula."""
    q = np.asarray(queries, dtype=np.float64)
    k = np.asarray(keys, dtype=np.float64)
    if q.ndim != 2 or k.ndim != 2 or q.shape[1] != k.shape[1]:
        raise ValueError("Q and K must be [N,D] and [M,D]")
    return np.linalg.norm(q, axis=0) * np.linalg.norm(k, axis=0)


def _validate_qk(queries: np.ndarray, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = np.asarray(queries, dtype=np.float64)
    k = np.asarray(keys, dtype=np.float64)
    if q.ndim != 2 or k.ndim != 3 or q.shape[1] != k.shape[2]:
        raise ValueError("Expected Q [Q,D] and blocked K [B,T,D]")
    if not np.isfinite(q).all() or not np.isfinite(k).all():
        raise ValueError("Q and K must be finite")
    return q, k


def true_block_max_scores(queries: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """Z_b(q) = max_{k in block b} q @ k, without attention scaling."""
    q, k = _validate_qk(queries, keys)
    return np.einsum("qd,btd->qbt", q, k).max(axis=2)


def quest_upper_bounds_from_metadata(
    queries: np.ndarray, key_min: np.ndarray, key_max: np.ndarray
) -> np.ndarray:
    """Full-dimensional QUEST upper bound from per-dimension Key extrema."""
    q = np.asarray(queries, dtype=np.float64)
    lo = np.asarray(key_min, dtype=np.float64)
    hi = np.asarray(key_max, dtype=np.float64)
    if q.ndim != 2 or lo.shape != hi.shape or lo.ndim != 2 or q.shape[1] != lo.shape[1]:
        raise ValueError("Expected Q [Q,D], key_min/key_max [B,D]")
    if np.any(lo > hi) or not np.isfinite(lo).all() or not np.isfinite(hi).all():
        raise ValueError("Invalid Key extrema")
    return np.maximum(q[:, None, :] * lo[None, :, :], q[:, None, :] * hi[None, :, :]).sum(axis=2)


def quest_upper_bounds(queries: np.ndarray, keys: np.ndarray) -> np.ndarray:
    _, k = _validate_qk(queries, keys)
    return quest_upper_bounds_from_metadata(queries, k.min(axis=1), k.max(axis=1))


def _check_basis(basis: np.ndarray, dim: int, atol: float = 1e-10) -> np.ndarray:
    r = np.asarray(basis, dtype=np.float64)
    if r.ndim != 2 or r.shape[0] != dim:
        raise ValueError("basis must have shape [D,r]")
    if not np.allclose(r.T @ r, np.eye(r.shape[1]), atol=atol, rtol=0):
        raise ValueError("basis columns must be orthonormal")
    return r


def low_rank_quest_bounds(
    queries: np.ndarray, keys: np.ndarray, basis: np.ndarray, *, residual: bool
) -> tuple[np.ndarray, dict]:
    """Low-rank QUEST bound, optionally compensated by the exact residual bound.

    Without residual compensation the returned expression is only an upper bound
    in the selected subspace. With compensation it upper-bounds full QK scores.
    """
    q, k = _validate_qk(queries, keys)
    r = _check_basis(basis, q.shape[1])
    qh = q @ r
    kh = np.einsum("btd,dr->btr", k, r)
    low = quest_upper_bounds(qh, kh)
    q_residual = q - (q @ r) @ r.T
    k_residual = k - np.einsum("btr,rd->btd", kh, r.T)
    rho = np.linalg.norm(k_residual, axis=2).max(axis=1)
    q_residual_norm = np.linalg.norm(q_residual, axis=1)
    upper = low + q_residual_norm[:, None] * rho[None, :] if residual else low
    return upper, {
        "block_max_key_residual_norm": rho,
        "query_residual_norm": q_residual_norm,
        "residual_compensation": q_residual_norm[:, None] * rho[None, :],
        "full_space_bound_guaranteed": bool(residual),
    }


def causal_ema_history(scores: np.ndarray, decay: float = 0.8) -> np.ndarray:
    """EMA[t] uses scores[0:t+1]; EMA[t] is available to predict frame t+1."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim < 1 or not np.isfinite(values).all():
        raise ValueError("scores must be a finite array with time on axis 0")
    if not 0.0 <= decay <= 1.0:
        raise ValueError("decay must be in [0,1]")
    out = np.empty_like(values)
    state = np.zeros_like(values[0])
    for index, current in enumerate(values):
        state = current if index == 0 else decay * state + (1.0 - decay) * current
        out[index] = state
    return out


def prepare_memory_sets(
    active: np.ndarray, resident: np.ndarray, prefetched: np.ndarray
) -> dict[str, np.ndarray]:
    """Separate Active/Resident/Prefetched sets; prefetch never changes Active."""
    def ids(value: np.ndarray) -> np.ndarray:
        array = np.asarray(value, dtype=np.int64)
        if array.ndim != 1 or len(np.unique(array)) != len(array):
            raise ValueError("memory set IDs must be unique and one-dimensional")
        return np.sort(array)

    active_ids, resident_ids, prefetch_ids = ids(active), ids(resident), ids(prefetched)
    prepared = np.union1d(resident_ids, prefetch_ids)
    return {
        "active": active_ids.copy(),
        "resident": resident_ids,
        "prefetched": prefetch_ids,
        "prepared": prepared,
        "demand_hit": np.isin(active_ids, prepared),
    }
