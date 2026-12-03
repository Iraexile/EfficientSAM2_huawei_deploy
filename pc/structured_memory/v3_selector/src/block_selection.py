"""Fixed 4x4 conditioning-frame selectors with explicit token provenance."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

GRID = 64
BLOCK = 4
BLOCKS_PER_SIDE = GRID // BLOCK
NUM_BLOCKS = BLOCKS_PER_SIDE ** 2
TOKENS_PER_BLOCK = BLOCK ** 2
NUM_TOKENS = GRID ** 2


def build_block_tokens() -> np.ndarray:
    grid = np.arange(NUM_TOKENS, dtype=np.int64).reshape(GRID, GRID)
    return grid.reshape(BLOCKS_PER_SIDE, BLOCK, BLOCKS_PER_SIDE, BLOCK).transpose(
        0, 2, 1, 3
    ).reshape(NUM_BLOCKS, TOKENS_PER_BLOCK).copy()


BLOCK_TOKENS = build_block_tokens()
TOKEN_TO_BLOCK = np.empty(NUM_TOKENS, dtype=np.int64)
for _block_id, _tokens in enumerate(BLOCK_TOKENS):
    TOKEN_TO_BLOCK[_tokens] = _block_id


@dataclass
class SelectionResult:
    conditioning_frame_id: int
    inference_frame_id: int
    layer_id: int
    method: str
    block_size: int
    block_budget: int
    block_ids: Optional[np.ndarray]
    original_token_indices: np.ndarray
    selected_token_count: int
    block_scores: Optional[np.ndarray]
    actual_nk: int
    target_tensor_shape: tuple[int, ...]

    def metadata(self) -> dict:
        result = asdict(self)
        result["block_ids"] = None if self.block_ids is None else self.block_ids.tolist()
        result["original_token_indices"] = self.original_token_indices.tolist()
        result["block_scores"] = None if self.block_scores is None else self.block_scores.tolist()
        result["target_tensor_shape"] = list(self.target_tensor_shape)
        return result


@dataclass
class SpatialPrior:
    mask_area: np.ndarray
    mask_binary: np.ndarray
    boundary: np.ndarray
    coverage: np.ndarray
    distance: np.ndarray
    foreground_empty: bool


def make_spatial_prior(condition_mask: np.ndarray) -> SpatialPrior:
    """Align an original-resolution binary mask to the 64x64 feature grid.

    Area interpolation supplies fractional foreground coverage. A nearest-neighbor
    copy at >0.5 defines foreground for recall and distance calculations. The
    boundary is a two-sided 4-neighbor morphological band. If foreground is empty,
    distance uses the documented finite sentinel 1e6 solely for deterministic sort.
    """
    mask = torch.from_numpy(condition_mask.astype(np.float32))[None, None]
    area = F.interpolate(mask, size=(GRID, GRID), mode="area")[0, 0].numpy()
    nearest = F.interpolate(mask, size=(GRID, GRID), mode="nearest")[0, 0].numpy() > 0.5
    padded = np.pad(nearest, 1, mode="constant", constant_values=False)
    center = padded[1:-1, 1:-1]
    neighbors = (
        padded[:-2, 1:-1] | padded[2:, 1:-1] |
        padded[1:-1, :-2] | padded[1:-1, 2:]
    )
    fg_edge = center & ~(
        padded[:-2, 1:-1] & padded[2:, 1:-1] &
        padded[1:-1, :-2] & padded[1:-1, 2:]
    )
    bg_edge = ~center & neighbors
    boundary = fg_edge | bg_edge
    block_coverage = area.reshape(
        BLOCKS_PER_SIDE, BLOCK, BLOCKS_PER_SIDE, BLOCK
    ).transpose(0, 2, 1, 3).reshape(NUM_BLOCKS, TOKENS_PER_BLOCK).mean(axis=1)
    foreground_empty = not bool(nearest.any())
    if foreground_empty:
        distance = np.full(NUM_BLOCKS, 1e6, dtype=np.float64)
    else:
        fg_yx = np.argwhere(nearest).astype(np.float64)
        by, bx = np.divmod(np.arange(NUM_BLOCKS), BLOCKS_PER_SIDE)
        centers = np.stack(((by + 0.5) * BLOCK, (bx + 0.5) * BLOCK), axis=1)
        distance = np.sqrt(((centers[:, None, :] - fg_yx[None, :, :]) ** 2).sum(axis=2).min(axis=1))
    return SpatialPrior(area, nearest, boundary, block_coverage, distance, foreground_empty)


def _validate_budget(block_budget: int) -> None:
    if not 1 <= block_budget <= NUM_BLOCKS:
        raise ValueError(f"Invalid block budget: {block_budget}")


def indices_from_blocks(block_ids: np.ndarray) -> np.ndarray:
    block_ids = np.asarray(block_ids, dtype=np.int64)
    if block_ids.ndim != 1 or len(np.unique(block_ids)) != len(block_ids):
        raise ValueError("Block IDs must be a unique one-dimensional sequence")
    if len(block_ids) and (block_ids.min() < 0 or block_ids.max() >= NUM_BLOCKS):
        raise ValueError("Block ID out of range")
    indices = BLOCK_TOKENS[block_ids].reshape(-1)
    indices.sort()
    if len(np.unique(indices)) != len(indices):
        raise AssertionError("Duplicate token indices")
    return indices.astype(np.int64)


def select_scores(scores: np.ndarray, block_budget: int) -> np.ndarray:
    _validate_budget(block_budget)
    scores = np.asarray(scores)
    if scores.shape != (NUM_BLOCKS,) or not np.isfinite(scores).all():
        raise ValueError("Block scores must be finite with shape (256,)")
    order = np.lexsort((np.arange(NUM_BLOCKS), -scores))
    return np.sort(order[:block_budget].astype(np.int64))


def select_random(block_budget: int, seed: int) -> np.ndarray:
    _validate_budget(block_budget)
    permutation = np.random.default_rng(seed).permutation(NUM_BLOCKS)
    return np.sort(permutation[:block_budget].astype(np.int64))


def select_spatial(prior: SpatialPrior, block_budget: int) -> np.ndarray:
    _validate_budget(block_budget)
    ids = np.arange(NUM_BLOCKS)
    order = np.lexsort((ids, prior.distance, -prior.coverage))
    return np.sort(order[:block_budget].astype(np.int64))


def select_token_mass(token_mass: np.ndarray, token_budget: int) -> np.ndarray:
    token_mass = np.asarray(token_mass)
    if token_mass.shape != (NUM_TOKENS,) or not np.isfinite(token_mass).all():
        raise ValueError("Token mass must be finite with shape (4096,)")
    if not 1 <= token_budget <= NUM_TOKENS:
        raise ValueError("Invalid token budget")
    order = np.lexsort((np.arange(NUM_TOKENS), -token_mass))
    return np.sort(order[:token_budget].astype(np.int64))


def make_result(
    *, inference_frame_id: int, layer_id: int, method: str, block_budget: int,
    token_indices: np.ndarray, block_ids: Optional[np.ndarray], block_scores: Optional[np.ndarray],
    non_conditioning_tokens: int, trailing_shape: tuple[int, ...] = (1, 1, 256),
) -> SelectionResult:
    token_indices = np.asarray(token_indices, dtype=np.int64)
    if token_indices.ndim != 1 or len(np.unique(token_indices)) != len(token_indices):
        raise ValueError("Token indices must be unique and one-dimensional")
    if len(token_indices) > 1 and not np.all(token_indices[1:] > token_indices[:-1]):
        raise ValueError("Token indices must retain original ascending order")
    if len(token_indices) and (token_indices.min() < 0 or token_indices.max() >= NUM_TOKENS):
        raise ValueError("Conditioning token index out of range")
    if method != "T0":
        if block_ids is None or len(token_indices) != block_budget * TOKENS_PER_BLOCK:
            raise ValueError("Structured selectors must return complete blocks")
        if not np.array_equal(indices_from_blocks(block_ids), token_indices):
            raise ValueError("Block and token provenance disagree")
    actual_nk = int(non_conditioning_tokens + len(token_indices))
    return SelectionResult(
        conditioning_frame_id=0,
        inference_frame_id=int(inference_frame_id),
        layer_id=int(layer_id),
        method=method,
        block_size=BLOCK,
        block_budget=int(block_budget),
        block_ids=None if block_ids is None else np.asarray(block_ids, dtype=np.int64),
        original_token_indices=token_indices,
        selected_token_count=len(token_indices),
        block_scores=block_scores,
        actual_nk=actual_nk,
        target_tensor_shape=(trailing_shape[0], trailing_shape[1], actual_nk, trailing_shape[2]),
    )
