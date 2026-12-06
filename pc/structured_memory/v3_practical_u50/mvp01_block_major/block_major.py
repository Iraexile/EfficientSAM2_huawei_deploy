"""Isolated PC prototype for a full conditioning frame in block-major order.

The bank keeps the Phase C BF16-RNE *values* in an FP32 container. It does not
change the deployed graph, the SMR history, or the four-layer attention path.
"""

from __future__ import annotations

import numpy as np

GRID = 64
BLOCK_SIDE = 4
CHANNELS = 64
BLOCKS_PER_SIDE = GRID // BLOCK_SIDE
BLOCK_COUNT = BLOCKS_PER_SIDE**2
TOKENS_PER_BLOCK = BLOCK_SIDE**2
TOKEN_COUNT = GRID**2
SELECTED_BLOCK_COUNT = 128
COMPACT_TOKENS = SELECTED_BLOCK_COUNT * TOKENS_PER_BLOCK


def _maps() -> tuple[np.ndarray, np.ndarray]:
    logical_to_slot = np.empty(TOKEN_COUNT, dtype=np.int32)
    slot_to_logical = np.empty(TOKEN_COUNT, dtype=np.int32)
    for logical_id in range(TOKEN_COUNT):
        y, x = divmod(logical_id, GRID)
        block_id = (y // BLOCK_SIDE) * BLOCKS_PER_SIDE + x // BLOCK_SIDE
        within_block = (y % BLOCK_SIDE) * BLOCK_SIDE + x % BLOCK_SIDE
        slot = block_id * TOKENS_PER_BLOCK + within_block
        logical_to_slot[logical_id] = slot
        slot_to_logical[slot] = logical_id
    return logical_to_slot, slot_to_logical


LOGICAL_TO_SLOT, SLOT_TO_LOGICAL = _maps()
BLOCK_LOGICAL_IDS = SLOT_TO_LOGICAL.reshape(BLOCK_COUNT, TOKENS_PER_BLOCK)


def bf16_rne_in_fp32(values: np.ndarray) -> np.ndarray:
    """Match the frozen C++ BF16Round bit operation, retaining float32 bytes."""
    floats = np.asarray(values, dtype=np.float32)
    bits = floats.view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
    return rounded.astype(np.uint32, copy=False).view(np.float32)


class BlockMajorBank:
    """One full frame, direct NCHW input -> contiguous [256, 16, 64] bank."""

    def __init__(self, nchw: np.ndarray):
        source = np.asarray(nchw)
        if source.shape != (1, CHANNELS, GRID, GRID) or source.dtype != np.float32:
            raise ValueError("expected float32 NCHW [1,64,64,64]")
        self.blocks = np.empty((BLOCK_COUNT, TOKENS_PER_BLOCK, CHANNELS), dtype=np.float32)
        for by in range(BLOCKS_PER_SIDE):
            for bx in range(BLOCKS_PER_SIDE):
                block_id = by * BLOCKS_PER_SIDE + bx
                y, x = by * BLOCK_SIDE, bx * BLOCK_SIDE
                # Only one 4x4x64 block is staged. No full token-major bank exists.
                tile = np.moveaxis(source[0, :, y:y + BLOCK_SIDE, x:x + BLOCK_SIDE], 0, -1)
                self.blocks[block_id] = bf16_rne_in_fp32(tile.reshape(TOKENS_PER_BLOCK, CHANNELS))
        assert self.blocks.flags.c_contiguous

    def logical_token(self, logical_id: int) -> np.ndarray:
        if not 0 <= logical_id < TOKEN_COUNT:
            raise ValueError("logical token ID outside [0,4095]")
        return self.blocks.reshape(TOKEN_COUNT, CHANNELS)[LOGICAL_TO_SLOT[logical_id]]

    def strict_full_frame(self) -> np.ndarray:
        """Explicit original-ID reconstruction for correctness checks only."""
        return self.blocks.reshape(TOKEN_COUNT, CHANNELS)[LOGICAL_TO_SLOT]


class FixedCompactBuffer:
    """Fixed 2048-token FP32 output with a permanent equal-size reorder scratch."""

    def __init__(self):
        self.features = np.empty((COMPACT_TOKENS, CHANNELS), dtype=np.float32)
        self.logical_ids = np.empty(COMPACT_TOKENS, dtype=np.int32)
        self._scratch = np.empty_like(self.features)
        self._scratch_ids = np.empty_like(self.logical_ids)
        self.count = 0

    def fill(self, bank: BlockMajorBank, block_ids: np.ndarray, *, order: str) -> tuple[np.ndarray, np.ndarray]:
        ids = np.asarray(block_ids)
        if ids.shape != (SELECTED_BLOCK_COUNT,) or ids.dtype.kind not in "iu":
            raise ValueError("expected 128 integer Block IDs")
        if np.any(ids < 0) or np.any(ids >= BLOCK_COUNT) or np.unique(ids).size != SELECTED_BLOCK_COUNT:
            raise ValueError("Block IDs must be unique and within [0,255]")
        if order not in ("block", "strict"):
            raise ValueError("order must be block or strict")
        self.count = COMPACT_TOKENS
        target = self._scratch if order == "strict" else self.features
        target_ids = self._scratch_ids if order == "strict" else self.logical_ids
        # Each selected 4 KiB block is read and copied as one contiguous span.
        for i, block_id in enumerate(ids):
            start = i * TOKENS_PER_BLOCK
            end = start + TOKENS_PER_BLOCK
            target[start:end] = bank.blocks[int(block_id)]
            target_ids[start:end] = BLOCK_LOGICAL_IDS[int(block_id)]
        if order == "strict":
            permutation = np.argsort(self._scratch_ids, kind="stable")
            np.take(self._scratch, permutation, axis=0, out=self.features)
            self.logical_ids[:] = self._scratch_ids[permutation]
        return self.features[:self.count], self.logical_ids[:self.count]
