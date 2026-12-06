"""Small contract tests that do not depend on private experiment assets."""

import unittest

import numpy as np

from block_major import (
    BLOCK_COUNT,
    BLOCK_LOGICAL_IDS,
    CHANNELS,
    COMPACT_TOKENS,
    LOGICAL_TO_SLOT,
    SLOT_TO_LOGICAL,
    TOKEN_COUNT,
    BlockMajorBank,
    FixedCompactBuffer,
    bf16_rne_in_fp32,
)


class BlockMajorContractTests(unittest.TestCase):
    def test_exhaustive_bijection_and_spatial_identity(self):
        np.testing.assert_array_equal(np.sort(LOGICAL_TO_SLOT), np.arange(TOKEN_COUNT))
        np.testing.assert_array_equal(np.sort(SLOT_TO_LOGICAL), np.arange(TOKEN_COUNT))
        np.testing.assert_array_equal(SLOT_TO_LOGICAL[LOGICAL_TO_SLOT], np.arange(TOKEN_COUNT))
        np.testing.assert_array_equal(LOGICAL_TO_SLOT[SLOT_TO_LOGICAL], np.arange(TOKEN_COUNT))
        self.assertEqual(BLOCK_LOGICAL_IDS.shape, (BLOCK_COUNT, 16))
        for block_id, logical_ids in enumerate(BLOCK_LOGICAL_IDS):
            by, bx = divmod(block_id, 16)
            expected = [((by * 4 + dy) * 64 + bx * 4 + dx) for dy in range(4) for dx in range(4)]
            np.testing.assert_array_equal(logical_ids, expected)

    def test_direct_write_and_fixed_capacity_reuse(self):
        nchw = (np.arange(TOKEN_COUNT * CHANNELS, dtype=np.float32) / 37).reshape(1, CHANNELS, 64, 64)
        bank = BlockMajorBank(nchw)
        expected = bf16_rne_in_fp32(nchw[0].transpose(1, 2, 0).reshape(TOKEN_COUNT, CHANNELS))
        np.testing.assert_array_equal(bank.strict_full_frame().view(np.uint32), expected.view(np.uint32))
        self.assertEqual(bank.blocks.shape, (256, 16, 64))
        self.assertEqual(bank.blocks.strides, (4096, 256, 4))
        selected = np.arange(0, 256, 2, dtype=np.int64)
        compact = FixedCompactBuffer()
        backing_id = id(compact.features)
        block_features, block_logical = compact.fill(bank, selected, order="block")
        expected_ids = BLOCK_LOGICAL_IDS[selected].reshape(-1)
        np.testing.assert_array_equal(block_logical, expected_ids)
        np.testing.assert_array_equal(block_features.view(np.uint32), expected[expected_ids].view(np.uint32))
        strict_features, strict_logical = compact.fill(bank, selected, order="strict")
        self.assertEqual(id(compact.features), backing_id)
        self.assertEqual(compact.features.shape, (COMPACT_TOKENS, CHANNELS))
        self.assertTrue(compact.features.flags.c_contiguous)
        np.testing.assert_array_equal(strict_logical, np.sort(expected_ids))
        np.testing.assert_array_equal(strict_features.view(np.uint32), expected[strict_logical].view(np.uint32))

    def test_reject_invalid_contracts(self):
        with self.assertRaises(ValueError):
            BlockMajorBank(np.zeros((4096, 64), dtype=np.float32))
        bank = BlockMajorBank(np.zeros((1, 64, 64, 64), dtype=np.float32))
        compact = FixedCompactBuffer()
        for bad in (np.arange(127), np.repeat(0, 128), np.arange(127).tolist() + [256]):
            with self.assertRaises(ValueError):
                compact.fill(bank, bad, order="strict")
        with self.assertRaises(ValueError):
            compact.fill(bank, np.arange(128), order="unknown")
        with self.assertRaises(ValueError):
            bank.logical_token(TOKEN_COUNT)


if __name__ == "__main__":
    unittest.main()
