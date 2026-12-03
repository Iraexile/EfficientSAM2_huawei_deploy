import unittest

import numpy as np

from src.block_selection import (
    BLOCK_TOKENS, NUM_BLOCKS, NUM_TOKENS, TOKEN_TO_BLOCK,
    indices_from_blocks, make_result, select_random, select_scores,
    select_token_mass,
)


class BlockSelectionTest(unittest.TestCase):
    def test_coordinate_contract(self):
        self.assertEqual(BLOCK_TOKENS.shape, (256, 16))
        for token in range(NUM_TOKENS):
            y, x = divmod(token, 64)
            expected = (y // 4) * 16 + x // 4
            self.assertEqual(int(TOKEN_TO_BLOCK[token]), expected)
            self.assertIn(token, BLOCK_TOKENS[expected])
        self.assertEqual(sorted(BLOCK_TOKENS.reshape(-1).tolist()), list(range(NUM_TOKENS)))

    def test_random_prefixes_and_order(self):
        for seed in (42, 123, 2026):
            permutation = np.random.default_rng(seed).permutation(NUM_BLOCKS)
            for budget in (64, 128, 192, 256):
                selected = select_random(budget, seed)
                self.assertTrue(np.array_equal(selected, np.sort(permutation[:budget])))
                indices = indices_from_blocks(selected)
                self.assertEqual(len(indices), budget * 16)
                self.assertTrue(np.all(indices[1:] > indices[:-1]))

    def test_score_ties_use_block_id(self):
        selected = select_scores(np.ones(NUM_BLOCKS), 64)
        self.assertTrue(np.array_equal(selected, np.arange(64)))

    def test_full_result(self):
        blocks = np.arange(NUM_BLOCKS)
        indices = indices_from_blocks(blocks)
        result = make_result(
            inference_frame_id=7, layer_id=0, method="E0-Block", block_budget=256,
            token_indices=indices, block_ids=blocks, block_scores=None,
            non_conditioning_tokens=9240 - 4096,
        )
        self.assertEqual(result.actual_nk, 9240)
        self.assertEqual(result.conditioning_frame_id, 0)
        self.assertEqual(result.target_tensor_shape, (1, 1, 9240, 256))

    def test_token_reference_budget(self):
        indices = select_token_mass(np.ones(NUM_TOKENS), 1024)
        self.assertTrue(np.array_equal(indices, np.arange(1024)))


if __name__ == "__main__":
    unittest.main()
