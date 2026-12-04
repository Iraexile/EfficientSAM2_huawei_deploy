"""Unit tests for numerical and causal contracts used by later phases."""
from __future__ import annotations

import unittest

import numpy as np

from src.math_reference import (
    NUM_BLOCKS,
    block_token_table,
    causal_ema_history,
    full_svd_basis,
    joint_qk_saliency,
    low_rank_quest_bounds,
    prepare_memory_sets,
    quest_upper_bounds,
    tokens_from_blocks,
    true_block_max_scores,
)


class MathReferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(20261204)

    def test_full_quest_bound_with_positive_and_negative_queries(self) -> None:
        q = self.rng.normal(size=(33, 7))
        k = self.rng.normal(size=(9, 16, 7))
        true = true_block_max_scores(q, k)
        upper = quest_upper_bounds(q, k)
        np.testing.assert_array_less(true - upper, np.full_like(true, 1e-10))
        self.assertLessEqual(float(np.max(true - upper)), 1e-10)

    def test_low_rank_residual_is_full_space_bound(self) -> None:
        q = self.rng.normal(size=(11, 8))
        k = self.rng.normal(size=(6, 16, 8))
        basis = full_svd_basis(self.rng.normal(size=(40, 8)))[:, :3]
        true = true_block_max_scores(q, k)
        compensated, details = low_rank_quest_bounds(q, k, basis, residual=True)
        self.assertTrue(details["full_space_bound_guaranteed"])
        self.assertLessEqual(float(np.max(true - compensated)), 1e-10)

    def test_uncompensated_low_rank_bound_is_not_full_space_bound(self) -> None:
        basis = np.zeros((4, 2))
        basis[0, 0] = basis[1, 1] = 1.0
        q = np.array([[0.0, 0.0, 2.0, 0.0]])
        k = np.zeros((1, 2, 4))
        k[0, :, 2] = 3.0
        low, details = low_rank_quest_bounds(q, k, basis, residual=False)
        compensated, _ = low_rank_quest_bounds(q, k, basis, residual=True)
        true = true_block_max_scores(q, k)
        self.assertFalse(details["full_space_bound_guaranteed"])
        self.assertLess(float(low[0, 0]), float(true[0, 0]))
        self.assertGreaterEqual(float(compensated[0, 0]), float(true[0, 0]))

    def test_complete_svd_transform_preserves_dot_products(self) -> None:
        q = self.rng.normal(size=(13, 8))
        k = self.rng.normal(size=(19, 8))
        basis = full_svd_basis(self.rng.normal(size=(50, 8)))
        reference = q @ k.T
        transformed = (q @ basis) @ (k @ basis).T
        np.testing.assert_allclose(basis.T @ basis, np.eye(8), atol=1e-12, rtol=0)
        np.testing.assert_allclose(transformed, reference, atol=2e-12, rtol=2e-12)

    def test_joint_saliency_definition(self) -> None:
        q = np.array([[3.0, 0.0], [4.0, 2.0]])
        k = np.array([[0.0, 5.0], [2.0, 0.0]])
        np.testing.assert_allclose(joint_qk_saliency(q, k), [10.0, 10.0])

    def test_block_token_original_coordinates_and_round_trip(self) -> None:
        table = block_token_table()
        self.assertEqual(table.shape, (NUM_BLOCKS, 16))
        np.testing.assert_array_equal(table[0, :5], [0, 1, 2, 3, 64])
        np.testing.assert_array_equal(table[1, :5], [4, 5, 6, 7, 68])
        np.testing.assert_array_equal(table[-1, -5:], [4031, 4092, 4093, 4094, 4095])
        for block_id in (0, 1, 16, 17, 128, 255):
            ids = tokens_from_blocks(np.array([block_id]))
            np.testing.assert_array_equal(ids, np.sort(table[block_id]))
        all_ids = tokens_from_blocks(np.arange(NUM_BLOCKS))
        np.testing.assert_array_equal(all_ids, np.arange(4096))

    def test_causal_ema_has_fixed_cold_start_and_no_future_leak(self) -> None:
        scores = self.rng.normal(size=(6, 5))
        history = causal_ema_history(scores, decay=0.8)
        np.testing.assert_array_equal(history[0], scores[0])
        changed = scores.copy()
        changed[4:] = 1e9
        changed_history = causal_ema_history(changed, decay=0.8)
        np.testing.assert_array_equal(history[:4], changed_history[:4])
        np.testing.assert_allclose(history[3], 0.8 * history[2] + 0.2 * scores[3])

    def test_prefetch_and_residency_do_not_change_active_set(self) -> None:
        active = np.array([7, 2, 11])
        result = prepare_memory_sets(active, resident=np.array([2]), prefetched=np.array([7, 9]))
        np.testing.assert_array_equal(result["active"], np.sort(active))
        np.testing.assert_array_equal(result["prefetched"], [7, 9])
        np.testing.assert_array_equal(result["demand_hit"], [True, True, False])
        self.assertEqual(len(result["active"]), 3)


if __name__ == "__main__":
    unittest.main()
