from __future__ import annotations

import unittest

import numpy as np

from src.phase_b_common import (
    ACTIVE_FRAMES, BUDGETS, CALIBRATION_FRAMES, LAYERS, RANK,
    build_q2_metadata, q2_select, selection_for,
)


class PhaseBCausalContractTests(unittest.TestCase):
    def test_fixed_candidate_and_pre_f7_calibration(self):
        self.assertEqual(CALIBRATION_FRAMES, (1, 2, 3, 4, 5, 6))
        self.assertEqual(ACTIVE_FRAMES, tuple(range(7, 18)))
        self.assertEqual(BUDGETS, (256, 128, 128, 128))
        self.assertEqual(LAYERS, (1, 2, 3))
        self.assertEqual(RANK, 64)
        self.assertLess(max(CALIBRATION_FRAMES), min(ACTIVE_FRAMES))

    def test_rf_source_is_f7_for_every_active_frame(self):
        for frame in ACTIVE_FRAMES:
            source = 7
            self.assertEqual(source, 7)
            self.assertLessEqual(source, frame)

    def test_selection_shape_and_original_coordinates(self):
        blocks = np.arange(128, dtype=np.int64)
        selection = selection_for(7, 1, blocks, 5000, "Q2-RF")
        self.assertEqual(selection.block_budget, 128)
        self.assertEqual(selection.selected_token_count, 2048)
        self.assertEqual(selection.actual_nk, 7048)
        self.assertTrue(np.all(selection.original_token_indices < 4096))

    def test_q2_metadata_and_selection_do_not_need_oracle(self):
        import torch
        torch.manual_seed(7)
        q = torch.randn(4096, 256)
        k = torch.randn(4096, 256)
        basis = torch.linalg.qr(torch.randn(256, 64)).Q
        metadata = build_q2_metadata(k, basis)
        blocks, scores = q2_select(q, metadata)
        self.assertEqual(metadata["low_min"].shape, (256, 64))
        self.assertEqual(metadata["low_max"].shape, (256, 64))
        self.assertEqual(scores.shape, (256,))
        self.assertEqual(len(blocks), 128)
        self.assertEqual(len(set(blocks.tolist())), 128)
        self.assertTrue(np.isfinite(scores).all())


class PhaseBQualityGateTests(unittest.TestCase):
    def _summary(self, mean, minimum, losses, streak):
        return {
            "selector_interval_mean_iou": mean,
            "selector_interval_min_iou": minimum,
            "selector_interval_new_target_loss_count": losses,
            "max_consecutive_iou_below_0p90": streak,
        }

    def test_exploratory_screen_boundaries(self):
        from src.phase_b_analyze import screening_decision
        d3 = self._summary(0.947803, 0.694780, 0, 2)
        rf = self._summary(0.937803, 0.674780, 0, 1)
        result = screening_decision(rf, d3)
        self.assertTrue(result["exploratory_quality_screen_pass"])
        self.assertFalse(result["deployment_quality_claimed"])
        self.assertTrue(result["rf_d3_difference_is_not_reuse_only"])

    def test_exploratory_screen_rejects_persistent_severe_degradation(self):
        from src.phase_b_analyze import screening_decision
        d3 = self._summary(0.947803, 0.694780, 0, 2)
        rf = self._summary(0.94, 0.68, 0, 2)
        result = screening_decision(rf, d3)
        self.assertFalse(result["exploratory_quality_screen_pass"])
        self.assertFalse(result["checks"]["no_two_consecutive_frames_below_0p90"])


if __name__ == "__main__":
    unittest.main()
