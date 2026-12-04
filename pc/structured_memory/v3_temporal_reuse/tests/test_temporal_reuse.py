from __future__ import annotations

import unittest
import numpy as np

from src.temporal_reuse import (
    FRAMES, POLICIES, latest_refresh_frame, selection_set_metrics,
)


class TemporalReuseTests(unittest.TestCase):
    def test_refresh_schedules_include_cold_start_and_fixed_frames(self):
        self.assertEqual(POLICIES["R2"], (7, 9, 11, 13, 15, 17))
        self.assertEqual(POLICIES["R4"], (7, 11, 15))
        self.assertEqual(POLICIES["RF"], (7,))
        for schedule in POLICIES.values():
            self.assertEqual(schedule[0], 7)
            self.assertTrue(set(schedule).issubset(FRAMES))

    def test_nonrefresh_uses_latest_refresh_not_previous_oracle(self):
        self.assertEqual(latest_refresh_frame(10, POLICIES["R2"]), 9)
        self.assertEqual(latest_refresh_frame(10, POLICIES["R4"]), 7)
        self.assertEqual(latest_refresh_frame(14, POLICIES["R4"]), 11)
        self.assertEqual(latest_refresh_frame(17, POLICIES["RF"]), 7)

    def test_set_metrics_and_replacement_counts(self):
        current = np.arange(128, dtype=np.int64)
        reused = np.concatenate((np.arange(120, dtype=np.int64), np.arange(128, 136, dtype=np.int64)))
        result = selection_set_metrics(current, reused)
        self.assertEqual(result["recall_at_128"], 120 / 128)
        self.assertEqual(result["jaccard"], 120 / 136)
        self.assertEqual(result["new_blocks_vs_current"], 8)
        self.assertEqual(result["replaced_blocks_vs_current"], 8)

    def test_refresh_is_exact_and_no_future_source(self):
        current = np.arange(128, dtype=np.int64)
        result = selection_set_metrics(current, current)
        self.assertEqual(result["recall_at_128"], 1.0)
        self.assertEqual(result["jaccard"], 1.0)
        for policy, schedule in POLICIES.items():
            for frame in FRAMES:
                self.assertLessEqual(latest_refresh_frame(frame, schedule), frame, policy)


if __name__ == "__main__":
    unittest.main()
