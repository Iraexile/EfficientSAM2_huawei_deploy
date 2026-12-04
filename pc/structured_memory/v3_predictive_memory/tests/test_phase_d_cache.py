"""Deterministic Phase D cache-policy regression tests."""
from __future__ import annotations

import unittest

import numpy as np

from src.phase_d_cache import CacheState, HEAT_DECAY


class PhaseDCacheTests(unittest.TestCase):
    def test_c0_has_no_cross_frame_residency(self) -> None:
        cache = CacheState("C0", 2)
        self.assertTrue(cache.prepare(3))
        cache.begin_frame()
        self.assertEqual(cache.resident, [])
        self.assertTrue(cache.prepare(3))

    def test_c1_lru_only_demand_touch_changes_recency(self) -> None:
        cache = CacheState("C1", 2)
        cache.prepare(0)
        cache.prepare(1)
        cache.touch_demand(np.array([0]), frame=7)
        cache.prepare(2)
        self.assertEqual(cache.resident, [0, 2])
        self.assertEqual(cache.evictions, 1)

    def test_c2_heat_decays_and_prefetch_does_not_increment(self) -> None:
        cache = CacheState("C2", 2)
        cache.prepare(0)
        cache.touch_demand(np.array([0]), frame=7)
        cache.begin_frame()
        self.assertAlmostEqual(float(cache.heat[0]), HEAT_DECAY)
        cache.prepare(1)
        self.assertAlmostEqual(float(cache.heat[1]), 0.0)
        cache.touch_demand(np.array([0]), frame=8)
        self.assertAlmostEqual(float(cache.heat[0]), HEAT_DECAY + 1.0)
        self.assertEqual(cache.last_demand[0], 8)
        self.assertNotIn(1, cache.last_demand)

    def test_capacity_and_cold_miss_contract(self) -> None:
        for policy in ("C0", "C1", "C2"):
            cache = CacheState(policy, 2)
            self.assertTrue(cache.prepare(0))
            self.assertTrue(cache.prepare(1))
            self.assertFalse(cache.prepare(1))
            self.assertTrue(cache.prepare(2))
            self.assertLessEqual(len(cache.resident), 2)
            self.assertEqual(cache.evictions, 1)
            self.assertLessEqual(cache.peak_resident, 2)


if __name__ == "__main__":
    unittest.main()
