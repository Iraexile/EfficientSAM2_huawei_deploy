"""Phase D deterministic cache simulation; no asynchronous or hardware claims."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .d3_replay import RAW, SUMMARY
from .io_utils import write_csv, write_json
from .phase_d_access import DEMANDS, FRAMES, PREDICTORS

HERE = Path(__file__).resolve().parents[1]
CORRECTNESS = HERE / "results" / "correctness"
CAPACITIES = (128, 192)
POLICIES = ("C0", "C1", "C2")
HEAT_DECAY = 0.8
HEAT_SATURATION = 1_000_000.0
TOKENS_PER_BLOCK = 16
MEMORY_DIM = 64
PROJECTED_DIM = 256
DTYPE_BYTES = 4
MEMORY_BLOCK_BYTES = TOKENS_PER_BLOCK * MEMORY_DIM * DTYPE_BYTES
PROJECTED_KV_BLOCK_BYTES = 2 * TOKENS_PER_BLOCK * PROJECTED_DIM * DTYPE_BYTES


class CacheState:
    """C0 reset, C1 demand-touched LRU, or C2 demand-only decaying heat."""

    def __init__(self, policy: str, capacity: int):
        if policy not in POLICIES or capacity < 1:
            raise ValueError("Unsupported cache policy or capacity")
        self.policy = policy
        self.capacity = capacity
        self.resident: list[int] = []
        self.heat = np.zeros(256, dtype=np.float64)
        self.last_demand: dict[int, int] = {}
        self.evictions = 0
        self.peak_resident = 0

    def begin_frame(self) -> None:
        if self.policy == "C0":
            self.resident.clear()
            self.heat.fill(0.0)
            self.last_demand.clear()
        elif self.policy == "C2":
            self.heat *= HEAT_DECAY

    def _evict(self) -> None:
        if self.policy in ("C0", "C1"):
            victim = self.resident.pop(0)
        else:
            victim = min(
                self.resident,
                key=lambda block: (self.heat[block], self.last_demand.get(block, -1), block),
            )
            self.resident.remove(victim)
        self.evictions += 1

    def prepare(self, block: int) -> bool:
        """Prepare one Block; return True only for a new data preparation event."""
        block = int(block)
        if block in self.resident:
            return False
        if len(self.resident) >= self.capacity:
            self._evict()
        self.resident.append(block)
        self.peak_resident = max(self.peak_resident, len(self.resident))
        return True

    def touch_demand(self, active: np.ndarray, frame: int) -> None:
        for value in active.tolist():
            block = int(value)
            if self.policy == "C1" and block in self.resident:
                self.resident.remove(block)
                self.resident.append(block)
            elif self.policy == "C2":
                self.heat[block] = min(HEAT_SATURATION, self.heat[block] + 1.0)
                self.last_demand[block] = frame


def reuse_lookup() -> dict:
    grouped = {}
    with (SUMMARY / "phase_d_reuse_distance.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["demand_trace"], int(row["frame"]), int(row["layer"]))
            grouped.setdefault(key, []).append(row)
    result = {}
    for key, rows in grouped.items():
        finite = np.asarray([
            float(row["reuse_distance_distinct_blocks"])
            for row in rows if row["reuse_distance_distinct_blocks"]
        ], dtype=np.float64)
        result[key] = {
            "reuse_distance_mean_finite": float(finite.mean()) if len(finite) else None,
            "reuse_distance_p50_finite": float(np.median(finite)) if len(finite) else None,
            "reuse_distance_max_finite": float(finite.max()) if len(finite) else None,
            "reuse_cold_first_use_count": sum(row["cold_first_use"] == "True" for row in rows),
        }
    return result


def load_case(trace: str, frame: int, layer: int) -> tuple[np.ndarray, dict]:
    with np.load(RAW / "phase_d_trace" / f"f{frame:03d}_l{layer}.npz", allow_pickle=False) as source:
        active = source[f"{trace.lower()}_blocks"].copy()
    with np.load(RAW / "phase_d_predictions" / f"{trace.lower()}_f{frame:03d}_l{layer}.npz", allow_pickle=False) as source:
        predictions = {
            predictor: source[f"{trace}_{predictor}_blocks"].copy() for predictor in PREDICTORS
        }
    return active, predictions


def simulate() -> list[dict]:
    rows = []
    reuse = reuse_lookup()
    for trace in DEMANDS:
        for layer in (1, 2, 3):
            cases = {frame: load_case(trace, frame, layer) for frame in FRAMES}
            for capacity in CAPACITIES:
                for policy in POLICIES:
                    for prefetch_mode in ("none", *PREDICTORS):
                        cache = CacheState(policy, capacity)
                        cumulative_working_set = set()
                        for frame in FRAMES:
                            active, predictions = cases[frame]
                            active_before = active.copy()
                            cache.begin_frame()
                            resident_before = set(cache.resident)
                            predicted = (
                                np.empty(0, dtype=np.int64) if prefetch_mode == "none"
                                else predictions[prefetch_mode]
                            )
                            predicted = np.asarray(predicted, dtype=np.int64)
                            predicted_set = set(predicted.tolist())
                            prefetch_already_resident = predicted_set & resident_before
                            prefetch_new = predicted_set - resident_before
                            prefetch_new_events = 0
                            for block in sorted(predicted_set):
                                prefetch_new_events += int(cache.prepare(block))
                            prepared_after_prefetch = set(cache.resident)
                            active_set = set(active.tolist())
                            hits = active_set & prepared_after_prefetch
                            misses = active_set - prepared_after_prefetch
                            demand_new_events = 0
                            for block in sorted(misses):
                                demand_new_events += int(cache.prepare(block))
                            cache.touch_demand(active, frame)
                            if not np.array_equal(active, active_before) or len(active_set) != 128:
                                raise RuntimeError("Active Set changed during cache simulation")
                            prefetch_demand_overlap = predicted_set & active_set
                            effective_prefetch = prefetch_demand_overlap & prepared_after_prefetch
                            redundant_prefetch = prefetch_already_resident | (predicted_set - active_set)
                            new_prepare_events = prefetch_new_events + demand_new_events
                            cumulative_working_set.update(active_set)
                            row = {
                                "demand_trace": trace, "layer": layer, "frame": frame,
                                "capacity_blocks": capacity, "policy": policy,
                                "prefetch_mode": prefetch_mode, "prefetch_enabled": prefetch_mode != "none",
                                "active_block_count": len(active_set), "predicted_block_count": len(predicted_set),
                                "resident_before_count": len(resident_before),
                                "resident_after_prefetch_count": len(prepared_after_prefetch),
                                "resident_after_demand_count": len(cache.resident),
                                "peak_resident_blocks": cache.peak_resident,
                                "demand_hit_blocks": len(hits), "demand_hit_rate": len(hits) / 128,
                                "cache_miss_blocks": len(misses),
                                "critical_path_new_prepare_blocks": len(misses),
                                "prefetch_accuracy": len(prefetch_demand_overlap) / len(predicted_set) if predicted_set else 0.0,
                                "prefetch_demand_coverage": len(effective_prefetch) / 128,
                                "prefetch_new_prepare_blocks": prefetch_new_events,
                                "prefetch_already_resident_blocks": len(prefetch_already_resident),
                                "false_prefetch_blocks": len(predicted_set - active_set),
                                "redundant_prefetch_blocks": len(redundant_prefetch),
                                "new_prepare_block_events": new_prepare_events,
                                "unique_new_prepare_blocks": len(prefetch_new | misses),
                                "eviction_count": cache.evictions,
                                "working_set_size": len(active_set),
                                "cumulative_working_set_size": len(cumulative_working_set),
                                "compact_repack_blocks": 128,
                                "new_memory64_logical_bytes": new_prepare_events * MEMORY_BLOCK_BYTES,
                                "new_projected_kv_logical_bytes": new_prepare_events * PROJECTED_KV_BLOCK_BYTES,
                                "repack_memory64_logical_bytes": 128 * MEMORY_BLOCK_BYTES,
                                "repack_projected_kv_logical_bytes": 128 * PROJECTED_KV_BLOCK_BYTES,
                                "active_set_unchanged": True,
                                "logical_bytes_not_dram_traffic": True,
                                "real_async_prefetch_executed": False,
                                **reuse[(trace, frame, layer)],
                            }
                            rows.append(row)
    return rows


def main() -> None:
    rows = simulate()
    write_csv(SUMMARY / "phase_d_cache_metrics.csv", rows)
    validation = {
        "phase": "D-cache", "row_count": len(rows), "expected_row_count": 1584,
        "trace_count": len(DEMANDS), "capacities": list(CAPACITIES), "policies": list(POLICIES),
        "prefetch_modes": ["none", *PREDICTORS], "heat_decay": HEAT_DECAY,
        "heat_saturation": HEAT_SATURATION,
        "c2_heat_updates": "demand only; prefetch never increments heat",
        "all_active_sets_unchanged": all(row["active_set_unchanged"] for row in rows),
        "all_active_sets_128": all(row["active_block_count"] == 128 for row in rows),
        "all_resident_counts_within_capacity": all(
            row["resident_after_demand_count"] <= row["capacity_blocks"]
            and row["peak_resident_blocks"] <= row["capacity_blocks"] for row in rows
        ),
        "c0_without_prefetch_always_misses": all(
            row["cache_miss_blocks"] == 128 for row in rows
            if row["policy"] == "C0" and row["prefetch_mode"] == "none"
        ),
        "full_compact_repack_counted_every_frame": all(row["compact_repack_blocks"] == 128 for row in rows),
        "memory64_bytes_per_block": MEMORY_BLOCK_BYTES,
        "projected_kv_bytes_per_block_per_layer": PROJECTED_KV_BLOCK_BYTES,
        "logical_bytes_not_dram_traffic": True, "real_async_prefetch_executed": False,
        "phase_e_closed_loop_executed": False,
    }
    validation["status"] = "PASS" if all([
        validation["row_count"] == 1584, validation["all_active_sets_unchanged"],
        validation["all_active_sets_128"], validation["all_resident_counts_within_capacity"],
        validation["c0_without_prefetch_always_misses"], validation["full_compact_repack_counted_every_frame"],
    ]) else "FAIL"
    write_json(CORRECTNESS / "phase_d_cache_validation.json", validation)
    print(json.dumps(validation, indent=2), flush=True)
    if validation["status"] != "PASS":
        raise SystemExit("Phase D cache validation failed")


if __name__ == "__main__":
    main()
