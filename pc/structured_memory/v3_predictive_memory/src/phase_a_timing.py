"""Phase A frozen-state A0/A1/A2 timing with formal ABBA validation."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from .d3_replay import ACTIVE, BUDGETS, HISTORICAL_EVENTS, RAW
from .historical import MVP02
from .io_utils import write_csv, write_json
from v3_mvp02_historical_src.block_selection import indices_from_blocks, make_result, select_scores  # noqa: E402
from v3_mvp02_historical_src.replay import oracle_scores  # noqa: E402
from v3_mvp02_historical_src.runtime import condition_forward, p0  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
SUMMARY = HERE / "results/summary"
CORRECTNESS = HERE / "results/correctness"
NQ = 4096
D_MODEL = 256
RAW_STATE = RAW / "candidate_states"


def load_events() -> dict:
    events = json.loads(HISTORICAL_EVENTS.read_text(encoding="utf-8"))
    return {(event["frame"], event["layer"]): event for event in events}


def load_case(frame: int, layer: int) -> dict:
    path = RAW_STATE / f"f{frame:03d}_l{layer}.npz"
    with np.load(path, allow_pickle=False) as source:
        q = torch.from_numpy(source["q"]).cuda()
        k = torch.from_numpy(source["k"]).cuda()
        v = torch.from_numpy(source["v"]).cuda()
        mask = torch.from_numpy(source["mem_mask"]).cuda()
        num_excl = int(source["num_obj_ptr_tokens"])
        shapes = {
            name: {
                "shape": list(value.shape), "stride": list(value.stride()),
                "contiguous": value.is_contiguous(), "dtype": str(value.dtype),
            }
            for name, value in (("q", q), ("k", k), ("v", v))
        }
    return {
        "frame": frame, "layer": layer, "q": q, "k": k, "v": v,
        "mask": mask, "num_excl": num_excl, "tensor_layout": shapes,
        "source_path": str(path.relative_to(HERE)),
    }


def prepare_module(module, case):
    module.mem_info = {
        "obj_idx": 0, "enable_mem_prune": True, "num_maskmem": 7,
        "num_frame_to_prune": 0, "frame_delete_indices": [],
        "mem_masks": {0: [case["mask"]] * 4},
    }
    module.drop_ratio_log = []


def fixed_selection(case, event, method="D3-Fixed-ID"):
    budget = int(event["block_budget"])
    blocks = np.asarray(event["block_ids"], dtype=np.int64)
    non_conditioning = int(case["mask"].sum()) + 4096 + case["num_excl"]
    return make_result(
        inference_frame_id=case["frame"], layer_id=case["layer"], method=method,
        block_budget=budget, token_indices=indices_from_blocks(blocks),
        block_ids=blocks, block_scores=None, non_conditioning_tokens=non_conditioning,
    )


def run_attention(module, case, event, variant: str):
    """Execute the actual frozen-state variant, including selector/index work."""
    layer = case["layer"]
    if variant == "A0" or (layer == 0 and variant in ("A1", "A2")):
        return module.forward(
            q=case["q"], k=case["k"], v=case["v"],
            num_k_exclude_rope=case["num_excl"], layer_idx=layer,
        )[0]
    if variant == "A1":
        selection = fixed_selection(case, event)
        return condition_forward(
            module, case["q"], case["k"], case["v"], case["num_excl"],
            layer, selection,
        )[0]
    if variant == "A2":
        non_conditioning = int(case["mask"].sum()) + 4096 + case["num_excl"]
        full_blocks = np.arange(256, dtype=np.int64)
        full = make_result(
            inference_frame_id=case["frame"], layer_id=layer, method="Oracle-Full-Probe",
            block_budget=256, token_indices=indices_from_blocks(full_blocks),
            block_ids=full_blocks, block_scores=None, non_conditioning_tokens=non_conditioning,
        )
        _, _, details = condition_forward(
            module, case["q"], case["k"], case["v"], case["num_excl"], layer,
            full, capture_details=True,
        )
        # This is the inherited MVP01/02 scoring implementation. It computes O2
        # alongside O1 and is deliberately retained in the probe-inclusive cost.
        scores = oracle_scores(details["probabilities"], details["v_post_rope"])
        block_scores = scores["o1"].detach().cpu().numpy()
        blocks = select_scores(block_scores, int(event["block_budget"]))
        selection = make_result(
            inference_frame_id=case["frame"], layer_id=layer, method="O1",
            block_budget=int(event["block_budget"]), token_indices=indices_from_blocks(blocks),
            block_ids=blocks, block_scores=block_scores, non_conditioning_tokens=non_conditioning,
        )
        if not np.array_equal(blocks, np.asarray(event["block_ids"])):
            raise RuntimeError(f"O1 selection mismatch F{case['frame']} L{layer}")
        output = condition_forward(
            module, case["q"], case["k"], case["v"], case["num_excl"], layer, selection,
        )[0]
        del details, scores
        return output
    raise ValueError(variant)


def timed_call(module, case, event, variant: str) -> dict:
    prepare_module(module, case)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    cpu_start = time.perf_counter_ns()
    output = run_attention(module, case, event, variant)
    end_event.record()
    end_event.synchronize()
    cpu_end = time.perf_counter_ns()
    if not torch.isfinite(output).all():
        raise RuntimeError("Non-finite attention output")
    original_nk = int(case["k"].shape[1])
    if variant == "A0" or case["layer"] == 0:
        selected_tokens = 4096
    else:
        selected_tokens = int(event["block_budget"]) * 16
    main_nk = int(case["mask"].sum()) + selected_tokens + 4096 + case["num_excl"]
    qk_flops = 2 * NQ * main_nk * D_MODEL
    pv_flops = qk_flops
    probe_nk = (int(case["mask"].sum()) + 8192 + case["num_excl"]) if variant == "A2" and case["layer"] > 0 else 0
    probe_qk_flops = 2 * NQ * probe_nk * D_MODEL
    probe_pv_flops = probe_qk_flops
    cuda_ms = float(start_event.elapsed_time(end_event))
    return {
        "cuda_ms": cuda_ms, "cpu_wall_ms": (cpu_end - cpu_start) / 1e6,
        "actual_nk": main_nk, "pre_smr_input_nk": original_nk, "probe_nk": probe_nk,
        "selected_condition_tokens": selected_tokens,
        "main_qk_flops": qk_flops, "main_pv_flops": pv_flops,
        "probe_qk_flops": probe_qk_flops, "probe_pv_flops": probe_pv_flops,
        "total_qk_flops_including_probe": qk_flops + probe_qk_flops,
        "total_pv_flops_including_probe": pv_flops + probe_pv_flops,
        "effective_main_qk_pv_gflops": (qk_flops + pv_flops) / (cuda_ms * 1e6) if cuda_ms > 0 else None,
        "condition_kv_gather_logical_bytes": 2 * selected_tokens * 64 * 4,
        "packed_kv_write_logical_bytes": 2 * main_nk * 64 * 4,
        "explicit_final_event_synchronizations": 1,
        "o2_min_denominator_scalar_reads": 128 if variant == "A2" and case["layer"] > 0 else 0,
        "output_shape": list(output.shape), "output_stride": list(output.stride()),
        "output_contiguous": output.is_contiguous(),
    }


def summarize_samples(samples: list[dict], protocol: str) -> list[dict]:
    rows = []
    groups = {}
    for sample in samples:
        key = (sample["frame"], sample["layer"], sample["variant"])
        groups.setdefault(key, []).append(sample)
    for (frame, layer, variant), values in sorted(groups.items()):
        row = {
            "protocol": protocol, "frame": frame, "layer": layer, "variant": variant,
            "sample_count": len(values), "actual_nk": values[0]["actual_nk"],
            "pre_smr_input_nk": values[0]["pre_smr_input_nk"], "probe_nk": values[0]["probe_nk"],
            "main_qk_flops": values[0]["main_qk_flops"], "main_pv_flops": values[0]["main_pv_flops"],
            "probe_qk_flops": values[0]["probe_qk_flops"], "probe_pv_flops": values[0]["probe_pv_flops"],
            "total_qk_flops_including_probe": values[0]["total_qk_flops_including_probe"],
            "total_pv_flops_including_probe": values[0]["total_pv_flops_including_probe"],
        }
        for metric in ("cuda_ms", "cpu_wall_ms"):
            array = np.asarray([value[metric] for value in values], dtype=np.float64)
            for name, value in (
                ("mean", array.mean()), ("p50", np.quantile(array, 0.5)),
                ("p90", np.quantile(array, 0.9)), ("p99", np.quantile(array, 0.99)),
                ("min", array.min()), ("max", array.max()), ("std", array.std(ddof=1)),
            ):
                row[f"{metric}_{name}"] = float(value)
            row[f"{metric}_cv"] = float(array.std(ddof=1) / array.mean())
        rows.append(row)
    return rows


def quick_screen(predictor, events) -> tuple[list[dict], list[dict], list[dict]]:
    samples, metadata = [], []
    with torch.inference_mode():
        for frame in (7, 12, 17):
            for layer in range(4):
                case = load_case(frame, layer)
                module = predictor.memory_attention.layers[layer].cross_attn_image
                event = events[(frame, layer)]
                case_meta = {
                    "frame": frame, "layer": layer, "source_path": case["source_path"],
                    "tensor_layout": case["tensor_layout"],
                }
                metadata.append(case_meta)
                for variant in ("A0", "A1", "A2"):
                    torch.cuda.reset_peak_memory_stats()
                    for _ in range(3):
                        timed_call(module, case, event, variant)
                    for sample_index in range(10):
                        record = timed_call(module, case, event, variant)
                        samples.append({
                            "protocol": "quick", "frame": frame, "layer": layer,
                            "variant": variant, "sample_index": sample_index, **record,
                        })
                    case_meta[f"{variant}_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                    case_meta[f"{variant}_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
                print(f"QUICK F{frame} L{layer} complete", flush=True)
                del case
                torch.cuda.empty_cache()
    stats = summarize_samples(samples, "quick")
    return samples, stats, metadata


def formal_abba(predictor, events) -> list[dict]:
    samples = []
    with torch.inference_mode():
        for layer in (1, 2, 3):
            case = load_case(7, layer)
            module = predictor.memory_attention.layers[layer].cross_attn_image
            event = events[(7, layer)]
            sequence_order = 0
            for round_id in range(3):
                for block_id, variant in enumerate(("A0", "A1", "A1", "A0")):
                    torch.cuda.reset_peak_memory_stats()
                    for _ in range(3):
                        timed_call(module, case, event, variant)
                    for sample_index in range(10):
                        record = timed_call(module, case, event, variant)
                        samples.append({
                            "protocol": "formal_abba", "frame": 7, "layer": layer,
                            "variant": variant, "round": round_id, "block_id": block_id,
                            "sample_index": sample_index, "sequence_order": sequence_order,
                            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                            "peak_reserved_bytes": torch.cuda.max_memory_reserved(), **record,
                        })
                        sequence_order += 1
            print(f"FORMAL F7 L{layer} complete; 60 samples per variant", flush=True)
            del case
            torch.cuda.empty_cache()
    return samples


def pair_differences(samples: list[dict], protocol: str) -> list[dict]:
    rows = []
    if protocol == "quick":
        groups = {}
        for sample in samples:
            if sample["variant"] in ("A0", "A1"):
                groups.setdefault((sample["frame"], sample["layer"], sample["variant"]), []).append(sample)
        for (frame, layer, _), a0 in sorted(groups.items()):
            if _ != "A0":
                continue
            a1 = groups[(frame, layer, "A1")]
            for index, (left, right) in enumerate(zip(a0, a1)):
                rows.append({
                    "protocol": protocol, "frame": frame, "layer": layer, "pair_index": index,
                    "a0_cuda_ms": left["cuda_ms"], "a1_cuda_ms": right["cuda_ms"],
                    "a1_minus_a0_cuda_ms": right["cuda_ms"] - left["cuda_ms"],
                    "a0_cpu_wall_ms": left["cpu_wall_ms"], "a1_cpu_wall_ms": right["cpu_wall_ms"],
                    "a1_minus_a0_cpu_wall_ms": right["cpu_wall_ms"] - left["cpu_wall_ms"],
                })
    else:
        for layer in (1, 2, 3):
            for round_id in range(3):
                subset = [s for s in samples if s["layer"] == layer and s["round"] == round_id]
                a0 = sorted((s for s in subset if s["variant"] == "A0"), key=lambda s: s["sequence_order"])
                a1 = sorted((s for s in subset if s["variant"] == "A1"), key=lambda s: s["sequence_order"])
                if len(a0) != 20 or len(a1) != 20:
                    raise RuntimeError("ABBA pairing count mismatch")
                for index, (left, right) in enumerate(zip(a0, a1)):
                    rows.append({
                        "protocol": protocol, "frame": 7, "layer": layer, "round": round_id,
                        "pair_index": index, "a0_cuda_ms": left["cuda_ms"], "a1_cuda_ms": right["cuda_ms"],
                        "a1_minus_a0_cuda_ms": right["cuda_ms"] - left["cuda_ms"],
                        "a0_cpu_wall_ms": left["cpu_wall_ms"], "a1_cpu_wall_ms": right["cpu_wall_ms"],
                        "a1_minus_a0_cpu_wall_ms": right["cpu_wall_ms"] - left["cpu_wall_ms"],
                    })
    for row in rows:
        for metric in ("cuda_ms", "cpu_wall_ms"):
            a0 = row[f"a0_{metric}"]
            row[f"t_available_{metric}"] = -row[f"a1_minus_a0_{metric}"]
            row[f"speedup_{metric}"] = a0 / row[f"a1_{metric}"] if row[f"a1_{metric}"] > 0 else None
    return rows


def budget_summary(stats: list[dict]) -> list[dict]:
    rows = []
    keys = sorted({(row["protocol"], row["frame"], row["layer"]) for row in stats})
    for protocol, frame, layer in keys:
        variants = {row["variant"]: row for row in stats if (row["protocol"], row["frame"], row["layer"]) == (protocol, frame, layer)}
        if "A0" not in variants or "A1" not in variants:
            continue
        a0, a1 = variants["A0"], variants["A1"]
        row = {"protocol": protocol, "frame": frame, "layer": layer}
        for metric in ("cuda_ms", "cpu_wall_ms"):
            row[f"a0_mean_{metric}"] = a0[f"{metric}_mean"]
            row[f"a1_mean_{metric}"] = a1[f"{metric}_mean"]
            row[f"t_available_{metric}"] = a0[f"{metric}_mean"] - a1[f"{metric}_mean"]
            row[f"speedup_{metric}"] = a0[f"{metric}_mean"] / a1[f"{metric}_mean"]
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick-only", action="store_true")
    args = parser.parse_args()
    gate_path = CORRECTNESS / "phase_a_replay_gate.json"
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if not gate.get("profiling_eligible"):
        raise SystemExit("Fixed-ID equivalence gate has not passed")
    predictor = p0.build_predictor("topk")
    predictor.eval()
    events = load_events()
    quick_samples, quick_stats, metadata = quick_screen(predictor, events)
    write_csv(SUMMARY / "phase_a_quick_samples.csv", quick_samples)
    write_csv(SUMMARY / "phase_a_quick_statistics.csv", quick_stats)
    write_json(SUMMARY / "phase_a_case_layout_and_memory.json", metadata)
    formal_samples = []
    formal_stats = []
    if not args.quick_only:
        formal_samples = formal_abba(predictor, events)
        formal_stats = summarize_samples(formal_samples, "formal_abba")
        write_csv(SUMMARY / "phase_a_formal_abba_samples.csv", formal_samples)
        write_csv(SUMMARY / "phase_a_formal_abba_statistics.csv", formal_stats)
    pairs = pair_differences(quick_samples, "quick")
    if formal_samples:
        pairs += pair_differences(formal_samples, "formal_abba")
    write_csv(SUMMARY / "phase_a_paired_differences.csv", pairs)
    budgets = budget_summary(quick_stats + formal_stats)
    write_csv(SUMMARY / "phase_a_single_layer_budget.csv", budgets)
    formal_counts_ok = args.quick_only or all(
        sum(s["layer"] == layer and s["variant"] == variant for s in formal_samples) == 60
        for layer in (1, 2, 3) for variant in ("A0", "A1")
    )
    validation = {
        "phase": "A-single-layer", "quick_sample_count": len(quick_samples),
        "quick_expected_sample_count": 360,
        "formal_sample_count": len(formal_samples),
        "formal_expected_sample_count": 0 if args.quick_only else 360,
        "formal_60_samples_per_variant": formal_counts_ok,
        "a2_probe_inclusive_separate": True,
        "a1_real_gather_compact_attention": True,
        "fixed_id_replay_gate_passed": True,
        "primary_formal_scope": "F7 L1-L3; 3 ABBA rounds; 3 warmups + 10 samples per block; 60 samples per variant",
        "timing_scope": "CUDA Event and CPU wall include fixed-ID mapping/selector work; L0 A1/A2 are original full-path controls",
        "a2_scope": "Inherited oracle_scores computes O2 alongside O1; 128 scalar denominator reads per compressed-layer probe included; offline quality metrics excluded",
        "logical_bytes_not_dram_traffic": True,
        "different_boundaries_not_additive": True,
        "status": "PASS" if len(quick_samples) == 360 and formal_counts_ok else "FAIL",
    }
    write_json(CORRECTNESS / "phase_a_single_layer_validation.json", validation)
    print(json.dumps(validation, indent=2), flush=True)
    del predictor
    torch.cuda.empty_cache()
    if validation["status"] != "PASS":
        raise SystemExit("Single-layer timing sample-count validation failed")


if __name__ == "__main__":
    main()
