"""CFA-02 C: real grouped SDPA execution, fixed-state numerical gates and ABBA."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from common import MacroPartitioner, cfa, dump, expand_macro_labels, sha, tau_name, unpacked

VIDEOS = ("dog", "kite-surf", "goat", "soapbox")
FRAMES = (7, 8, 17)
LAYERS = (2, 3)
CONFIGS = ("L2", "L3", "L2+L3")
TAU = .995
DENSE_ATTENTION = cfa.attention


def dense_cross(q, k, v, pointers):
    """Real recent-logits/SMR contract; both B0 and candidates use this same path."""
    return DENSE_ATTENTION(q, k, v, "dense", pointers)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def block_tokens(ids):
    ids = np.asarray(ids, dtype=np.int64)
    by, bx = ids // 16, ids % 16
    yy = by[:, None, None, None] * 4 + np.arange(4)[None, :, None, None]
    xx = bx[:, None, None, None] * 4 + np.arange(4)[None, None, :, None]
    return (yy * 64 + xx).ravel()


def grouped_attention_core(q, k, v, labels, support, preserve_key_order=True):
    """Return raw [B,H,N,D]; the caller owns the single Output Projection."""
    output = torch.empty_like(q)
    unions = []
    for group in range(int(labels.max()) + 1):
        query_ids = np.flatnonzero(labels == group)
        assert len(query_ids)
        union = support[query_ids].any(axis=0)
        key_ids = block_tokens(np.flatnonzero(union))
        if preserve_key_order:
            key_ids = np.sort(key_ids)
        assert len(key_ids) and len(key_ids) == len(np.unique(key_ids))
        if preserve_key_order:
            assert np.array_equal(key_ids, np.sort(key_ids))
        qg = q[:, :, torch.from_numpy(query_ids)].contiguous()
        kg = k[:, :, torch.from_numpy(key_ids)].contiguous()
        vg = v[:, :, torch.from_numpy(key_ids)].contiguous()
        result = sdpa(qg, kg, vg, dropout_p=0)
        output[:, :, torch.from_numpy(query_ids)] = result
        unions.append(union)
    return output, unions


def grouped_attention(q, k, v, labels, support, project):
    """Standalone Self wrapper: exactly one projection, matching dense_attention."""
    raw, unions = grouped_attention_core(q, k, v, labels, support)
    return project(raw[:, 0]), unions


def dense_attention(q, k, v, project):
    return project(sdpa(q, k, v, dropout_p=0)[:, 0])


def summarize(values):
    values = np.asarray(values)
    return dict(mean=float(values.mean()), p05=float(np.quantile(values, .05)),
                p50=float(np.quantile(values, .50)), p95=float(np.quantile(values, .95)),
                min=float(values.min()), max=float(values.max()))


def select_candidates(ab_dir):
    states = read_csv(ab_dir / "b_state.csv")
    macros = read_csv(ab_dir / "b_macro.csv")
    eligible = [r for r in states if float(r["tau"]) == TAU and r["method"] == "B2_fixed" and int(r["g"]) in (4, 16)]
    by_g = {g: [float(r["ratio"]) for r in eligible if int(r["g"]) == g] for g in (4, 16)}
    g = min(by_g, key=lambda x: sum(by_g[x]) / len(by_g[x]))
    averages = {}
    for method in ("B3_quadtree", "B4_rectangle", "B6_quadtree_migrate", "B6_rectangle_migrate"):
        values = [float(r["ratio"]) for r in states if float(r["tau"]) == TAU and int(r["g"]) == g and r["method"] == method]
        averages[method] = sum(values) / len(values)
    # B6 is the per-macro better of the two registered DP+migration starts.
    best_values = []
    keys = sorted(set((r["video"], int(r["frame"]), int(r["layer"])) for r in macros))
    for key in keys:
        rows = [r for r in macros if (r["video"], int(r["frame"]), int(r["layer"])) == key and
                float(r["tau"]) == TAU and int(r["g"]) == g and r["method"].startswith("B6_")]
        total = sum(min(float(r["ratio"]) for r in rows if (int(r["macro_y"]), int(r["macro_x"])) == (my, mx))
                    for my in range(4) for mx in range(4)) / 16
        best_values.append(total)
    averages["B6_best"] = sum(best_values) / len(best_values)
    fixed_mean = sum(by_g[g]) / len(by_g[g])
    ordered = sorted(averages, key=averages.get)
    adaptive = next((method for method in ordered if averages[method] < fixed_mean - 1e-12), ordered[0])
    return g, adaptive, dict(available_videos=list(VIDEOS), missing_videos=["bike-packing", "drift-straight"],
        representative_tau=TAU, selected_fixed=f"B2_fixed_g{g}", selected_adaptive=f"{adaptive}_g{g}",
        fixed_mean_ratio=fixed_mean, adaptive_mean_ratios=averages,
        selection_rule="lowest equal-weight available-state C; B6_best selects cheaper DP+migration per macro")


def combine_b6(plan_data, macros, video, frame, layer, g):
    selected = {}
    for my in range(4):
        for mx in range(4):
            rows = [r for r in macros if r["video"] == video and int(r["frame"]) == frame and
                    int(r["layer"]) == layer and float(r["tau"]) == TAU and int(r["g"]) == g and
                    int(r["macro_y"]) == my and int(r["macro_x"]) == mx and r["method"].startswith("B6_")]
            winner = min(rows, key=lambda r: int(r["c"]))["method"]
            local = plan_data[f"t{tau_name(TAU)}_g{g}_{winner}"].reshape(64, 64)[my * 16:(my + 1) * 16,
                mx * 16:(mx + 1) * 16].reshape(8, 2, 8, 2).transpose(0, 2, 1, 3).reshape(64, 4)[:, 0].reshape(8, 8)
            unique = sorted(set(local.ravel().tolist()))
            mapping = {value: index for index, value in enumerate(unique)}
            selected[my, mx] = np.vectorize(mapping.__getitem__, otypes=[np.int16])(local)
    return expand_macro_labels(selected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--ab", required=True, type=Path)
    parser.add_argument("--private", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--gate-only", action="store_true")
    parser.add_argument("--gate-report", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.gate_only:
        assert args.gate_report and json.loads(args.gate_report.read_text())["numerical_gate"] == "PASS"
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    videos = ("dog",) if args.pilot else VIDEOS
    g, adaptive, selection = select_candidates(args.ab)
    dump(args.out / "selection.json", selection)
    macros = read_csv(args.ab / "b_macro.csv")
    runner = cfa.Replay(args.workspace)
    timings, numerical, risk, selected_plan_manifest = [], [], [], []
    stop_votes = []
    for video in videos:
        for frame in ((7,) if args.pilot else FRAMES):
            data, manifest = cfa.load_case(args.assets, video, frame)
            for layer in LAYERS:
                saved = np.load(args.private / f"{video}_F{frame:02d}_L{layer}.npz", allow_pickle=False)
                q = torch.from_numpy(saved["q"]).contiguous()
                k = torch.from_numpy(saved["k"]).contiguous()
                v = torch.from_numpy(saved["v"]).contiguous()
                before = torch.from_numpy(saved["before"])
                support = unpacked(saved[f"s4_t{tau_name(TAU)}"], 256)
                full_support = unpacked(saved["s4_t1.000"], 256)
                plan_data = np.load(args.private / f"plans_{video}_F{frame:02d}_L{layer}.npz", allow_pickle=False)
                fixed_labels = plan_data[f"t{tau_name(TAU)}_g{g}_B2_fixed"]
                if adaptive == "B6_best":
                    adaptive_labels = combine_b6(plan_data, macros, video, frame, layer, g)
                else:
                    adaptive_labels = plan_data[f"t{tau_name(TAU)}_g{g}_{adaptive}"]
                project = runner.ma.layers[layer].self_attn.out_proj
                for candidate, labels in (("fixed", fixed_labels), ("adaptive", adaptive_labels)):
                    # Structural gates and retained mass/projected update risk on the actual fixed state.
                    assert len(np.unique(labels)) == 16 * g and len(labels) == 4096
                    for use_full in (True, False):
                        masks = full_support if use_full else support
                        observed, unions = grouped_attention(q, k, v, labels, masks, project)
                        reference = dense_attention(q, k, v, project)
                        check = cfa.differences(observed, reference)
                        assert np.isfinite(observed.numpy()).all()
                        if use_full:
                            assert check["pass"], (video, frame, layer, candidate, check)
                            numerical.append(dict(video=video, frame=frame, layer=layer, candidate=candidate,
                                config="self_tau100", **check, smr="MISSING_recent_disabled"))
                        else:
                            retained_q = np.empty(4096)
                            for group in range(int(labels.max()) + 1):
                                ids = np.flatnonzero(labels == group)
                                retained_q[ids] = (saved["mass4"][ids] * unions[group][None, :]).sum(axis=1)
                            absolute = (observed - reference).norm(dim=-1).numpy()
                            residual = before[0].norm(dim=-1).numpy()
                            relative = absolute / np.maximum(1e-8, residual)
                            for name, values in (("retained_mass", retained_q), ("projected_error_over_residual", relative)):
                                row = dict(video=video, frame=frame, layer=layer, candidate=candidate, metric=name, **summarize(values))
                                risk.append(row)
                    # True Self timing, including gather/pack/SDPA/scatter/projection.
                    if args.gate_only:
                        continue
                    dense_attention(q, k, v, project)
                    grouped_attention(q, k, v, labels, support, project)
                    for round_id in range(3):
                        for slot, variant in enumerate(("B0", "candidate", "candidate", "B0")):
                            start = time.perf_counter_ns()
                            if variant == "B0":
                                observed = dense_attention(q, k, v, project)
                            else:
                                observed, _ = grouped_attention(q, k, v, labels, support, project)
                            ms = (time.perf_counter_ns() - start) / 1e6
                            timings.append(dict(video=video, frame=frame, layer=layer, config="self", candidate=candidate,
                                round=round_id, slot=slot, variant=variant, ms=ms, observed=float(observed.norm())))
                del saved, plan_data
            # Four-layer serial MA, with grouped Self only in the registered layer configuration.
            plan_by_layer = {}
            full_by_layer = {}
            for layer in LAYERS:
                plan_data = np.load(args.private / f"plans_{video}_F{frame:02d}_L{layer}.npz", allow_pickle=False)
                fixed = plan_data[f"t{tau_name(TAU)}_g{g}_B2_fixed"]
                adapt = combine_b6(plan_data, macros, video, frame, layer, g) if adaptive == "B6_best" else plan_data[f"t{tau_name(TAU)}_g{g}_{adaptive}"]
                state = np.load(args.private / f"{video}_F{frame:02d}_L{layer}.npz", allow_pickle=False)
                plan_by_layer[layer] = {"fixed": (fixed, unpacked(state[f"s4_t{tau_name(TAU)}"], 256)),
                    "adaptive": (adapt, unpacked(state[f"s4_t{tau_name(TAU)}"], 256))}
                full_by_layer[layer] = {"fixed": (fixed, unpacked(state["s4_t1.000"], 256)),
                    "adaptive": (adapt, unpacked(state["s4_t1.000"], 256))}
            for candidate in ("fixed", "adaptive"):
                for config in CONFIGS:
                    selected_layers = [int(x[1]) for x in config.split("+")]
                    counter = {"self": 0}
                    def attention(q, k, v, mode, pointers=None):
                        if pointers is not None:
                            return dense_cross(q, k, v, pointers)
                        layer = counter["self"]
                        counter["self"] += 1
                        if layer in selected_layers:
                            labels, masks = plan_by_layer[layer][candidate]
                            result, _ = grouped_attention_core(q, k, v, labels, masks)
                            return result, None
                        return sdpa(q, k, v, dropout_p=0), None
                    def baseline_attention(q, k, v, mode, pointers=None):
                        return dense_cross(q, k, v, pointers) if pointers is not None else (sdpa(q, k, v, dropout_p=0), None)
                    with patch.object(cfa, "attention", attention):
                        for check_tau in ((1.0,) if args.gate_only else (.995,)):
                            active_plans = plan_by_layer if check_tau == .995 else full_by_layer
                            def checked_attention(q, k, v, mode, pointers=None, active_plans=active_plans):
                                if pointers is not None:
                                    return dense_cross(q, k, v, pointers)
                                layer = counter["self"]
                                counter["self"] += 1
                                if layer in selected_layers:
                                    labels, masks = active_plans[layer][candidate]
                                    result, _ = grouped_attention_core(q, k, v, labels, masks)
                                    return result, None
                                return sdpa(q, k, v, dropout_p=0), None
                            with patch.object(cfa, "attention", checked_attention):
                                counter["self"] = 0
                                observed, observed_details = runner.run(data, inspect=True)
                            with patch.object(cfa, "attention", baseline_attention):
                                reference, reference_details = runner.run(data, inspect=True)
                            check = cfa.differences(observed, reference)
                            numerical.append(dict(video=video, frame=frame, layer=-1, candidate=candidate,
                                config=f"ma_{config}_tau{check_tau}", **check,
                                block_equal=all(np.array_equal(a["block"], b["block"]) for a, b in zip(observed_details, reference_details)),
                                smr_order=all(torch.equal(a["smr"], b["smr"]) for a, b in zip(observed_details, reference_details)),
                                smr_set=all(torch.equal(a["smr"].sort().values, b["smr"].sort().values) for a, b in zip(observed_details, reference_details)),
                                smr="EVALUATED_real_recent"))
                            if check_tau == 1.0 and not (check["pass"] and numerical[-1]["block_equal"] and numerical[-1]["smr_order"] and numerical[-1]["smr_set"]):
                                write_csv(args.out / "numerical.csv", numerical)
                                dump(args.out / "decision.json", dict(numerical_gate="FAIL", failed_check=numerical[-1],
                                    all_candidates_all_configs_all_rounds_slower=None,
                                    full_causal_quality="NOT_RUN_numerical_gate_failed",
                                    h3="BLOCKED_tau100_serial_MA_gate",
                                    note="Stop before formal performance; earlier pilot timings are not formal evidence."))
                                print("STOP: tau100 serial MA numerical gate", numerical[-1], flush=True)
                                return
                    if args.gate_only:
                        continue
                    with patch.object(cfa, "attention", attention):
                        runner.run(data)
                        counter["self"] = 0
                        runner.run(data)
                        counter["self"] = 0
                        for round_id in range(3):
                            for slot, variant in enumerate(("B0", "candidate", "candidate", "B0")):
                                # B0 uses the identical loop/backend but bypasses grouping.
                                active = baseline_attention if variant == "B0" else attention
                                with patch.object(cfa, "attention", active):
                                    counter["self"] = 0
                                    start = time.perf_counter_ns()
                                    output, _ = runner.run(data)
                                    ms = (time.perf_counter_ns() - start) / 1e6
                                timings.append(dict(video=video, frame=frame, layer=-1, config=config, candidate=candidate,
                                    round=round_id, slot=slot, variant=variant, ms=ms, observed=float(output.norm())))
                    pairs = [t for t in timings if t["video"] == video and t["frame"] == frame and t["config"] == config and
                             t["candidate"] == candidate and t["layer"] == -1]
                    for round_id in range(3):
                        rows = [t for t in pairs if t["round"] == round_id]
                        b0 = (rows[0]["ms"] + rows[3]["ms"]) / 2
                        cand = (rows[1]["ms"] + rows[2]["ms"]) / 2
                        stop_votes.append(dict(video=video, frame=frame, config=config, candidate=candidate,
                                               round=round_id, candidate_slower=cand > b0, paired_delta_ms=cand - b0))
            print(video, frame, "C gate complete" if args.gate_only else "C complete", flush=True)
    if args.gate_only:
        write_csv(args.out / "numerical.csv", numerical)
        dump(args.out / "decision.json", dict(numerical_gate="PASS", checks=len(numerical),
            candidates=2, configurations=list(CONFIGS), states=len(videos) * len(FRAMES),
            smr="EVALUATED_real_recent", formal_performance="NOT_RUN_gate_only"))
        return
    write_csv(args.out / "timing.csv", timings)
    write_csv(args.out / "numerical.csv", numerical)
    write_csv(args.out / "risk.csv", risk)
    write_csv(args.out / "stop_votes.csv", stop_votes)
    all_slower = all(row["candidate_slower"] for row in stop_votes)
    decision = dict(all_candidates_all_configs_all_rounds_slower=all_slower,
        full_causal_quality="NOT_RUN_all_candidates_slower" if all_slower else "BLOCKED_missing_two_fixed_videos",
        h3="no_precomputed_execution_speedup" if all_slower else "mixed_or_positive_fixed_state_execution_see_raw_data",
        note="Four available videos only; no six-video quality claim is possible.")
    dump(args.out / "decision.json", decision)
    dump(args.out / "environment.json", dict(torch=torch.__version__, threads=4, interop=1,
        backend="CPU Self SDPA + Dense Cross with real recent", precision="FP32 highest", measurement="3-round ABBA; four serial MA layers; one Output Projection"))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
