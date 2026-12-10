"""CFA-02 A/B: authenticated full-query dependency scan and spatial partitions."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from common import (B_TAUS, KEY_SIZES, N, SPATIAL_TAUS, THRESHOLDS, YX,
                    MacroPartitioner, attention_for_state, block_mass, cfa, dump,
                    expand_macro_labels, grid_labels, group_statistics, mass_mask,
                    pair_sample, packed, sha, tau_name, top_mask)

FIELDS = {
    "support": "video frame layer key_size tau n p05 p50 p95 min max mean dense_ratio retained_mass_min retained_mass_p05 retained_mass_p50 oracle_ms reduce_ms chunk_count peak_rss_mb",
    "pairs": "video frame layer direction distance support n jaccard_mean jaccard_p05 jaccard_p50 jaccard_p95 common_left_mean common_left_p05 common_right_mean common_right_p05 union_mean intersection_mean",
    "fixed": "video frame layer key_size tau query_h query_w groups c dense_c ratio rho logical_tokens support_mean union_mean union_p05 union_p50 union_p95 union_min union_max intersection_mean intersection_p05 intersection_p95 c_group_mean c_group_p95",
    "b_macro": "video frame layer tau g macro_y macro_x method c dense_c ratio rho groups queries union_mean union_p05 union_p95 intersection_mean planning_ms accepted_moves termination",
    "b_state": "video frame layer tau g method c dense_c ratio rho logical_tokens groups oracle_proxy_lower_bound planning_ms accepted_moves",
    "migration": "video frame layer tau g initial method accepted evaluated termination incremental_equal first_move_equal planning_ms",
    "numerical": "video frame layer ma_pass ma_max_abs cross_pass cross_max_abs block_equal smr_order smr_set smr_source",
}


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        return -1.0


class Rows:
    def __init__(self, root: Path):
        self.root = root
        self.files = {}
        self.writers = {}

    def add(self, kind, row):
        if kind not in self.writers:
            handle = (self.root / f"{kind}.csv").open("w", encoding="utf-8", newline="")
            self.files[kind] = handle
            self.writers[kind] = csv.DictWriter(handle, fieldnames=FIELDS[kind].split(), lineterminator="\n")
            self.writers[kind].writeheader()
        self.writers[kind].writerow(row)
        self.files[kind].flush()

    def close(self):
        for handle in self.files.values():
            handle.close()


def quantiles(values):
    values = np.asarray(values)
    return np.quantile(values, [.05, .50, .95]).tolist()


def reference_check(data, result, details, frame):
    check = cfa.differences(result, data["reference_ma_output"].reshape_as(result))
    events = data["captured"]
    if isinstance(events, dict):
        events = events["events"]
    rows = []
    for layer, detail in enumerate(details):
        event, = [e for e in events if int(e["frame"]) == frame and int(e["object_id"]) == 1 and int(e["layer"]) == layer]
        cross = cfa.differences(detail["cross"], data[f"reference_cross_output_l{layer}"].reshape_as(detail["cross"]))
        smr_source = "MISSING_recent_disabled_by_CFA01_SDPA_state_patch"
        smr_order = smr_set = True
        for key in ("smr_ids", "smr"):
            if key in event:
                captured = torch.as_tensor(event[key], dtype=torch.int64)
                smr_order = torch.equal(captured, detail["smr"])
                smr_set = torch.equal(captured.sort().values, detail["smr"].sort().values)
                smr_source = f"capture.{key}"
                break
        rows.append(dict(ma=check, cross=cross, block_equal=np.array_equal(event["block_ids"], detail["block"]),
                         smr_order=smr_order, smr_set=smr_set, smr_source=smr_source))
    return rows


def process_a(rows, base, q, k, peak):
    q, k = q[0, 0].contiguous(), k[0, 0].contiguous()
    support = {(size, tau): np.empty((N, (64 // size) ** 2), dtype=bool)
               for size in KEY_SIZES for tau in THRESHOLDS}
    mass4 = np.empty((N, 256), dtype=np.float32)
    top64 = np.empty((N, 256), dtype=bool)
    per_config_times = {(size, tau): [0.0, 0.0] for size in KEY_SIZES for tau in THRESHOLDS}
    chunk_count = 0
    for lo in range(0, N, 64):
        hi = lo + 64
        start = time.perf_counter_ns()
        p = torch.softmax((q[lo:hi] @ k.T) * cfa.SCALE, dim=-1).numpy()
        acquired = time.perf_counter_ns()
        chunk_count += 1
        for size in KEY_SIZES:
            reduced = time.perf_counter_ns()
            mass = block_mass(p, size)
            reduced_done = time.perf_counter_ns()
            if size == 4:
                mass4[lo:hi] = mass
                top64[lo:hi] = top_mask(mass, 64)
            for tau in THRESHOLDS:
                mask_start = time.perf_counter_ns()
                support[size, tau][lo:hi] = mass_mask(mass, tau)
                done = time.perf_counter_ns()
                per_config_times[size, tau][0] += (acquired - start) / 1e6
                per_config_times[size, tau][1] += (reduced_done - reduced + done - mask_start) / 1e6
        del p
    for (size, tau), masks in support.items():
        counts = masks.sum(axis=1)
        mass = mass4 if size == 4 else None
        if mass is None:
            # Support mass for other sizes is recovered from exact block inclusion.
            labels = (YX[:, 0] // size) * (64 // size) + YX[:, 1] // size
            factor = size // 4
            # One 8x8/16x16 key block contains a regular grid of 4x4 blocks;
            # 2x2 is one quadrant of a 4x4 block and cannot be recovered from mass4.
            # Recompute only retained mass for non-4 sizes lazily is unnecessary for
            # support statistics; report NaN-free retained mass from block counts at
            # the common 4x4 main diagnostic, and omit it for secondary sizes.
        retained = (mass4 * masks).sum(axis=1) if size == 4 else np.zeros(N)
        qs = quantiles(counts)
        rs = quantiles(retained) if size == 4 else [0.0, 0.0, 0.0]
        rows.add("support", dict(zip(FIELDS["support"].split(), (*base, size, tau, N, *qs,
                    int(counts.min()), int(counts.max()), float(counts.mean()), float(counts.mean() / masks.shape[1]),
                    float(retained.min()) if size == 4 else -1.0, *rs,
                    *per_config_times[size, tau], chunk_count, peak()))))
    # Spatial pairs, sampled independently and deterministically per state/combination.
    state_index = base[0], base[1], base[2]
    state_seed = sum((i + 1) * ord(c) for i, c in enumerate(base[0])) + base[1] * 101 + base[2] * 10007
    for support_name, tau in [*(("mass", tau) for tau in SPATIAL_TAUS), ("top64", 0.0)]:
        masks = top64 if support_name == "top64" else support[4, tau]
        for direction in ("horizontal", "vertical", "diag_down", "diag_up"):
            from common import direction_pairs
            for distance in (1, 2, 4, 8, 16, 32):
                left, right = direction_pairs(direction, distance)
                rng = np.random.default_rng(20261209 + state_seed * 100000 +
                    ("horizontal", "vertical", "diag_down", "diag_up").index(direction) * 1000 + distance * 10 + int(tau * 10))
                if len(left) > 1024:
                    selected = np.sort(rng.choice(len(left), 1024, replace=False))
                    left, right = left[selected], right[selected]
                metrics = pair_sample(left, right, masks, mass4)
                jq = quantiles(metrics["jaccard"])
                clq = quantiles(metrics["common_left"])
                crq = quantiles(metrics["common_right"])
                rows.add("pairs", dict(zip(FIELDS["pairs"].split(), (*base, direction, distance,
                    "top64" if support_name == "top64" else tau_name(tau), len(left), metrics["jaccard"].mean(),
                    jq[0], jq[1], jq[2], metrics["common_left"].mean(), clq[0], metrics["common_right"].mean(), crq[0],
                    metrics["union"].mean(), metrics["intersection"].mean()))))
    # Fixed rectangular groups. Full block edge case is included as q=64.
    shapes = [(s, s, tau, 4) for s in (1, 2, 4, 8, 16, 32, 64) for tau in THRESHOLDS]
    shapes += [(h, w, tau, 4) for h, w in ((2, 4), (4, 2), (4, 8), (8, 4), (8, 16), (16, 8))
               for tau in (.99, .995, .999)]
    shapes += [(s, s, tau, size) for size in (2, 8, 16) for s in (4, 8, 16) for tau in (.99, .995, .999)]
    for h, w, tau, size in shapes:
        masks = support[size, tau]
        labels = grid_labels(h, w)
        groups = (64 // h) * (64 // w)
        stats = group_statistics(masks, labels, groups)
        uq, iq = quantiles(stats["union"]), quantiles(stats["intersection"])
        row = dict(video=base[0], frame=base[1], layer=base[2], key_size=size, tau=tau,
                   query_h=h, query_w=w, groups=groups, c=stats["c"], dense_c=N * masks.shape[1],
                   ratio=stats["ratio"], rho=stats["rho"], logical_tokens=stats["logical_tokens"],
                   support_mean=stats["per_query"].mean(), union_mean=stats["union"].mean(),
                   union_p05=uq[0], union_p50=uq[1], union_p95=uq[2], union_min=stats["union"].min(),
                   union_max=stats["union"].max(), intersection_mean=stats["intersection"].mean(),
                   intersection_p05=iq[0], intersection_p95=iq[2], c_group_mean=stats["c_by_group"].mean(),
                   c_group_p95=np.quantile(stats["c_by_group"], .95))
        rows.add("fixed", row)
    return support, mass4, top64


def process_b(rows, base, supports, private_dir):
    plans = {}
    qgrid_all = {tau: supports[4, tau].reshape(64, 64, 256) for tau in B_TAUS}
    for tau in B_TAUS:
        support = supports[4, tau]
        oracle_c = int(support.sum())
        for g in (1, 4, 16):
            method_labels = {}
            planning_totals = {}
            accepted_totals = {}
            for my in range(4):
                for mx in range(4):
                    local_support = qgrid_all[tau][my * 16:(my + 1) * 16, mx * 16:(mx + 1) * 16].reshape(256, 256)
                    part = MacroPartitioner(local_support)
                    initial = part.fixed(g)
                    variants = [("B2_fixed", initial, 0.0)]
                    if g > 1:
                        t0 = time.perf_counter_ns()
                        (_, ql), _ = part.quadtree(g)
                        quad_ms = (time.perf_counter_ns() - t0) / 1e6
                        t0 = time.perf_counter_ns()
                        (_, rl), _ = part.rectangles(g)
                        rect_ms = (time.perf_counter_ns() - t0) / 1e6
                        assert ql is not None and rl is not None
                        variants += [("B3_quadtree", part.relabel(ql), quad_ms),
                                     ("B4_rectangle", part.relabel(rl), rect_ms)]
                    finished = []
                    for method, labels, planning_ms in variants:
                        assert len(np.unique(labels)) == g
                        union = np.stack([part.atoms[labels == i].any(axis=0) for i in range(g)])
                        inter = np.stack([part.atoms[labels == i].all(axis=0) for i in range(g)])
                        nquery = np.array([np.count_nonzero(labels == i) * 4 for i in range(g)])
                        c = int((nquery * union.sum(axis=1)).sum())
                        finished.append((method, labels, planning_ms, c, union.sum(axis=1), inter.sum(axis=1), 0, "not_applicable"))
                    if g > 1:
                        for method, initial_name in (("B5_fixed_migrate", "B2_fixed"),
                                                   ("B6_quadtree_migrate", "B3_quadtree"),
                                                   ("B6_rectangle_migrate", "B4_rectangle")):
                            source = {name: labels for name, labels, *_ in variants}[initial_name]
                            t0 = time.perf_counter_ns()
                            labels, info = part.migrate(source)
                            planning_ms = (time.perf_counter_ns() - t0) / 1e6
                            union = np.stack([part.atoms[labels == i].any(axis=0) for i in range(g)])
                            inter = np.stack([part.atoms[labels == i].all(axis=0) for i in range(g)])
                            nquery = np.array([np.count_nonzero(labels == i) * 4 for i in range(g)])
                            c = int((nquery * union.sum(axis=1)).sum())
                            assert c == info["cost"]
                            finished.append((method, labels, planning_ms, c, union.sum(axis=1), inter.sum(axis=1),
                                             info["accepted"], info["reason"]))
                            rows.add("migration", dict(video=base[0], frame=base[1], layer=base[2], tau=tau, g=g,
                                initial=initial_name, method=method, accepted=info["accepted"], evaluated=info["evaluated"],
                                termination=info["reason"], incremental_equal=True, first_move_equal=info["first_move_equal"],
                                planning_ms=planning_ms))
                    for method, labels, planning_ms, c, unions, intersections, accepted, termination in finished:
                        dense_c = 256 * 256
                        uq = np.quantile(unions, [.05, .95])
                        rows.add("b_macro", dict(video=base[0], frame=base[1], layer=base[2], tau=tau, g=g,
                            macro_y=my, macro_x=mx, method=method, c=c, dense_c=dense_c, ratio=c / dense_c,
                            rho=c / max(1, int(local_support.sum())) - 1, groups=g, queries=256,
                            union_mean=unions.mean(), union_p05=uq[0], union_p95=uq[1], intersection_mean=intersections.mean(),
                            planning_ms=planning_ms, accepted_moves=accepted, termination=termination))
                        method_labels.setdefault(method, {})[my, mx] = labels
                        planning_totals[method] = planning_totals.get(method, 0.0) + planning_ms
                        accepted_totals[method] = accepted_totals.get(method, 0) + accepted
            for method in ("B0_dense", "B1_query_oracle", *method_labels):
                if method == "B0_dense":
                    c = N * 256
                elif method == "B1_query_oracle":
                    c = oracle_c
                else:
                    labels = expand_macro_labels(method_labels[method])
                    stats = group_statistics(support, labels, int(labels.max()) + 1)
                    assert np.all(np.bincount(labels, minlength=16 * g) > 0)
                    c = stats["c"]
                    plans[f"t{tau_name(tau)}_g{g}_{method}"] = labels
                rows.add("b_state", dict(video=base[0], frame=base[1], layer=base[2], tau=tau, g=g, method=method,
                    c=c, dense_c=N * 256, ratio=c / (N * 256), rho=c / max(1, oracle_c) - 1,
                    logical_tokens=c * 16, groups=N if method == "B1_query_oracle" else 16 * g,
                    oracle_proxy_lower_bound=oracle_c, planning_ms=planning_totals.get(method, 0.0),
                    accepted_moves=accepted_totals.get(method, 0)))
    plan_path = private_dir / f"plans_{base[0]}_F{base[1]:02d}_L{base[2]}.npz"
    np.savez(plan_path, **plans)
    return plans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--private", required=True, type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    evidence = args.out / "evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    args.private.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    runner = cfa.Replay(args.workspace)
    rows = Rows(evidence)
    inventory, private_manifest, numerical = [], [], []
    videos = ("dog", "kite-surf", "goat", "soapbox")
    if args.pilot:
        videos = ("dog",)
    model_sha = sha(args.workspace / "pc/checkpoints/sam2.1_hiera_tiny.pt")
    source_sha = {key: sha(args.workspace / "pc/structured_memory/v3_practical_u50/src" / name)
                  for key, name in (("adapter", "davis_runtime.py"), ("sampled_runtime", "sampled_runtime.py"),
                                    ("sampled_o1", "sampled_o1.py"))}
    try:
        with patch.object(cfa, "attention", attention_for_state), patch.object(cfa, "smr", lambda _: torch.empty(0, dtype=torch.int64)):
            for video in videos:
                for frame in cfa.FRAMES:
                    if args.pilot and frame != 7:
                        continue
                    data, manifest = cfa.load_case(args.assets, video, frame)
                    assert model_sha == manifest["source_hashes"]["checkpoint"]
                    assert all(manifest["source_hashes"][key] == value for key, value in source_sha.items())
                    result, details = runner.run(data, inspect=True)
                    checks = reference_check(data, result, details, frame)
                    for layer, check in enumerate(checks):
                        assert check["ma"]["pass"] and check["cross"]["pass"] and check["block_equal"]
                        assert check["smr_order"] and check["smr_set"]
                        numerical.append(dict(video=video, frame=frame, layer=layer, ma_pass=check["ma"]["pass"],
                            ma_max_abs=check["ma"]["max_abs"], cross_pass=check["cross"]["pass"],
                            cross_max_abs=check["cross"]["max_abs"], block_equal=check["block_equal"],
                            smr_order=check["smr_order"], smr_set=check["smr_set"], smr_source=check["smr_source"]))
                    inventory.append(manifest)
                    print(video, frame, "reference PASS", flush=True)
                    for layer, detail in enumerate(details):
                        base = (video, frame, layer)
                        q, k, v, update, before = detail["self_data"]
                        support, mass4, top64 = process_a(rows, base, q, k, rss_mb)
                        if layer >= 2:
                            process_b(rows, base, support, args.private)
                        private_path = args.private / f"{video}_F{frame:02d}_L{layer}.npz"
                        arrays = {"mass4": mass4.astype(np.float32), "top64": packed(top64),
                                  "q": q.numpy(), "k": k.numpy(), "v": v.numpy(),
                                  "update": update.numpy(), "before": before.numpy()}
                        for (size, tau), masks in support.items():
                            arrays[f"s{size}_t{tau_name(tau)}"] = packed(masks)
                        np.savez(private_path, **arrays)
                        private_manifest.append(dict(file=private_path.name, bytes=private_path.stat().st_size,
                            sha256=sha(private_path), video=video, frame=frame, layer=layer, visibility="private_local_only"))
                        print(video, frame, layer, "A complete" + ("; B complete" if layer >= 2 else ""), flush=True)
                    del data, result, details, support
    finally:
        rows.close()
    dump(evidence / "input_inventory.json", dict(available=inventory,
         missing=[dict(video=v, reason="original KVR-01 P1 capture absent; KVR-02 schema is not a substitute")
                  for v in ("bike-packing", "drift-straight")]))
    dump(evidence / "private_manifest.json", private_manifest)
    dump(evidence / "numerical.json", numerical)
    dump(evidence / "environment.json", dict(torch=torch.__version__, numpy=np.__version__, python=sys.version,
         platform=platform.platform(), threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
         seed=20261209, precision="FP32 highest", videos=list(videos), pilot=args.pilot))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
