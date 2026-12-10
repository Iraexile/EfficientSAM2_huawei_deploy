"""P1: lineage-preserving token-count correction, total planning and sensitivity."""
import argparse
import csv
import json
from pathlib import Path
import time
import numpy as np

from common import MacroPartitioner, grid_labels, group_statistics, unpacked

VIDEOS = ("dog", "kite-surf", "goat", "soapbox")


def read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ab", required=True, type=Path)
    p.add_argument("--private", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    fixed = read(args.ab / "fixed.csv")
    corrected = []
    changed = 0
    for old in fixed:
        video, frame, layer = old["video"], int(old["frame"]), int(old["layer"])
        size = int(old["key_size"]); h, w = int(old["query_h"]), int(old["query_w"])
        data = np.load(args.private / f"{video}_F{frame:02d}_L{layer}.npz")
        support = unpacked(data[f"s{size}_t{float(old['tau']):.3f}"], (64 // size) ** 2)
        labels = grid_labels(h, w); groups = (64 // h) * (64 // w)
        stats = group_statistics(support, labels, groups, block_side=size)
        assert stats["c"] == int(old["c"])
        assert abs(stats["ratio"] - float(old["ratio"])) < 1e-12
        assert abs(stats["rho"] - float(old["rho"])) < 1e-10
        changed += stats["logical_tokens"] != int(old["logical_tokens"])
        old["logical_tokens"] = stats["logical_tokens"]
        old["kv_load_tokens"] = stats["kv_load_tokens"]
        old["lineage"] = "recomputed_from_CFA02_private_support;C_ratio_rho_unchanged"
        corrected.append(old)
    write(args.out / "fixed_corrected.csv", corrected)

    states = read(args.ab / "b_state.csv")
    macros = read(args.ab / "b_macro.csv")
    initial_for = {"B5_fixed_migrate": "B2_fixed", "B6_quadtree_migrate": "B3_quadtree",
                   "B6_rectangle_migrate": "B4_rectangle"}
    def key(r):
        return (r["video"], int(r["frame"]), int(r["layer"]), float(r["tau"]), int(r["g"]), int(r["macro_y"]), int(r["macro_x"]))
    for r in macros:
        if r["method"] in initial_for:
            initial = next(x for x in macros if key(x) == key(r) and x["method"] == initial_for[r["method"]])
            r["initial_planning_ms"] = initial["planning_ms"]
            r["total_planning_ms"] = float(initial["planning_ms"]) + float(r["planning_ms"])
        else:
            r["initial_planning_ms"] = 0.0
            r["total_planning_ms"] = float(r["planning_ms"])
    for r in states:
        if r["method"] in initial_for:
            selected = [x for x in macros if x["video"] == r["video"] and int(x["frame"]) == int(r["frame"]) and
                        int(x["layer"]) == int(r["layer"]) and float(x["tau"]) == float(r["tau"]) and
                        int(x["g"]) == int(r["g"]) and x["method"] == r["method"]]
            r["planning_ms_original_increment_only"] = r["planning_ms"]
            r["planning_ms"] = sum(float(x["total_planning_ms"]) for x in selected)
        else:
            r["planning_ms_original_increment_only"] = ""
        r["planning_semantics"] = "initial_DP_plus_migration" if r["method"] in initial_for else "unchanged"
    write(args.out / "b_macro_corrected.csv", macros)
    write(args.out / "b_state_corrected.csv", states)

    sensitivity = []
    for video in VIDEOS:
        for frame in (7, 8, 17):
            for layer in (2, 3):
                data = np.load(args.private / f"{video}_F{frame:02d}_L{layer}.npz")
                for atom, key_size in ((4, 4), (2, 8)):
                    support = unpacked(data[f"s{key_size}_t0.995"], (64 // key_size) ** 2)
                    qgrid = support.reshape(64, 64, -1)
                    for my in range(4):
                        for mx in range(4):
                            local = qgrid[my * 16:(my + 1) * 16, mx * 16:(mx + 1) * 16].reshape(256, -1)
                            # Temporarily map macro-local supports to the generic atom implementation.
                            part = MacroPartitioner(local)
                            part.atoms = __import__("common").atom_support(local, atom=atom)
                            part.side = part.atoms.shape[0]
                            part.atom_queries = atom * atom
                            part.leaf_cache = {}
                            fixed_labels = part.fixed(4)
                            variants = [("B2_fixed", fixed_labels, 0.0, 0.0)]
                            for method, solver in (("B3_quadtree", part.quadtree), ("B4_rectangle", part.rectangles)):
                                start = time.perf_counter_ns(); (cost, labels), _ = solver(4)
                                elapsed = (time.perf_counter_ns() - start) / 1e6
                                assert labels is not None
                                variants.append((method, part.relabel(labels), elapsed, 0.0))
                            for method, initial_name in (("B5_fixed_migrate", "B2_fixed"),
                                ("B6_quadtree_migrate", "B3_quadtree"), ("B6_rectangle_migrate", "B4_rectangle")):
                                source = next(x for x in variants if x[0] == initial_name)
                                start = time.perf_counter_ns(); labels, info = part.migrate(source[1])
                                migration_ms = (time.perf_counter_ns() - start) / 1e6
                                variants.append((method, labels, source[2] + migration_ms, info["accepted"]))
                            for method, labels, planning_ms, accepted in variants:
                                union = np.stack([part.atoms[labels == i].any(axis=0) for i in range(4)])
                                sizes = np.array([np.count_nonzero(labels == i) * atom * atom for i in range(4)])
                                c = int((sizes * union.sum(axis=1)).sum())
                                sensitivity.append(dict(video=video, frame=frame, layer=layer, atom=atom,
                                    key_size=key_size, tau=.995, g=4, macro_y=my, macro_x=mx, method=method,
                                    c=c, dense_c=256 * support.shape[1], ratio=c / (256 * support.shape[1]),
                                    logical_tokens=c * key_size * key_size,
                                    kv_load_tokens=int(union.sum()) * key_size * key_size,
                                    planning_ms_total=planning_ms, accepted_moves=accepted))
                print("sensitivity", video, frame, layer, flush=True)
    write(args.out / "b_sensitivity.csv", sensitivity)
    summary = dict(fixed_rows=len(corrected), logical_token_rows_changed=changed,
        unchanged=["C", "C/C_dense", "rho", "support", "partition_labels"],
        logical_tokens="C*key_side^2", kv_load_tokens="sum_group_union_blocks*key_side^2",
        migration_planning="initial_DP_plus_migration", sensitivity_rows=len(sensitivity),
        missing_videos=["bike-packing", "drift-straight"])
    (args.out / "p1_summary.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode())
    print(summary)


if __name__ == "__main__":
    main()
