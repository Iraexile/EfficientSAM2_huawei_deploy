"""Reproduce CFA-01's original 128-query and adjacent-pair statistics exactly."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from common import YX, unpacked


def read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cfa01", required=True, type=Path)
    p.add_argument("--cfa00", required=True, type=Path)
    p.add_argument("--private", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    queries = np.array(json.loads((args.cfa00 / "environment.json").read_text())["sampled_query_ids"])
    near = (queries // 64) * 64 + ((queries % 64) ^ 1)
    old_query = read(args.cfa01 / "query.csv")
    old_pair = read(args.cfa01 / "pair.csv")
    rows = []
    for video in ("dog", "kite-surf", "goat", "soapbox"):
        for frame in (7, 8, 17):
            for layer in range(4):
                data = np.load(args.private / f"{video}_F{frame:02d}_L{layer}.npz")
                mass4 = data["mass4"]
                for size in (4, 8):
                    for tau in (.9, .95, .99):
                        support = unpacked(data[f"s{size}_t{tau:.3f}"], (64 // size) ** 2)
                        order = np.argsort(queries)
                        actual = support[queries[order]].sum(axis=1)
                        old = [r for r in old_query if r["video"] == video and int(r["frame"]) == frame and
                               int(r["layer"]) == layer and int(r["size"]) == size and float(r["threshold"]) == tau]
                        old.sort(key=lambda r: int(r["query"]))
                        expected = np.array([int(r["blocks"]) for r in old])
                        assert np.array_equal(np.array([int(r["query"]) for r in old]), queries[order])
                        rows.append(dict(video=video, frame=frame, layer=layer, check=f"support_s{size}_t{tau}",
                            n=len(queries), max_abs=float(np.max(np.abs(actual - expected))), exact=bool(np.array_equal(actual, expected))))
                top = unpacked(data["top64"], 256)
                inter = (top[queries] & top[near]).sum(axis=1)
                union = (top[queries] | top[near]).sum(axis=1)
                jac = inter / union
                common = (mass4[queries] * top[queries] * top[near]).sum(axis=1)
                old = [r for r in old_pair if r["video"] == video and int(r["frame"]) == frame and
                       int(r["layer"]) == layer and r["relation"] == "adjacent" and int(r["size"]) == 4 and r["support"] == "top128"]
                # CFA-01 block top-budget is 64 at size=4; token top128 is a different diagnostic.
                old = [r for r in old_pair if r["video"] == video and int(r["frame"]) == frame and
                       int(r["layer"]) == layer and r["relation"] == "adjacent" and int(r["size"]) == 4 and r["support"] == "top_budget"]
                old.sort(key=lambda r: int(r["query"]))
                expected_j = np.array([float(r["jaccard"]) for r in old])
                expected_c = np.array([float(r["common_mass_q"]) for r in old])
                jac, common = jac[order], common[order]
                rows.append(dict(video=video, frame=frame, layer=layer, check="adjacent_top64", n=len(queries),
                    max_abs=float(max(np.max(np.abs(jac - expected_j)), np.max(np.abs(common - expected_c)))),
                    exact=bool(np.allclose(jac, expected_j, atol=1e-12, rtol=0) and np.allclose(common, expected_c, atol=1e-12, rtol=0))))
    args.out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print("CFA-01 checks", len(rows), "exact", sum(r["exact"] for r in rows), "max_abs", max(r["max_abs"] for r in rows))


if __name__ == "__main__":
    main()
