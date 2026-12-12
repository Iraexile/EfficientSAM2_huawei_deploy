"""Verify controls, recompute staged quality gates and index public evidence."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean


MOVIES = ("dog", "drift-straight", "soapbox")
FIRST = 7


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def rows(root, mode, movie):
    path = root / mode / movie
    assert load(path / "run.json")["completed"]
    with gzip.open(path / "selection.jsonl.gz", "rt", encoding="ascii") as stream:
        ids = {(r["frame"], r["layer"]): r for r in map(json.loads, stream)}
    return records(path / "frames.csv"), ids


def control(root, private, movie):
    import numpy as np

    base_rows, base_ids = rows(root, "p1", movie)
    test_rows, test_ids = rows(root, "q100", movie)
    base_run = load(root / "p1" / movie / "run.json")
    test_run = load(root / "q100" / movie / "run.json")
    difference = {}
    with np.load(private / "p1" / movie / "control.npz") as a, \
         np.load(private / "q100" / movie / "control.npz") as b:
        assert set(a.files) == set(b.files) == {"self_l0", "self_l1", "self_l2", "self_l3", "logits", "memory"}
        for key in a.files:
            ref, evaluated = a[key], b[key]
            delta = np.abs(evaluated - ref)
            bad = int((delta > 1e-4 + 1e-4 * np.abs(ref)).sum())
            difference[key] = dict(shape=list(ref.shape), max_abs=float(delta.max()),
                                   nonzero=int(np.count_nonzero(delta)), outside=bad,
                                   passed=bool(np.allclose(evaluated, ref, atol=1e-4, rtol=1e-4)))
    checks = dict(
        allclose=all(x["passed"] for x in difference.values()),
        all_masks_equal=all(int(row["mask_difference_pixels"]) == 0 for row in test_rows),
        all_ordered_ids_equal=test_ids == {key: r for key, r in base_ids.items() if key[0] <= FIRST},
        same_dispatch=base_run["dispatch"] == test_run["dispatch"],
        same_condition_memory=base_run["condition_memory_sha256"] == test_run["condition_memory_sha256"],
        control_frames=len(test_rows) == FIRST + 1 and [x["frame_name"] for x in test_rows] ==
                       [x["frame_name"] for x in base_rows[:FIRST+1]])
    return dict(movie=movie, passed=all(checks.values()), checks=checks, comparison=difference)


def longest_streak(frames):
    longest = current = 0
    last = None
    for f in frames:
        current = current + 1 if last is not None and last + 1 == f else 1
        last = f
        longest = max(current, longest)
    return longest


def jf(row):
    return (float(row["J"]) + float(row["F"])) / 2


def quality(rows, indices):
    j, f = (100 * mean(float(rows[i][key]) for i in indices) for key in ("J", "F"))
    return dict(J=j, F=f, JF=(j+f)/2)


def summarize(root, baseline, mode, movie):
    reference, ref_ids = rows(baseline, "p1", movie)
    candidate, cand_ids = rows(root, mode, movie)
    base_run = load(baseline / "p1" / movie / "run.json")
    run = load(root / mode / movie / "run.json")
    assert run["condition_memory_sha256"] == base_run["condition_memory_sha256"]
    assert [r["frame_name"] for r in candidate] == [r["frame_name"] for r in reference]
    assert cand_ids.keys() == ref_ids.keys()
    assert all(c["logits_sha256"] == r["logits_sha256"] and c["memory_sha256"] == r["memory_sha256"]
               and int(c["mask_difference_pixels"]) == 0
               for c, r in zip(candidate[:FIRST], reference[:FIRST]))
    assert all(r == ref_ids[key] for key, r in cand_ids.items() if key[0] < FIRST)
    deltas = [100 * (jf(c) - jf(r)) for c, r in zip(candidate, reference)]
    scored = range(1, len(deltas)-1)
    active = range(FIRST, len(deltas))
    delta = mean(deltas[1:-1])
    changed = [i for i, r in enumerate(candidate) if int(r["mask_difference_pixels"]) > 0]
    empty = [i for i, r in enumerate(candidate) if not int(r["mask_pixels"]) and int(r["gt_pixels"])]
    new_empty = [i for i in empty if int(reference[i]["mask_pixels"]) > 0]
    recovery = {str(i): next((f for f in range(i+1, len(candidate))
                              if int(candidate[f]["mask_pixels"])), None) for i in new_empty}
    serious = [i for i, d in enumerate(deltas) if d <= -10]
    worst = min(active, key=deltas.__getitem__)
    stability = longest_streak(new_empty) < 2 and longest_streak(serious) < 5

    differences = []
    for key, r in ref_ids.items():
        if key[0] < FIRST:
            continue
        c = cand_ids[key]
        item = dict(frame=key[0], layer=key[1])
        for kind in ("s64_block_ids", "smr_top204_rank", "smr_fifo_gather_order"):
            ref, test = r[kind], c[kind]
            assert ref is not None and test is not None
            a, b = set(ref), set(test)
            item[kind+"_set_changed"] = a != b
            item[kind+"_order_changed"] = ref != test
            item[kind+"_jaccard"] = len(a & b) / len(a | b)
        differences.append(item)
    key_fields = [key for key in differences[0] if key.endswith("_changed")]
    return dict(movie=movie, mode=mode, official={**quality(candidate, scored), "delta_pp": delta},
                baseline_official=quality(reference, scored),
                active={**quality(candidate, active), "delta_pp": mean(deltas[FIRST:])},
                pass_jf=delta >= -1, pass_stability=stability, passed=delta >= -1 and stability,
                first_mask_difference=next(iter(changed), None),
                first_frame_drop_gt_1pp=next((i for i,d in enumerate(deltas) if d < -1), None),
                worst_frame=worst, worst_frame_drop_pp=deltas[worst],
                max_mask_difference_pixels=max(int(c["mask_difference_pixels"]) for c in candidate),
                empty_with_gt=empty, new_empty=new_empty, recovery=recovery,
                new_empty_streak=longest_streak(new_empty), severe_drop_streak=longest_streak(serious),
                early_f0_f6_equal=True,
                selection_summary={key: dict(count=sum(r[key] for r in differences),
                                             first=next((r["frame"] for r in differences if r[key]),None))
                                   for key in key_fields},
                selection_calls=len(differences), selection_differences=differences,
                dispatch=run["dispatch"])


def emit(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--private", type=Path)
    parser.add_argument("--stage", required=True, choices=("control", "A", "B", "C", "manifest"))
    args = parser.parse_args()
    root = args.root
    if args.stage == "manifest":
        paths = sorted(p for p in root.parent.rglob("*") if p.is_file()
                       and p.name != "MANIFEST.json" and "__pycache__" not in p.parts)
        emit(root / "MANIFEST.json", {p.relative_to(root.parent).as_posix(): {
             "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths})
        return
    if args.stage == "control":
        result = [control(root, args.private, movie) for movie in MOVIES]
        emit(root / "controls.json", result)
        print(json.dumps([{"movie":r["movie"], "passed":r["passed"], "checks":r["checks"]} for r in result]))
        if not all(r["passed"] for r in result):
            raise SystemExit(3)
        return
    assert all(r["passed"] for r in load(root / "controls.json"))
    if args.stage == "C":
        prior = load(root / "stage-B.json")
        assert prior["decision"] == "C"
        sequence = prior["layer_video"]
        result = [summarize(root / f"L{layer}", root, "q75", sequence) for layer in range(4)]
        for layer, r in enumerate(result):
            r["intervened_layer"] = layer
        emit(root / "stage-C.json", {"videos":result, "decision":"STOP"})
    else:
        if args.stage == "B":
            assert load(root / "stage-A.json")["decision"] == "B"
        mode = "q50" if args.stage == "A" else "q75"
        result = [summarize(root, root, mode, movie) for movie in MOVIES]
        failed = [r for r in result if not r["passed"]]
        record = dict(videos=result, mean_delta_pp=mean(r["official"]["delta_pp"] for r in result),
                      worst_delta_pp=min(r["official"]["delta_pp"] for r in result),
                      decision=("B" if args.stage == "A" else "C") if failed else "STOP")
        if args.stage == "B" and failed:
            record["layer_video"] = min(failed, key=lambda r: r["official"]["delta_pp"])["movie"]
        emit(root / f"stage-{args.stage}.json", record)
    print(json.dumps([{k: r[k] for k in ("movie", "mode", "official", "passed")} for r in result]))


if __name__ == "__main__":
    main()
