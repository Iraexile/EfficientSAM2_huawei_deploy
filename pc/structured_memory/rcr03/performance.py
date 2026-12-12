"""Execute the fixed serial CFA-00 replay for full Self and existing Q75."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys
from time import perf_counter_ns

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SM = HERE.parent
for folder in (SM / "cfa00", SM / "rcr01"):
    sys.path.insert(0, str(folder))
import replay as cfa
from experiment import q_map

VIDEOS = ("dog", "drift-straight", "soapbox")
FRAME = 7
ORDERS = ("ABBA", "BAAB", "ABBA")
MODES = ("sdpa", "dense")
DENSE = cfa.attention


class SelfAdapter:
    """Wrap only Self's SDPA and output projection in the existing Replay."""
    def __init__(self, replay):
        self.modules = [layer.self_attn.out_proj for layer in replay.ma.layers]
        identity = torch.arange(4096)
        self.mappings = {"A": None, "Q100": (identity, identity), "B": q_map(None, "q75")}

    @contextmanager
    def use(self, mode, inspect=False, profile=False):
        mapping = self.mappings[mode]
        orig = [module.forward for module in self.modules]
        shapes, projections, kernels = [], [], []
        audit = dict(shapes=shapes, projections=projections, dispatch=kernels)

        def attention(q, k, v, backend, pointers=None):
            if pointers is not None:
                return DENSE(q, k, v, backend, pointers)
            if mapping:
                q = q.index_select(2, mapping[0])
            if inspect:
                shapes.append([list(x.shape) for x in (q, k, v)])
            if profile and not kernels:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
                    result = DENSE(q, k, v, backend)
                kernels.extend(event.key for event in profiler.key_averages() if "scaled_dot_product" in event.key)
                assert len(kernels) >= 2, kernels
                return result
            return DENSE(q, k, v, backend)

        def projected(fn, inputs):
            out = fn(inputs)
            if mapping:
                out = out.index_select(1, mapping[1])
            if inspect:
                projections.append({"input_tokens": inputs.shape[1], "output_tokens": out.shape[1]})
            return out

        cfa.attention = attention
        for module, fn in zip(self.modules, orig):
            module.forward = lambda x, old=fn: projected(old, x)
        try:
            yield audit
        finally:
            cfa.attention = DENSE
            for module, fn in zip(self.modules, orig):
                module.forward = fn


def identity(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def comparisons(candidate, reference):
    result = cfa.differences(candidate, reference)
    result["relative_l2"] = float(torch.linalg.vector_norm(candidate-reference) /
                                  torch.linalg.vector_norm(reference).clamp_min(1e-9))
    return result


def inspect(replay, adapter, data, mode, profile):
    with adapter.use(mode, inspect=True, profile=profile) as audit:
        output, details = replay.run(data, modes=MODES, inspect=True)
    n = 3072 if mode == "B" else 4096
    assert audit["shapes"] == [[[1,1,n,256], [1,1,4096,256], [1,1,4096,256]]] * 4
    assert audit["projections"] == [{"input_tokens":n, "output_tokens":4096}] * 4
    assert output.shape == (4096,1,256) and len(details) == 4
    assert torch.isfinite(output).all()
    for row in details:
        assert row["recent"].shape == (4096,4096) and len(row["smr"]) == 204
        assert torch.isfinite(row["recent"]).all() and torch.isfinite(row["cross"]).all()
        assert torch.isfinite(row["self_data"][3]).all()
    return output, details, audit


def diagnostic(replay, adapter, state, movie, first):
    main, layers, audit = inspect(replay, adapter, state, "A", first)
    test, q100, audit100 = inspect(replay, adapter, state, "Q100", first)
    approx, q75, audit75 = inspect(replay, adapter, state, "B", first)
    fixed_events = state["captured"]
    if isinstance(fixed_events, dict):
        fixed_events = fixed_events["events"]
    checks = {"strong_vs_capture": comparisons(main, state["reference_ma_output"].reshape_as(main)),
              "q100_vs_strong": comparisons(test, main)}
    reports = []
    gates = [value["pass"] for value in checks.values()]
    for index, (base, control, variant) in enumerate(zip(layers, q100, q75)):
        capture, = [row for row in fixed_events if int(row["frame"]) == FRAME
                    and int(row["layer"]) == index and int(row["object_id"]) == 1]
        capture_block = np.array_equal(base["block"], capture["block_ids"])
        capture_cross = comparisons(base["cross"], state[f"reference_cross_output_l{index}"].reshape_as(base["cross"]))
        control_check = {name: comparisons(a, b) for name, a, b in (
                         ("self", control["self_data"][3], base["self_data"][3]),
                         ("cross", control["cross"], base["cross"]),
                         ("recent", control["recent"], base["recent"]),
                         ("recent_v", control["recent_v"], base["recent_v"]))}
        ordered = np.array_equal(control["block"], base["block"]) and torch.equal(control["smr"], base["smr"])
        gates.extend([capture_block, capture_cross["pass"], ordered, *(x["pass"] for x in control_check.values())])
        cross_nk = int(base["cross_data"][1].shape[2])
        assert variant["cross_data"][1].shape[2] == cross_nk
        reports.append(dict(layer=index, strong_block_ids_capture_equal=bool(capture_block),
                            strong_cross_capture=capture_cross,
                            q100_checks=control_check, q100_ordered_s64_and_smr_equal=bool(ordered),
                            q75_self=comparisons(variant["self_data"][3], base["self_data"][3]),
                            q75_cross=comparisons(variant["cross"], base["cross"]),
                            q75_recent=comparisons(variant["recent"], base["recent"]),
                            q75_s64_intersection=len(set(variant["block"]) & set(base["block"])),
                            q75_smr_intersection=len(set(variant["smr"].tolist()) & set(base["smr"].tolist())),
                            strong_s64_ids=base["block"].tolist(), strong_smr_rank=base["smr"].tolist(),
                            q75_s64_ids=variant["block"].tolist(), q75_smr_rank=variant["smr"].tolist(),
                            cross_nk=cross_nk))
    return dict(movie=movie, frame=FRAME, passed=all(gates), checks=checks, layers=reports,
                q75_vs_strong=comparisons(approx, main), shapes={"A":audit, "Q100":audit100,"B":audit75})


def once(replay, state):
    start = perf_counter_ns()
    output, recent = replay.run(state, modes=MODES)
    main_end = perf_counter_ns()
    feedback = [cfa.smr(scores) for scores in recent]
    finish = perf_counter_ns()
    assert output.shape == (4096,1,256) and all(rank.shape == (204,) for rank in feedback)
    return {"ma_ms": (main_end-start)/1e6, "feedback_ms": (finish-main_end)/1e6,
            "total_ms": (finish-start)/1e6}


def timed(replay, adapter, states, out):
    samples = []
    for movie, state in states.items():
        for mode in "AB":
            with adapter.use(mode):
                once(replay, state)
        for round_id, order in enumerate(ORDERS, 1):
            for slot, mode in enumerate(order):
                with adapter.use(mode):
                    measurement = once(replay, state)
                samples.append(dict(movie=movie, frame=FRAME, round=round_id, slot=slot,
                                    order=order, mode=mode, **measurement))
            cfa.write_csv(out / "timing.csv", samples)
        print(f"COMPLETE {movie}, {len(ORDERS)} paired rounds", flush=True)
    return samples


def summarize(out):
    with (out / "timing.csv").open(encoding="utf-8", newline="") as handle:
        samples = list(csv.DictReader(handle))
    if len(samples) != len(VIDEOS) * len(ORDERS) * 4:
        raise ValueError("incomplete paired timing")
    fields = ("ma_ms", "feedback_ms", "total_ms")
    result = []
    for movie in VIDEOS:
        rows = [r for r in samples if r["movie"] == movie]
        rounds = []
        for i, order in enumerate(ORDERS, 1):
            matched = [r for r in rows if int(r["round"]) == i]
            assert "".join(r["mode"] for r in matched) == order and [int(r["slot"]) for r in matched] == list(range(4))
            rounds.append({"round":i, "order":order, **{
                key: mean(float(r[key]) for r in matched if r["mode"]=="A") -
                     mean(float(r[key]) for r in matched if r["mode"]=="B") for key in fields}})
        def stats(values):
            return dict(mean=mean(values), p50=median(values), min=min(values), max=max(values))
        by_arm = {mode:{key:stats([float(r[key]) for r in rows if r["mode"]==mode]) for key in fields} for mode in ("A","B")}
        gain = by_arm["A"]["total_ms"]["mean"]-by_arm["B"]["total_ms"]["mean"]
        result.append(dict(movie=movie, frame=FRAME, per_arm=by_arm, paired=rounds,
                           mean_total_delta_ms=gain, total_reduction_pct=100*gain/by_arm["A"]["total_ms"]["mean"],
                           positive_total_rounds=sum(row["total_ms"]>0 for row in rounds)))
    stable = all(item["positive_total_rounds"] == len(ORDERS) and item["mean_total_delta_ms"]>0 for item in result)
    cfa.dump(out / "timing-summary.json", dict(stable_positive=stable, videos=result, measured_slots=len(samples)))
    print(f"STABLE_POSITIVE {stable}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for value in ("workspace","kvr01","kvr011","evidence"):
        parser.add_argument("--"+value, required=True, type=Path)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.summarize_only:
        summarize(args.evidence)
        return
    assert identity(args.evidence / "six-video.json")["decision"] == "B"
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    expected = identity(SM / "cfa00/evidence/sample_manifest.json")
    fixed = {(item["video"], int(item["frame"])): item for item in expected}
    # The immutable captures and their provenance were checked by CFA-00.
    states, captures = {}, []
    for movie in VIDEOS:
        asset = args.kvr01 if movie == "drift-straight" else args.kvr011
        data, capture = cfa.load_case(asset, movie, FRAME)
        manifest = fixed[movie, FRAME]
        for key in ("manifest_sha256", "selection_events_sha256", "files", "source_hashes"):
            assert capture[key] == manifest[key], (movie,key)
        states[movie] = data
        captures.append(capture)
    checkpoint = cfa.sha(args.workspace / "pc/checkpoints/sam2.1_hiera_tiny.pt")
    assert all(row["source_hashes"]["checkpoint"] == checkpoint for row in captures)
    practical = args.workspace / "pc/structured_memory/v3_practical_u50/src"
    for role, file in (("adapter","davis_runtime.py"), ("sampled_runtime","sampled_runtime.py"), ("sampled_o1","sampled_o1.py")):
        assert all(row["source_hashes"][role] == cfa.sha(practical / file) for row in captures), role
    cfa.dump(args.evidence / "ma-inputs.json", dict(captures=captures, checkpoint_sha256=checkpoint,
             torch=torch.__version__, threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
             mkl=torch.backends.mkl.is_available(), dtype="float32"))
    replay = cfa.Replay(args.workspace)
    adapter = SelfAdapter(replay)
    controls = []
    with torch.inference_mode():
        for movie, state in states.items():
            item = diagnostic(replay, adapter, state, movie, not controls)
            controls.append(item)
            cfa.dump(args.evidence / "ma-controls.json", controls)
            print(f"MA CONTROL {movie} {item['passed']}", flush=True)
        if not all(item["passed"] for item in controls):
            raise SystemExit("MA control failed")
        timed(replay, adapter, states, args.evidence)
    summarize(args.evidence)


if __name__ == "__main__":
    main()
