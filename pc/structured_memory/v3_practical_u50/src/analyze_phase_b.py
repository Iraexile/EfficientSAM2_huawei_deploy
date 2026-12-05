"""Analyze paired MVP05 quality/compute and apply the frozen candidate rule."""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from io_utils import sha256_file, write_json  # noqa: E402

RESULTS = ROOT / "results" / "phase_b"
SCOPES = ["official_semisupervised", "complete_video", "f7_to_end"]
SAMPLED = ["U50-S256", "U50-S64"]


def load_subset(subset: str, configs: list[str]):
    evaluations, videos, objects, frames, summaries = {}, [], [], [], {}
    for config in configs:
        base = RESULTS / "raw" / subset / "quality" / config
        evaluation = json.loads((base / "evaluation.json").read_text(encoding="utf-8"))
        if evaluation["status"] != "PASS":
            raise RuntimeError(f"Evaluation integrity failed: {subset}/{config}")
        evaluations[config] = evaluation
        videos.append(pd.read_csv(base / "video_metrics.csv"))
        objects.append(pd.read_csv(base / "object_metrics.csv"))
        frames.append(pd.read_csv(base / "frame_metrics.csv"))
        summaries[config] = {}
        for sequence in evaluation_sequence_order(evaluation, videos[-1]):
            summary_path = RESULTS / "raw" / subset / config / sequence / "run_summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary["status"] != "PASS":
                raise RuntimeError(f"Runtime evidence failed: {subset}/{config}/{sequence}")
            summaries[config][sequence] = summary
    return evaluations, pd.concat(videos, ignore_index=True), pd.concat(objects, ignore_index=True), pd.concat(frames, ignore_index=True), summaries


def evaluation_sequence_order(evaluation: dict, video: pd.DataFrame) -> list[str]:
    if evaluation["subset"] == "train":
        return list(json.loads((ROOT / "configs" / "protocol.json").read_text(encoding="utf-8"))["phase_b"]["development_sequences"])
    return sorted(video["sequence"].unique().tolist())


def paired_rows(video: pd.DataFrame, configs: list[str]) -> pd.DataFrame:
    rows = []
    for config in configs:
        references = ["E0"] + (["U50-O1"] if config in SAMPLED else [])
        if config == "E0":
            continue
        for reference in references:
            if reference == config:
                continue
            for scope in SCOPES:
                actual = video[(video.config_id == config) & (video.scope == scope)].sort_values("sequence")
                baseline = video[(video.config_id == reference) & (video.scope == scope)].sort_values("sequence")
                if actual.sequence.tolist() != baseline.sequence.tolist():
                    raise RuntimeError("Paired video identities differ")
                for (_, a), (_, b) in zip(actual.iterrows(), baseline.iterrows()):
                    rows.append({
                        "comparison": f"{config}_vs_{reference}", "config_id": config, "reference_config_id": reference,
                        "sequence": a.sequence, "scope": scope,
                        "candidate_J": a["J-Mean"], "reference_J": b["J-Mean"],
                        "candidate_F": a["F-Mean"], "reference_F": b["F-Mean"],
                        "candidate_JF": a["J&F-Mean"], "reference_JF": b["J&F-Mean"],
                        "delta_J": a["J-Mean"] - b["J-Mean"], "delta_F": a["F-Mean"] - b["F-Mean"],
                        "delta_JF": a["J&F-Mean"] - b["J&F-Mean"],
                    })
    return pd.DataFrame(rows)


def paired_object_rows(objects: pd.DataFrame, configs: list[str]) -> pd.DataFrame:
    rows = []
    official = objects[objects.scope == "official_semisupervised"]
    for config in configs:
        references = ["E0"] + (["U50-O1"] if config in SAMPLED else [])
        if config == "E0":
            continue
        for reference in references:
            actual = official[official.config_id == config].sort_values(["sequence", "object_id"])
            baseline = official[official.config_id == reference].sort_values(["sequence", "object_id"])
            if actual.object_key.tolist() != baseline.object_key.tolist():
                raise RuntimeError("Paired object identities differ")
            for (_, a), (_, b) in zip(actual.iterrows(), baseline.iterrows()):
                rows.append({
                    "comparison": f"{config}_vs_{reference}", "config_id": config, "reference_config_id": reference,
                    "sequence": a.sequence, "object_id": a.object_id, "object_key": a.object_key,
                    "candidate_J": a["J-Mean"], "reference_J": b["J-Mean"], "delta_J": a["J-Mean"] - b["J-Mean"],
                    "candidate_F": a["F-Mean"], "reference_F": b["F-Mean"], "delta_F": a["F-Mean"] - b["F-Mean"],
                    "candidate_JF": a["J&F-Mean"], "reference_JF": b["J&F-Mean"], "delta_JF": a["J&F-Mean"] - b["J&F-Mean"],
                })
    return pd.DataFrame(rows)


def bootstrap(paired: pd.DataFrame, seed: int, resamples: int, video_count: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, video_count, size=(resamples, video_count))
    rows = []
    for (comparison, scope), group in paired.groupby(["comparison", "scope"], sort=True):
        group = group.sort_values("sequence")
        if len(group) != video_count:
            raise RuntimeError(f"Unexpected paired count: {comparison}/{scope}")
        for metric, column in (("J", "delta_J"), ("F", "delta_F"), ("J&F", "delta_JF")):
            values = group[column].to_numpy(dtype=np.float64)
            distribution = values[indices].mean(axis=1)
            rows.append({
                "comparison": comparison, "scope": scope, "metric": metric,
                "statistic": "paired_video_mean_difference", "videos": video_count,
                "resamples": resamples, "seed": seed, "observed": float(values.mean()),
                "bootstrap_mean": float(distribution.mean()),
                "ci95_low": float(np.quantile(distribution, 0.025)),
                "ci95_high": float(np.quantile(distribution, 0.975)),
                "bootstrap_sd": float(distribution.std(ddof=1)),
            })
    return pd.DataFrame(rows)


def compute_rows(summaries: dict) -> pd.DataFrame:
    rows = []
    fields = [
        "main_qk_flops_f7_to_end", "main_pv_flops_f7_to_end", "selector_qk_flops_f7_to_end",
        "selector_softmax_flops_f7_to_end", "selector_block_reduction_flops_f7_to_end",
        "q_projection_flops_f7_to_end", "score_k_projection_flops_f7_to_end",
        "main_k_projection_flops_f7_to_end", "main_v_projection_flops_f7_to_end", "out_projection_flops_f7_to_end",
    ]
    for config, sequences in summaries.items():
        for sequence, summary in sequences.items():
            row = {"config_id": config, "sequence": sequence}
            for field in fields:
                row[field] = int(summary[field])
            row["selector_topk_comparisons_upper_bound"] = int(summary["selector_events"]) * (0 if config == "E0" else 256 * 255 // 2)
            row["selector_qk_softmax_reduction_flops"] = row["selector_qk_flops_f7_to_end"] + row["selector_softmax_flops_f7_to_end"] + row["selector_block_reduction_flops_f7_to_end"]
            row["selector_with_score_k_projection_flops"] = row["selector_qk_softmax_reduction_flops"] + row["score_k_projection_flops_f7_to_end"]
            rows.append(row)
    return pd.DataFrame(rows)


def diagnostic_tables(subset: str, summaries: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    if subset != "train":
        return pd.DataFrame(), pd.DataFrame()
    frames = []
    for sequence in summaries["U50-O1"]:
        path = RESULTS / "raw" / subset / "U50-O1" / sequence / "selector_diagnostics.csv"
        frames.append(pd.read_csv(path))
    raw = pd.concat(frames, ignore_index=True)
    metrics = ["recall_at_128", "jaccard_at_128", "score_mean_absolute_error_vs_o1", "score_relative_l2_vs_o1", "condition_mass_retention", "compact_output_relative_l2_vs_full_e0", "compact_output_relative_l2_vs_o1"]
    rows = []
    for method, group in raw.groupby("method", sort=True):
        row = {"method": method, "rows": len(group), "videos": int(group.sequence.nunique()), "query_count": int(group.query_count.iloc[0])}
        for metric in metrics:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_min"] = float(group[metric].min())
            row[f"{metric}_max"] = float(group[metric].max())
        rows.append(row)
    return raw, pd.DataFrame(rows)


def persistence_rows(frames: pd.DataFrame, configs: list[str]) -> pd.DataFrame:
    rows = []
    active = frames[frames.scope == "f7_to_end"]
    for config in configs:
        if config == "E0":
            continue
        for sequence in sorted(active.sequence.unique()):
            actual = active[(active.config_id == config) & (active.sequence == sequence)]
            reference = active[(active.config_id == "E0") & (active.sequence == sequence)]
            frame_ids = sorted(actual.frame.unique())
            deltas = []
            for frame in frame_ids:
                a = actual[actual.frame == frame]["J&F"].mean()
                b = reference[reference.frame == frame]["J&F"].mean()
                deltas.append(float(a - b))
            maximum = current = 0
            for value in deltas:
                current = current + 1 if value < -0.01 else 0
                maximum = max(maximum, current)
            rows.append({"config_id": config, "sequence": sequence, "active_frames": len(deltas), "mean_frame_delta_JF": float(np.mean(deltas)), "worst_frame_delta_JF": float(np.min(deltas)), "max_consecutive_frames_delta_JF_below_minus_0p01": maximum})
    return pd.DataFrame(rows)


def config_summary(evaluations: dict, compute: pd.DataFrame) -> pd.DataFrame:
    rows = []
    e0_main = float(compute[compute.config_id == "E0"][["main_qk_flops_f7_to_end", "main_pv_flops_f7_to_end"]].sum(axis=1).sum())
    e0_selector = float(compute[compute.config_id == "E0"].selector_qk_flops_f7_to_end.sum())
    for config, evaluation in evaluations.items():
        current = compute[compute.config_id == config]
        main = float(current[["main_qk_flops_f7_to_end", "main_pv_flops_f7_to_end"]].sum(axis=1).sum())
        selector = float(current.selector_qk_flops_f7_to_end.sum())
        direct = evaluation["direct_official_global_unrounded"]
        e0 = evaluations["E0"]["direct_official_global_unrounded"]
        rows.append({
            "config_id": config, "videos": evaluation["videos"], "objects": evaluation["objects"],
            "official_J_three_decimals": float(evaluation["official_global_cli_three_decimals"]["J-Mean"]),
            "official_JF_three_decimals": float(evaluation["official_global_cli_three_decimals"]["J&F-Mean"]),
            "official_J_unrounded": direct["J-Mean"], "official_JF_unrounded": direct["J&F-Mean"],
            "delta_J_vs_E0": direct["J-Mean"] - e0["J-Mean"], "delta_JF_vs_E0": direct["J&F-Mean"] - e0["J&F-Mean"],
            "f7_J_object_macro": evaluation["scope_object_macro"]["f7_to_end"]["J-Mean"],
            "f7_JF_object_macro": evaluation["scope_object_macro"]["f7_to_end"]["J&F-Mean"],
            "main_qkpv_reduction_vs_E0": 1.0 - main / e0_main,
            "selector_qk_flops": int(selector),
            "selector_qk_reduction_vs_O1": None if config in ("E0", "U50-O1") else 1.0 - selector / float(compute[compute.config_id == "U50-O1"].selector_qk_flops_f7_to_end.sum()),
            "quality_screen_pass": bool(direct["J-Mean"] - e0["J-Mean"] >= -0.01 and direct["J&F-Mean"] - e0["J&F-Mean"] >= -0.01),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", choices=["train", "val"], required=True)
    args = parser.parse_args()
    protocol = json.loads((ROOT / "configs" / "protocol.json").read_text(encoding="utf-8"))
    if args.subset == "train":
        configs = ["E0", "U50-O1", *SAMPLED]
    else:
        freeze = json.loads((RESULTS / "candidate_freeze.json").read_text(encoding="utf-8"))
        if not freeze.get("train_screen_pass") or freeze.get("frozen_candidate") not in SAMPLED:
            raise RuntimeError("No Train-frozen sampled candidate is eligible for Val")
        configs = ["E0", "U50-O1", freeze["frozen_candidate"]]
    evaluations, video, objects, frames, summaries = load_subset(args.subset, configs)
    paired = paired_rows(video, configs)
    paired_objects = paired_object_rows(objects, configs)
    compute = compute_rows(summaries)
    summary = config_summary(evaluations, compute)
    boot = bootstrap(paired, int(protocol["phase_b"]["bootstrap"]["seed"]), int(protocol["phase_b"]["bootstrap"]["resamples"]), int(evaluations["E0"]["videos"]))
    diagnostics_raw, diagnostics_summary = diagnostic_tables(args.subset, summaries)
    persistence = persistence_rows(frames, configs)
    analysis = RESULTS / "analysis" / args.subset
    analysis.mkdir(parents=True, exist_ok=True)
    for name, frame in (("config_summary.csv", summary), ("paired_video_metrics.csv", paired), ("paired_object_metrics.csv", paired_objects), ("bootstrap.csv", boot), ("selector_compute_by_video.csv", compute), ("selector_diagnostic_summary.csv", diagnostics_summary), ("selector_diagnostics.csv", diagnostics_raw), ("persistence_by_video.csv", persistence), ("video_metrics.csv", video), ("object_metrics.csv", objects), ("frame_metrics.csv", frames)):
        frame.to_csv(analysis / name, index=False, lineterminator="\n")
    lookup = summary.set_index("config_id")
    if args.subset == "train":
        eligible = [config for config in SAMPLED if bool(lookup.loc[config, "quality_screen_pass"])]
        frozen = "U50-S64" if "U50-S64" in eligible else "U50-S256" if "U50-S256" in eligible else None
        decision = {
            "stage": "MVP05-Phase-B-Train-candidate-freeze",
            "frozen_candidate": frozen, "eligible_candidates": eligible,
            "train_screen_pass": frozen is not None,
            "selection_rule": "Choose S64 if it passes; otherwise S256 if it passes; otherwise no sampled Val run.",
            "quality_threshold": "Official unrounded object-macro J and J&F each >= same-adapter E0 - 0.01",
            "config_summary": summary.to_dict(orient="records"),
            "evaluation_sha256": {config: sha256_file(RESULTS / "raw" / "train" / "quality" / config / "evaluation.json") for config in configs},
            "source_sha256": {"analyzer": sha256_file(HERE / "analyze_phase_b.py"), "protocol": sha256_file(ROOT / "configs" / "protocol.json")},
            "val_already_run": False, "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        write_json(RESULTS / "candidate_freeze.json", decision)
    else:
        candidate = configs[-1]
        worst = paired[(paired.comparison == f"{candidate}_vs_E0") & (paired.scope == "official_semisupervised")].sort_values("delta_JF").iloc[0]
        decision = {
            "stage": "MVP05-Phase-B-Val-frozen-candidate-decision",
            "frozen_candidate": candidate,
            "val_screen_pass": bool(lookup.loc[candidate, "quality_screen_pass"]),
            "quality_threshold": "Official unrounded object-macro J and J&F each >= same-adapter E0 - 0.01",
            "worst_video_by_official_delta_JF_vs_E0": {"sequence": worst.sequence, "delta_JF": float(worst.delta_JF), "delta_J": float(worst.delta_J)},
            "config_summary": summary.to_dict(orient="records"),
            "stop_rule": "A failed candidate stops without changing samples or rerunning another candidate on Val.",
            "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        write_json(RESULTS / "val_decision.json", decision)
    metadata = {
        "stage": f"MVP05-Phase-B-{args.subset}-analysis", "status": "PASS",
        "configs": configs, "videos": int(evaluations["E0"]["videos"]), "objects": int(evaluations["E0"]["objects"]),
        "bootstrap": protocol["phase_b"]["bootstrap"], "no_figures_generated": True,
        "candidate_decision": decision, "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    write_json(analysis / "analysis.json", metadata)
    print(json.dumps({"subset": args.subset, "decision": decision, "config_summary": summary.to_dict(orient="records")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
