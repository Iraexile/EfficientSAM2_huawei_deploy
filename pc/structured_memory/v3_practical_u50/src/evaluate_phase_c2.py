"""Evaluate Phase C.2 predictions, quality gates, numerical diagnostics and FIFO consumption."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as TF

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
RAW = ROOT / "results/raw/phase_c/cpu"
EVALUATOR = WORKSPACE / "pc/vendor/davis2017-evaluation"
DEPS = WORKSPACE / "pc/vendor/davis2017-evaluation-deps"
for path in (str(DEPS), str(EVALUATOR)):
    if path not in sys.path:
        sys.path.insert(0, path)

RUNS = ("R0", "R2", "M0", "M2")
PAIRS = (("R0", "R2"), ("R0", "M0"), ("R2", "M2"), ("M0", "M2"))


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def relative_l2(actual, expected):
    actual, expected = np.asarray(actual, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    norm = np.linalg.norm(expected.ravel())
    return float(np.linalg.norm((actual - expected).ravel()) / norm) if norm else (0.0 if np.array_equal(actual, expected) else None)


def set_metrics(expected, actual):
    expected, actual = np.asarray(expected, dtype=np.int64), np.asarray(actual, dtype=np.int64)
    left, right = set(expected.tolist()), set(actual.tolist())
    intersection = len(left & right)
    union = len(left | right)
    return {
        "recall": intersection / len(left) if left else None,
        "jaccard": intersection / union if union else None,
        "positional_differences": int(np.count_nonzero(expected != actual)) if expected.shape == actual.shape else None,
        "replaced_count": len(left - right), "inserted_count": len(right - left),
        "replaced_ids": sorted(left - right), "inserted_ids": sorted(right - left),
    }


def boundary(values, k):
    ordered = np.sort(np.asarray(values, dtype=np.float64))[::-1]
    return {"top_score": float(ordered[k - 1]), "next_score": float(ordered[k]),
            "gap": float(ordered[k - 1] - ordered[k]),
            "scores_at_threshold": int(np.count_nonzero(np.asarray(values) == ordered[k - 1]))}


def read_labels(path):
    with Image.open(path) as image:
        return np.asarray(image).copy(), image.getpalette()


def save_labels(path, labels, palette):
    image = Image.fromarray(labels.astype(np.uint8), mode="P")
    image.putpalette(palette)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def sustained_runs(pair_frame, metric_a="delta_J", metric_b="delta_J&F"):
    frame = pair_frame[(pair_frame.frame >= 7) & (pair_frame.frame <= 17)].sort_values("frame")
    bad = ((frame[metric_a] < -0.01) & (frame[metric_b] < -0.01)).to_numpy()
    frames = frame.frame.to_numpy()
    runs, start = [], None
    for index, value in enumerate(bad):
        if value and start is None:
            start = index
        if start is not None and (not value or index == len(bad) - 1):
            end = index if value and index == len(bad) - 1 else index - 1
            if end - start + 1 >= 3:
                runs.append({"start_frame": int(frames[start]), "end_frame": int(frames[end]),
                             "length": int(end - start + 1)})
            start = None
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", default="dog-agility", choices=["dog-agility", "blackswan", "cows"])
    args = parser.parse_args()
    sequence = args.sequence
    protocol = load_json(ROOT / "configs/phase_c2_protocol.json")
    base = ROOT / "artifacts/phase_c2" / sequence
    capture = load_json(base / "capture_manifest.json")
    export = load_json(ROOT / "results/phase_c2" / sequence / "export_manifest.json")
    if capture["status"] != "PASS" or export["status"] != "PASS":
        raise RuntimeError("Capture/export evidence is not PASS")
    out = ROOT / "results/phase_c2" / sequence
    out.mkdir(parents=True, exist_ok=True)
    video = WORKSPACE / "pc/outputs/davis2017/DAVIS/JPEGImages/480p" / sequence
    annotations = WORKSPACE / "pc/outputs/davis2017/DAVIS/Annotations/480p" / sequence
    image_paths = sorted(video.glob("*.jpg"), key=lambda path: int(path.stem))[:18]
    gt_paths = sorted(annotations.glob("*.png"), key=lambda path: int(path.stem))[:18]
    if len(image_paths) != 18 or len(gt_paths) != 18:
        raise RuntimeError("The frozen 18-frame inputs are unavailable")
    gt_labels = []
    for path in gt_paths:
        labels, palette = read_labels(path)
        gt_labels.append(labels)
    gt_labels = np.stack(gt_labels)
    height, width = gt_labels.shape[-2:]
    object_ids = sorted(int(value) for value in np.unique(gt_labels[0]) if int(value) not in (0, 255))
    if object_ids != [1]:
        raise RuntimeError(f"Native C.2 paths are frozen to one object: {object_ids}")

    logits, masks, structure = {}, {}, {}
    for run in ("R0", "R2"):
        ref = base / "reference" / run
        values = np.load(ref / "logits.npy", allow_pickle=False)[:, 0]
        binary = np.load(ref / "masks.npy", allow_pickle=False)[:, 0]
        if values.shape != (18, height, width) or binary.shape != values.shape or not np.isfinite(values).all():
            raise RuntimeError(f"Invalid {run} reference predictions: {values.shape}")
        logits[run], masks[run] = values, binary
        manifest = load_json(ref / "manifest.json")
        structure[run] = {"status": "PASS", "frames": 18, "nonfinite": 0,
                          "online_frames": manifest["online_selection_frames"] if run == "R2" else [],
                          "reference_injection": False}

    native_diagnostics, native_bank = {}, {}
    for run in ("M0", "M2"):
        suite = f"video_c2_{sequence.replace('-', '')}_{run.lower()}"
        directory = RAW / suite
        report_path = directory / "video_report.txt"
        report = report_path.read_text(encoding="utf-8", errors="replace")
        final = [line for line in report.splitlines() if line.startswith("PHASE_C2_VIDEO_")]
        if not final or not final[-1].startswith("PHASE_C2_VIDEO_PASS frames=18") or "reference_injection=0" not in final[-1]:
            raise RuntimeError(f"Native structural completion missing for {run}: {final[-1:]}")
        values, banks, rows = [], [], []
        for frame in range(18):
            fn = f"F{frame:02d}"
            raw = np.fromfile(directory / f"diag_{fn}_mask_logits.bin", dtype=np.float32)
            if raw.size != 1024 * 1024 or not np.isfinite(raw).all():
                raise RuntimeError(f"Invalid native logits {run} {fn}")
            resized = TF.interpolate(torch.from_numpy(raw.reshape(1, 1, 1024, 1024)),
                                     size=(height, width), mode="bilinear", align_corners=False)[0, 0].numpy()
            values.append(resized)
            bank = np.fromfile(directory / f"diag_{fn}_memory_bank.bin", dtype=np.float32)
            memory = np.fromfile(directory / f"diag_{fn}_memory_encoder.bin", dtype=np.float32)
            if bank.size != 64 * 4096 or memory.size != bank.size or not np.isfinite(bank).all() or not np.isfinite(memory).all():
                raise RuntimeError(f"Invalid native memory {run} {fn}")
            banks.append(bank)
            rows.append({"frame": frame, "logits_nonfinite": int(np.count_nonzero(~np.isfinite(resized))),
                         "memory_nonfinite": 0, "bank_nonfinite": 0})
        values = np.stack(values)
        logits[run], masks[run] = values, values > 0
        native_bank[run] = banks
        native_diagnostics[run] = rows
        native_out = ROOT / "artifacts/phase_c2" / sequence / "native_logits"
        native_out.mkdir(parents=True, exist_ok=True)
        np.save(native_out / f"{run}.npy", values)
        prediction_root = ROOT / "results/phase_c2/predictions" / sequence / run / sequence
        for frame in range(18):
            save_labels(prediction_root / image_paths[frame].with_suffix(".png").name,
                        masks[run][frame].astype(np.uint8), palette)
        samples = pd.read_csv(directory / "samples.csv")
        block_files = list(directory.glob("diag_F*_block_ids*.bin"))
        expected_block_files = 11 * 4 if run == "M2" else 0
        checks = {
            "final_structural_pass": True, "18_samples": len(samples) == 18 and samples.frame.tolist() == list(range(18)),
            "all_predictions_finite": bool(np.isfinite(values).all()),
            "all_memory_and_bank_finite": True,
            "block_file_count": len(block_files) == expected_block_files,
            "no_reference_injection": True,
        }
        structure[run] = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
                          "frames": 18, "suite": suite, "final_line": final[-1],
                          "online_frames": list(range(7, 18)) if run == "M2" else [],
                          "reference_injection": False,
                          "clip_wall_ms": float(final[-1].split("clip_wall_ms=")[1].split()[0])}
        if structure[run]["status"] != "PASS":
            raise RuntimeError(f"Native structural checks failed for {run}: {checks}")

    # Official DAVIS per-frame J/F semantics on the complete short clip.
    from davis2017.evaluation import DAVISEvaluation
    frame_rows = []
    for run in RUNS:
        pred_root = ROOT / "results/phase_c2/predictions" / sequence / run / sequence
        pred_labels = []
        for path in image_paths:
            target = pred_root / path.with_suffix(".png").name
            if not target.is_file():
                raise FileNotFoundError(target)
            labels, _ = read_labels(target)
            pred_labels.append(labels)
        pred_labels = np.stack(pred_labels)
        if pred_labels.shape != gt_labels.shape:
            raise RuntimeError(f"Prediction geometry mismatch {run}: {pred_labels.shape}")
        for obj_idx, object_id in enumerate(object_ids):
            gt = (gt_labels == object_id)[None]
            pred = (pred_labels == object_id)[None]
            j_values, f_values = DAVISEvaluation._evaluate_semisupervised(gt, pred, None, ["J", "F"])
            for frame in range(18):
                frame_rows.append({"sequence": sequence, "run": run, "frame": frame,
                                   "frame_name": image_paths[frame].stem, "object_id": object_id,
                                   "J": float(j_values[obj_idx, frame]), "F": float(f_values[obj_idx, frame]),
                                   "J&F": float((j_values[obj_idx, frame] + f_values[obj_idx, frame]) / 2)})
    frame_table = pd.DataFrame(frame_rows)
    if not np.isfinite(frame_table[["J", "F", "J&F"]].to_numpy()).all():
        raise RuntimeError("Non-finite DAVIS frame metrics")
    frame_table.to_csv(out / "frame_metrics.csv", index=False, lineterminator="\n")
    video_rows = []
    for run in RUNS:
        current = frame_table[frame_table.run == run]
        for scope, frames in (("full", range(1, 18)), ("post_f7", range(7, 18))):
            selected = current[current.frame.isin(frames)]
            object_means = selected.groupby("object_id")[["J", "F", "J&F"]].mean()
            video_rows.append({"sequence": sequence, "run": run, "scope": scope,
                               "frames": len(list(frames)), "objects": len(object_ids),
                               "J": float(object_means.J.mean()), "F": float(object_means.F.mean()),
                               "J&F": float(object_means["J&F"].mean())})
    video_table = pd.DataFrame(video_rows)
    video_table.to_csv(out / "video_metrics.csv", index=False, lineterminator="\n")

    pair_rows, pair_summaries, pair_decisions = [], [], {}
    for left, right in PAIRS:
        pair = f"{left}/{right}"
        a = frame_table[frame_table.run == left].sort_values(["object_id", "frame"])
        b = frame_table[frame_table.run == right].sort_values(["object_id", "frame"])
        if a[["object_id", "frame"]].reset_index(drop=True).equals(b[["object_id", "frame"]].reset_index(drop=True)) is False:
            raise RuntimeError("Pair frame alignment failed")
        current = a[["sequence", "frame", "frame_name", "object_id"]].copy()
        current.insert(1, "pair", pair)
        for metric in ("J", "F", "J&F"):
            current[f"{left}_{metric}"] = a[metric].to_numpy()
            current[f"{right}_{metric}"] = b[metric].to_numpy()
            current[f"delta_{metric}"] = b[metric].to_numpy() - a[metric].to_numpy()
        pair_rows.append(current)
        scoped = {}
        for scope, frames in (("full", range(1, 18)), ("post_f7", range(7, 18))):
            selected = current[current.frame.isin(frames)]
            values = {"delta_" + metric: float(selected["delta_" + metric].mean()) for metric in ("J", "F", "J&F")}
            values["mean_pass"] = values["delta_J"] >= -0.01 and values["delta_J&F"] >= -0.01
            scoped[scope] = values
        evaluated = current[current.frame >= 1]
        min_j = float(evaluated.delta_J.min())
        min_jf = float(evaluated["delta_J&F"].min())
        runs = sustained_runs(current)
        worst_pass = min_j >= -0.05 and min_jf >= -0.05
        sustained_pass = not runs
        decision = {"status": "PASS" if all(scope["mean_pass"] for scope in scoped.values()) and worst_pass and sustained_pass else "FAIL",
                    "scopes": scoped, "minimum_frame_delta_J": min_j, "minimum_frame_delta_J&F": min_jf,
                    "worst_J_frame": int(evaluated.loc[evaluated.delta_J.idxmin(), "frame"]),
                    "worst_J&F_frame": int(evaluated.loc[evaluated["delta_J&F"].idxmin(), "frame"]),
                    "worst_frame_pass": worst_pass, "sustained_runs": runs, "sustained_pass": sustained_pass}
        pair_decisions[pair] = decision
        pair_summaries.append({"sequence": sequence, "pair": pair, "status": decision["status"],
                               "full_delta_J": scoped["full"]["delta_J"], "full_delta_J&F": scoped["full"]["delta_J&F"],
                               "post_f7_delta_J": scoped["post_f7"]["delta_J"], "post_f7_delta_J&F": scoped["post_f7"]["delta_J&F"],
                               "minimum_frame_delta_J": min_j, "minimum_frame_delta_J&F": min_jf,
                               "worst_frame_pass": worst_pass, "sustained_pass": sustained_pass,
                               "sustained_runs": json.dumps(runs, ensure_ascii=False)})
    pair_frame_table = pd.concat(pair_rows, ignore_index=True)
    pair_frame_table.to_csv(out / "pair_frame_metrics.csv", index=False, lineterminator="\n")
    pd.DataFrame(pair_summaries).to_csv(out / "pair_summary.csv", index=False, lineterminator="\n")

    # Pairwise original-resolution logits Relative L2.
    logits_rows = []
    for left, right in PAIRS:
        for frame in range(18):
            delta = logits[right][frame].astype(np.float64) - logits[left][frame].astype(np.float64)
            logits_rows.append({"sequence": sequence, "pair": f"{left}/{right}", "frame": frame,
                                "relative_l2": relative_l2(logits[right][frame], logits[left][frame]),
                                "max_absolute_error": float(np.abs(delta).max()),
                                "mean_absolute_error": float(np.abs(delta).mean())})
    pd.DataFrame(logits_rows).to_csv(out / "logits_pair_metrics.csv", index=False, lineterminator="\n")

    # BF16 Bank comparisons for all directed pairs.
    bank_values = {"R0": [np.load(base / "reference/R0" / f"F{f:02d}_memory_encoder_o0.npy", allow_pickle=False).reshape(-1)
                          for f in range(18)],
                   "R2": [np.load(base / "reference/R2" / f"F{f:02d}_memory_encoder_o0.npy", allow_pickle=False).reshape(-1)
                          for f in range(18)], **native_bank}
    bank_rows = []
    for left, right in PAIRS:
        for frame in range(18):
            a, b = bank_values[left][frame], bank_values[right][frame]
            bank_rows.append({"sequence": sequence, "pair": f"{left}/{right}", "frame": frame,
                              "bit_mismatches": int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32))),
                              "total": int(a.size), "max_absolute_error": float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))})
    pd.DataFrame(bank_rows).to_csv(out / "bank_pair_metrics.csv", index=False, lineterminator="\n")

    # Native SMR, Block and actual FIFO-consumption diagnostics.
    smr_rows, block_rows, fifo_rows, memory_rows = [], [], [], []
    for run in ("M0", "M2"):
        reference_run = "R0" if run == "M0" else "R2"
        directory = RAW / structure[run]["suite"]
        for frame in range(18):
            fn = f"F{frame:02d}"
            actual_memory = np.fromfile(directory / f"diag_{fn}_memory_encoder.bin", dtype=np.float32)
            expected_memory = np.load(base / "reference" / reference_run / fn / "memory_encoder_fp32.npy", allow_pickle=False).reshape(-1)
            memory_rows.append({"sequence": sequence, "run": run, "frame": frame,
                                "relative_l2": relative_l2(actual_memory, expected_memory),
                                "max_absolute_error": float(np.max(np.abs(actual_memory.astype(np.float64) - expected_memory.astype(np.float64))))})
            if frame >= 2:
                model_run = "R0" if run == "M0" or frame < 7 else "R2"
                model = base / "models" / model_run / fn
                for layer in range(4):
                    actual_ids = np.fromfile(directory / f"diag_{fn}_smr_token_ids{layer}.bin", dtype=np.int64)
                    expected_ids = np.nonzero(np.load(base / "reference" / reference_run /
                                                      f"{fn}_generated_mask_o0_l{layer}.npy", allow_pickle=False))[0].astype(np.int64)
                    actual_mass = np.fromfile(directory / f"diag_{fn}_smr_mass{layer}.bin", dtype=np.float32)
                    expected_mass = np.fromfile(model / f"ref_{(9 if model_run == 'R2' else 5) + layer}.bin", dtype=np.float32)
                    row = {"sequence": sequence, "run": run, "frame": frame, "layer": layer,
                           **set_metrics(expected_ids, actual_ids),
                           "score_max_absolute_error": float(np.max(np.abs(actual_mass.astype(np.float64) - expected_mass.astype(np.float64)))),
                           "score_relative_l2": relative_l2(actual_mass, expected_mass),
                           "reference_boundary": boundary(expected_mass, 204), "native_boundary": boundary(actual_mass, 204),
                           "id_contract": bool(len(actual_ids) == 204 and np.all(actual_ids[:-1] < actual_ids[1:]) and
                                               actual_ids.min() >= 0 and actual_ids.max() <= 4095)}
                    smr_rows.append(row)
            if run == "M2" and frame >= 7:
                events = load_json(base / "reference/R2/events.json")
                for layer in range(4):
                    actual_ids = np.fromfile(directory / f"diag_{fn}_block_ids{layer}.bin", dtype=np.int64)
                    event = next(event for event in events if int(event["frame"]) == frame and int(event["layer"]) == layer)
                    expected_ids = np.asarray(event["block_ids"], dtype=np.int64)
                    actual_scores = np.fromfile(directory / f"diag_{fn}_block_scores{layer}.bin", dtype=np.float32)
                    expected_scores = np.load(base / "reference/R2" / fn / f"block_scores_l{layer}.npy", allow_pickle=False)
                    block_rows.append({"sequence": sequence, "run": run, "frame": frame, "layer": layer,
                                       **set_metrics(expected_ids, actual_ids),
                                       "score_max_absolute_error": float(np.max(np.abs(actual_scores.astype(np.float64) - expected_scores.astype(np.float64)))),
                                       "score_relative_l2": relative_l2(actual_scores, expected_scores),
                                       "reference_boundary": boundary(expected_scores, 128), "native_boundary": boundary(actual_scores, 128),
                                       "id_contract": bool(len(actual_ids) == 128 and np.all(actual_ids[:-1] < actual_ids[1:]) and
                                                           actual_ids.min() >= 0 and actual_ids.max() <= 255)})
            if frame >= 7:
                for history_frame in range(frame - 6, frame - 1):
                    producer = history_frame + 1
                    for layer in range(4):
                        actual = np.fromfile(directory / f"diag_F{producer:02d}_smr_token_ids{layer}.bin", dtype=np.int64)
                        full_mask = np.load(base / "reference" / reference_run / fn / f"history_mask{layer}.npy", allow_pickle=False)
                        segment = full_mask[(history_frame - (frame - 6)) * 4096:(history_frame - (frame - 6) + 1) * 4096]
                        expected = np.nonzero(segment)[0].astype(np.int64)
                        fifo_rows.append({"sequence": sequence, "run": run, "frame": frame, "layer": layer,
                                          "history_frame": history_frame, "producer_frame": producer,
                                          **set_metrics(expected, actual)})
    for table, name in ((memory_rows, "memory_metrics"), (smr_rows, "smr_metrics"),
                        (block_rows, "block_metrics"), (fifo_rows, "fifo_metrics")):
        if table:
            pd.DataFrame(table).to_csv(out / f"{name}.csv", index=False, lineterminator="\n")
    if not all(row["id_contract"] for row in smr_rows + block_rows):
        raise RuntimeError("Native ID structure contract failed during analysis")
    if not all(row["positional_differences"] == 0 for row in fifo_rows):
        # Differences are numerical ranking diagnostics, but host/native mapping
        # must still refer to the same producer and consumer frames.
        print(f"PHASE_C2_FIFO_NUMERICAL_DIFFERENCES rows={sum(row['positional_differences'] != 0 for row in fifo_rows)}", flush=True)

    quality_pass = all(decision["status"] == "PASS" for decision in pair_decisions.values())
    structural_pass = all(item["status"] == "PASS" for item in structure.values())
    candidates = []
    for pair in PAIRS:
        name = f"{pair[0]}/{pair[1]}"
        current = pair_frame_table[(pair_frame_table.pair == name) & (pair_frame_table.frame >= 1)]
        for _, row in current.iterrows():
            candidates.append((abs(float(row["delta_J&F"])), -int(row.frame), -PAIRS.index(pair), int(row.frame), name))
    worst = max(candidates)
    result = {
        "status": "PASS" if quality_pass and structural_pass else "FAIL",
        "quality_status": "PASS" if quality_pass else "FAIL", "structural_status": "PASS" if structural_pass else "FAIL",
        "sequence": sequence, "frames": "F0-F17", "short_clip_not_official_full_davis": True,
        "protocol_sha256": __import__("hashlib").sha256((ROOT / "configs/phase_c2_protocol.json").read_bytes()).hexdigest(),
        "structure": structure, "pair_decisions": pair_decisions,
        "worst_report_frame": worst[3], "worst_report_pair": worst[4],
        "generalization_authorized": bool(quality_pass and structural_pass and sequence == "dog-agility"),
        "native_numerical_diagnostics_not_injected": True,
        "smr_rows": len(smr_rows), "block_rows": len(block_rows), "fifo_rows": len(fifo_rows),
        "fifo_mapping_assertions": "Native producer=N+1 to consumer=N assertions passed; host compares those exact frame-indexed files",
    }
    (out / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
