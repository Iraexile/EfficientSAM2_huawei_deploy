"""Strict evidence audit for one complete Phase C.2 four-path short-clip experiment."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from run_phase_c2_device import complete_result, required_names

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAIRS = ("R0/R2", "R0/M0", "R2/M2", "M0/M2")
RUNS = ("R0", "R2", "M0", "M2")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition, message, failures):
    if not condition:
        failures.append(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", default="dog-agility", choices=["dog-agility", "blackswan", "cows"])
    parser.add_argument("--require-visualization", action="store_true")
    args = parser.parse_args()
    sequence = args.sequence
    out = ROOT / "results/phase_c2" / sequence
    base = ROOT / "artifacts/phase_c2" / sequence
    raw = ROOT / "results/raw/phase_c/cpu"
    failures = []
    protocol_hash = sha256(ROOT / "configs/phase_c2_protocol.json")
    capture_source = base / "capture_manifest.json"
    capture_path = out / "capture_manifest.json"
    capture_path.write_bytes(capture_source.read_bytes())
    capture = load(capture_path)
    export = load(out / "export_manifest.json")
    analysis = load(out / "analysis.json")
    require(capture["status"] == "PASS" and capture["protocol_sha256"] == protocol_hash,
            "capture/protocol hash gate", failures)
    require(export["status"] == "PASS" and export["graph_count"] == 28 and
            export["all_same_input_ort_and_integer_checks_pass"], "28 graph ORT/export gate", failures)
    require(analysis["protocol_sha256"] == protocol_hash and analysis["frames"] == "F0-F17",
            "analysis protocol/frame gate", failures)
    require(analysis["structure"]["R2"]["online_frames"] == list(range(7, 18)),
            "R2 online frame set", failures)
    require(analysis["structure"]["M2"]["online_frames"] == list(range(7, 18)),
            "M2 online frame set", failures)
    require(all(not analysis["structure"][run]["reference_injection"] for run in RUNS),
            "reference-free causal contract", failures)

    evidence_paths = [ROOT / "configs/phase_c2_protocol.json", capture_path,
                      out / "export_manifest.json", out / "analysis.json"]
    hap_path = ROOT / "results/phase_c2/dog-agility/hap_manifest.json"
    hap = load(hap_path)
    require(hap["status"] == "PASS" and
            sha256(ROOT.parents[2] / hap["hap"]) == hap["sha256"],
            "installed HAP identity", failures)
    evidence_paths.append(hap_path)
    for run in ("M0", "M2"):
        suite = f"video_c2_{sequence.replace('-', '')}_{run.lower()}"
        bundle_source = ROOT / "artifacts/phase_c2_bundles" / suite / "manifest.json"
        bundle_path = out / f"{run.lower()}_bundle_manifest.json"
        bundle_path.write_bytes(bundle_source.read_bytes())
        bundle_manifest = load(bundle_path)
        evidence_paths.append(bundle_path)
        require(bundle_manifest["protocol_sha256"] == protocol_hash and
                bundle_manifest["reference_injection"] is False and
                bundle_manifest["reference_writeback"] is False and
                bundle_manifest["frozen_block_ids"] is False and
                bundle_manifest["frozen_followup_memory"] is False,
                f"{run} bundle causal flags", failures)
        require(bundle_manifest["online_frames"] == (list(range(7, 18)) if run == "M2" else []),
                f"{run} bundle online frames", failures)
        directory = raw / suite
        complete, status = complete_result(directory, run)
        require(complete and status == "PASS", f"{run} complete native structural evidence", failures)
        for name in required_names(run):
            path = directory / name
            require(path.is_file() and path.stat().st_size > 0, f"missing/empty {suite}/{name}", failures)
            if path.is_file():
                evidence_paths.append(path)
        for name in ("probe.txt", "samples.csv", "video_report.txt"):
            evidence_paths.append(directory / name)
        samples = pd.read_csv(directory / "samples.csv")
        require(samples.frame.tolist() == list(range(18)), f"{run} sample frame order", failures)
        recovery_path = out / f"{run.lower()}_transfer_recovery.json"
        if recovery_path.is_file():
            recovery = load(recovery_path)
            require(recovery["status"] == "PASS" and recovery["native_rerun"] is False and
                    recovery["file_count"] == len(recovery["files"]),
                    f"{run} direct recovery contract", failures)
            for record in recovery["files"]:
                recovered = directory / record["path"]
                require(recovered.is_file() and recovered.stat().st_size == record["bytes"] and
                        sha256(recovered) == record["sha256"],
                        f"{run} direct recovery hash {record['path']}", failures)
            evidence_paths.append(recovery_path)
        for kind in ("transfer_incident", "infrastructure_incident"):
            incident_path = out / f"{run.lower()}_{kind}.json"
            if incident_path.is_file():
                evidence_paths.append(incident_path)

    expected_counts = {"frame_metrics.csv": 72, "video_metrics.csv": 8, "pair_frame_metrics.csv": 72,
                       "pair_summary.csv": 4, "logits_pair_metrics.csv": 72, "bank_pair_metrics.csv": 72,
                       "memory_metrics.csv": 36, "smr_metrics.csv": 128, "block_metrics.csv": 44,
                       "fifo_metrics.csv": 440}
    for name, count in expected_counts.items():
        table = pd.read_csv(out / name)
        require(len(table) == count, f"{name} row count {len(table)} != {count}", failures)
        evidence_paths.append(out / name)
    frame = pd.read_csv(out / "frame_metrics.csv")
    require(set(frame.run) == set(RUNS) and set(frame.frame) == set(range(18)),
            "frame metric coverage", failures)
    require(np.isfinite(frame[["J", "F", "J&F"]].to_numpy()).all(), "finite frame metrics", failures)
    pair_frame = pd.read_csv(out / "pair_frame_metrics.csv")
    pair_summary = pd.read_csv(out / "pair_summary.csv")
    for pair in PAIRS:
        current = pair_frame[pair_frame.pair == pair]
        require(current.frame.tolist() == list(range(18)), f"{pair} alignment", failures)
        summary = pair_summary[pair_summary.pair == pair]
        require(len(summary) == 1, f"{pair} summary uniqueness", failures)
        mean_pass = True
        for scope, frames in (("full", range(1, 18)), ("post_f7", range(7, 18))):
            selected = current[current.frame.isin(frames)]
            scope_pass = (float(selected.delta_J.mean()) >= -0.01 and
                          float(selected["delta_J&F"].mean()) >= -0.01)
            mean_pass = mean_pass and scope_pass
        evaluated = current[current.frame >= 1]
        worst_pass = bool(evaluated.delta_J.min() >= -0.05 and evaluated["delta_J&F"].min() >= -0.05)
        post = current[current.frame >= 7]
        bad = ((post.delta_J < -0.01) & (post["delta_J&F"] < -0.01)).tolist()
        sustained = any(all(bad[index:index + 3]) for index in range(len(bad) - 2))
        expected_status = "PASS" if mean_pass and worst_pass and not sustained else "FAIL"
        require(str(summary.iloc[0].status) == expected_status and
                analysis["pair_decisions"][pair]["status"] == expected_status,
                f"{pair} independently recomputed gate/status mismatch", failures)
    require(bool((pair_summary.status == "PASS").all()) == (analysis["quality_status"] == "PASS"),
            "aggregate quality status consistency", failures)

    images = sorted((ROOT.parents[2] / "pc/outputs/davis2017/DAVIS/JPEGImages/480p" / sequence).glob("*.jpg"),
                    key=lambda path: int(path.stem))[:18]
    for run in RUNS:
        pred = ROOT / "results/phase_c2/predictions" / sequence / run / sequence
        for image_path in images:
            path = pred / image_path.with_suffix(".png").name
            require(path.is_file(), f"missing prediction {run}/{image_path.stem}", failures)
            if path.is_file():
                with Image.open(path) as image:
                    require(image.size == (854, 480), f"prediction size {run}/{image_path.stem}", failures)
                evidence_paths.append(path)
    if args.require_visualization:
        qualitative = out / "qualitative"
        manifest = load(qualitative / "visualization_manifest.json")
        require(manifest["status"] == "PASS" and manifest["source_analysis_sha256"] == sha256(out / "analysis.json"),
                "visualization manifest/source", failures)
        for frame_id in range(18):
            for group in ("six_column", "differences"):
                path = qualitative / group / f"F{frame_id:02d}.png"
                require(path.is_file() and path.stat().st_size > 0, f"missing {group} F{frame_id:02d}", failures)
                evidence_paths.append(path)
        for name in ("j_curve.png", "boundary_f_curve.png", "jf_curve.png"):
            evidence_paths.append(qualitative / "curves" / name)
        video = qualitative / f"{sequence}_six_column_overlay.mp4"
        require(video.is_file() and video.stat().st_size > 10000, "comparison video", failures)
        video_validation_path = qualitative / "video_validation.json"
        require(video_validation_path.is_file(), "video decode validation missing", failures)
        if video_validation_path.is_file():
            video_validation = load(video_validation_path)
            require(video_validation.get("status") == "PASS" and video_validation.get("decoded_frames") == 18,
                    "video decode validation not 18 frames", failures)
        evidence_paths += [video, video_validation_path, qualitative / "core_frames.json",
                           qualitative / "visualization_manifest.json"]
        for record in manifest["files"]:
            path = qualitative / record["path"]
            require(path.is_file() and sha256(path) == record["sha256"], f"visualization hash {record['path']}", failures)

    unique_paths = sorted(set(path.resolve() for path in evidence_paths))
    records = [{"path": str(path.relative_to(ROOT.resolve())).replace("\\", "/"),
                "bytes": path.stat().st_size, "sha256": sha256(path)}
               for path in unique_paths if path.is_file()]
    manifest = {"status": "PASS" if not failures else "FAIL", "sequence": sequence,
                "evidence_status": "PASS" if not failures else "FAIL",
                "research_status": analysis["status"], "quality_status": analysis["quality_status"],
                "structural_status": analysis["structural_status"],
                "generalization_authorized": analysis["generalization_authorized"],
                "protocol_sha256": protocol_hash, "failures": failures, "file_count": len(records), "files": records}
    manifest_path = out / "strict_validation.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in manifest.items() if key != "files"}, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
