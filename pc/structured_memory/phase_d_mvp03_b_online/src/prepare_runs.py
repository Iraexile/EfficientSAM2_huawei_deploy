"""Prepare the frozen M2 bundle as B0/B2 precheck or three-round ABBA jobs."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
QUEUE = ROOT / "artifacts/queue"
RESULTS = ROOT / "results"


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def link(source: Path, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-bundle", type=Path, required=True)
    parser.add_argument("--mode", required=True, choices=["precheck", "profile"])
    args = parser.parse_args()
    source = args.source_bundle.resolve()
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("status") != "PASS" or manifest.get("run_id") != "M2"
            or manifest.get("frame_count") != 18 or manifest.get("online_frames") != list(range(7, 18))
            or manifest.get("reference_injection") is not False):
        raise RuntimeError("Source is not the frozen 18-frame M2 causal bundle")
    if (source / "models/native_mode.txt").read_text(encoding="ascii").strip() != "C2":
        raise RuntimeError("Both B0 and B2 require the frozen C2/U50-S64-P1 graphs")
    if QUEUE.exists():
        for path in sorted(QUEUE.iterdir()):
            if path.is_dir() and (path / "suite.json").is_file():
                shutil.rmtree(path)
            else:
                raise RuntimeError(f"Unrecognized queue entry: {path}")
    QUEUE.mkdir(parents=True, exist_ok=True)
    cache_tag = hashlib.sha256(manifest_path.read_bytes() + f"|mvp03-b-{args.mode}-v1".encode()).hexdigest()
    if args.mode == "precheck":
        plan = [
            {"suite": "precheck_b0", "variant": "B0", "round": 0, "repetition": 1, "b2_enabled": False},
            {"suite": "precheck_b2", "variant": "B2", "round": 0, "repetition": 1, "b2_enabled": True},
        ]
    else:
        plan = []
        for round_id in range(1, 4):
            for letter, repetition, variant, b2 in (
                ("a1", 1, "B0", False), ("b1", 1, "B2", True),
                ("b2", 2, "B2", True), ("a2", 2, "B0", False),
            ):
                plan.append({"suite": f"profile_r{round_id}_{letter}_{variant.lower()}",
                             "variant": variant, "round": round_id, "repetition": repetition,
                             "letter": letter, "b2_enabled": b2})
    for job in plan:
        suite = job["suite"]
        target = QUEUE / suite
        for path in sorted(source.rglob("*")):
            if path.is_file():
                link(path, target / path.relative_to(source))
        metadata = {
            "kind": "video", "threads": 4, "cache_tag": cache_tag, "shared_cache": True,
            "b2_enabled": job["b2_enabled"],
            "write_diagnostics": args.mode == "precheck",
            "reference_checks": args.mode == "precheck",
            "variant": job["variant"], "round": job["round"], "repetition": job["repetition"],
        }
        (target / "suite.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        (target / "suite.txt").write_text(f"MVP03B {args.mode} {suite}\n", encoding="utf-8")
    run_plan = {
        "schema": "phase-d-mvp03-b-run-plan/v1", "mode": args.mode,
        "source_manifest_sha256": sha256(manifest_path), "cache_tag": cache_tag,
        "sequence": "dog-agility", "frames": "F0-F17", "online_frames": "F7-F17",
        "threads": 4, "backend": "MindSpore Lite CPU FP32", "jobs": plan,
        "write_diagnostics": args.mode == "precheck", "reference_checks": args.mode == "precheck",
        "shared_input_cache": True, "independent_native_call_per_job": True,
        "causal_state_reset_per_job": True,
    }
    output = RESULTS / args.mode / "run_plan.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(run_plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "mode": args.mode, "jobs": len(plan), "cache_tag": cache_tag}, indent=2))


if __name__ == "__main__":
    main()
