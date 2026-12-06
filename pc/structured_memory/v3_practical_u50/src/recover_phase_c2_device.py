"""Recover a completed Phase C.2 native suite after an HTTP upload interruption.

This transfers only the required result files through hdc. It never launches the app
or reruns native inference, and preserves any partial HTTP result directory.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from run_phase_c2_device import complete_result, required_names
from run_phase_c_video_device import HDC, RESULTS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEVICE_ROOT = "/data/app/el2/100/base/com.example.efficientsam2/haps/entry/files/v3-mvp05-phase-c-video-v1"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True)
    parser.add_argument("--run", required=True, choices=["M0", "M2"])
    args = parser.parse_args()
    if not args.suite.startswith("video_c2_"):
        raise SystemExit("Phase C.2 suite name required")

    bundle_manifest = ROOT / "artifacts/phase_c2_bundles" / args.suite / "manifest.json"
    cache_tag = sha256(bundle_manifest)
    remote = f"{DEVICE_ROOT}/{cache_tag}/{args.suite}"
    target = RESULTS / args.suite
    staging = RESULTS / "recovery" / f"{args.suite}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    staging.mkdir(parents=True, exist_ok=False)
    names = ["probe.txt", "samples.csv", "video_report.txt"] + required_names(args.run)
    records = []
    try:
        for index, name in enumerate(names, 1):
            destination = staging / name
            result = subprocess.run([str(HDC), "file", "recv", f"{remote}/{name}", str(destination)],
                                    capture_output=True, text=True, errors="replace")
            if result.returncode or not destination.is_file() or destination.stat().st_size == 0:
                raise RuntimeError(f"hdc recovery failed for {name}: {result.stdout}{result.stderr}")
            records.append({"path": name, "bytes": destination.stat().st_size, "sha256": sha256(destination)})
            if index % 20 == 0 or index == len(names):
                print(f"PHASE_C2_RECOVERY_PROGRESS {index}/{len(names)}", flush=True)
        complete, status = complete_result(staging, args.run)
        if not complete:
            raise RuntimeError("Recovered files do not form one complete native 18-frame result")
        metadata = {
            "status": "PASS",
            "suite": args.suite,
            "run": args.run,
            "native_status": status,
            "reason": "HTTP upload interrupted after native completion; direct hdc recovery without rerun",
            "native_rerun": False,
            "reference_injection": False,
            "cache_tag": cache_tag,
            "device_source": remote,
            "recovered_at_utc": datetime.now(timezone.utc).isoformat(),
            "file_count": len(records),
            "files": records,
        }
        if target.exists():
            archive = RESULTS / "video_attempts" / f"{args.suite}_partial_http_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(target), str(archive))
            metadata["partial_http_archive"] = str(archive.relative_to(ROOT)).replace("\\", "/")
        serialized = json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
        (staging / "transfer_recovery.json").write_text(serialized, encoding="utf-8")
        shutil.move(str(staging), str(target))
        published = ROOT / "results/phase_c2" / args.suite.removeprefix("video_c2_").removesuffix("_m0").removesuffix("_m2")
        # The suite names use dogagility while the result directory uses dog-agility.
        if args.suite == "video_c2_dogagility_m0" or args.suite == "video_c2_dogagility_m2":
            published = ROOT / "results/phase_c2/dog-agility"
        published.mkdir(parents=True, exist_ok=True)
        (published / f"{args.run.lower()}_transfer_recovery.json").write_text(serialized, encoding="utf-8")
        print(f"PHASE_C2_RECOVERY_COMPLETE status={status} suite={args.suite} files={len(records)}", flush=True)
    except Exception:
        # Keep the staging directory for diagnosis; never delete recovered evidence.
        raise


if __name__ == "__main__":
    main()
