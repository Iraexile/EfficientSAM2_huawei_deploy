"""Hash actual read-only inputs and write repository-relative run provenance."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from src.assets import CASES, CHECKPOINT, DYNAMIC_ROOT, LAYER_IO_ROOT, P0_ROOT, ROOT, VIDEO, case_name, environment, sha256_file  # noqa: E402


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main():
    assets = {CHECKPOINT, ROOT / "pc/vendor/Efficient-SAM2/build_model/window_bypass.py", ROOT / "pc/vendor/Efficient-SAM2/sam2/modeling/sam2_base.py"}
    assets.update(VIDEO.glob("*.jpg"))
    for policy in ("full", "topk", "mtp"):
        assets.add(P0_ROOT / policy / "video_res_masks.npz")
        assets.add(P0_ROOT / policy / "run_meta.json")
    for policy in ("topk", "mtp"):
        assets.update((P0_ROOT / policy / "masks").glob("*.npy"))
        assets.update((P0_ROOT / policy / "masks").glob("*.npz"))
        for frame in (7, 12, 17):
            for layer in range(4):
                assets.add(LAYER_IO_ROOT / policy / f"layerio_f{frame:03d}_l{layer}.npz")
    for policy, frame, layer in CASES:
        case = DYNAMIC_ROOT / case_name(policy, frame, layer)
        assets.add(case / "status.json")
        for index in range(3):
            assets.add(case / f"trace_input_{index}.npy")
        assets.add(case / "ref_0.bin")
    rows = []
    for path in sorted(assets):
        if not path.exists():
            raise FileNotFoundError(path)
        rows.append({
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "access": "read_only_input",
        })
    with (HERE / "evidence_hashes.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256", "access"])
        writer.writeheader()
        writer.writerows(rows)
    meta = {
        "experiment": "V3-MVP01",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_branch": git("branch", "--show-current"),
        "git_head_at_provenance": git("rev-parse", "HEAD"),
        "target_remote": git("remote", "get-url", "archive-target"),
        "environment": environment(),
        "historical_input_count": len(rows),
        "scope": "PC original dynamic SMR; frozen replay FP32; no mobile deployment",
        "conditioning_frame_id": 0,
        "prompt": {"frame": 0, "obj_id": 1, "box": [210, 350, 400, 550]},
        "ground_truth_available": False,
    }
    (HERE / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(rows)} input hashes")


if __name__ == "__main__":
    main()
