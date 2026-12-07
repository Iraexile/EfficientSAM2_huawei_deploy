#!/usr/bin/env python3
"""Finalize public evidence after strict local capture validation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent
WORKTREE = ROOT.parents[2]
BASE = "f90cda717d4eafdda9bf111e836a4f9cdbd51a59"
REPORT = ROOT / "MVP03_A1_CAPTURE_REPORT.md"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    validation = json.loads((ROOT / "results/validation.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "results/asset_manifest.json").read_text(encoding="utf-8"))
    historical = json.loads((ROOT / "results/historical_m2_comparison.json").read_text(encoding="utf-8"))
    assert validation["status"] == "PASS" and validation["native_exit"] == 0
    assert validation["diagnostic_failures_preserved"] == 58
    assert validation["f7_bank"] == 7 and validation["f7_fifo"] == 5
    assert validation["asset_count"] == manifest["asset_count"] == 122
    assert historical["comparisons"] == historical["byte_equal"] == 44
    assert manifest["all_tensor_assets_from_single_new_native_run"] is True
    assert manifest["old_m2_or_r2_assets_used_as_new_outputs"] is False
    raw = ROOT / "results/local" / manifest["suite"]
    total = 0
    for item in manifest["assets"]:
        name = item["path"].removeprefix("raw_assets/")
        path = raw / name
        assert path.is_file(), name
        assert path.stat().st_size == item["bytes"], name
        assert sha256(path) == item["sha256"], name
        total += item["bytes"]
    assert total == 205870368
    base_bytes = subprocess.check_output(["git", "show", BASE +
        ":pc/structured_memory/v3_practical_u50/native/phase_c_video.cpp"], cwd=WORKTREE)
    base_text = base_bytes.decode("utf-8")
    capture_text = (ROOT / "native/phase_c_video_capture.cpp").read_text(encoding="utf-8")
    extract = lambda text: text[text.index("void AppendFeature("):text.index("void TokensFromNchw(")]
    assert extract(base_text) == extract(capture_text)
    assert hashlib.sha256(base_bytes).hexdigest() == "71ba271a96f9697813cd06fbe3cca790f6d445cd2191dd41d57467e658b66ee7"

    public = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or any(part in {".assets", ".build", "local", "__pycache__"} for part in path.parts):
            continue
        relative = path.relative_to(ROOT).as_posix()
        if relative in {"results/source_manifest.json", "results/evidence_index.json"}:
            continue
        public.append(path)
    private_markers = ["/" + "Users/", "App" + "Data", "6XE0225B" + "05030865"]
    forbidden = re.compile(r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]|ghp_[A-Za-z0-9]+|github_pat_[A-Za-z0-9_]+|" +
                           "|".join(re.escape(item) for item in private_markers) + ")")
    for path in public:
        text = path.read_text(encoding="utf-8")
        hit = forbidden.search(text)
        assert not hit, f"Private material in {path.relative_to(ROOT)}: {hit.group(0) if hit else ''}"
    assert not any(path.suffix in {".bin", ".ms", ".hap", ".so", ".npy"} for path in public)
    source_records = [{"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
                       "sha256": sha256(path)} for path in public]
    source_manifest = {"schema": "phase-d-mvp03-a1-public-source-manifest/v1",
        "base_commit": BASE, "run_id": manifest["run_id"], "file_count": len(source_records),
        "raw_tensor_files_published": 0, "absolute_local_paths_published": False,
        "files": source_records}
    source_path = ROOT / "results/source_manifest.json"
    source_path.write_text(json.dumps(source_manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    index = {"schema": "phase-d-mvp03-a1-evidence-index/v1",
        "task_id": manifest["task_id"], "definition_sha256": manifest["definition_sha256"],
        "base_commit": BASE, "codex_supplement_commit": "ca614fdaa2c9021226a4035b523be492f36e93e3",
        "run_id": manifest["run_id"], "report_path": "MVP03_A1_CAPTURE_REPORT.md",
        "report_sha256": sha256(REPORT), "asset_manifest_sha256": sha256(ROOT / "results/asset_manifest.json"),
        "validation_sha256": sha256(ROOT / "results/validation.json"),
        "input_provenance_sha256": sha256(ROOT / "results/input_provenance.json"),
        "build_environment_sha256": sha256(ROOT / "results/build_environment.json"),
        "historical_m2_comparison_sha256": sha256(ROOT / "results/historical_m2_comparison.json"),
        "diagnostic_source_diff_sha256": sha256(ROOT / "results/diagnostic_source.diff"),
        "source_manifest_sha256": sha256(source_path), "asset_count": 122,
        "asset_bytes": total, "diagnostic_failures_preserved": 58,
        "ordinary_artifact_only": True, "formal_state_changed": False,
        "abba_executed": False, "mvp03_b_started": False}
    (ROOT / "results/evidence_index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"MVP03_A1_EVIDENCE_PASS public_files={len(source_records)} assets=122 bytes={total} report_sha256={index['report_sha256']}")


if __name__ == "__main__":
    main()
