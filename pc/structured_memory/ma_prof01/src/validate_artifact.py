"""Validate the public MA-PROF-01 artifact and build its hash manifest."""
from pathlib import Path
import hashlib
import json
import re

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = ["MA_PROF01_REPORT.md", "HISTORICAL_EVIDENCE_INDEX.md", "EXECUTION_GRAPH.md",
            "PROTOCOL.md", "REPRODUCTION.md", "results/frame_timings.csv",
            "results/layer_component_timings.csv", "results/recent_marginal_timings.csv",
            "results/correctness_summary.json", "results/analysis_summary.json",
            "results/mechanism_accounting.json", "figures/four_layer_coarse_breakdown.png",
            "figures/attention_core_breakdown.png"]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    for rel in REQUIRED:
        assert (ROOT / rel).is_file(), rel
    forbidden_suffixes = {".npy", ".npz", ".ckpt", ".pt", ".pth", ".onnx", ".ms", ".wav", ".mp4"}
    files = [p for p in ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name != "EVIDENCE_MANIFEST.json"]
    for path in files:
        assert path.suffix.lower() not in forbidden_suffixes, f"Private/media payload: {path}"
        if path.suffix.lower() in {".md", ".py", ".json", ".csv", ".log"} and path.name != "validate_artifact.py":
            text = path.read_text(encoding="utf-8")
            assert not re.search(r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]|/Users/|message-queue-assets|GH_TOKEN\s*=|GITHUB_TOKEN\s*=)", text), f"Local path or credential pattern: {path}"
    frames = pd.read_csv(ROOT / "results/frame_timings.csv")
    layers = pd.read_csv(ROOT / "results/layer_component_timings.csv")
    recent = pd.read_csv(ROOT / "results/recent_marginal_timings.csv")
    assert (len(frames), len(layers), len(recent)) == (198, 396, 396)
    assert frames.groupby(["sequence", "mode"]).size().eq(33).all()
    assert layers.groupby("sequence").size().eq(132).all()
    correctness = json.loads((ROOT / "results/correctness_summary.json").read_text(encoding="utf-8"))
    assert correctness["status"] == "PASS" and correctness["all_ids_exact"]
    analysis = json.loads((ROOT / "results/analysis_summary.json").read_text(encoding="utf-8"))
    assert analysis["status"] == "COMPLETE" and analysis["all_runs_retained"]
    assert min(analysis["coverage_fraction_by_video"].values()) > 0.98
    assert max(analysis["residual_ms_by_video"].values()) < 3.0
    mechanism = json.loads((ROOT / "results/mechanism_accounting.json").read_text(encoding="utf-8"))
    assert mechanism["compact_kv_range_F7_F17"] == [7192, 7228]
    report = (ROOT / "MA_PROF01_REPORT.md").read_text(encoding="utf-8")
    assert "TODO" not in report and "PLACEHOLDER" not in report
    manifest = {
        "schema": "ma-prof01-evidence-manifest/v1",
        "base_commit": "857f330d357904c57cf3583038458d156295e51d",
        "report_path": "pc/structured_memory/ma_prof01/MA_PROF01_REPORT.md",
        "report_sha256": sha(ROOT / "MA_PROF01_REPORT.md"),
        "public_files": len(files), "private_tensors_included": False,
        "validation": "PASS", "raw_rows": {"frames": 198, "layers": 396, "recent": 396},
        "files": [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(files)],
    }
    (ROOT / "EVIDENCE_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"status": "PASS", "public_files": len(files), "report_sha256": manifest["report_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
