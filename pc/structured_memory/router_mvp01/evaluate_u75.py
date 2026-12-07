"""Evaluate U75 with the same pinned DAVIS evaluator and scope implementation as Phase B."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
SOURCE = Path(os.environ["ROUTER_ASSET_ROOT"]).resolve()
DEPS = HERE / "private/deps"
VENDOR_DEPS = SOURCE / "pc/vendor/davis2017-evaluation-deps"
EVALUATOR = SOURCE / "pc/vendor/davis2017-evaluation"
DAVIS = SOURCE / "pc/outputs/davis2017/DAVIS"
for path in (WORKSPACE, DEPS, VENDOR_DEPS, EVALUATOR):
    sys.path.insert(0, str(path))

import numpy as np
import pandas as pd
from pc.structured_memory.v3_practical_u50.src.run_closed_loop import hash_predictions, manifests
from pc.structured_memory.v3_practical_u50.src import evaluate_phase_b as phase_b

def main():
    rows = manifests("val")
    assert len(rows) == 30 and sum(int(r["object_count"]) for r in rows) == 61
    predictions = HERE / "private/predictions/val/U75-S64"
    for row in rows:
        seq = row["sequence"]
        summary = json.loads((HERE/"private/raw/val/U75-S64"/seq/"run_summary.json").read_text(encoding="utf-8"))
        assert summary["status"] == "PASS"
        names = [f"{i:05d}" for i in range(int(row["frame_count"]))]
        assert summary["prediction"] == hash_predictions(predictions/seq, names)
    workspace = HERE / "private/evaluation_workspace/val/U75-S64"
    workspace.mkdir(parents=True, exist_ok=True)
    for row in rows:
        seq = row["sequence"]
        dest = workspace / seq
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(predictions / seq, dest)
    command = [
        sys.executable, str(WORKSPACE/"pc/structured_memory/v3_feasibility_first/src/official_cli_windows.py"),
        "--task", "semi-supervised", "--set", "val",
        "--results_path", str(workspace), "--davis_path", str(DAVIS),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(DEPS), str(VENDOR_DEPS), str(EVALUATOR)))
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(command, cwd=EVALUATOR, env=env, encoding="utf-8", errors="replace",
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    output = HERE / "private/raw/val/quality/U75-S64"
    output.mkdir(parents=True, exist_ok=True)
    (output/"official_cli.log").write_text(proc.stdout, encoding="utf-8")
    if proc.returncode:
        raise RuntimeError(f"Official evaluator exit {proc.returncode}: {proc.stdout[-2000:]}")
    global_csv = workspace / "global_results-val.csv"
    sequence_csv = workspace / "per-sequence_results-val.csv"
    shutil.copy2(global_csv, output/"official_global.csv")
    shutil.copy2(sequence_csv, output/"official_per_sequence.csv")
    global_table = pd.read_csv(global_csv)
    sequence_table = pd.read_csv(sequence_csv)
    assert len(global_table) == 1 and len(sequence_table) == 61
    expected_keys = {f"{r['sequence']}_{i}" for r in rows for i in range(1,int(r["object_count"])+1)}
    assert set(sequence_table["Sequence"]) == expected_keys
    phase_b.RESULTS = HERE / "private"
    official = {
        "workspace": workspace, "output_dir": output, "per_sequence": sequence_table,
        "global": global_table.iloc[0].to_dict(), "expected_objects": 61,
    }
    detail = phase_b.detailed_metrics("U75-S64", "val", [r["sequence"] for r in rows], DAVIS, official)
    checks = {"official_exit_zero": proc.returncode == 0, "30_videos_61_objects": True,
              **detail["checks"]}
    report = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
              "pinned_evaluator_commit": "ac7c43fca936f9722837b7fbd337d284ba37004b",
              "official_global": official["global"], "detailed": detail,
              "command_relative": "official_cli_windows.py --task semi-supervised --set val --results_path <private/U75> --davis_path <local DAVIS>"}
    (HERE/"u75_evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str)+"\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "checks": checks,
                      "official_JF": float(official["global"]["J&F-Mean"]),
                      "f7_jf": detail["scope_object_macro"]["f7_to_end"]["J&F-Mean"]}), flush=True)
    if report["status"] != "PASS":
        raise SystemExit("U75 official evaluation FAIL")

if __name__ == "__main__":
    main()
