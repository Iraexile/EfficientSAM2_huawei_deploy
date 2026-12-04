"""Run the pinned official CLI after installing the Windows frame-ID adapter."""
from __future__ import annotations

import argparse
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from evaluation_compat import install_windows_frame_id_adapter

install_windows_frame_id_adapter()
runpy.run_path(
    str(WORKSPACE / "pc" / "vendor" / "davis2017-evaluation" / "evaluation_method.py"),
    run_name="__main__",
)

# Pandas 3 writes CRCRLF through the official text file handles on Windows.
# Normalize only the two generated CSVs to LF after the untouched official code
# returns; all fields, values, row order and metric computations remain unchanged.
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--set", default="val")
parser.add_argument("--results_path", required=True)
known, _ = parser.parse_known_args()
for name in (f"global_results-{known.set}.csv", f"per-sequence_results-{known.set}.csv"):
    path = Path(known.results_path) / name
    payload = path.read_bytes()
    normalized = payload.replace(b"\r\r\n", b"\n")
    if normalized != payload:
        path.write_bytes(normalized)
        print(f"Normalized Windows CSV line endings: {path}", flush=True)
