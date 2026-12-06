"""Reuse the validated FP32 Memory Encoder recovery for the all-E0 reference."""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

import recover_phase_c_memory_reference as recovery


def main():
    recovery.REF = ROOT / "artifacts/phase_c1_video/e0_reference"
    recovery.OUT = ROOT / "results/phase_c1/video/e0_memory_encoder_fp32_reference.json"
    recovery.main()


if __name__ == "__main__":
    main()
