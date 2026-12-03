# Reproduction

Run from the repository root with the existing project environment `pc/.venv/Scripts/python.exe`. The historical assets listed in `evidence_hashes.csv` must exist at their recorded repository-relative paths.

```powershell
# Unit tests
pc/.venv/Scripts/python.exe -m unittest discover -s pc/structured_memory/v3_selector/tests -t pc/structured_memory/v3_selector -v

# Phase A: 24 full controls, then Top-K/MTP 18-frame closed loops
pc/.venv/Scripts/python.exe pc/structured_memory/v3_selector/run_phase_a.py

# Phase B: 24 cases, 504 compact candidate replays
pc/.venv/Scripts/python.exe pc/structured_memory/v3_selector/run_phase_b.py

# Phase B3b: full pre-projection path for the 36 follow-up configurations
pc/.venv/Scripts/python.exe pc/structured_memory/v3_selector/run_phase_b3b.py

# Phase B strict analysis and PNG/PDF/SVG figures; uses the managed analysis Python
python pc/structured_memory/v3_selector/analyze_phase_b.py

# Phase C: G0/E0 controls plus Top-K S1/O1 B50 and MTP S1 B50 closed loops
pc/.venv/Scripts/python.exe pc/structured_memory/v3_selector/run_phase_c.py

# Phase C strict tables and C01–C04 figures; uses the managed analysis Python
python pc/structured_memory/v3_selector/analyze_phase_c.py
```

The scripts create outputs only below `pc/structured_memory/v3_selector/`. Phase A exits nonzero on a failed dependency gate. Console logs may contain local paths and are therefore excluded from publication; structured CSV/JSON files are the canonical results. Large NPZ/Tensor outputs and `results/raw/*.log` remain local.

## Final result and stopped phase

Phase C execution and controls pass, but all three B50 candidates fail the prespecified F7–F17 quality gates. The decision artifacts are:

- `reports/V3C_CLOSED_LOOP_REPORT.md`: per-frame quality, feedback drift, Frame 14 failures, and figure interpretation.
- `reports/V3D_PROFILING_REPORT.md`: **NOT EXECUTED / SKIPPED BY PRESPECIFIED QUALITY GATE**.
- `reports/V3_MVP01_FINAL_REPORT.md`: answers to all ten protocol questions and the final research decision.

There is intentionally no Phase D command or profiling result. Do not use `wall_time_s_quality_only_not_profiling` from the quality NPZ files as latency or speedup evidence. The suggested Top-K O1 B75 diagnostic is future work and was not run in this round.

## Fixed numerical settings

- Frozen B3a Q/K/V and projection weights: FP32.
- TF32 disabled for CUDA matmul and cuDNN in the final experiment runs.
- Original inference mode and original SMR configuration retained.
- The framework's consolidated conditioning storage is BF16; Phase A compares its raw 16-bit values before/after propagation without converting them into a numerical FP32 claim.
- Strict implementation tolerance: `abs(actual-reference) <= 1e-4 + 1e-4*abs(reference)`; bitwise results are recorded separately.
- Phase C masks use `logits > 0`; Boundary F1 tolerance is 2 pixels; double-empty IoU/Dice is 1 and single-empty is 0.

## Data boundaries

The 24 frozen cases are Top-K/MTP × Frames 7/12/17 × Layers 0–3. They are not adjacent-frame traces and cannot establish temporal locality; the 88-trace expansion was not run. No ground-truth annotation is bundled with the bedroom clip, so Phase C IoU/Dice values are agreement with E0/G0 rather than ground-truth accuracy. The primary closed-loop gate uses only F7–F17, where the Selector is active; full-video values are reported separately.
