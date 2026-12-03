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

# Strict analysis and PNG/PDF/SVG figures; uses the managed analysis Python
python pc/structured_memory/v3_selector/analyze_phase_b.py
```

The scripts create outputs only below `pc/structured_memory/v3_selector/`. Phase A exits nonzero on a failed dependency gate. Console logs may contain local paths and are therefore excluded from publication; structured CSV/JSON files are the canonical results.

## Fixed numerical settings

- Frozen B3a Q/K/V and projection weights: FP32.
- TF32 disabled for CUDA matmul and cuDNN.
- Original inference mode and original SMR configuration retained.
- The framework's consolidated conditioning storage is BF16; Phase A compares its raw 16-bit values before/after propagation without converting them into a numerical FP32 claim.
- Strict implementation tolerance: `abs(actual-reference) <= 1e-4 + 1e-4*abs(reference)`; bitwise results are recorded separately.

## Data boundaries

The 24 frozen cases are Top-K/MTP × Frames 7/12/17 × Layers 0–3. They are not adjacent-frame traces and cannot establish temporal locality. No ground-truth annotation is bundled with the bedroom clip.
