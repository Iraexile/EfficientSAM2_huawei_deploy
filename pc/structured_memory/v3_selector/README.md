# EfficientSAM2 V3-MVP01 Conditioning Block Selector

This directory contains the isolated PC/PyTorch experiment for fixed 4×4 selection on the conditioning frame of the original dynamic SMR path. Vendor code, model weights, historical traces, and prior reports are read-only inputs.

## Scope

- SAM2.1 Hiera Tiny; original checkpoint and 18-frame bedroom video.
- Original Top-K and MTP SMR policies.
- Conditioning frame 0 remains fully stored. Selection changes only the K/V tokens entering Cross-Attention.
- Phase A full controls must pass before any approximate selector.
- Oracle methods are offline diagnostics, not deployable zero-cost selectors.
- No GT is available; mask IoU means agreement with a reference output, not ground-truth accuracy.
- PC GPU results are not extrapolated to mobile CPU/NPU performance.

## Current status

Phase A: **PASS** — 24/24 frozen full controls bitwise equal; both 18-frame Top-K/MTP full-control runs preserve final masks, generated/consumed SMR masks, and conditioning-memory bits.

See `reports/V3A_BASELINE_REPORT.md` and `validation_summary.json`.

## Layout

- `src/`: selection contract, frozen replay, and independent runtime wrapper.
- `tests/`: coordinate, ordering, budget, and provenance tests.
- `configs/`: frozen experiment matrix.
- `results/`: raw, correctness, quality, locality, and profiling data.
- `figures/`: figures generated only from executed experiments.
- `reports/`: phase reports and final research decision.

All paths in committed manifests are repository-relative. Large historical tensors remain in their original local assets and are identified by SHA-256 rather than copied into this deliverable.
