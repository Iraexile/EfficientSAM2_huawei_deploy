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

Phase B: **PASS** — 528 frozen-replay rows (24 E0 + 504 compact candidates), exact budgets, finite outputs, and 96/96 direct O2 identity checks. Thirty-six B3b full-path checks for the follow-up candidates are bitwise equal to B3a. Oracle O1/O2 outperform random at B50 in 12/12 paired cases for each policy; the low-cost S1 spatial prior does not. Adjacent-frame locality and latency remain unmeasured.

See `reports/V3A_BASELINE_REPORT.md`, `reports/V3B_SELECTOR_REPORT.md`, and `validation_summary.json`. The strict analysis bundle is under `results/analysis/`; all six Phase B figures have PNG/PDF/SVG exports under `figures/`.

## Layout

- `src/`: selection contract, frozen replay, and independent runtime wrapper.
- `tests/`: coordinate, ordering, budget, and provenance tests.
- `configs/`: frozen experiment matrix.
- `results/`: raw, correctness, quality, locality, and profiling data.
- `figures/`: figures generated only from executed experiments.
- `reports/`: phase reports and final research decision.

All paths in committed manifests are repository-relative. Large historical tensors remain in their original local assets and are identified by SHA-256 rather than copied into this deliverable.
