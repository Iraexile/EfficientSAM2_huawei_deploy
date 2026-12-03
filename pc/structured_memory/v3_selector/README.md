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

Phase B: **PASS** — 528 frozen-replay rows (24 E0 + 504 compact candidates), exact budgets, finite outputs, and 96/96 direct O2 identity checks. Thirty-six B3b full-path checks for the follow-up candidates are bitwise equal to B3a. Oracle O1/O2 outperform random at B50 in 12/12 paired cases for each policy; the low-cost S1 spatial prior does not.

Phase C: **EXECUTION PASS / ALL CANDIDATE QUALITY GATES FAIL** — six 18-frame runs completed with valid controls, but Top-K S1 B50, Top-K O1 B50, and MTP S1 B50 all miss the F7–F17 Mean IoU ≥ 0.98 and Min IoU ≥ 0.90 gates. Their Mean IoUs are 0.878867, 0.878100, and 0.882636; their Min IoUs are 0.747258, 0.716564, and 0.761677. Frame 14 is the worst frame for all three, and none recovers to 0.98 before the video ends. No new empty mask or persistent target loss occurs.

Phase D: **NOT EXECUTED / SKIPPED BY PRESPECIFIED QUALITY GATE** — no candidate is quality-qualified, so no profiling, speedup, or net-benefit claim is produced. Quality-run wall times are not profiling data. Adjacent-frame locality, Working Set, and Reuse Distance remain unmeasured; the 88-trace expansion was not run.

Start with `reports/V3_MVP01_FINAL_REPORT.md`. Phase reports are `reports/V3A_BASELINE_REPORT.md`, `reports/V3B_SELECTOR_REPORT.md`, `reports/V3C_CLOSED_LOOP_REPORT.md`, and `reports/V3D_PROFILING_REPORT.md`. The strict analysis bundle is under `results/analysis/`; B01–B06 and C01–C04 have PNG/PDF/SVG exports under `figures/`. See `validation_summary.json` for the Phase C control and gate summary, and `REPRODUCTION.md` for commands.

## Layout

- `src/`: selection contract, frozen replay, and independent runtime wrapper.
- `tests/`: coordinate, ordering, budget, and provenance tests.
- `configs/`: frozen experiment matrix.
- `results/`: raw, correctness, quality, locality, and profiling data.
- `figures/`: figures generated only from executed experiments.
- `reports/`: phase reports and final research decision.

All paths in committed manifests are repository-relative. Large historical tensors remain in their original local assets and are identified by SHA-256 rather than copied into this deliverable.
