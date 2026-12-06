# V3-MVP05 Phase C.2 — Cross-backend Numerical Robustness

## Scope and preserved decisions

Base Commit `eb322bd244ace6cf3d4553ab7a1dd42d8c6dcfe6`. The frozen algorithm is U50-S64-P1: 4×4 Blocks, Top-128 per layer, S64 scoring, original SMR, BF16 RNE Memory Bank and FP32 compute. This is an 18-frame Train/dog-agility causal screening experiment, not an official full-DAVIS evaluation.

Historical Phase A **FAIL**, Phase C strict validation **FAIL** and Phase C.1 native bitwise/numerical acceptance **FAIL** remain unchanged. Phase C four-layer online performance primary **PASS** and combined latency reduction **11.594%** also remain unchanged; the formal performance graph was not modified.

## Causal execution contract

R0/R2 and M0/M2 each independently execute F0–F17 with only F0 GT initialization. R2/M2 continuously execute online selection on exactly F7–F17. No reference injection, reference write-back, frozen Block IDs or frozen follow-up Memory is used. Shared F0 mask-prompt assets and reference tensors are diagnostic references, not final-state injection.

Overall research status: **PASS**. Quality: **PASS**; structural: **PASS**. M2 online frames: [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17].

## Path metrics

Deltas always mean the second path minus the first. `full` is F1–F17 and `post_f7` is F7–F17. J/F/J&F use unmodified DAVIS 2017 semantics with `void_pixels=None`.

| Path | Scope | J | Boundary F | J&F |
|---|---|---|---|---|
| R0 | full | 0.935599 | 0.965142 | 0.950370 |
| R0 | post_f7 | 0.943749 | 0.964079 | 0.953914 |
| R2 | full | 0.935587 | 0.965269 | 0.950428 |
| R2 | post_f7 | 0.943731 | 0.964276 | 0.954004 |
| M0 | full | 0.935521 | 0.965097 | 0.950309 |
| M0 | post_f7 | 0.943693 | 0.964038 | 0.953865 |
| M2 | full | 0.935530 | 0.965187 | 0.950358 |
| M2 | post_f7 | 0.943707 | 0.964175 | 0.953941 |

## Four directed quality gates

| Pair | Status | Full ΔJ | Full ΔJ&F | Post-F7 ΔJ | Post-F7 ΔJ&F | Worst ΔJ | Worst ΔJ&F | Sustained runs |
|---|---|---|---|---|---|---|---|---|
| R0/R2 | PASS | -0.000012 | 0.000058 | -0.000018 | 0.000090 | -0.000685 @F17 | -0.000727 @F16 | none |
| R0/M0 | PASS | -0.000078 | -0.000061 | -0.000056 | -0.000049 | -0.000332 @F17 | -0.000439 @F14 | none |
| R2/M2 | PASS | -0.000057 | -0.000070 | -0.000024 | -0.000063 | -0.000331 @F03 | -0.000355 @F07 | none |
| M0/M2 | PASS | 0.000009 | 0.000049 | 0.000013 | 0.000076 | -0.000535 @F17 | -0.000676 @F09 | none |

The preregistered worst-report sample is **F13, M0/M2**, with ΔJ=+0.000492, ΔF=+0.001338, ΔJ&F=+0.000915. All four pairs must pass; M0/M2 proximity alone is not treated as deployment correctness.

## Cross-backend numerical and structural diagnostics

| Pair | Max Logits RelL2 | Max Logits Abs | Bank bit mismatches | Affected frames | Max Bank Abs |
|---|---|---|---|---|---|
| R0/R2 | 0.045193 | 10.690311 | 923221 | 11 | 0.445312 |
| R0/M0 | 0.007880 | 1.786148 | 168897 | 18 | 0.181641 |
| R2/M2 | 0.008029 | 1.786148 | 246910 | 18 | 0.140625 |
| M0/M2 | 0.045054 | 10.631109 | 924028 | 11 | 0.439453 |

- SMR: 128 rows; ID contract all PASS = True; Recall min/mean = 0.990196/0.998698; Jaccard min/mean = 0.980583/0.997411; rows with positional ID differences = 30; minimum reference/native Top-K boundary gap = 1.86264515e-08/1.36788003e-08.
- Online Block: 44 rows; ID contract all PASS = True; Recall min/mean = 0.992188/0.999645; Jaccard min/mean = 0.984496/0.999295; rows with positional ID differences = 2; minimum reference/native Top-K boundary gap = 4.20841388e-08/1.67856342e-07.
- FP32 Memory Encoder: maximum Relative L2 = 0.003519; maximum absolute error = 0.180758 over 36 native frame checks.
- FIFO: 440 exact producer-indexed host comparisons; rows with numerical ID differences = 82; minimum Recall/Jaccard = 0.990196/0.980583. Native producer=N+1 to consumer=N assertions passed; these numerical differences are not silently discarded.

The original same-input export gate remains `atol=rtol=1e-4` with exact integer IDs. Causal cross-backend differences above are diagnostics; no clamp or write-back is applied. Non-finite predictions and ID structure violations are structural failures, not quality noise.

## Clip timing boundary

| Run | Clip wall (s) | Mean frame wall (ms) | Max frame wall (ms) | Final native record |
|---|---|---|---|---|
| M0 | 239.691 | 12905.835 | 18114.200 | PHASE_C2_VIDEO_PASS frames=18 diagnostic_failures=173 clip_wall_ms=239691 mode=C0 reference_injection=0 |
| M2 | 236.066 | 12701.499 | 18779.800 | PHASE_C2_VIDEO_PASS frames=18 diagnostic_failures=199 clip_wall_ms=236066 mode=C2 reference_injection=0 |

These are bundle-ready cold clip diagnostics including builds, scheduling, tensor transfer and native glue. They exclude upload/JPEG decode/offline visualization and are not a replacement for the Phase C ABBA performance result.

## Qualitative evaluation

All 18 original-resolution predictions per path, 18 six-column figures, 18 difference figures, three metric curves and the H.264 comparison video are preserved under `results/phase_c2/dog-agility/qualitative/`.

Core frames: F00, F07, F12, F17, F13. The additional frame is selected by the frozen largest-absolute-directed-pair-delta rule. The video contains every F0–F17 frame and is generated offline after timed execution.

## Generalization gate

- blackswan: quality PASS, structural PASS; worst report F13 (R2/M2).
- cows: quality PASS, structural PASS; worst report F11 (M0/M2).

## Evidence and reproduction

Frozen protocol: `configs/phase_c2_protocol.json` (SHA-256 `c09c47abca51fe77d970a6b05d5794d3b79d4c5a5c036bb52b40c8bc227c349d`). Per-frame quality, directed-pair, Logits, Bank, Memory, SMR, Block and FIFO tables are under `results/phase_c2/dog-agility/`. Raw native reports, timings and diagnostic binaries are preserved under `results/raw/phase_c/cpu/`. `strict_validation.json` records evidence hashes separately from the scientific quality decision.
