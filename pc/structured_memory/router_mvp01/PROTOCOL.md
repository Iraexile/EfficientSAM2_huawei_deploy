# Router MVP-01 frozen protocol

Source: research Issue #11. Fixed base: `f90cda717d4eafdda9bf111e836a4f9cdbd51a59`.

The sole online early signal is mean consecutive predicted-mask change over F1→F2 through F5→F6: `1 - |M_t ∩ M_(t-1)| / |M_t ∪ M_(t-1)|`, computed at native DAVIS resolution. Both empty masks yield zero change; exactly one empty mask yields one. Average the five transitions per object, then average objects equally within each video. F0 is the first-frame GT prompt and is excluded from the signal.

The primary outcome is per-video F7+ `E0 J&F - U50-S64 J&F`, averaging each object's frame J&F and then averaging objects equally. Positive values mean U50 loss. Secondary outcomes are worst F7+ video-macro frame loss, longest consecutive F7+ run where `U50-E0 < -0.01`, `U75-U50` recovery, and E0 absolute F7+ quality. The video is the independent correlation and bootstrap unit. Spearman rho and 10,000 video bootstrap resamples (fixed seed 20261207) are descriptive; no Val threshold fitting.

E0 is 256/256 condition blocks, U50 is 128/256, U75 is 192/256 in each of four independent layers. S64 uses the frozen 8×8 grid with offset (3,3), full post-SMR K denominator, ascending selected block IDs, original RoPE, all 4,096 formal queries, original SMR/recent/pointer/writeback. All runs use the same SAM2.1 Hiera Tiny checkpoint, FP32 with TF32 disabled, DAVIS 2017 Val 30 videos and 61 objects, F0 GT prompt only, F1–F6 E0, F7+ separate causal candidate histories. The Phase B path is P0 and results must be labeled P0, not P1.

Historical E0/U50 output reuse requires each task's source/input identity and prediction hashes to match, complete 30/61 coverage, identical F0–F6 masks, and a same-path smoke with current code. If any check fails, rerun affected paths. U75 requires a fresh full closed-loop run. The official pinned semi-supervised evaluator uses F1 through penultimate frame; F7+ diagnostics use F7 through the final frame.

No Router policy, motion-causality claim, new candidate budget, device benchmark, or Val threshold tuning is in scope.
