# V3-A Baseline and Selector Invariants

## Verdict

- Offline full controls: **24/24 PASS**.
- Saved-output bitwise equality: **24/24**; maximum absolute error **0.000e+00**.
- Closed-loop Top-K: **PASS**.
- Closed-loop MTP: **PASS**.

## Audited path

The only prompt creates conditioning frame 0. `SAM2Base` concatenates selected conditioning outputs first, followed by five SMR-controlled historical frames, the latest frame, and object pointers. For Frames 7/12/17, original unpruned lengths are respectively 28700/28720/28736, including 28/48/64 pointer tokens. The original SMR path gathers 64-dimensional K/V before the 64→256 projections. The V3 wrapper performs the additional conditioning gather at that same pre-projection point.

The original `apply_rotary_enc_prune` receives a combined condition/history mask, so every retained token uses its original 64×64 coordinate. Pointer tokens remain outside RoPE. Latest-frame scores are sliced from the last 4096 RoPE-eligible keys, and the original `track_step` still performs softmax, query averaging, Top-K/MTP generation, and FIFO updates.

## Full-control checks

Every case checks complete unique ascending condition IDs; exact non-condition K/V; frozen post-RoPE Q/K/V; pointer exclusion; latest-frame score/value equality; original input immutability; finite outputs; and the strict tolerance `1e-4 + 1e-4*abs(reference)`. Raw rows are in `results/correctness/phase_a_offline.csv`.

Both closed loops run all 18 frames with the selector active only on the original SMR interval 7–17. They compare final masks, all generated FIFO masks, all consumed masks, and conditioning-memory hashes against read-only P0 assets. No future mask or memory is injected.

## Decision

Phase B is permitted only when both offline and closed-loop controls pass. These controls establish integration correctness only; they do not establish approximation quality or speedup.
