# Phase D MVP-02-A: offline C++ PC validation

## Identity and trust

- Task: [Issue #7](https://github.com/Iraexile/EfficientSAM2_huawei_deploy/issues/7), `urn:uuid:e0260f35-a204-4633-a7e1-dd0ddc4a9aa7`, definition SHA-256 `51c644ff62b8c19cc0ec15894f119038c7d0c164f0f5b4f17049e671af3480ac`.
- Frozen research baseline: `f90cda717d4eafdda9bf111e836a4f9cdbd51a59`. The reviewed MVP-01-A artifact is `7fe3fccdd50cd5f504d3cc366c280a61313df01b`; its six files were cherry-picked into this separate branch before the C++ work.
- GACP bootstrap and fixed protocol source at `7cb657f255f51423e608fca3f0fa49d08f4b9202` verified. Issue #7 remains `unverified`: historical Policy/Context pair has no reviewed trust anchor. User-direct authorization covers this offline work and ordinary artifact, not a formal Approval, Claim, Result, or task-state change.
- All historical Phase A, C, C.1 FAIL and Phase C.2 PASS evidence remains unchanged. This is an isolated PC correctness check, with no phone, model inference, or new performance acceptance.

## Interface and data flow

The C++17 API in `phase_d::mvp02_a` takes explicit lengths and caller-owned contiguous buffers. The NCHW input is FP32 `[1,64,64,64]` (262144 floats). `WriteTokenMajor` directly transposes it into A0 `Tok64 [4096,64]`; `WriteBlockMajor` directly writes A1/A2 `[256,16,64]`. Both apply the frozen BF16 round-to-nearest-even bit operation while retaining an FP32 container. Each bank is 1 MiB. Neither write first materializes the other full bank. The caller must provide non-overlapping input/output storage.

`LogicalToSlot` and `SlotToLogical` preserve every original `(y,x)` ID on the 64×64 grid. `Prepare` validates exactly 128 unique Block IDs, forms 2048 original Token IDs in Block Order and Strict sorted order, and builds a fixed inverse selected-position table. It never changes input IDs. It is called outside timed read loops by a later runner.

| Arm | Write | Read | Output order | Per-read copy boundary |
| --- | --- | --- | --- | --- |
| A0 | Direct NCHW→Tok64 | 2048 discrete original Token reads | Original ID ascending | 2048 × 256-byte feature copies |
| A1 | Direct NCHW→BlockPack | 128 contiguous 4096-byte Block copies into scratch, then 2048 × 256-byte Strict reorder copies | Original ID ascending | 512 KiB gather + 512 KiB reorder writes |
| A2 | Same BlockPack | 128 contiguous 4096-byte Block copies directly into output | Input Block order, with original IDs | 512 KiB gather writes; no Strict reorder |

All three return exactly 2048×64 FP32 features (512 KiB) and 2048 int32 original IDs (8 KiB), using the same `Workspace` type and caller allocation policy. The fixed workspace also contains 512 KiB A1 scratch, so each arm reserves 1032 KiB regardless of which fields it uses. A `Plan` holds 2048 Block-order IDs, 2048 Strict IDs, 4096 inverse positions, and 128 Block IDs: 32.5 KiB. The module performs no dynamic allocation on valid write/prepare/read paths. Mapping is computed for 4096 slots during direct BlockPack write; `Prepare` does the ID mapping and sort once per selection. These are operation and capacity counts, not measured latency. A later unified runner must time write, prepare, gather, and Strict reorder separately under equal allocation conditions.

## PC evidence

Compiled with MinGW-W64 GCC 16.2.0 using `-std=c++17 -O2 -Wall -Wextra -Werror -pedantic` on Windows. Python 3.12.16 and NumPy 2.5.4 only prepare the temporary fixture and report; the module itself uses only the C++ standard library.

`test_block_memory.cpp` exhaustively checks 4096-token bidirectional mapping and spatial identity, BF16 RNE even/odd midpoint cases, duplicate Block ID and invalid-length rejection. The real-data path uses existing DAVIS 2017 Train dog-agility F0/F7 R2 assets only. `run_pc_validation.py` checks source shapes and dtype, hashes all three input files, writes them to a temporary directory, then removes that directory. It performs no inference.

The PC run passed: both full 4096-token C++ banks match the pre-existing F0 stored Bank bitwise; all four F7 layers use 128 unique Blocks and 2048 unique Token IDs. A0 and A1 match that Bank in Strict original-ID order bitwise; A2 matches A0 bitwise after alignment by original ID. Each layer is read twice into the same fixed workspaces. The exact source hashes and machine-readable PASS are in `validation.json`. No raw tensors, Block IDs, weights, dataset files, credentials, local absolute paths, or device logs are published.

## Limits and follow-up boundary

A2 is a 64-dimensional raw Feature read micro-path. It does not prove that post-RoPE K or Attention can consume Block Order, and it does not establish end-to-end equivalence or speedup. No phone, HDC, GPU/NPU, physical BF16 bank, migration, Rolling Pool, cross-frame K cache, or graph reuse was used. A later device experiment requires separate authorization; this handoff is for review and Kimi's independent runner integration only.
