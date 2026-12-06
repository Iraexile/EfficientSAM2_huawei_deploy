# Phase D MVP-01-A PC correctness report

## Identity and scope

- Research baseline: `f90cda717d4eafdda9bf111e836a4f9cdbd51a59`.
- Issue #5 task ID: `urn:uuid:a45abd11-3d13-48d5-b2df-d29f91291a48`; definition SHA-256: `ceff5d1bf180fbe345ac1cce7c90e21960176dd0f55a05b4a7b87c35b10fcde1`.
- User-direct authorization for only MVP-01-A. GACP projection remains `unverified` because the historical Policy/Context pair lacks a reviewed trust anchor. This work is an ordinary artifact, with no Approval, Claim, formal Result, or task-state change.
- Isolated PC prototype only. The existing U50-S64-P1 path and all historical PASS/FAIL records remain untouched.

## Physical layout and contracts

`BlockMajorBank` accepts the existing F0 Memory Encoder `float32 [1,64,64,64]` output and writes BF16 round-to-nearest-even values into a C-contiguous `float32 [256,16,64]` array. Its byte strides are `[4096,256,4]`: each 4×4 spatial block is a contiguous 4096-byte span. The full bank is 1 MiB. The FP32 container deliberately matches the existing Phase C stored values; this prototype does not claim a physical BF16 bank.

For logical token `(y,x)` on the 64×64 grid, `block_id = (y//4)*16 + x//4`, `within = (y%4)*4 + x%4`, and `slot = block_id*16 + within`. Forward and inverse maps cover all 4096 tokens bijectively. One 4×4×64 tile is staged at a time; no full token-major Bank is materialized during writing.

`FixedCompactBuffer` accepts exactly 128 distinct Block IDs in `[0,255]`, copies 16×64 features per ID as one contiguous block, and exposes a fixed `float32 [2048,64]` feature buffer (512 KiB). Block Order follows the input Block ID order and spatial order within each block. Strict Order sorts the corresponding 2048 logical IDs, using a preallocated 512 KiB feature scratch. Both modes preserve the selected set. The scratch makes this a correctness prototype rather than a memory-footprint improvement.

## Evidence and results

- Three small contract tests passed: exhaustive 4096-token mapping and spatial identity; direct-write value/stride and fixed-buffer reuse; invalid Block ID/shape/order rejection.
- The read-only real-data validator passed against existing Phase C.2 F0 Memory Encoder output and stored Bank, plus F7 selections in all four layers. The full 4096-token F0 bank matches the old stored values bitwise after logical-ID reconstruction. Each F7 layer selected 128 distinct blocks and 2048 tokens. For every layer, Block Order matches the old Bank at the corresponding logical IDs bitwise, Strict Order matches sorted logical IDs bitwise, and Block Order aligned by original ID matches Strict Order bitwise.
- `validation.json` contains reference-file SHA-256 hashes, layout, capacity, four layer result hashes, and explicit `device_run:false` / `performance_claim:false`. The raw tensor and event files are not published here.
- Environment for this PC check: Windows PowerShell, Python 3.12.16, NumPy 2.5.4. No device or new model inference was run.

## Boundaries and next review

This evidence establishes storage/read mapping and selected-value equivalence for one F0 conditioning Bank and existing F7 Block IDs. It does not establish end-to-end output equivalence, timing benefit, memory reduction, deployed C++ integration, Rolling Pool behavior, K/V Projection or RoPE caching, or shape/graph reuse. There is no MVP-02 implementation in this branch. Before any later implementation, review whether Strict Order's reorder cost and the deployed graph's tensor format outweigh contiguous block reads; measure those variables separately.
