# CAT-01 reproduction

Source: Issue #14, fixed CAT-00 case manifest at `ef3b0755dd73475fe58a8f9646f7cbaa2aaedf7a`. This isolated branch adds only `pc/structured_memory/cat01/`. The original P1 runtime and selected block IDs are not modified.

## Private prerequisites

Use the existing DAVIS 2017 Val frames, model checkpoint and a PC CUDA environment for input capture. Set `CAT01_ASSET_ROOT` to the local repository that owns `pc/outputs/davis2017/DAVIS` and `pc/checkpoints/sam2.1_hiera_tiny.pt`. Set `CAT01_PRIVATE_ROOT` to a private path outside the repository. Original frames, weights, tensor arrays and prediction masks remain private.

The capture script imports the fixed P1 runtime and its local `pc/structured_memory/p0_smr_trace.py` helper. An exact copy of the capture helper is provided at `cat01/runtime_support/p0_smr_trace.py`; if the root helper is absent, copy this file to the root helper path before running. The public provenance lists its raw SHA-256. It executes six independent causal runs through only the last needed frame. F0 GT prompt only; actual P1 selection IDs are saved. GPU time is excluded from CPU performance results.

```powershell
$env:CAT01_ASSET_ROOT = '<local asset repository>'
$env:CAT01_PRIVATE_ROOT = '<private tensor directory>'
if (!(Test-Path pc/structured_memory/p0_smr_trace.py)) { Copy-Item pc/structured_memory/cat01/runtime_support/p0_smr_trace.py pc/structured_memory/p0_smr_trace.py }
python pc/structured_memory/cat01/capture_replay.py
python pc/structured_memory/cat01/summarize.py capture
```

`capture_replay.py --sequences dog,bike-packing` can resume selected videos. The verifier recomputes SHA-256, byte size, case keys and shapes for all 72 private NPZ files. `evidence/capture_manifest.json` contains private URI labels and hashes, never absolute private paths or tensor bytes.

## Replay and analysis

The CPU backend is PyTorch FP32 with Intel MKL, not the unmerged Mate 80 B2 implementation. The machine is pinned to four available logical CPUs if Windows permits. Dense uses one MKL call with four intraop threads. Q/KV/H use at most four external Python workers, each with one-thread MKL, and no nested worker parallelism. The formal timer includes packing, task launch, all QK/softmax/PV work, global segment reduction, recent-score reconstruction and output projection. `kernel_ms` is the longest worker task, excluding dispatch and reduction. Preprojection selector/K/V projection and feedback to the next frame are absent from the timed boundary.

```powershell
$env:CAT01_PRIVATE_ROOT = '<private tensor directory>'
python pc/structured_memory/cat01/bench.py --stage smoke
foreach ($i in 0..3) { python pc/structured_memory/cat01/bench.py --stage screen --shard "$i/4" }
python pc/structured_memory/cat01/summarize.py screen
# No candidate passed the conditional extension gate; the 72-Case performance stage was not run.
python pc/structured_memory/cat01/edge_contract.py
# The following separate diagnostic runs produce SMR and condition-only evidence:
foreach ($i in 0..3) { python pc/structured_memory/cat01/validate_smr.py --shard "$i/4" }
foreach ($i in 0..3) { python pc/structured_memory/cat01/condition_probe.py --shard "$i/4" }
python pc/structured_memory/cat01/analyze_extra.py
```

`bench.py` writes numerical checks and raw formal ABBA samples after each case, so interrupted runs preserve evidence. `summarize.py` verifies the four sample slots per round, computes within-round D/C means and paired deltas, then reports case macro statistics and case-resampled 95% intervals. Case selection, numerical tolerances, warmups, repeats, thread policy and extension rule were frozen in `PROTOCOL.md` before performance measurement.

## Limits

GPU reference output and recent scores are saved as cross-backend diagnostics; same-backend CPU Dense is the numerical gate. Private tensor data are necessary to rerun; public hashes make their identity auditable but do not reconstruct the tensors. Selection-to-Output, cache traffic, exact DRAM bytes, and Mate 80 behavior are UNKNOWN from this PC replay.
