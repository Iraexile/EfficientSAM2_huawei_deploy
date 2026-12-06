# Phase D MVP-01-A: PC block-major correctness

This isolated prototype starts from research commit `f90cda717d4eafdda9bf111e836a4f9cdbd51a59` for Issue #5. It writes one full F0 Memory Encoder output directly to a contiguous `[256,16,64]` NumPy bank and reads 128 selected blocks into a fixed 2048-token buffer. It does not change the model, application entry point, or deployed execution path.

Run with Python 3.12, NumPy 2.5.4 (or a compatible NumPy):

```powershell
python -m unittest discover -s pc/structured_memory/v3_practical_u50/mvp01_block_major -p 'test_*.py' -v
python pc/structured_memory/v3_practical_u50/mvp01_block_major/validate_real_f7.py --reference-dir <existing-phase-c2-reference/R2>
```

The real-data validator reads existing local Phase C.2 `F00/memory_encoder_fp32.npy`, `F00_memory_encoder_o0.npy`, and `events.json`; it does not generate model outputs. `validation.json` records hashes and pass/fail findings without copying raw tensors. See [REPORT.md](REPORT.md) for the precise scope and limitations.
