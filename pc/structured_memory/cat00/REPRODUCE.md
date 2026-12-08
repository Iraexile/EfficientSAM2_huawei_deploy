# CAT-00 reproduction

Checkout fixed Commit f90cda717d4eafdda9bf111e836a4f9cdbd51a59 or this independent artifact branch. The tracked Phase B Val U50-S64 `selection_events.json`, `task.json`, `run_summary.json`, and dataset manifest are required. This analysis performs no model inference.

From repository root, using Python 3.12+:

```powershell
python pc/structured_memory/cat00/analyze_topology.py
python pc/structured_memory/cat00/plot_topology.py
```

The first command uses only Python standard library and regenerates the full event/video CSVs, 72-case manifest and provenance JSON. The second requires Matplotlib 3.11.2 and regenerates the PNG plots. Compare SHA-256 of the generated files with the fixed artifact Commit. An early smoke was run on `bike-packing` F7/object 1/layer 0 to verify 128 distinct sorted IDs and the recorded SHA-256 before the full 14,228-event pass.

The source records are PC PyTorch P0, FP32. They do not contain full Q/K/V Replay inputs; the script cannot run CPU Attention or infer P1+B2 full-Val equivalence.
