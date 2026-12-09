# Reproduce CFA-01

Supply the local frozen P1 workspace and the existing KVR-01 and KVR-01.1 capture roots. Each root contains per-video folders and source manifests. The workspace needs the original vendor checkout, P1 checkpoint and original local helper as described in the parent CFA-00 reproduction. DAVIS 480p annotations classify offline Query regions. Install the same CPU-capable PyTorch build, NumPy, Pillow and Matplotlib. Run from this directory.

```powershell
$env:OPENBLAS_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
python analyze.py --workspace <P1-workspace> --kvr01 <KVR01-artifacts> --kvr011 <KVR011-artifacts> --gt <DAVIS-Annotations-480p> --out evidence
python summarize.py
python plot.py
```

The last two commands run on the archived CSVs and JSON files with no private assets. Keep the adjacent CFA-00 directory at the pinned parent for the legacy result recheck. Source verification checks each consumed NPY against its size and SHA-256, plus the three P1 source files and checkpoint. Shape and dtype are recorded in the sample manifest.

`query.csv` contains size, geometry and retained mass of independently ranked 90/95/99% support sets. `size` is the Key Block side in feature tokens. `token_block_cover` counts Blocks intersected by the minimal separately ranked Token set. Distances are Chebyshev on the feature grid. Components use four-neighbor connectivity. `local_mass` sums Key probabilities at distance ≤4. `pair.csv` compares selected Token or Block support, with `size=1` meaning Tokens. `tile.csv` records the observed union and intersection of held-out Query support sets in each 16×16 region. `strategy.csv` contains all equal-budget recall and projected-error samples. `maps.json` stores the fitted Block IDs and mean calibration probability mass for each region. Its rows are aggregates, with no Q/K/V arrays or complete Attention rows. `cost.csv` contains individual measured acquisition, aggregation, fitting and lookup samples. `summary.json` contains quantiles, counterexamples, allocation accounting and the startup quality gate.

A serialization check found a missing bounding-box indicator in the first export. The archived dataset comes from a complete regenerated run after fixing the field and adding normalized entropy. The physical runs process unchanged input identities and budget. The summary rejects CSV records whose number of fields does not match the header.
