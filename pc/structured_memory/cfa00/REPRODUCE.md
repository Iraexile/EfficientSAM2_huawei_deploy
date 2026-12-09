# CFA-00 reproduction

Use the frozen P1 source and original weight referenced by sample_manifest.json. The source workspace needs the original vendor checkout and local p0_smr_trace helper used by P1. The capture roots each contain sequence folders and signed-off local capture manifests. Use KVR-01 for bike-packing and drift-straight, KVR-01.1 for the other four videos. The scripts validate file sizes and hashes. No new video inference is called.

```powershell
python replay.py --workspace <source> --kvr01 <kvr01-artifacts> --kvr011 <kvr011-artifacts> --out evidence
python region_probe.py --workspace <source> --kvr01 <kvr01-artifacts> --kvr011 <kvr011-artifacts> --out evidence --gt <DAVIS-Annotations-480p>
python summarize.py
```

The analysis can recompute summary.json from the public JSON and CSV files without private tensors. Its output location is the evidence directory alongside the scripts. Every timing slot is retained. Rerunning timings on a different machine or OS schedule can change the values. The profiler in region_probe runs outside paired timings. Region analysis uses ground truth only to label offline diagnostic strata.
