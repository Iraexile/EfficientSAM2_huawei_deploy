# RCR-01 reproduction

Use the frozen P1 source workspace with the local vendor checkout and original model checkpoint. Provide the two KVR captured asset roots containing per-video folders and capture manifests. Keep the parent CFA-00 directory for its audited P1 runner. The run uses DAVIS 480p annotations only after inference for region labels. Use CPU-capable PyTorch 2.11, NumPy and Pillow.

```powershell
python observe.py --workspace <P1-workspace> --kvr01 <KVR01-artifacts> --kvr011 <KVR011-artifacts> --gt <DAVIS-Annotations-480p> --out evidence
python experiment.py --workspace <P1-workspace> --kvr01 <KVR01-artifacts> --kvr011 <KVR011-artifacts> --gt <DAVIS-Annotations-480p> --out evidence
python summarize.py
python probe_dispatch.py
```

Observe first. The candidate matrix and stopping rule are in PROTOCOL.md. The summary only needs the public numeric files. The dispatch probe uses identical dimensions and dtype on CPU and is outside formal timing. To re-export the ordered ID evidence without changing the timing file, call experiment.py with the same inputs and add `--diagnostics-only`. The published ID evidence was recovered this way after the initial timing run, with the original timing hash checked.

Native preflight metadata is recorded in native_inventory.json. These are hash and final-row summaries from failed local traces. Do not combine them with validated steady-state device results.
