# Reproduction

Run from a Windows PowerShell session with access to the frozen SAM2.1 Tiny checkpoint, DAVIS 2017 trainval 480p, the pinned vendor source/evaluator and Phase B archived Val outputs:

```powershell
.\pc\structured_memory\router_mvp01\reproduce.ps1 -AssetRoot <local-asset-repository-root>
```

The script uses an isolated worktree and creates local junctions only for ignored data, checkpoint and vendor directories. It copies the local P0 helper if this ignored source is absent and verifies its SHA-256 (`f51b70081055ce61f3dbfe9cf451a125974b7f2496d4d9fff58224960867d9e2`). It verifies the archived E0/U50 outputs, runs one same-path smoke, runs the full U75-S64 P0 closed loop, invokes the pinned official evaluator and computes 30-video statistics. Private predictions, weights and data stay under ignored paths. All published CSV and figures are produced from those outputs.

The original Phase B E0/U50 data were generated with the 0da23b3c adapter/runtime snapshot and are reuse-gated by source, input and prediction SHA-256 plus the current-code same-path smoke. The U75 run uses the f90cda7 adapter and changes only the runtime budget constant to 192 inside the fresh process. Source hashes and environment are recorded in the evidence manifests. This is a PC P0 quality study; it is not a P1 or phone latency result.
