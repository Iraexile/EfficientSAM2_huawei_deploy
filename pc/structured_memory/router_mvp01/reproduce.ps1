param(
    [Parameter(Mandatory=$true)][string]$AssetRoot
)
$ErrorActionPreference = "Stop"
$asset = (Resolve-Path -LiteralPath $AssetRoot).Path
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..\..\..")).Path
$python = Join-Path $asset "pc\.venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Missing Python environment: $python" }
foreach ($name in @("vendor", "checkpoints", "outputs")) {
    $dest = Join-Path $repo "pc\$name"
    $src = Join-Path $asset "pc\$name"
    if (-not (Test-Path -LiteralPath $src -PathType Container)) { throw "Missing asset: $src" }
    if (-not (Test-Path -LiteralPath $dest)) { New-Item -ItemType Junction -Path $dest -Target $src | Out-Null }
}
$p0 = Join-Path $repo "pc\structured_memory\p0_smr_trace.py"
if (-not (Test-Path -LiteralPath $p0)) {
    Copy-Item -LiteralPath (Join-Path $asset "pc\structured_memory\p0_smr_trace.py") -Destination $p0
}
if ((Get-FileHash -LiteralPath $p0 -Algorithm SHA256).Hash.ToLowerInvariant() -ne "f51b70081055ce61f3dbfe9cf451a125974b7f2496d4d9fff58224960867d9e2") { throw "P0 helper identity mismatch" }
$env:ROUTER_ASSET_ROOT = $asset
$deps = Join-Path $PSScriptRoot "private\deps"
if (-not (Test-Path -LiteralPath (Join-Path $deps "scipy"))) {
    & $python -m pip install --disable-pip-version-check --no-input --target $deps scipy pandas matplotlib
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
}
foreach ($script in @("audit_reuse.py", "same_path_smoke.py", "run_u75.py", "evaluate_u75.py", "analyze.py")) {
    & $python (Join-Path $PSScriptRoot $script)
    if ($LASTEXITCODE -ne 0) { throw "$script failed" }
}
