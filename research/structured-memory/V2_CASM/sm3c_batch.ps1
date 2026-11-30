$ErrorActionPreference='Stop'
foreach ($policy in @('topk','mtp')) {
  $cases=@(@('baseline','strict'),@('A_dense','strict'),@('B_union','strict'),@('E_gray','strict'),@('A_dense','segment'),@('B_union','segment'),@('E_gray','segment'),@('D_binary','strict'),@('D_binary','segment'))
  foreach ($case in $cases) {
    $layout=$case[0]; $mode=$case[1]
    $name="$($policy)_$($layout)_$($mode)"
    $dir=Join-Path $PSScriptRoot "sm3c_results/$name"
    if (Test-Path "$dir/summary.json") { Write-Output "EXISTING_COMPLETE $name"; continue }
    & "$PSScriptRoot/../../experiments/run_python_args.ps1" "$PSScriptRoot/sm3c_online.py" --policy $policy --layout $layout --mode $mode *> "$PSScriptRoot/sm3c_$name.log"
    if ($LASTEXITCODE) {throw "Failed $name"}
    Write-Output "COMPLETE $name"
  }
}
