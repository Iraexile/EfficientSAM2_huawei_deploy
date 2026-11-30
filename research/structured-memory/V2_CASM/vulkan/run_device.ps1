param([ValidateSet('caps','async','smoke','cases')][string]$Stage='caps',[string]$Target='',[string]$Hdc='D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe')
# Execute only after user confirms Mate 80 connection/authorization.
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
if(!$Target){$targets=@(& $Hdc list targets | Where-Object {$_ -and $_ -notmatch 'Empty|\[|\]'});if($targets.Count -ne 1){throw 'Connect one authorized Mate 80 or supply -Target'};$Target=$targets[0].Trim()}
$stamp=Get-Date -Format 'yyyyMMdd-HHmmss'
$remote="/data/local/tmp/casm_sm4b_$stamp"
$output="$root/device_results/$stamp-$Stage"
New-Item -ItemType Directory -Force $output | Out-Null
function HdcCall([string[]]$Arguments){$result=& $Hdc -t $Target @Arguments;if($LASTEXITCODE){throw 'hdc command failed'};return $result}
function Run([string]$Name,[string]$Command){$result=HdcCall -Arguments @('shell',"cd $remote && LD_LIBRARY_PATH=$remote $Command; rc=`$?; printf 'CASM_REMOTE_EXIT=%d\n' `"`$rc`"");$result|Set-Content "$output/$Name.log";if(($result -join "`n") -notmatch 'CASM_REMOTE_EXIT=0'){throw "Device command failed: $Name; inspect preserved log"}}
HdcCall -Arguments @('shell',"mkdir -p $remote/spv") | Out-Null
foreach($f in Get-ChildItem "$root/device" -File){HdcCall -Arguments @('file','send',$f.FullName,"$remote/$($f.Name)")|Out-Null}
foreach($f in Get-ChildItem "$root/device/spv" -File){HdcCall -Arguments @('file','send',$f.FullName,"$remote/spv/$($f.Name)")|Out-Null}
HdcCall -Arguments @('shell',"chmod 755 $remote/casm_memory_probe")|Out-Null
foreach($key in @('const.product.model','const.product.software.version','const.hardware.chipname')){HdcCall -Arguments @('shell',"param get $key") | Set-Content "$output/$key.txt"}
if($Stage -eq 'caps'){Run 'caps' './casm_memory_probe --caps';Write-Output "Saved $output; verify device identity before continuing";return}
if($Stage -eq 'async'){Run 'async' './casm_memory_probe --async-test';Write-Output "Saved $output";return}
$cases=Import-Csv "$root/case_manifest.csv"
if($Stage -eq 'smoke'){$cases=@($cases | Where-Object {$_.prediction -eq '7' -and $_.memory_frame -eq '1' -and $_.variant -eq 'real' -and $_.policy -eq 'topk'})}
foreach($case in $cases){$name=$case.case;if($name -notmatch '^[a-zA-Z0-9_]+$'){throw 'Unsafe case name'};HdcCall -Arguments @('file','send',"$root/cases/$name.bin","$remote/$name.bin")|Out-Null;Run $name "./casm_memory_probe --case $name.bin spv $name.gpu";HdcCall -Arguments @('file','recv',"$remote/$name.gpu","$output/$name.gpu")|Out-Null}
Write-Output "Saved $output; run verify_device.py --results with this directory; this is not a performance benchmark"
