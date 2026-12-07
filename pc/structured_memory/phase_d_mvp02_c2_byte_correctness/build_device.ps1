param([string]$Studio='D:/DevEco Studio')
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../../..").Path
$env:DEVECO_SDK_HOME="$Studio/sdk"
$env:NODE_HOME="$Studio/tools/node"
$env:JAVA_HOME="$Studio/jbr"
$env:PATH="$Studio/tools/node;$Studio/jbr/bin;$Studio/sdk/default/openharmony/previewer/common/bin;"+$env:PATH
Push-Location $root
try {
    & "$Studio/tools/hvigor/bin/hvigorw.bat" assembleHap --mode module -p product=default --no-daemon
    if($LASTEXITCODE){throw 'MVP02C2 HAP build failed'}
    $hap="$root/entry/build/default/outputs/default/entry-default-signed.hap"
    if(!(Test-Path $hap)){throw 'signed HAP missing'}
    Get-FileHash $hap -Algorithm SHA256 | Select-Object Hash
} finally {Pop-Location}
