param([string]$SdkNative='D:/DevEco Studio/sdk/default/openharmony/native')
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
New-Item -ItemType Directory -Force "$root/device/spv" | Out-Null
Copy-Item -LiteralPath "$root/build_ohos/casm_memory_probe" -Destination "$root/device/casm_memory_probe"
Copy-Item -LiteralPath "$SdkNative/llvm/lib/aarch64-linux-ohos/libc++_shared.so" -Destination "$root/device/libc++_shared.so"
Get-ChildItem "$root/spv" -Filter '*.spv' | Copy-Item -Destination "$root/device/spv"
Get-ChildItem "$root/device" -Recurse -File | Get-FileHash -Algorithm SHA256 | Select-Object Path,Hash | ConvertTo-Json | Set-Content "$root/device_manifest.json"
