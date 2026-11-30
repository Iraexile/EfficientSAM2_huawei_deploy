$ErrorActionPreference='Stop'
$linuxRoot='/mnt/c/Users/hp/EfficientSAM2/pc/structured_memory_v2/native'
& wsl.exe -d Ubuntu -- cmake -S $linuxRoot -B "$linuxRoot/build_sanitized_linux" -G Ninja -DCMAKE_BUILD_TYPE=Debug '-DCMAKE_CXX_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer -g -O1'
if($LASTEXITCODE){throw 'Sanitizer configure failed'}
& wsl.exe -d Ubuntu -- cmake --build "$linuxRoot/build_sanitized_linux" --target test_native test_edges
if($LASTEXITCODE){throw 'Sanitizer build failed'}
& wsl.exe -d Ubuntu -- env ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 ctest --test-dir "$linuxRoot/build_sanitized_linux" --output-on-failure
if($LASTEXITCODE){throw 'Sanitizer tests failed'}
