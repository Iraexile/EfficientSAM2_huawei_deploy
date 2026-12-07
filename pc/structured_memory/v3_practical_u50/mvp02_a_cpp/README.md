# Phase D MVP-02-A: C++ PC storage/read prototype

Issue #7, frozen research baseline `f90cda717d4eafdda9bf111e836a4f9cdbd51a59`. The parent branch includes a cherry-pick of the reviewed MVP-01-A ordinary artifact for comparison. This directory contains only the isolated C++17 standard-library module, PC test, and read-only validator. No production inference path or device control is changed.

From the repository root, compile with a C++17 compiler and run the PC validator (example for Windows PowerShell and MinGW):

```powershell
$base = 'pc/structured_memory/v3_practical_u50/mvp02_a_cpp'
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic "$base/block_memory.cpp" "$base/test_block_memory.cpp" -o "$env:TEMP/mvp02a_pc_test.exe"
python "$base/run_pc_validation.py" --executable "$env:TEMP/mvp02a_pc_test.exe" --reference-dir 'PATH/TO/phase_c2/dog-agility/reference/R2'
```

The validator reads the existing F0 unrounded Encoder output, F0 stored Bank and F7 four-layer Block IDs from one R2 source. It creates temporary binary fixtures that are deleted after the test. The committed `validation.json` contains only hashes and correctness findings, never raw tensors or Block IDs. Run the executable without arguments for the synthetic mapping, BF16 RNE midpoint and invalid-input checks. See [REPORT.md](REPORT.md) for interface, memory costs, and limits.
