#!/usr/bin/env bash
set -u
MSL="$HOME/mslite/mindspore-lite-2.11.0-linux-x64"
export LD_LIBRARY_PATH="$MSL/tools/converter/lib:${LD_LIBRARY_PATH:-}"
CONVERTER="$MSL/tools/converter/converter/converter_lite"
ROOT=/mnt/c/Users/hp/EfficientSAM2/pc/structured_memory/v3_feasibility_first
BASE="$ROOT/artifacts/track_b/models"
mkdir -p "$ROOT/artifacts/track_b/conversion_logs"
status=0
for dir in "$BASE"/*; do
  [ -d "$dir" ] || continue
  name=$(basename "$dir")
  [ -f "$dir/model.onnx" ] || continue
  if [ -f "$dir/model.ms" ]; then echo "CPU_SKIP $name"; continue; fi
  echo "CPU_CONVERT $name"
  if "$CONVERTER" --fmk=ONNX --modelFile="$dir/model.onnx" --outputFile="$dir/model" > "$ROOT/artifacts/track_b/conversion_logs/${name}_cpu.log" 2>&1; then
    echo "CPU_OK $name"
  else
    echo "CPU_FAIL $name"; status=1
  fi
done
exit "$status"
