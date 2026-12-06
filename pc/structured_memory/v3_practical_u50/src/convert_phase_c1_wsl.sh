#!/usr/bin/env bash
set -u
MSL="$HOME/mslite/mindspore-lite-2.11.0-linux-x64"
export LD_LIBRARY_PATH="$MSL/tools/converter/lib:${LD_LIBRARY_PATH:-}"
CONVERTER="$MSL/tools/converter/converter/converter_lite"
ROOT=/mnt/c/Users/hp/EfficientSAM2/pc/structured_memory/v3_practical_u50
BASE="$ROOT/artifacts/phase_c1_video_models"
LOGS="$ROOT/artifacts/phase_c1_video_conversion_logs"
mkdir -p "$LOGS"
status=0
count=0
for onnx in "$BASE"/*/F07/model.onnx; do
  [ -f "$onnx" ] || continue
  dir=$(dirname "$onnx")
  mode=$(basename "$(dirname "$dir")")
  if [ -f "$dir/model.ms" ]; then echo "PHASE_C1_MS_SKIP $mode"; continue; fi
  echo "PHASE_C1_MS_CONVERT $mode"
  if "$CONVERTER" --fmk=ONNX --modelFile="$onnx" --outputFile="$dir/model" > "$LOGS/$mode.log" 2>&1; then
    echo "PHASE_C1_MS_OK $mode"; count=$((count+1))
  else
    echo "PHASE_C1_MS_FAIL $mode"; status=1
  fi
done
echo "PHASE_C1_MS_CONVERTED=$count STATUS=$status"
exit "$status"
