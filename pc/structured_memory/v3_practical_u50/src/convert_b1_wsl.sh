#!/usr/bin/env bash
set -u
MSL="$HOME/mslite/mindspore-lite-2.11.0-linux-x64"
export LD_LIBRARY_PATH="$MSL/tools/converter/lib:${LD_LIBRARY_PATH:-}"
CONVERTER="$MSL/tools/converter/converter/converter_lite"
ROOT=/mnt/c/Users/hp/EfficientSAM2/pc/structured_memory/v3_practical_u50
BASE="$ROOT/artifacts/b1_models"
LOGS="$ROOT/artifacts/b1_conversion_logs"
mkdir -p "$LOGS"
status=0
count=0
for onnx in "$BASE"/*/*/*/model.onnx; do
  [ -f "$onnx" ] || continue
  dir=$(dirname "$onnx")
  rel=${dir#"$BASE/"}
  safe=${rel//\//_}
  if [ -f "$dir/model.ms" ]; then echo "B1_MS_SKIP $rel"; continue; fi
  echo "B1_MS_CONVERT $rel"
  if "$CONVERTER" --fmk=ONNX --modelFile="$onnx" --outputFile="$dir/model" > "$LOGS/$safe.log" 2>&1; then
    echo "B1_MS_OK $rel"; count=$((count+1))
  else
    echo "B1_MS_FAIL $rel"; status=1
  fi
done
echo "B1_MS_CONVERTED=$count STATUS=$status"
exit "$status"
