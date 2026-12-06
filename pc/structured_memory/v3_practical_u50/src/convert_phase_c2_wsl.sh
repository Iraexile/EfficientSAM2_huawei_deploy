#!/usr/bin/env bash
set -u
MSL="$HOME/mslite/mindspore-lite-2.11.0-linux-x64"
export LD_LIBRARY_PATH="$MSL/tools/converter/lib:${LD_LIBRARY_PATH:-}"
CONVERTER="$MSL/tools/converter/converter/converter_lite"
ROOT=/mnt/c/Users/hp/EfficientSAM2/pc/structured_memory/v3_practical_u50
SEQUENCE=${1:-dog-agility}
BASE="$ROOT/artifacts/phase_c2/$SEQUENCE/models"
LOGS="$ROOT/artifacts/phase_c2/$SEQUENCE/conversion_logs"
mkdir -p "$LOGS"
status=0
count=0
for onnx in "$BASE"/*/F*/model.onnx; do
  [ -f "$onnx" ] || continue
  dir=$(dirname "$onnx")
  run=$(basename "$(dirname "$dir")")
  frame=$(basename "$dir")
  name="${run}_${frame}"
  if [ -f "$dir/model.ms" ]; then echo "PHASE_C2_MS_SKIP $name"; continue; fi
  echo "PHASE_C2_MS_CONVERT $name"
  if "$CONVERTER" --fmk=ONNX --modelFile="$onnx" --outputFile="$dir/model" > "$LOGS/$name.log" 2>&1; then
    echo "PHASE_C2_MS_OK $name"; count=$((count+1))
  else
    echo "PHASE_C2_MS_FAIL $name"; status=1
  fi
done
echo "PHASE_C2_MS_CONVERTED=$count STATUS=$status"
exit "$status"
