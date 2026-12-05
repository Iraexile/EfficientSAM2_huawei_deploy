#!/usr/bin/env bash
set -u
MSL="$HOME/mslite/mindspore-lite-2.11.0-linux-x64"
export LD_LIBRARY_PATH="$MSL/tools/converter/lib:${LD_LIBRARY_PATH:-}"
CONVERTER="$MSL/tools/converter/converter/converter_lite"
ROOT=/mnt/c/Users/hp/EfficientSAM2/pc/structured_memory/v3_practical_u50
BASE="$ROOT/artifacts/phase_c_models"
LOGS="$ROOT/artifacts/phase_c_conversion_logs"
mkdir -p "$LOGS"
status=0
count=0
for onnx in "$BASE"/*/*/model.onnx; do
  [ -f "$onnx" ] || continue
  dir=$(dirname "$onnx")
  rel=${dir#"$BASE/"}
  case "$rel" in development_*) echo "PHASE_C_MS_SKIP_DEVELOPMENT $rel"; continue;; esac
  safe=${rel//\//_}
  if [ -f "$dir/model.ms" ]; then echo "PHASE_C_MS_SKIP $rel"; continue; fi
  echo "PHASE_C_MS_CONVERT $rel"
  if "$CONVERTER" --fmk=ONNX --modelFile="$onnx" --outputFile="$dir/model" > "$LOGS/$safe.log" 2>&1; then
    echo "PHASE_C_MS_OK $rel"; count=$((count+1))
  else
    echo "PHASE_C_MS_FAIL $rel"; status=1
  fi
done
echo "PHASE_C_MS_CONVERTED=$count STATUS=$status"
exit "$status"
