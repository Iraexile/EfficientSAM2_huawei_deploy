#!/usr/bin/env bash
set -u
MSL="$HOME/mslite/mindspore-lite-2.11.0-linux-x64"
export LD_LIBRARY_PATH="$MSL/tools/converter/lib:${LD_LIBRARY_PATH:-}"
CONVERTER="$MSL/tools/converter/converter/converter_lite"
ROOT=/mnt/c/Users/hp/EfficientSAM2/pc/structured_memory/v3_practical_u50
BASE="$ROOT/artifacts/models"
LOGS="$ROOT/artifacts/conversion_logs"
mkdir -p "$LOGS"
status=0
cases="${1:-}"
for case in "$BASE"/*; do
  [ -d "$case" ] || continue
  case_id=$(basename "$case")
  case "$case_id" in .* ) continue;; esac
  if [ -n "$cases" ]; then
    match=0
    IFS=',' read -ra requested <<< "$cases"
    for wanted in "${requested[@]}"; do [ "$case_id" = "$wanted" ] && match=1; done
    [ "$match" = 1 ] || continue
  fi
  for mode in A0 A1 A2 A3; do
    dir="$case/$mode"
    [ -f "$dir/model.onnx" ] || continue
    for stem in model diagnostic; do
      [ -f "$dir/$stem.onnx" ] || continue
      if [ -f "$dir/$stem.ms" ]; then echo "MS_SKIP $case_id $mode $stem"; continue; fi
      echo "MS_CONVERT $case_id $mode $stem"
      if "$CONVERTER" --fmk=ONNX --modelFile="$dir/$stem.onnx" --outputFile="$dir/$stem" > "$LOGS/${case_id}_${mode}_${stem}.log" 2>&1; then
        echo "MS_OK $case_id $mode $stem"
      else
        echo "MS_FAIL $case_id $mode $stem"
        status=1
      fi
    done
  done
done
exit "$status"
