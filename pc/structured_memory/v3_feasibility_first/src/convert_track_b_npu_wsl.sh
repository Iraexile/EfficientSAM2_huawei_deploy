#!/usr/bin/env bash
# Convert every fixed-ID Track B ONNX graph with the existing CANN 6.1.1.0 OMG.
set -u
ROOT=/mnt/c/Users/hp/EfficientSAM2/pc/structured_memory/v3_feasibility_first
MODELS="$ROOT/artifacts/track_b/models"
EVIDENCE="$ROOT/results/raw/track_b/npu_conversion"
OMG_DIR=/home/iraexile/cannkit-6.1.1.0/ddk-extract/DDK-tools-next-6.1.1.0/tools/tools_omg
mkdir -p "$EVIDENCE"
printf 'case_id,exit_code,omc_bytes,status\n' > "$EVIDENCE/conversion_status.csv"
cd "$OMG_DIR" || exit 2
for DIR in "$MODELS"/*; do
  [ -d "$DIR" ] || continue
  CASE=$(basename "$DIR")
  [ -f "$DIR/model.onnx" ] || continue
  if [ -f "$DIR/model_npu.omc" ]; then
    BYTES=$(stat -c %s "$DIR/model_npu.omc")
    printf '%s,0,%s,EXISTING\n' "$CASE" "$BYTES" >> "$EVIDENCE/conversion_status.csv"
    continue
  fi
  ./omg --model="$DIR/model.onnx" --framework=5 --output="$DIR/model_npu" --target=omc --platform=kirin9020 > "$EVIDENCE/$CASE.log" 2>&1
  CODE=$?
  BYTES=0
  [ -f "$DIR/model_npu.omc" ] && BYTES=$(stat -c %s "$DIR/model_npu.omc")
  STATUS=FAIL
  [ "$CODE" -eq 0 ] && [ "$BYTES" -gt 0 ] && STATUS=CONVERTED
  printf '%s,%s,%s,%s\n' "$CASE" "$CODE" "$BYTES" "$STATUS" >> "$EVIDENCE/conversion_status.csv"
  printf '%s exit=%s bytes=%s status=%s\n' "$CASE" "$CODE" "$BYTES" "$STATUS"
done
