#!/bin/sh
set -eu
case "$JUAN_DIR" in
  /models/juanito) export JUAN_CALIBRATION="$JUAN_DIR/calibration.json" ;;
  /models/nano|/models/medio) export JUAN_CALIBRATION="" ;;
  /models/mega) : "${JUAN_QWEN4_GGUF:?Use compose.mega.yaml for Mega Juan Turbo}" ;;
  *) exit 1 ;;
esac
exec /app/juan
