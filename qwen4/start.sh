#!/bin/sh
set -eu
: "${JUAN_QWEN4_GGUF:?Mount the Qwen4 GGUF shards under /models}"
JUAN_DIR=$(mktemp -d)
export JUAN_DIR
python3 /app/qwen4/tokenizer.py "$JUAN_QWEN4_GGUF" > "$JUAN_DIR/tokenizer.json"
exec /app/juan
