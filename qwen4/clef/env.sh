# Source from run.sh or the L4 test with the model and build directories.
JUAN_CLEF_DIR=$(realpath "$1")
libdir=$(realpath "$2")
export JUAN_CLEF_DIR
export JUAN_QWEN4_GGUF="$JUAN_CLEF_DIR/clef.gguf" JUAN_CLEF_NGRAM="$JUAN_CLEF_DIR/ngram.gguf"
export TINTERO_QWEN4_PLE_HOST_MIB=0 TINTERO_QWEN4_PLE_ROW_CACHE=1 TINTERO_QWEN4_ELASTIC=0
export TINTERO_QWEN4_PREFILL_CHUNK=${TINTERO_QWEN4_PREFILL_CHUNK:-640}
export LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
