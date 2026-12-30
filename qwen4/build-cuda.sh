#!/bin/bash
set -eu
src=${1:?path to Tintero source}
out=${2:-target/qwen4-cuda}
here=$(dirname "$0")
mkdir -p "$out"
# Patch only the pinned Qwen4 sources in a private build directory.
work=$(mktemp -d "$out/build.XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/src"
cp -R "$src/src/qwen4" "$work/src/"
patch -s --fuzz=0 -d "$work" -p1 < "$here/parallel.patch"
flags=(-O3 -std=c++20 -arch=sm_89 -Xcompiler=-fPIC -DNDEBUG -DTINTERO_QWEN4_CUDA=1
       -DJUAN_MOE_BATCH=1 -I"$work/src/qwen4" -I"$src/src/qwen4" -I"$src/src/ik2")
pids=()
objects=()
for file in gpu_engine weights hadamard pk_moe; do
    nvcc "${flags[@]}" --split-compile=6 -c "$work/src/qwen4/$file.cu" -o "$work/$file.o" &
    pids+=("$!")
    objects+=("$work/$file.o")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then exit 1; fi
nvcc "${flags[@]}" -shared -Xlinker=-z,defs "$here/prefill.cpp" "${objects[@]}" -lcublas -lcuda -o "$work/libjuan_qwen4_cuda.so"
mv "$work/libjuan_qwen4_cuda.so" "$out/"
