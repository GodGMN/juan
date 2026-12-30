#!/bin/bash
set -eu
src=${1:?path to Tintero source}
out=${2:-target/qwen4}
here=$(dirname "$0")
mkdir -p "$out"
work=$(mktemp -d "$out/build.XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/src"
cp -R "$src/src/qwen4" "$work/src/"
patch -s --fuzz=0 -d "$work" -p1 < "$here/parallel.patch"
arch=${JUAN_HIP_ARCH:-gfx1151}
flags=(-O3 -std=c++20 -fPIC --offload-arch="$arch" -DNDEBUG -DQWEN4_MMA_RDNA3_WMMA=1
       -DSTRATA_USE_HIP=1 -DTINTERO_QWEN4_CUDA=1 -DJUAN_MOE_BATCH=1
       -I"$work/src/qwen4" -I"$src/src/qwen4" -I"$src/src/ik2"
       -I"$src/include/strata/hip_compat" -include "$src/include/strata/hip_compat/cuda_runtime.h")
pids=()
for file in weights hadamard gpu_engine pk_moe; do
    hipcc "${flags[@]}" -x hip -c "$work/src/qwen4/$file.cu" -o "$work/$file.o" &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then exit 1; fi
hipcc "${flags[@]}" -c "$here/prefill.cpp" -o "$work/prefill.o"
hipcc --offload-arch="$arch" -shared -Wl,-z,defs "$work"/*.o -lhipblas -o "$work/libjuan_qwen4_hip.so"
mv "$work/libjuan_qwen4_hip.so" "$out/"
