#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${2:-target/clef-build}
mkdir -p "$out"
out=$(realpath "$out")
torch=$(python3 -c 'import torch; print(torch.__path__[0])')
abi=$(python3 -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')
flags=(-std=c++20 -O2 -fPIC -D_GLIBCXX_USE_CXX11_ABI=$abi)
link=(-L"$torch/lib" -Wl,-rpath,"$torch/lib" -ltorch -ltorch_cpu -lc10)
cxx=${CXX:-g++}
rust=${CLEF_RUST_LIB:-"$out/rust/release/libjuan_clef.a"}
if [[ -z ${CLEF_RUST_LIB:-} ]]; then
    cargo build --locked --release --manifest-path "$here/Cargo.toml" --target-dir "$out/rust"
fi
objects=()
if [[ $1 == fixture ]]; then
    flags+=(-DCLEF_TEST_CPU)
    objects+=("$here/fixture.cpp")
    lib=libclef_fixture.so
else
    src=$(realpath "$1")
    work=$(mktemp -d "$out/build.XXXXXX")
    trap 'rm -rf "$work"' EXIT
    mkdir "$work/src"
    cp -R "$src/src/qwen4" "$work/src/"
    patch -s --fuzz=0 -d "$work" -p1 < "$here/tintero.patch"
    flags+=(-I"$work/src/qwen4" -I"$src/src/qwen4" -I"$src/src/ik2")
    pids=()
    for f in gpu_engine weights hadamard pk_moe; do
        nvcc -std=c++20 -O3 -arch="${CLEF_ARCH:-sm_89}" -Xcompiler=-fPIC -DNDEBUG \
            -D_GLIBCXX_USE_CXX11_ABI="$abi" -DTINTERO_QWEN4_CUDA=1 -I"$src/src/qwen4" -I"$src/src/ik2" \
            -c "$work/src/qwen4/$f.cu" -o "$work/$f.o" &
        pids+=("$!")
        objects+=("$work/$f.o")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    (( failed == 0 )) || exit 1
    objects+=("$here/backbone.cpp")
    link+=(-Wl,--no-as-needed -ltorch_cuda -lc10_cuda -L"${CUDA_HOME:-/usr/local/cuda}/lib64" -lcudart -lcublas -lcuda)
    lib=libjuan_clef.so
fi
"$cxx" "${flags[@]}" -I"$torch/include" -I"$torch/include/torch/csrc/api/include" \
    -shared -Wl,-z,defs "$here/native.cpp" "${objects[@]}" "$rust" "${link[@]}" -o "$out/$lib"
