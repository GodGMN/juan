#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-target/vision}
mkdir -p "$out"
if [[ -z ${JUAN_IMAGE_LIB:-} ]]; then
    cargo build --manifest-path "$here/Cargo.toml" --locked --release --target-dir "$out/rust"
    JUAN_IMAGE_LIB="$out/rust/release/libjuan_image.a"
fi
torch=$(python3 -c 'import torch; print(torch.__path__[0])')
abi=$(python3 -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')
"${CXX:-g++}" -std=c++20 -O2 -fPIC -D_GLIBCXX_USE_CXX11_ABI="$abi" \
    -I"$torch/include" -I"$torch/include/torch/csrc/api/include" -shared -Wl,-z,defs \
    "$here/native.cpp" "$JUAN_IMAGE_LIB" -L"$torch/lib" -Wl,-rpath,"$torch/lib" \
    -ltorch -ltorch_cpu -lc10 -o "$out/libjuan_vision.so"
