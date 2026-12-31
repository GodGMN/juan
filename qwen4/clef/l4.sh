#!/bin/bash
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader |grep 'L4'
df -h .
nvcc --version
export OMP_NUM_THREADS=2
bash clef/fetch.sh model backbone >weights.log 2>&1 &
weights=$!
CLEF_RUST_LIB=$PWD/libjuan_clef.a bash clef/build.sh . build >compile.log 2>&1 &
build=$!
bash clef/fetch.sh model
python3 clef/export.py model
wait "$build"
wait "$weights"
cp juan build/
source clef/env.sh model build
g++ -std=c++20 -shared -fPIC clef/probe.cpp -o build/probe.so
parity=0
python3 clef/verify.py build/libjuan_clef.so build/probe.so 2>&1 | tee parity.log || parity=$?
build/juan >server.log 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
CLEF_REAL=1 python3 clef/smoke.py
echo 'L4 smoke passed'
exit "$parity"
