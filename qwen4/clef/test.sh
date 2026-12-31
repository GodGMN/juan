#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export JUAN_CLEF_DIR=${JUAN_CLEF_DIR:-"$PWD/target/clef-native"}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
export JUAN_PORT=${JUAN_PORT:-19736}
out="$PWD/target/clef-test"
mkdir -p "$out"
bash "$here/fetch.sh" "$JUAN_CLEF_DIR"
python3 "$here/export.py" "$JUAN_CLEF_DIR"
cargo test --manifest-path "$here/Cargo.toml" --locked --release --target-dir "$out/rust"
bash "$here/build.sh" fixture "$out"
python3 "$here/verify.py" "$out/libclef_fixture.so"
blood build -o "$out/juan"
testdir=$(mktemp -d)
trap 'rm -rf "$testdir"' EXIT
cp "$out/libclef_fixture.so" "$testdir/libjuan_clef.so"
LD_LIBRARY_PATH="$testdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$out/juan" &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; rm -rf "$testdir"' EXIT
python3 "$here/smoke.py"
