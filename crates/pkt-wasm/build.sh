#!/bin/sh
# Build the two wasm builds: <out>/pkg-simd128 and <out>/pkg-scalar (ES module + .wasm, for Node and the browser).
# Usage: crates/pkt-wasm/build.sh [out-dir]   (out-dir default: $CARGO_TARGET_DIR or target, /pkt-wasm)
# PKT_WASM_FEATURES: cargo features of pkt-wasm for both builds (e.g. simd128-wide), default none.
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
target=${CARGO_TARGET_DIR:-$root/target}
out=${1:-$target/pkt-wasm}
for build in simd128 scalar; do
    if [ "$build" = simd128 ]; then feature=+simd128; else feature=-simd128; fi
    RUSTFLAGS="-C target-feature=$feature" CARGO_TARGET_DIR="$target/wasm-$build" \
        cargo build --manifest-path "$root/Cargo.toml" -p pkt-wasmism --lib --release --target wasm32-unknown-unknown \
        --features "${PKT_WASM_FEATURES:-}"
    wasm-bindgen --target web --out-dir "$out/pkg-$build" \
        "$target/wasm-$build/wasm32-unknown-unknown/release/pkt_wasm.wasm"
    printf '{"type": "module"}\n' > "$out/pkg-$build/package.json"
done
