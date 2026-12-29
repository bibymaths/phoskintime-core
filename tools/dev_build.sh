#!/bin/sh
# Build phoskintime_core._core and copy it into python/phoskintime_core/, for work in the checkout (python/tests with
# python/ on sys.path, gates/). Usage: tools/dev_build.sh [python]   (default python3; CPython >= 3.12 with nanobind,
# plus cmake, cargo and a C++17 compiler). CARGO_TARGET_DIR is honoured.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
python=$(command -v "${1:-python3}")
target=${CARGO_TARGET_DIR:-$root/target}
build=$target/nanobind
CARGO_TARGET_DIR="$target" cmake -S "$root/bindings/nanobind" -B "$build" -DPython_EXECUTABLE="$python"
CARGO_TARGET_DIR="$target" cmake --build "$build" --parallel
cp "$build"/_core*.so "$root/python/phoskintime_core/"
