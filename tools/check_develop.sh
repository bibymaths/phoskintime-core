#!/bin/bash
# Full check of a checkout after a merge: the root workspace, the pkt-py workspace and the Python tests.
# Usage: tools/check_develop.sh <scratch dir on local disk> [taskset cpu list]
set -e
S=$1; C=${2:-0-7}; R=$(git rev-parse --show-toplevel)
mkdir -p "$S"; rm -rf "$S/src"; git -C "$R" worktree prune; git -C "$R" worktree add -q --detach "$S/src" HEAD
trap 'git -C "$R" worktree remove --force "$S/src"' EXIT
cd "$S/src"
export CARGO_TARGET_DIR=$S/target-root
taskset -c $C cargo test -q --workspace --release > "$S/root.log" 2>&1 || { echo "root workspace: FAIL"; exit 1; }
grep -E "^test result" "$S/root.log" | awk '{p+=$4; f+=$6} END {print "root workspace: passed",p,"failed",f}'
taskset -c $C cargo build -q --release -p pkt-cli
CARGO_TARGET_DIR=$S/target-py taskset -c $C cargo test -q --release --manifest-path crates/pkt-py/Cargo.toml > "$S/py-rust.log" 2>&1 || { echo "pkt-py: FAIL"; exit 1; }
CARGO_TARGET_DIR=$S/target-py taskset -c $C cargo build -q --release --manifest-path crates/pkt-py/Cargo.toml --example pktpy_dump
[ -d "$S/venv" ] || { uv venv -q --python 3.14 "$S/venv"; VIRTUAL_ENV=$S/venv uv pip install -q maturin numpy pytest jsonschema; }
. "$S/venv/bin/activate"
CARGO_TARGET_DIR=$S/target-py taskset -c $C maturin develop -q --release > "$S/maturin.log" 2>&1
PKTPY_DUMP_BIN=$S/target-py/release/examples/pktpy_dump PKTCORE_BIN=$S/target-root/release/pktcore \
  taskset -c $C python -m pytest -q python/tests 2>&1 | tail -1
