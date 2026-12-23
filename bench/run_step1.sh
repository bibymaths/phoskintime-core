#!/bin/sh
# Step 1 (#110 E1 check): the SciPy baseline at shapes B and A, one start each, and the reference engine from the
# same start (shape A capped at 600 s). Sequential so the timings do not share the machine. Output: runs/baseline/.
set -u
cd "$(dirname "$0")/.."
PY=".ref-env-074/bin/python -I"
mkdir -p runs/baseline
$PY bench/baseline_scipy.py --shape B --starts 0 --jac grouped --reference-seconds 0 \
    --work-dir runs/baseline/work_B --out runs/baseline/B_grouped.json > runs/baseline/B_grouped.log 2>&1
$PY bench/baseline_scipy.py --shape B --starts 0 --jac engine \
    --work-dir runs/baseline/work_B --out runs/baseline/B_engine.json > runs/baseline/B_engine.log 2>&1
$PY bench/baseline_scipy.py --shape A --starts 0 --jac grouped --reference-seconds 600 \
    --work-dir runs/baseline/work_A --out runs/baseline/A_grouped.json > runs/baseline/A_grouped.log 2>&1
echo done > runs/baseline/step1.done
