#!/bin/bash
# Fit benchmark on one PhosKinTime run: every solver with TRF, then every optimizer with a few solvers.
# Same 20 starts (the reference's x0), same tolerances (rtol = atol = 1e-8, ftol = xtol = gtol = 1e-12), same budget.
# Each multistart is scored by PhosKinTime's objective at 1e-10 (gates/g2_objective.py) and by the G3 rule
# (gates/g3_fit.py). Wall times are on whatever else runs on the machine: the load average is logged per cell.
# Usage: bench/fit_matrix.sh <run dir> <problem json> <out dir> [threads] [stage: 1|2|all]
set -u
cd "$(dirname "$0")/.."
RUN=$1; P=$2; O=$3; T=${4:-8}; STAGE=${5:-all}
BIN=$O/pktcore-fit; mkdir -p "$O"; [ -f "$BIN" ] || cp "${PKTCORE_FIT:-target/release/pktcore-fit}" "$BIN"
git rev-parse --short HEAD > "$O/commit"
{ git diff --quiet HEAD && echo clean || echo "dirty (uncommitted changes)"; sha256sum "$BIN" | cut -d" " -f1; } >> "$O/commit"
SOLVERS="sdirk4 kvaerno3 kvaerno4 kvaerno5 kencarp3 kencarp4 kencarp5 sil3 implicit_euler bosh3 tsit5 dopri5 dopri8 rk23 rk45 dop853 heun midpoint ralston"
cell() {  # method optimizer
  local W=$O/$1_$2; [ -f "$W/g3.json" ] && return; mkdir -p "$W"
  echo "$(date +%T) $1 $2 start load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$O/log"
  local s=$(date +%s.%N)
  "$BIN" fit "$P" --sbmlsim-runs "$RUN/optimization/sbmlsim_runs" --threads "$T" --method "$1" --optimizer "$2" \
    > "$W/fit.json" 2> "$W/fit.err"; local rc=$?
  echo "$(date +%T) $1 $2 fit $rc wall $(echo "$(date +%s.%N) - $s" | bc) load $(cut -d' ' -f1-3 /proc/loadavg)" >> "$O/log"
  PYTHONPATH=python .ref-env-074/bin/python gates/g2_objective.py --problem "$P" --run-dir "$RUN" --core-fit "$W/fit.json" \
    --bin "$BIN" --work "$W" --out "$W/g2_objective.json" > "$W/g2obj.log" 2>&1
  python3 gates/g3_fit.py --g2 "$W/g2_objective.json" --summary "$RUN/optimization/multistart_summary.csv" \
    --core-fit "$W/fit.json" --dataset "$1_$2" --out "$W/g3.json" > "$W/g3.log" 2>&1
  echo "$(date +%T) $1 $2 scored" >> "$O/log"
}
if [ "$STAGE" != 2 ]; then for m in $SOLVERS; do cell "$m" trf; done; fi
if [ "$STAGE" != 1 ]; then
  best=$(python3 bench/fit_matrix_summary.py "$O" --fastest-trf)
  for m in $(echo "kencarp4 sdirk4 $best" | tr ' ' '\n' | awk '!s[$0]++'); do
    for opt in trf blm lbfgsb tnc; do cell "$m" "$opt"; done
  done
fi
python3 bench/fit_matrix_summary.py "$O" > "$O/summary.txt"; touch "$O/done"
