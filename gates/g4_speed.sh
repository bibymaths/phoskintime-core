#!/bin/bash
# G4 (speed and memory) on one finished PhosKinTime v0.7.4 run: ACCEPTANCE.md G4, protocol of 2026-12-26.
#
#   gates/g4_speed.sh <run folder> <name> [rounds] [cpu]
#
# Rounds (default 5), interleaved, each side's process pinned to the same CPU (default 40), BLAS on one thread:
#   baseline: bench/baseline_scipy.py --run-dir <copy of the run> (SciPy TRF, grouped forward differences, the run's
#             settings, the run's 20 starts), one process from the run folder to the 20 fits, scoring off;
#   core:     the PEtab import (G4_IMPORT, below) of the run's export, then `pktcore-fit fit --threads 1`
#             from the reference's own x0 of every start (as G3).
# Each process under /usr/bin/time, or gates/rtime.py where it is missing (wall seconds, peak RSS; `timer`); the load before and after every process. Then
# gates/g4_score.py scores every start of every round with PhosKinTime's objective at rtol = atol = 1e-10 and writes
# the verdict. Outputs under runs/g4/<name>/ (or $G4_WORK); the run folder is only read (the baseline gets a copy).
# The binary (PKTCORE_FIT, default target/release/pktcore-fit) is copied first, so a rebuild changes nothing.
# G4_EXP_TOL=<t> (an experiment, not the G4 protocol: the folder gets an EXPERIMENT file): both sides run with
# ftol = xtol = gtol = t instead of the run's settings.
# G4_IMPORT: the core's PEtab import. native (the default, owner decision 2026-12-27, ACCEPTANCE.md): the binary's
# own (`pktcore-fit import`, crate pkt-sbml); before round 1 it and the Python exporter run once, untimed, and their
# problem files must be the same bytes (else the run stops). python: the Python exporter
# (phoskintime_core.petab_import), the step of the protocol of 2026-12-26.
set -u
RUN=$(realpath "$1"); NAME=$2; ROUNDS=${3:-5}; CPU=${4:-40}
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
W=${G4_WORK:-runs/g4/$NAME}; mkdir -p "$W"
REF=$W/ref_run
if [ ! -d "$REF" ]; then
  rsync -a --exclude '*.png' --exclude '*.pdf' --exclude '*.zip' "$RUN/" "$REF/"; chmod -R u+w "$REF"
fi
cp "${PKTCORE_FIT:-target/release/pktcore-fit}" "$W/pktcore-fit"; BIN=$W/pktcore-fit
{ git rev-parse --short HEAD; git diff --quiet HEAD && echo clean || echo "dirty (uncommitted changes)"
  sha256sum "$BIN" | cut -d" " -f1; } > "$W/commit"
{ lscpu; echo; uname -a; echo; .ref-env-074/bin/python -V; } > "$W/machine.txt" 2>&1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
log() { echo "$(date +%T) $*" >> "$W/log"; }
# the timer: GNU time where it is installed, else gates/rtime.py (the same wait4 ru_maxrss as GNU time's %M)
if [ -x /usr/bin/time ]; then timed() { o=$1; shift; /usr/bin/time -f "%e %M" -o "$o" "$@"; }; TIMER="GNU time"
else timed() { o=$1; shift; python3 gates/rtime.py -o "$o" -- "$@"; }; TIMER="gates/rtime.py"; fi
echo "$TIMER" > "$W/timer"
load() { echo "$1 $(cut -d' ' -f1-3 /proc/loadavg)" >> "$D/load"; }
STARTS=$(seq -s' ' 0 19)
BTOL=(); CTOL=()
if [ -n "${G4_EXP_TOL:-}" ]; then
  BTOL=(--tol "$G4_EXP_TOL"); CTOL=(--ftol "$G4_EXP_TOL" --xtol "$G4_EXP_TOL" --gtol "$G4_EXP_TOL")
  echo "experiment, not the G4 protocol: ftol = xtol = gtol = $G4_EXP_TOL on both sides" > "$W/EXPERIMENT"
fi
IMPORT=${G4_IMPORT:-native}
rm -f "$W/import"  # the marker of an earlier native run in this folder
py_import() { .ref-env-074/bin/python -I -c "
import sys; sys.path.insert(0, 'python')
from phoskintime_core.petab_import import main
raise SystemExit(main(['$RUN/problem/petab_v1', '$1']))"; }
case "$IMPORT" in
  python) echo "Python exporter (phoskintime_core.petab_import)" > "$W/import" ;;
  native)
    py_import "$W/import_check_python.json" > /dev/null 2>&1 && "$BIN" import "$RUN/problem/petab_v1" "$W/import_check_native.json" > /dev/null \
      && cmp -s "$W/import_check_python.json" "$W/import_check_native.json" \
      || { echo "native import differs from the Python exporter's (or failed): stop" > "$W/log"; exit 1; }
    echo "native import (pktcore-fit import): the same bytes as the Python exporter's, checked before round 1" > "$W/import"
    rm -f "$W/import_check_python.json" "$W/import_check_native.json" ;;
  *) echo "G4_IMPORT: python or native" >&2; exit 2 ;;
esac
log "start $RUN rounds $ROUNDS cpu $CPU import $IMPORT"
for r in $(seq 1 "$ROUNDS"); do
  D=$W/round_$r; mkdir -p "$D"; : > "$D/load"
  load base_before
  # shellcheck disable=SC2086 # STARTS is a list of words
  timed "$D/base.time" taskset -c "$CPU" .ref-env-074/bin/python -I bench/baseline_scipy.py \
    --run-dir "$REF" --starts $STARTS --cores 1 --timings 0 --no-score "${BTOL[@]}" --out "$D/base.json" > "$D/base.log" 2>&1
  log "round $r baseline $? $(cat "$D/base.time" | tail -1)"; load base_after
  load core_before
  if [ "$IMPORT" = native ]; then
    timed "$D/import.time" taskset -c "$CPU" "$BIN" import "$RUN/problem/petab_v1" "$D/problem.json" > "$D/import.log" 2>&1
  else
    timed "$D/import.time" taskset -c "$CPU" .ref-env-074/bin/python -I -c "
import sys; sys.path.insert(0, 'python')
from phoskintime_core.petab_import import main
raise SystemExit(main(['$RUN/problem/petab_v1', '$D/problem.json']))" > "$D/import.log" 2>&1
  fi
  log "round $r import $? $(cat "$D/import.time" | tail -1)"
  timed "$D/fit.time" taskset -c "$CPU" "$BIN" fit "$D/problem.json" \
    --sbmlsim-runs "$RUN/optimization/sbmlsim_runs" --threads 1 "${CTOL[@]}" > "$D/core.json" 2> "$D/core.err"
  log "round $r core fit $? $(cat "$D/fit.time" | tail -1)"; load core_after
done
PYTHONPATH=python .ref-env-074/bin/python gates/g4_score.py --work "$W" --run-copy "$REF" --rounds "$ROUNDS" \
  --cpu "$CPU" --name "$NAME" --out "$W/g4.json" > "$W/score.log" 2>&1; log "score $?"
touch "$W/done"
