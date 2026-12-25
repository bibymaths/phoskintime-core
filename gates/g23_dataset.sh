#!/bin/bash
# G2 + G3 for one finished PhosKinTime study run (PEtab v1 export + sbmlsim multistart), reference v0.7.4.
#
#   gates/g23_dataset.sh <run folder> <name> [threads]
#
# Steps (outputs under runs/g23/<name>/, or $G23_WORK when set; nothing from the run folder is written to):
#   1. import the run's problem/petab_v1 -> runs/problems/<name>.problem.json (phoskintime_core.petab_import)
#   2. core multistart from the reference's own x0 of every start (pktcore-fit fit, sim tolerances as the run's)
#   3. G2 objective: PhosKinTime's Problem.terms at 1e-10 vs the core at 1e-10 on θ_start, every sbmlsim fit, every
#      core fit (gates/g2_objective.py)
#   4. G3 best objective + convergence rate (gates/g3_fit.py)
#   5. G2 Jacobian at θ_start and at the reference's best start (pktcore-fit jaccheck, ACCEPTANCE.md G2 protocol)
# The binary (PKTCORE_FIT, default target/release/pktcore-fit) is copied to runs/g23/<name>/ first, so a rebuild
# during the run changes nothing. PKTCORE_FIT_ARGS is appended to the fit command (e.g. "--optimizer ptrf");
# G23_SKIP_JAC=1 skips step 5 (the Jacobian check does not depend on the optimizer).
set -u
RUN=$(realpath "$1"); NAME=$2; THREADS=${3:-20}
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
W=${G23_WORK:-runs/g23/$NAME}; mkdir -p "$W" runs/problems
P=runs/problems/$NAME.problem.json
cp "${PKTCORE_FIT:-target/release/pktcore-fit}" "$W/pktcore-fit"; BIN=$W/pktcore-fit
git rev-parse --short HEAD > "$W/commit"
{ git diff --quiet HEAD && echo clean || echo "dirty (uncommitted changes)"; sha256sum "$BIN" | cut -d" " -f1; } >> "$W/commit"
log() { echo "$(date +%T) $*" >> "$W/log"; }
log "start $RUN"
.ref-env-074/bin/python -I -c "
import sys; sys.path.insert(0, 'python')
from phoskintime_core.petab_import import main
raise SystemExit(main(['$RUN/problem/petab_v1', '$P']))" > "$W/import.log" 2>&1; log "import $?"
best=$(python3 -c "
import csv; r=[x for x in csv.DictReader(open('$RUN/optimization/multistart_summary.csv')) if x['final_objective']]
print(min(r, key=lambda x: float(x['final_objective']))['start_id'])"); log "reference best start $best"
# shellcheck disable=SC2086 # PKTCORE_FIT_ARGS is a list of words
"$BIN" fit "$P" --sbmlsim-runs "$RUN/optimization/sbmlsim_runs" --threads "$THREADS" ${PKTCORE_FIT_ARGS:-} > "$W/fit.json" 2> "$W/fit.err"; log "fit $? ${PKTCORE_FIT_ARGS:-}"
PYTHONPATH=python .ref-env-074/bin/python gates/g2_objective.py --problem "$P" --run-dir "$RUN" --core-fit "$W/fit.json" \
  --bin "$BIN" --work "$W" --out "$W/g2_objective.json" > "$W/g2obj.log" 2>&1; log "g2_objective $?"
python3 gates/g3_fit.py --g2 "$W/g2_objective.json" --summary "$RUN/optimization/multistart_summary.csv" \
  --core-fit "$W/fit.json" --dataset "$NAME" --out "$W/g3.json" > "$W/g3.log" 2>&1; log "g3 $?"
if [ "${G23_SKIP_JAC:-0}" = 1 ]; then log "jaccheck skipped"; touch "$W/done"; exit 0; fi
"$BIN" jaccheck "$P" --rtol 1e-10 --atol 1e-10 --fd-rtol 1e-13 --fd-atol 1e-16 > "$W/jac_start.json" 2> "$W/jac_start.err"
log "jac_start $?"
"$BIN" jaccheck "$P" --sbmlsim-run "$RUN/optimization/sbmlsim_runs/PetabExperiment_run_$best.json" --rtol 1e-10 \
  --atol 1e-10 --fd-rtol 1e-13 --fd-atol 1e-16 > "$W/jac_best.json" 2> "$W/jac_best.err"; log "jac_best $?"
touch "$W/done"
