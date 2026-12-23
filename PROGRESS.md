# PROGRESS

## Done
- Step 0: branch `build/v0.1`, `CLAUDE.md`, `.gitignore`, `tools/check_no_data.py` (+ pre-commit hook), `ACCEPTANCE.md`.
- Data: 5 archives sha256 OK, unpacked, `study check` ok on all 5 (`data/README.local.md`). TNBC inputs (6 files)
  extracted from the owner's tarball into `data/real/tnbc/` (owner approval 2026-12-23).
- Reference env `.ref-env` (PhosKinTime decf22d from git, sbmlsim 0.84.0, sbmlsim-core 0.99.0, libroadrunner 2.12.0);
  pinned source clone `.ref-env/src-phoskintime` (decf22d) for tools/tests.
- Step 1 code: `bench/baseline_scipy.py` (SciPy TRF + grouped Jacobian, reuses pinned `tools/bench_jacobian.py`).
  Finding: engine step 1e-3·max(1,|x|) reproduced to 6e-14; structure correct (off-structure entries are integrator
  noise: at rtol 1e-10 they drop 1e5×), but at shipped rtol 1e-8 noise dominates some Jacobian columns.

## Running
- tmux `step1`: `bench/run_step1.sh` → `runs/baseline/{B_grouped,B_engine,A_grouped}.{json,log}`, `step1.done`.

## Next
- Step 1: compare with #110 E1 (eval ~10 ms, SciPy step ~8 s, engine step ~70 s at shape A).
- Step 2: `schema/` + exporter from `make_plan`/`ExportPlan`.
- G3 (owner suggestion 2026-12-23): KinOpt/TFOpt weights for the TGF-β networks with their latest versions (run, not
  changed) to exercise the weight-workbook path.

## Blockers
- (none)
