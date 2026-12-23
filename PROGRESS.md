# PROGRESS

## Done
- Step 0: branch `build/v0.1`, `CLAUDE.md`, `.gitignore`, `tools/check_no_data.py` (+ pre-commit hook), `ACCEPTANCE.md`.
- Data: 5 archives sha256 OK, unpacked, `study check` ok on all 5 (`data/README.local.md`). TNBC inputs (6 files)
  extracted from the owner's tarball into `data/real/tnbc/` (owner approval 2026-12-23).
- Reference env `.ref-env` (PhosKinTime decf22d from git, sbmlsim 0.84.0, sbmlsim-core 0.99.0, libroadrunner 2.12.0);
  pinned source clone `.ref-env/src-phoskintime` (decf22d) for tools/tests.
- Step 1 (`bench/baseline_scipy.py`, `bench/run_step1.sh`; results `runs/baseline/*.json`, not in git):
  - shape B (195 θ, 2909 rows): residuals 3.9 ms, grouped Jacobian 27 ms; SciPy TRF start 0: 13.5 s, cost
    5574.980487; reference engine fit (start 0, uncapped): 1004 s, 357 iterations, cost 5574.980417 (same optimum,
    1.3e-8 relative).
  - shape A (916 θ, 15386 rows): residuals 19.7 ms, grouped Jacobian 0.33 s (engine Jacobian 0.88 s); SciPy TRF
    start 0: 1288 s, 199 Jacobian steps, 6.5 s per step (1216 s of it in SciPy's own dense TRF), cost 35941.85;
    reference engine capped at 600 s: 4 iterations in 669 s (~150 s per iteration), far from converged.
  - vs #110 E1 (eval ~10 ms, SciPy step ~8 s, engine step ~70 s): evaluation 2x slower here, SciPy step similar,
    engine step ~2x slower. Machine differs (EPYC 7451 Zen 1, 2.3 GHz); the ratios between the three agree.
  - Finding: at the shipped rtol 1e-8 integrator noise dominates some FD Jacobian columns (structure is correct:
    at rtol 1e-10 off-structure entries drop 1e5x) -> the core's Jacobian replays the base run's steps.
- Step 2: `schema/phoskintime-core-model-1.schema.json`, `python/phoskintime_core` (SBML -> core model, exporter
  from `plan_at`/`write_sbml`, sha256), `gates/export_examples.py`: 4 families + 21 examples exported, schema-valid,
  round trip (`gates/results/export_examples.json`). Three examples need the settings their headers name
  (priors file in likelihood mode; observation_model likelihood; TF network knobs).
- Step 3 (in progress), `crates/core`:
  - tapes with CSE, exact rewrites, dead-code removal, forward-mode AD (exact block Jacobians, sparse entries);
  - lane kernels over a `Lanes` trait (alignwave pattern): AVX2 f64x4 and 2 x f64x4, NEON, simd128, portable;
    bit-identical to portable on random tapes (`tests/kernels.rs`);
  - Tarjan blocks, SDIRK4 (Hairer-Wanner, L-stable), worst-lane error control, time events, breakpoints;
  - factors of I - g J kept across steps (CVODE-style), faer sparse LU per lane above 16 states.
  - All 25 exported models load and simulate (`cargo run --release --example inspect -- runs/export_examples/*/core/model.core.json`).
  - Measured (8 identical parameter sets, distributive, 8 proteins): W=8 AVX2 45.9 ms, W=4 66.7 ms, scalar 195 ms.
    Interpreter dispatch (~4-10 ns/instruction) dominates, so more lanes per instruction is the lever; AVX2 vs
    SSE2 matters only for compare/select/min/max.

## Running
- (none)

## Next
- G1 harness: conformance suite (4 goldens + experiments) and roadrunner at rtol 1e-10 vs core; random θ (100 draws).
- Step 4: steady-state start, more events; G1 complete.
- Step 5: objective, replayed grouped Jacobian, TRF on faer QR/SVD, PyO3 bindings, G2/G3.
- G3 (owner suggestion 2026-12-23): KinOpt/TFOpt weights for the TGF-β networks with their latest versions.

## Blockers
- (none)
