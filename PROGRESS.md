# PROGRESS

## HANDOFF for pickup Saturday 2027-01-02, 20:30 IST (15:00 UTC); written 2026-12-30 ~22:30 CET

Owner rules in force: no subagents until further notice; questions via AskUserQuestion; ask before any change to a
solver default, an acceptance rule or a gate; push only when asked.

**Release 0.1.0 (decision 52): what is left**
1. **Release run**: `release-check` was pushed at ec18bff. Run 52830658976: sdist, Linux x86-64/aarch64 and
   macOS arm64 build and pass every test. Windows: 1 test failed (progress eta null; fixed in b5ad4c5,
   `perf_counter`). macOS x86-64: result not read, because the GitHub API rate limit was hit at 20:52 UTC. Next:
   push develop to `release-check` and read the new run (`gh run list -R bibymaths/phoskintime-core --branch
   release-check`). Don't poll in tight loops.
2. **Final gate rerun**: the agent `gates-final-0.1.0` was running in `.claude/worktrees/agent-a1743e45b6e9d871a`,
   on develop 1ea5fca. Its results go to that worktree's GATES.md / gates/results and its runs/final/. Two fails
   are already known:
   - G1 default start (KenCarp5 default; now reverted, decision 54). Rerun G1 on SDIRK4 at b5ad4c5 or later.
   - R1 (negative Section level; fixed in 9c0774d). Rerun R1.
   Merge the agent's branch when it reports. Do not remove the worktree before then.
3. **Review**: harness /code-review at high. It starts reviewer agents; ask the owner first (no-subagent rule).
4. Then the owner's go-ahead: publish via `release.yml` (manual start, `publish`), tag.

**Owner's queue of 2026-12-30 (SOLVER_GAPS follow-ups), in order, stop and report after each**
1. **G-01 option 1** (KenCarp5 tolerance calibration): *partial*.
   - The draws are those of `runs/g1_12_def/` (the same draws, models and SBML as the final rerun; checked).
   - Harness `runs/g01_calib/calib.py` (refs / score; the G1 rule as written, floor = max(ref atol, core atol)).
   - References: `runs/g01_calib/refs/*.npz` for 24 of 25 mechanisms. methylation_chain was still running in tmux
     `g01refs`, which writes `refs/ALL_DONE` when it ends.
   - Binary `/tmp/pkt-calib/release/pktcore-run` (release+jit, develop 8e5ae81).
   - Sweep (`runs/g01_calib/sweep/sweep.log`): k = 0.003 (rtol 3e-11, atol 3e-13) passes sequential and
     combinatorial (worst 0.44 / 0.37); k = 0.01 leaves 1 fail (1.10). Against SDIRK4 at the defaults: 3.1x / 3.3x
     fewer steps, wall 2.74 s vs 4.88 s and 9.39 s vs 17.48 s (one run each, CPU 90, loaded host).
   - To do:
     - score k = 0.003 (and 0.01) on all 25 mechanisms (`calib.py score runs/g1_12_def/<m> runs/g01_calib/refs/<m>.npz
       <bin> '{"method":"kencarp5","rtol":3e-11,"atol":3e-13}' <out>`);
     - time with repeats (median of 3) on a quiet pinned CPU against SDIRK4 at the defaults;
     - report. No default change without the owner.
2. **W4**: G3 combinatorial with ~200 starts for core and reference; a confidence interval on the convergence rates
   (is 6/20 vs 7/20 real?).
3. **G-09 Isensee**: which steady-state acceptance condition rejects it (derivative norm, positivity, eigenvalues),
   with values; what AMICI/PEtab do. Diagnosis only.
4. **G-08 Froehlich**: a bounded perf/callgrind profile; shares of RHS/tapes, Jacobian/sensitivities, linear
   algebra, trust region. Build nothing.
5. **G-03**: which Kennedy-Carpenter pair diffrax's KenCarp5 tableau is (2001 TM or 2019 APNUM); write it into
   SOLVER_GAPS section 5. Measure KenCarp5 with the PID preset against the I-controller on the G1 draws (as step 1).
   Then update PROGRESS and SOLVER_GAPS (section 1 measured column, section 5); commit on develop; don't push.

**SOLVER_GAPS "fix all" (owner 2026-12-31, decision 55: every fix opt-in, no defaults/gates/runs, main session, unit
tests only).** Done on develop, not pushed, none measured on a gate or workload:
G-01 options 2-3 (28d613a), G-02 (02d861f), G-03 (a5bc2c4, a60ea9e), G-05 (862c25e), G-06 (4c6646b), G-07
(508de69), G-08 (7f7f40b), G-10 (a336990, fa17870, ec26fca: tangent model, Hessian-vector products, second-order
adjoint), G-11 timed changes (e1a383b), G-12 (453497a), G-13 (48c655c), G-14 (f035d67), G-15 (79e3a50), G-16
(5f7c9a9), G-17 (ab0ae71 and later: polynomial and rational laws), G-18 mixed precision (single-precision block factors; GPU path not
done). G-04 partly (b32b073: Step/Dense outputs with per-lane control, lane by lane). G-11 delay(): forward mode via the
tangent model, plus `delay_history_control` (the cubic delay history was never error-controlled: 1.7e-6 off an exact
solution whatever rtol, measured on an invented DDE). Then (owner "fix the remaining", GPU via wgpu tested on CPU Vulkan, G-09 stays without runs): delay-model
Jacobians by tangent runs and the interpolated adjoint through delay(). GPU: opt-in `pkt-gpu` (wgpu, f32 explicit DP5, WGSL from the model), tested on llvmpipe only. G-04: Step/Dense in
the SIMD per-lane loop. G-09: diagnosed on Isensee (neutral states in a large block); opt-in `neutral_sets`, Isensee passes PB's rule
with it (one case). G-01: `Problem::evaluate_global` + `eval --global-error`. G-04: Rosenbrock in the SIMD
per-lane loop. G-11: general delay() forms and delayed outputs in the interpolated adjoint; the discrete adjoint through delay()
(Checkpoint::All, the history's nodes and the stops' times differentiated), across events too; backsolve refused by
design (owner). G-04 rest (multistep, state events, delay() in the SIMD per-lane loop): recorded and stopped (owner 2026-12-31), sized at 1-2 days in SOLVER_GAPS G-04. Next: release 0.1.0 queue.

**Paused work with handoffs**: web front end (`web2` 8332f20, phase 1 WIP, untested); #7 BioModels (worktree
`agent-a0da3a931e85a182a`, d5edfbf WIP; handoff in `.git/worktrees/agent-a0da3a931e85a182a/HANDOFF_BIOMODELS.md`).

## 2026-12-30: release 0.1.0 prep (owner decision 52; no subagents from this evening, owner)

- `.github/workflows/release.yml`: sdist + cp312-abi3 wheels for Linux x86-64/aarch64 (manylinux_2_28), macOS
  arm64/x86-64, Windows x86-64, each tested on its runner against the installed wheel; publishes (PyPI trusted
  publishing, `cargo publish --workspace`) only from a manual start with `publish`. A push to `release-check` builds
  and tests. Run 52822845166 (0618d4f): both Linux wheels built and tested; macOS and Windows pending.
- `cargo package --workspace --exclude pkt-capi --no-verify`: all 15 crates package; none carries `data/` files.
- README (GitHub, PyPI and crates.io page); one-line description and GitHub topics (owner); `pktcore` usage errors
  exit 2 instead of panicking.
- Running: the final gate rerun on 1ea5fca (gates-final-0.1.0 worktree). Paused with handoffs: web front end
  (`web2` 8332f20, phase 1 WIP, untested), #7 BioModels (worktree branch d5edfbf WIP; timings in its ignored
  runs/biomodels/, `.git/worktrees/agent-a0da3a931e85a182a/HANDOFF_BIOMODELS.md`).
- Open for 0.1.0: the gate results, the review (harness /code-review at high), the owner's go to publish and tag.

## 2026-12-30: web front end and panels, `pkt-app` (merged; owner decision 50 widens it)

- `pkt-app` (`pktbundle/1`, `schema/pktbundle-1.schema.json`), `web/index.html` + `web/app/`, `phoskintime_core.app`
  (`docs/APP.md`, including what of sbmlsim-web's run app is left out). No gate.
- `web/test/app.mjs` (headless Chromium, invented model): drawn values against `pktcore run`, largest difference
  2.2e-16; isolated server and coi-serviceworker.

## 2026-12-30: integration step 13 done; #12, #125, PB follow-ups merged (develop efd658c, pushed)

- **PhosKinTime's default backend is the core** (`core-replacement` f69afc27, pushed). The 47 core-forced failures
  were re-judged: 39 sbmlsim/roadrunner records now name their engine, 4 asserted the engine, 3 were the output-grid
  check (closed by `OutputMode::Step`, decision 48), 1 `log_det_F` (now -inf when F is singular). Suites on the wheel
  of e108413: default (core) 3390 passed, 0 failed, 114 skipped; sbmlsim forced: only the 3 default-dependent tests
  fail. `test_workers_exit_with_parent[spawn]` failed once under load (3/3 alone).
- **`OutputMode::Step`** (1999d3b): Runge-Kutta steps independent of the output times; outputs from side steps.
  Invented stiff model: shared times bit-identical across grids; error vs rtol 1e-12 at rtol 1e-8: step 6.3e-8,
  stop 5.3e-8.
- **#12** merged (032a591), **#125** merged on `core-replacement` (decisions 46, 49), **PB follow-ups** merged
  (ac85bd3): gate PB 30 pass / 7 fail of 37, still **fail**.
- Checks: develop ac85bd3 Rust 751 passed, 0 failed; Python 276 passed, 33 skipped.
- Release prep (efd658c): versions on internal dependencies, `docs/RELEASE.md`. Open: core CHANGELOG.md, the
  simulation default to KenCarp5.
- Running: #7 BioModels benchmark, web front end (pkt-app).

## 2026-12-30: gate PB rerun after the PEtab follow-ups

- Gate PB **fail** (GATES.md, `gates/results/pb.json`, core `776385a`): 37 cases, 37 read, 30 pass, 7 fail.
- Switch times of `piecewise` conditions that are expressions of constants are now stops (exact to 1e-12 on an
  invented model, all methods, sensitivities, adjoints); no jump term for the derivative with respect to the time.
- Open: Froehlich evaluation over an hour; Isensee pre-equilibration refused (neutral direction); Borghans,
  Crauste, Fiedler, Fujita need tighter than 1e-10 with KenCarp5; Giordano and Crauste reference at 1e-12 is off.
- `cargo tq` 743 passed, 0 failed, 8 ignored; python/tests 308 passed, 11 skipped.

## 2026-12-30: #11 PEtab benchmark collection, gate PB (branch of this entry, not merged)

- Gate PB **fail** (GATES.md, `gates/results/pb.json`): 37 cases, 16 read, 14 pass, 2 fail (Borghans as in R-PB;
  Giordano: absolute tolerance coarse for its small populations), 21 refused.
- Import fixes (11 -> 16 read): `<apply>` around a lone `<apply>`; `constant="false"` symbols nothing changes set by
  the tables; byte order mark; blank bounds of fixed parameters.
- Missing (refused): per-measurement observable / noise parameters; a condition value that names a parameter; a
  condition setting a species' initial value, an event-assigned or initial-assigned quantity; steady-state data
  (t = inf). Also open: `piecewise` switch times given by parameters are no breakpoints; the Python exporter refuses
  the SBML `layout` package the native reader reads.
- Fits and timings: not run.

## 2026-12-30: #8 batched sparse LU (branch of this entry, not merged)

- Scalar paths by share of samples (chronon; before): sparse LU solve 19% (152 states, largest block 61) and 24%
  (495 states, block 168); TRF dense (38% on cascade102) and the Jacobian sweep were AVX2 already; transcendentals
  at most 3%.
- `splu::SpLanes`: faer's bits, on by default for simplicial blocks (above `DENSE_MAX`);
  `batched_sparse_lu(false)` switches it off. Supernodal blocks and steady-state solves keep faer.
- blorn, one pinned CPU, median of 3 (load 4-11), invented problems, fit 1 start: 152 states 2.00 -> 1.58 s,
  495 states 3.47 -> 2.69 s (first run of 3: 3.45 -> 2.60), same cost and x; cascade24 (no sparse block)
  1.585 -> 1.603 s. Lane-batched simulation, 61-state block: W = 4 -16%, W = 8 -28%, W = 1 -3%, same bits.
- Dropped: an AVX2 instance of the Runge-Kutta step for W >= 4 (under 2% either way).

## 2026-12-30: #9 rest (branch of this entry, not merged)

Adjoint gradients accept steady-state and pre-equilibrated starts (implicit function theorem); forward sensitivities
under BDF take timed changes and start states; LSODA has forward sensitivities. Gate `rest_and_multistep_sens`
120/120 (GATES.md). cargo workspace and python/tests (299) pass on marvin. Still refused: forward sensitivities under
Radau5 and of a constant the pre-equilibration overrides.

## 2026-12-30: queue (owner decision 42)

Running: integration step 8; DE follow-ups (lanes); adjoints with events (#9); SBML writer and validator binding;
experiments + progress (done, awaiting a check of two python failures). Merged today: PEtab v1 -> v2 writer (PW pass).
With decision 43 (decision 47): control coefficients, thermodynamic/kinetic elasticity split, symbolic control coefficients, supply-demand scans; PhosKinTime after step 13: time-resolved response coefficients, futile-cycle diagnostics, drive vs occupancy split, supply-demand per phosphoform.
Then (decision 43, before the final gate rerun): sparse LU, Newton-Krylov, Adams, checkpointed adjoints; SSA, MCA, robust steady state, DAE and Radau5 sensitivities; GPU/WebGPU lanes, AOT codegen, sparsity + coloring, per-lane method switch.
Next core items (owner 2026-12-30, step 8 findings): sbmlsim's constant cost rows for fixed noise reported by the core (objective unchanged); DE members evaluated across threads (bit-identical, kept only if >=2% faster).
Queue, in order as slots free: fit progress callback; #3 DAE; #9 rest; failing gates; #5 SBML features; #8 SIMD and
sparse LU; integration steps 9-13; SED-ML + OMEX; #11 PEtab benchmarks; #7 BioModels; web front end and panels;
release preparation; last, the final gate rerun and a high-effort review.

## 2026-12-29: B9 E1 and E7 pass (fixed-order linear algebra, owner decision 22)

- Causes, measured: faer's SVD gives other bits natively than in wasm (conservation bases of `kinase_complex`; a
  59x59 R of the G4 fit: 6864 of 7021 values), and pkt-trf's portable kernels had no FMA. Now `pkt-linalg`'s one-sided
  Jacobi in `range_of` and pkt-trf's dense factorisation, and `mul_add` in the portable kernels.
- B9 pass, E1-E7 and N (`gates/results/b9_browser.json`); G1 default start pass 25/25
  (`gates/results/g1_random_fixed_linalg.json`), both on `7445a2c`.
- G4 fit (`tgfb_net_small_tf`, 1 thread, medians of interleaved runs): default 11.44 -> 11.55 s (+1.0%, 7 runs);
  non-default `--ptrf-structure dense` 12.25 -> 13.75 s (+12%, 5 runs).
- SciPy comparison 'underdetermined' is now decided by rounding, compared at 16 ulp in x (owner 2026-12-28).
- Not changed, not shown to differ: faer's sparse LU and QR paths, eigenvalues and inverse (steady acceptance), Laplace.

## 2026-12-28 evening: gate results on develop

Results re-read from `gates/results/` for the rows in GATES.md (verdicts are each file's own status field; rows with no
status field are `not run` as a whole, see below). Develop tip `e7c7ce1`; libm binaries `27e2406` (G1 default start),
`b0b99d1` (G1 steady, G2, G5), `f2da51e` (G2 commit), `196ac9d` (A2).

- **G1 default start, shared default**: pass, 25 of 25 mechanisms (`gates/results/g1_random_libm_shared.json`).
- **G1 steady floor** (marvin's run): pass, 25 of 25 (`gates/results/g1_random_steady_floor_libm_g5run.json`). The arthur
  run is kept; its methylation_chain reference timed out there, so it gives no verdict.
- **G1 steady plain**: fail, 2 of 25 mechanisms pass (`gates/results/g1_random_steady_libm.json`).
- **G2 order**: pass, 48 of 48 (`gates/results/g2_order_libm.json`). **G2 goldens**: fail, 77 pass / 2 fail / 36 outside
  scope (`gates/results/g2_goldens_libm.json`).
- **G5 robustness**: fail. The native builds fail their G1 default-start check; batch, failed lane, threads and seed,
  and failed solve pass; the wasm builds are not run (`gates/results/g5_robustness_libm.json`).
- **A2 wasm parity**: pass, worst 0.0 of the bound (`gates/results/a2_wasm_parity_libm.json`).
- **B9 browser**: E2 to E6 and N pass; E1 and E7 fail. Fix in progress: fixed-order linear algebra (owner decision 22)
  (`gates/results/b9_browser.json`).
- **SBML writer, all levels**: pass, all nine targets, 0 not passed (`gates/results/sbml_writer_levels.json`).
- **SBML readers L1, L2, L3**: N on the core engine; not run as a whole. L1: 13 libSBML reference failures and 1 model
  the core refuses. L2: 522 files the core refuses. L3: 237 files the core refuses (`gates/results/sbml_l1_reader.json`,
  `sbml_l2_reader.json`, `sbml_l3_reader.json`).
- **X3 fbc to cobra**: not run as a whole, not a pass: 4 equal, 369 known departures, 4 differing, 2 not run
  (`gates/results/x3_fbc_to_cobra.json`).
- **Owner decisions**: DECISIONS_PENDING.md has 24 owner decisions (numbered 1 to 24, all dated 2026-12-28).

## 2026-12-28: owner decisions 1, 3, 4 implemented

- Default step control is shared again; `per_lane` stays an option (tests and gates that need a set's own bits pass
  it). G1 default start rerun on the libm binary `27e2406`: **pass** 25/25 (`gates/results/g1_random_libm_shared.json`).
- The Laplace covariance is symmetrised in the core; `scales="sbmlsim"` uses the platform's math for sbmlsim's box.
- Tests: root workspace 646 passed, 0 failed; pkt-py 9 passed; Python 246 passed. Not run: `web/test/smoke.mjs`
  (runtime.js now chunks by sample list only with per-sample changes under shared control).

## 2026-12-28: B9 browser engine (merged)

- `web/`: vendored `coi-serviceworker`; test-only Playwright in `web/test`; `web/` and the Node runner are package
  data of the wheel (`phoskintime_core/_web`, links into the repository); fit in the browser
  (`runtime.instantiateProblem(json).fit`, one job per start).
- Gate `gates/b9_browser.py`: E2-E6 and N pass; E1 fails (kinase_complex rest states only) and E7 fails (fit, last
  bits), both put down to faer's run-time SIMD (inferred). Owner decision needed on both (GATES.md rows B9).
- Speed (2000 samples, 8 workers): native 3.1 s, Chromium 4.6 s, Node 5.0 s, Firefox 5.9 s (simd128).
- wasm size grew from about 4.2 MB to 7.8 MB with the fit (simd128).

## 2026-12-28 (later): gate results on develop

- **Merges since `4b3784c`** (develop `f91bcd5`): B3 batched scan (`333e8b3`); B4 code (`4f6c161`, gate not run);
  X3 converters (`d970b71`, rerun `d449881`); SBML levels gaps (`698f473`); renameSIds fix (`594cf4d`, with the
  rerun in `a6ce60b`); upstream SBML corrections checked against libSBML 5.22 (`a56c9ed`); R-PB rerun (`92e5491`).
- **Gate rows** (GATES.md, each with its result file): B3 e, g5 and cancel pass; B3 n fail (one sample, stacked).
  B4 not run (no result file on develop). X3 converters not run as a whole (unclassified differences; fbc to cobra
  stacked). SBML writer at all levels fail (79 model-target pairs refused for unit errors, stacked); X1 pass on the
  rerun with the validating writer. SBML reader L1 not run as a whole (13 libSBML test cases whose reference run
  failed), L2 and L3 pass on the files read; the reader N comparison uses libroadrunner (question stacked). R-PB:
  10 verified, 1 differs (Borghans, owner: stays), 26 not tested of 37.
- **Test totals on develop**: 631 passed, 0 failed (root workspace, run on `698f473`; develop has moved since).
- **Build speed (sccache)**: warm rebuild after wiping the target 578 s vs 730 s cold; all 118 compiles hit the
  cache. The `test-fast` profile is bit-identical but not faster; not adopted.
- **Open decisions**: 7 stacked for the owner and 1 provisional, all in DECISIONS_PENDING.md (B4 design-row rule,
  writer unit-error refusals, fbc to cobra departures, B3 n reference tolerance, reader N engine, G1 default start
  on per-lane step control, B8 tolerances and behaviour; provisional: `hypot` through libm).

## 2026-12-28 merges on develop (develop `d3ed9e1`)

- Checks: develop `f772cb6` passed 325 Rust and 167 Python tests. CI workflow disabled by the owner until release.
- **Part 3 rewrite** (`14d8908`): core/domain boundary (owner); domain crates depend on the core, never the reverse.
- **SBML every level and version** (`13ec72d`): readers L1v1-2 and L2v1-5 (L2 3769/3769, L1v2 226/226 at G1's rule;
  L3 hashes unchanged); writer to all 9 targets (820 models, 0 libSBML errors, 0 N failures; L3v2 default
  byte-identical); Infinity/NaN in problem documents; depth limits.
  - Gaps (GATES.md): L3 per-file N not run; L1v1 N not run; cross-version comparison only against L3; L2 0-D
    compartment refused with the wrong name.
- **Priors, one method** (`511c67b`): PEtab spec as petab 0.11; values 569/569; gradients 439 of 456 pass, 17 not
  tested. PhosKinTime fixtures bit-identical except nll by Σ ln Z. G2 goldens script updated with a self-check (G2 not
  rerun).
- **wasm simd128 at 4 and 8 lanes** (`eb4c6cf`): behind the off-by-default `simd128-wide` feature; bits equal to
  portable; A2 parity pass at 4 and 8 lanes; 1.79 % faster at 4 lanes, below the 2 % rule, so not default.
- **B1 `Model` and `simulate_batch`** (`cc5620d`): compile, simulate with y0, rhs/values/Jacobian; batch per lane
  bit for bit with one-lane runs. Gate pass on all four parts.
- **B7 Laplace, log density, batched density** (`4918ded`): `Problem.laplace(noise=exact|mean)`,
  `Problem.log_density` (lanes, threads; bit-equal to evaluate), LogDensity for zeus. Gates E, N and S pass on the
  branch; N against the independent implementation under the 2026-12-28 correlation-scale rule; the sbmlsim
  comparison stays fail with its cause. B7 N to be rerun on develop.
- **Bifurcation design** (`c02abaf`): `docs/BIFURCATION_DESIGN.md`; the same day the owner chose bifurcata-rs (MIT,
  derived code) as the one core crate.
- **`pkt-bif`** (`78f7da6`): bifurcata-rs adapted to the core (exact tape derivatives, conserved totals, events and
  hybrid cycles, JSON API, Python and CLI). Analytic gate pass 37/37. BifurcationKit gate fail: 9 pass, cat_fold
  point counts differ, cat_hopf not run (BifurcationKit stops). Owner: recorded as fail, no further reference tuning.
- **X3 validator** (`e891683`): 16000 documents agree with libSBML 5.22 (Test Suite 9306, libSBML validator tests
  6358, PEtab 40, fixtures 296); 1 fail (the recorded 10601 reproducer); 337 not run (packages, 2 libSBML crashes).
  XML entities expanded as expat does under its limit (owner), bounded at 13 MB; about 7x faster than libSBML.
- **R-PB rerun** (`d2de0c3`): AMICI gradients, libroadrunner-defect routing, priors judged; 8 verified, 3 differ,
  26 not tested of 37. The three differing problems are listed in the result file. Gate recorded as fail (GATES.md).
- **R1 report** (`3dee968`, `e382dcf`, `5e0c883`): `phoskintime_core.report` with LaTeX and Typst renderers in
  `pkt-report`; no bundled Typst compiler (an external Typst at run time, owner); a render that raises resets the
  renderer. Gate pass on all six checks under the owner's 2026-12-28 rules; first-rule results kept as fail.
- **rest_settle** (`f772cb6`, `e0c4d37`): `newton` the one method, with a Jacobian-free Krylov step (owner);
  `fixed_point` and `anderson` removed. Reference rule 296/296 within bound, 0 farther; timing grid faster than
  `fixed_point` in every row (median of 5). No G1 rerun on the new method is recorded yet.
- **Owner decisions recorded in ACCEPTANCE.md (2026-12-28)**: X3 known libSBML upstream differences pass only when
  cited (`docs/UPSTREAM_SBML_ISSUES.md`); libroadrunner defect cases judged against AMICI; SBO term hierarchy as a
  generated data file; Laplace comparison on the correlation scale; per-lane step control stays the default;
  codimension-2 refinement of the BifurcationKit reference (its fail stands).
- **Open after these merges**: B7 N rerun on develop; G1 rerun on `newton`; SBML gaps above; R-PB differing
  problems; BifurcationKit `cat_fold` and `cat_hopf`.

## G2: noise that varies with x, PEtab placeholders (2026-12-27, branch `g2-estimated-noise`, not merged)

- The 5 cases G2 order / goldens refused are loaded. Reference: PhosKinTime v0.7.4 exports `noise_sigma =
  "estimated"` as `noiseFormula exp(ln_sigma_<m>)` with `ln_sigma_<m>` estimated, normal prior
  (`exchange/petab.py` `noise_columns`, `_to_log_parameters`); its objective is Σ [ln σ + ½ ln 2π + r²/2] + the σ
  prior (`fit/noise.py`, `fit/objective_np.py` `prior_terms`); it fits through sbmlsim's least squares, whose
  likelihood rows are a data row and a scale row `sqrt(max(2 t + c, 0))` per measurement, `c = 100` (+ `max(0, -2 ln
  m)` for log; sbmlsim `fit/petab_v2/likelihood.py`). Multi-condition exports put per-condition fold-change scales /
  σ in `observableParameter<k>_<id>` / `noiseParameter<k>_<id>` (`exchange/petab_conditions.py`).
- Core (`crates/pkt-problem`): σ was already evaluated per row from the noise formula (nll and the data rows'
  Jacobian took it); now a noise that reads an estimated parameter, a state, a discrete variable or an
  initial-assignment / event target (through assignments) gives its measurements sbmlsim's scale rows, after the
  data rows and before the priors (`Problem::n_scale_rows`, `Eval::scale_cost`, `Eval::sigma`): least-squares cost
  = nll + a constant, so fits minimise the reference's objective. Problems without such noise: no scale rows, same
  residuals. `pkt-fit` `laplace` and the Python backend's sbmlsim surface refuse such problems by name.
- Importer: the refusals are gone; placeholders with one value in every row go into the formula, values per
  simulation condition become model constants set by the conditions; other forms refused by name.
- Gate scripts: the probe reports `sigma`, `scale_cost`, `n_scale_rows`; `g2_goldens.py` takes σ of a noise formula
  from the core and computes `breakdown.noise_prior` from the core's prior rows.
- Measured (`runs/g2n/`, commit `689c4f8`): G2 order **pass** 48/48 (was 43 + 5 refused); G2 goldens 77 pass, 2
  fail (the known sequential `rhs.json` Jacobian entry, 5.9e-6), 0 refused, 36 outside scope (was 72 / 2 / 5).
  The 4 likelihood-estimated goldens worst 1.0e-9, `two_conditions` 2.3e-10. `pktcore jaccheck` on two of the
  estimated golden problems (254 rows: 115 data, 115 scale, 24 prior): pass, worst 6.8e-7.
- Tests: `crates/pkt-fit/tests/estimated_noise.rs` (6: rows by hand, cost − nll constant, every row vs central
  differences at KenCarp5 / SDIRK4 / BDF, ptrf and TRF fits at a stationary point of nll, Laplace refused, fixed
  noise without rows; 3 mutations each killed), `python/tests/test_petab_import.py` (8), a backend test. Python
  suite 105 passed (ref env + the module built with `--features extension-module`), pkt-py 6 passed.

## W3: wide JIT value cache (2026-12-27, branch `w3-jit-regs`, not merged)

`jit_wide.rs` keeps values in ymm4-15 between tape instructions (next-use replacement, per group of 4 lanes;
calls store what they need and clear it) and leaves unstored the private temporaries of the tangent tapes
(`Tape::with_private` / `Builder::finish_private`: the jvp builders' temporaries, checked written once and read
only after; `jit_compile` drops any another tape touches). Same operations, order and operand bits; only memory
traffic changes. G4 tf fit, `--threads 1`, CPU 13, forced-alignment binaries, 5 interleaved runs:
develop 77ce08f median 13.471 s -> 12.547 s (**-6.9%**); second session 13.434 -> 12.574 (-6.4%, with a Copy
tweak since reverted: no separate gain); cache alone, no private temporaries: 13.057 (-2.8%). Bits: `starts[i].x`,
`cost`, `jacobian_evals`, `residual_evals` identical on tf, k1s10, k1, k1_combinatorial (`--threads 4`) and on
every timed tf run. Tests: `cargo test --release -p pkt-kernels -p pkt-sim` (with and without the jit
features), `PKTCORE_JIT=0 cargo test --release -p pkt-sim`; new heavy-reuse tape test fails under 4 of 5
mutations (the fifth, no operand pre-pin, is equivalent since evictions store what the instruction reads).

## Fit speed (2026-12-25)

k1s10 fit, starts 0 and 13, one thread, pinned, same bits throughout (run baselines and fit identical apart from
timings): 6.04 s -> 5.59 (Jacobian from the residual's forward run) -> 4.60 (faer's thin SVD in basin's TRF) -> 4.39
(stage sums in registers, stiffly accurate S) -> **2.71 (shared lanes, `563d413`) -> 2.25 (8 lanes, `c54698c`)**.
- Shared lanes: constants whose sensitivity directions never meet (disjoint register-level supports:
  `Compiled::direction_supports`, the closure through every tangent tape, block solves, events and the initial /
  rest tapes) share one SIMD lane; each output goes to the constant whose support holds it. 7 colours for 61
  parameters on the k1s10 family (1 sweep instead of 4), 9 for 132 on the k1 family (1 instead of 9): the
  output-row lower bound. Jacobian 62.2M -> 36.7M instructions; real k1 Jacobians 245 -> 71 ms. Bit-identical to a
  lane per constant on every real k1s10 / k1 problem (4 points each) and in `tests/shared_lanes.rs`. Review: a
  non-finite derivative (0 * inf) breaks the exact-zero argument, so a shared lane with one runs again with a lane
  per constant (`tests/shared_lanes.rs` fails without it).
- `Problem::jacobian_width`: 8 lanes when the colours fit (k1s10: 5.5 vs 7.0 ms per Jacobian), else 16 (k1: equal).
- Own trust-region solver `crates/pkt-trf` (owner request 2026-12-25; `ff92bf6`, `12e10c9`, `ed7018a`, review fixes
  after): SciPy 1.18.1's `least_squares(method="trf", tr_solver="exact")` ported decision by decision (bounded and
  unbounded), its linear algebra a staircase Householder QR of the augmented Jacobian applied to f on the fly (no Q,
  no U), then faer's SVD of the n x n R; AVX2 + FMA kernels behind runtime detection, portable for wasm32. Against
  SciPy on 22 invented cases (`tools/gen_trf_refs.py`): status, nfev, njev, iterations and active set equal on the 18
  determined ones, every iterate's cost within 1.7e-14; the 4 rank-deficient ones are decided by rounding (SciPy
  disagrees with itself on permuted rows). A review fuzzed 3000 more: no decision differs. Factorisation on the real
  Jacobians 1.54x (k1s10) and 1.56x (k1) faster than faer's thin SVD of J_aug. `--optimizer ptrf` on the k1s10 fit
  (starts 0, 13; after shared lanes): 2.04-2.19 s vs basin TRF 2.26-2.47 s, the same optimum to 1e-12. The fit
  default since the owner decision of 2026-12-25 (basin's TRF and the others by `--optimizer`). G3 with it (2026-12-25, `gates/results/g3_fit_ptrf.json`) passes 7 of the 8 data sets and fails
  k1_combinatorial on the rate by one start (6/20 vs 7/20: start 13 ends at the second optimum, basin's TRF at the
  best); the owner accepts that for the default. The same G3 with basin's TRF on
  that binary (`715e416`): all 160 fits bit-identical to `868a72c`'s (before shared lanes), all pass. Phase 2: a
  block-angular QR on the Jacobian's exact zeros (per-protein factorisations, one per lane) and the secular
  equation from structured factorisations instead of the SVD of R.
- pkt-trf phase 2 (on develop `54ff4da..466dfc9`, review fixes `caee391`; `Options::structure` Auto (default) / Dense /
  Forced; pkt-fit `FitOptions::ptrf_structure`, `pktcore fit --ptrf-structure`): a block-angular `J_aug` (blocks
  and global columns from the exact zeros of J, global columns chosen by a flop estimate, cached per sparsity
  pattern) is factored by a Householder QR per block and of the global rows, a one-sided Jacobi SVD per block
  triangle (4 blocks per AVX2 batch; portable for wasm32; batched = alone and AVX2 = fused portable, bit for bit),
  and SciPy's subproblem on that structure (an `n_g x n_g` Schur complement per alpha); used only when full rank is
  certain from rigorous singular-value bounds, else that iteration is dense, bit for bit as before (22 SciPy
  fixtures unchanged). Structured vs dense: 15560 + 4720 subproblems (p, alpha within a priori tolerances,
  n_iter equal), 80 whole runs and a 3000-problem fuzz with equal status / nfev / njev / iterations / active set,
  cost within 4.5e-14. Factor + one subproblem, one thread, pinned, median: k1s10 1.076 -> 0.090 ms (11.9x),
  k1 6.799 -> 0.275 ms (24.7x); synthetic blocks of 6, m = 4n, 1 / 8 global: n 200 20.7 / 21.5 -> 0.45 / 0.77 ms,
  n 500 238 / 271 -> 1.77 / 2.60 ms, n 1000 2209 / 2262 -> 5.50 / 7.18 ms, n 1500 7155 / 9210 -> 11.1 / 13.4 ms.
  k1s10 fit (`--optimizer ptrf`, starts 0, 13, 3 runs each, a loaded machine): auto 1.740-1.767 s vs dense
  2.087-2.099 s, all factorisations structured; start 0 the same 132 iterations, cost within 2.9e-15; start 13
  106 vs 118 iterations (rounding-level trajectory differences: dense with portable kernels takes 107), cost
  within 1.7e-14. Dense gives the same bits as `98e37b8` on this fit (x, cost, counts) and the same dense factor
  time (k1s10 1.06 ms, k1 6.73 ms); its fit wall time is 3% higher (median of 5 interleaved runs 2.094 vs 2.033 s;
  auto 1.746 s) with instructions +0.06% (callgrind, 30 evaluations): not explained, the factorisation is not it.
  k1: no sbmlsim runs folder under `runs/g2`, not run.
- G2 order and goldens (`b20b00f..5799460`, merge `9d8c421`; review: refused is not a pass, no false-pass paths):
  order **fail** (43 pass, 5 refused), goldens **fail** (69 pass, 5 fail, 5 refused, 36 outside scope); details in
  GATES.md. To pass: the core loads noise that depends on estimated parameters and placeholder noise / observable
  parameters; the 5 golden fails need an owner decision on the reference side (regenerated goldens or PhosKinTime's
  prior-term inconsistency), the tolerance stays.
- Wide-tape code (2026-12-25, after the JIT): AVX2 machine code for every tape at 8 and 16 lanes, written directly
  (`crates/pkt-kernels/src/jit_wide.rs`; Cranelift's x86-64 backend has 128-bit vectors only), placed in a
  Cranelift module. The AVX2 interpreter's own instructions per group of four lanes (vmovupd, vadd/sub/mul/divpd
  with the same operand order, xor/and masks, vcmppd with the same predicates, vblendvpd for Min/Max/Select);
  the rest through the interpreter on that one instruction. Measured op mix of the k1s10 fit's 8-lane tapes:
  Copy 23%, Mul 22%, Sub 16%, Add 11%, Geq 11%, Select 11%, Div 6%, the rest < 1%. Same bits as the interpreter:
  638 random tapes at 8 and 16 lanes, 1,042,296 register values (344,379 NaN) bit for bit; all 20 k1s10 starts
  identical with trf, ptrf and `PKTCORE_JIT=0`. Callgrind start 0 (ptrf): 3,729.9M -> 3,342.4M Ir (-10.4%);
  pinned starts 0,13 median of 5: 1.355 -> 1.281 s (-5.4%). Code: k1s10 578 KB in 2.0 ms, k1 1.2 MB in 4.1 ms
  (`examples/jit_stats.rs`). Before it (`b119a62`): one register check per broadcast / JIT call, 3,858.0M ->
  3,729.9M (-3.3%; `Iterator::max` did not vectorise and first made it worse, +0.6%).
- After the wide code (2026-12-25), same bits on every step (20 k1s10 starts with trf and ptrf, 8 k1 saturation
  starts), callgrind start 0 (ptrf) and pinned starts 0,13 (median of 5):
  - `7872cda` Newton start and sweep stage sums: the predictor's nonzero terms (stage, g p) once per stage, the
    Newton residual / update loops zipped (no index checks), the sensitivity stage sums per state with the sum in
    registers. 3,342.4M -> 3,170.0M; 1.282 -> 1.240 s.
  - `316e12c` native one-lane Cranelift code for the comparisons, And/Or/Xor/Not, Select, Min, Max, Abs, Sign
    (fcmp + select, `apply`'s results; the shims also reset the register forwarding). 3,170.0M -> 3,116.9M; 1.244
    -> 1.223 s. With the tests the wide-code review asked for (it found the code sound and bit-identical):
    several wide tapes in one module run from threads, specials at 8 lanes, every op aliased, the switches after
    compiling (`tests/jit_switch.rs`).
  - `972b819` one-lane LU solve inlined for blocks of 1 and 2 states (the fit models' sizes: k1s10 10 + 10, k1
    21 + 18 + three of 3-4), the pivot checked on the float. 3,116.9M -> 3,034.4M; 1.223 -> 1.182 s.
  - `aa2b92a` one-lane LU factor and the broadcast solve (`lu_solve_bcast`) inlined for 1 and 2 states.
    3,034.4M -> 2,955.9M; 1.190 -> 1.179 s.
  - `212ab2f` an implicit stage's Newton per block (`stage_block::<W, N>`) with the size a constant for dense blocks
    of 1 and 2 states. 2,955.9M -> 2,832.0M; 1.176 -> 1.156 s.
  - `f41bc4f` ShiftLu's dense factor / broadcast solve inline (sparse paths out of line). 2,832.0M -> 2,784.4M;
    1.148 -> 1.140 s (loaded machine).
  - `bec6d17` eval_at as one concatenated tape (time tape, every block's value and post tapes; 41 calls -> 1).
    2,784.4M -> 2,753.4M; 1.134 -> 1.120 s.
  Since the wide code: 3,342.4M -> 2,753.4M (-17.6%); since before it 3,729.9M (-26.2%); wall 1.355 -> 1.120 s.
  - `17e5216` runs reuse finished runs' work buffers (Compiled's pool, `take_work`); safe because nothing reads a
    buffer entry before writing it (NaN-filled buffers: all tests and fits identical; `tests/work_poison.rs`).
    2,753.2M -> 2,689.4M Ir (-2.3%); wall not measured on an idle machine (load 43-49).
  - `2e9e05c` output tangents and the lane Jacobian in flat buffers (`FlatJacobian`, `jacobian_flat_from`; the
    nested results kept as conversions): ~850 allocations per Jacobian gone, the colour gather a plain loop.
    2,689.4M -> 2,577.3M Ir (-4.2%); max RSS 12.7 -> 11.8 MB; pinned 1.111 -> 1.074 s (load 14).
  - `a5e6e0c` the small LU solves skip the last row's pivot (always that row), `jit::enabled` takes the "on"
    state with one comparison, `lanes::run_unchecked` with one register-file check per Newton block
    (`stage_block`). 2,577.3M -> 2,524.6M Ir (-2.0%); 68 starts identical (ptrf, trf, JIT=0, k1 saturation);
    pinned fastest 1.075 -> 1.062 s (load 12-15). Harness review (high): no important findings.
  - The G5 merge's `PKTCORE_PORTABLE` check put two loads in `has_avx2` (not inlined): 2,524.6M -> 2,535.7M Ir
    on merged develop (measured in its own target dir: a target dir shared with a worktree gives the worktree's
    binary). `20522f5` Work.k flat (stage l, state i at l * n_states + i): 2,535.7M -> 2,502.7M; `ed860db`
    has_avx2 one load of a cached answer, inlined: -> 2,481.8M (-2.1% for both). 88 starts identical (ptrf, trf,
    JIT=0, PORTABLE=1, k1 saturation). Harness review (high): one important finding, fixed in the next commit
    (another thread's first query could cache an answer of the old switch just after a `force_portable`; now
    the cache is written only over 0 or by `force_portable` itself; 2,481.6M Ir, bits unchanged).
  - `8f29898` no zero fill of buffers written in full (the lane Jacobian's `d`, the residual Jacobian's
    measurement rows): 2,481.6M -> 2,446.2M Ir (memset 56.4M -> 12.0M). `7eadac5` the sweep's J x dr update as
    one array per entry (8 scalar multiply-adds -> 2 + 2 AVX2): -> 2,397.1M. `a511865` the per-stage copy checks
    its register list once per sweep: -> 2,388.2M. Harness review (high) of the three: one important finding (the
    bound in usize could wrap to 0 for register u32::MAX on wasm32), fixed in `663ddb7` (u64; test
    `broadcast_regs.rs`). 88 starts identical after each.
  - The per-stage register copy of the broadcast sweep (`tangent_reads_stage`) copied 675 registers at k1s10, 604
    of them temporaries the stage's tangent tapes write before reading. Read-only analysis by subagents (Newton
    loop, sweep, allocations, the copy) found it; the copy now leaves those out (394 registers; written as 71 in
    `48fe07e` and here, a miscount, corrected 2026-12-26: 71 was the analysis's count, the code kept 323 more, see
    the entry below), the poison hook
    makes them NaN per stage and `stage_tangents.rs` (now also at W = 8) fails when a needed register is dropped
    (checked by two mutations: copy nothing; drop every 7th). 2,388.2M -> 2,314.1M Ir (-3.1%); pinned 1.036 ->
    0.983 s (fastest of 5, load ~5-6). 88 starts identical.
  - From the same analysis, one commit each, 88 starts identical after each (k1s10 start 0, Ir): `04c42ae` pins
    every method's bits first (golden_bits: 23 methods, 1 and 4 lanes, adaptive and constant steps;
    mutation-checked); `4e336bb` the one-lane Runge-Kutta stage sums with the stages outside the states
    (vectorises over states): 2,314.1M -> 2,197.9M (-5.0%); `02e93fc` the error sums the same way (Work.ee):
    -> 2,182.2M; `36c99fd` ShiftLu factor / broadcast solve always inline into the AVX2 sweep (no FMA added):
    -> 2,158.4M; `08e2d32` the stage derivative and stage_save over zipped slices: -> 2,131.2M; `b5a4ff6` the
    sweep's dk row and new-S flag per stage: -> 2,116.1M; `04994f3` pkt-trf's structure scan tests zero chunks
    first, all_finite vectorises (tests detect_nonfinite.rs, all_finite unit test): -> 2,091.6M; the lane
    colourings and not-own lists kept per model (LanePlans, the last 8 keys; test lane_plans.rs, mutation-checked):
    -> 2,035.4M. Together 2,388.2M -> 2,035.4M (-14.8%); pinned 1.036 -> 0.924 s (fastest of 5, load 3-6, not
    idle).
  - Tried and reverted (bits identical, slower): the sweep's dr sum with the stages outside the states (+1.6% Ir
    at W = 8: the lane loop already vectorises and keeps the sum in registers); the lane Jacobian written in one
    pass with the not-own mask (-0.3% Ir but +2% pinned wall time, branch and branch-free; possibly layout);
    the sweep's tangent and Jacobian tapes with their run decision taken once per sweep (a `lanes::Runner` per
    block, the register file checked once): -0.8% Ir but +1.8% pinned wall time (9 runs each, every one slower; +1.3% between builds with
    forced code alignment, 7 runs each, so not a layout effect).
  - `2088629` pins the implicit stages' Newton paths first (newton_paths.rs: 4 invented models x 7 methods x 5
    option sets at 1 and 4 lanes; every path of the 1- and 2-state blocks taken, counted with temporary counters:
    convergence by tolerance and by contraction rate, new factors after slow convergence, fresh factors too slow,
    a non-finite lane on old and on fresh factors, the exact linear solve, the step-size reset; mutation-checked).
    The next commit gives the dense 1- and 2-state blocks their own Newton (`stage_block_dense`): values and
    corrections in local arrays, the stage start read once, the register file and factors bound once per set of
    factors (they were reloaded from `Work` after every block evaluation). One-state iteration 109 -> 59
    instructions, two-state 168 -> 106. 2,035.4M -> 1,940.5M Ir (-4.7%); pinned median 0.931 -> 0.898 s (5 runs
    each, load ~3). 88 starts identical; newton_paths and golden_bits unchanged.
  - The per-stage copy kept 394 registers at k1s10, not 71: 323 (4170-4492) are temporaries of `const_jvp` and
    `time_jvp`, which a stage's tangent sequence never reads (the analysis subtracted the sequence's temporaries
    from every tangent read instead of keeping what the sequence reads). Now copied: the run's own values (time,
    states, discrete variables; a first version dropped a discrete variable the sequence does not read and the
    poison test caught it, model seed 13) and what the sequence reads before writing: 71. stage_tangents poisons
    the rest per stage (150 random models pass; dropping every 7th copied register fails both tests).
    1,940.5M -> 1,854.8M Ir (-4.4%); pinned median 0.895 -> 0.829 s (-7.4%: 20 KB less written per stage).
    88 starts identical.
  - An implicit stage's Newton start for every state at once (Work.yp: the stage start plus the predictor's
    terms, each state's in the predictor's order, a contiguous loop over the states) instead of per state inside
    each block: 1,854.8M -> 1,841.4M Ir (-0.7%); pinned median 0.829 -> 0.825 s (within noise). 88 starts
    identical; newton_paths, golden_bits and work_poison (yp poisoned too) unchanged.
  - The forward record flat (`SimResult::step_stages` one Vec, `(stages + 1) * n_states` entries a step, instead of
    a clone of the stage buffer per accepted step), the sweep's recorded states moved into its map instead of
    cloned, the one-lane run's end state broadcast only when an event is due: 1,841.4M -> 1,814.1M Ir (-1.5%);
    pinned median 0.826 -> 0.804 s (5 runs each; between builds with forced code alignment 1.013 -> 0.988 s, 7 runs).
    88 starts identical. Both event branches reached by the FD and bit tests (checked with a panic per branch);
    reading the first stage instead of the end state fails `forward_sensitivities_with_events`.
  - With the BDF forward sensitivities (2026-12-26), on the Runge-Kutta fit (k1s10 start 0, against the flat record
    rebuilt, `pktcore-v20`): the record is allocated at the last recorded run's length (`Work::rec_cap`) instead of
    grown, so it no longer depends on where realloc finds room: memcpy 33.9M -> 26.8M Ir. Before that hint the
    extra instructions of the BDF builds went up and down with unrelated edits (+3.0M .. +24M Ir: realloc copies
    and the inlined sweep's code); the sweep's Runge-Kutta copy has no BDF code (`seeded_body::<W, MS>`). Final:
    1,812.8M -> 1,807.3M Ir (-0.3%; callgrind totals of one binary moved 1.3M between two runs), branch
    mispredictions -4%, the same instruction-cache misses, page faults and RSS; pinned wall time **+0.7%** (median
    0.806 -> 0.812 s, 5 runs each; +0.6% between builds with forced code alignment, 9 runs each). The simulated L1
    data misses are 4-7% higher, in the JIT tapes and the sweep (+3.1M and +2.0M): the same code and loads on
    buffers placed differently. Candidate: fix the offsets of the sweep's hot buffers (register file, tangent
    registers, stage tangents) against each other instead of leaving them to the allocator.
  - `9982a07` (G5 failed-solve finding): a start whose final point cannot be evaluated, or has a non-finite cost,
    is `failed` whatever the optimizer reported (BLM called such a start converged). Test failed_start.rs (all
    five optimizers); no fit changes (88 starts identical, the same statuses). G5 stays fail.
  - Review of 7872cda..f41bc4f (2026-12-25): no high or medium finding; bits and every new unsafe precondition
    verified. Its low points done in `cd3cd26` (N bound of the small LU, JIT doc and dead shims, `lanes::runs_code`
    tested by `jit_switch`, MAX_PRED pinned, factor_dense assert; Ir unchanged) and `03ab33a` (golden bit hashes,
    12 cases, equal at 945dd55 and now; mutation-checked: the broadcast solve's and the small factors' last bits
    are seen, the Newton corrections' last bits round away). A review of the six
  commits is running. Left: `Work<8>` per Jacobian zeroes its buffers (~1.5%); the sweep's jac x dr loop
  (51M), its per-stage register broadcast (55M); `run`'s per-call checks (~65M over ~9M tape calls);
  `eval_at::<1>` (104M) and `seed_tan_stage::<8>` (63M) per stage.
- Cranelift JIT of the one-lane tapes (issue #10; `d9b8bca..8bfec60`, merge `04dfce4`, follow-ups `036a0e3`): cargo
  feature `jit` (pkt-kernels, forwarded by pkt-sim, phoskintime-core, pkt-cli; x86-64; default for pkt-cli's binaries,
  owner 2026-12-25, the library crates opt in; outputs record `"jit"`),
  `PKTCORE_JIT=0` / `jit::set_enabled(false)` switch it off. A `Tape` carries its native code; every one-lane
  primal tape of a model (start, constant, time, rates, flux, rest; each block's value, Jacobian and post tapes;
  event tapes) is compiled into one module when the model is compiled; the tangent and adjoint tapes (8 lanes)
  stay on the AVX2 interpreter. Add/Sub/Mul/Div/Neg/Copy native (no FMA), every other operation through the
  interpreter's own `apply`; every destination stored; values forwarded within 12 instructions. Bit for bit the
  interpreter: 1542 random tapes (every op, NaN payloads, ±0, ±inf, subnormals, aliasing, up to 50k
  instructions), 60 random invented models (413 simulations over 7 methods, 236 lane Jacobians, recorded runs,
  pre-equilibrations, per-lane sensitivities, adjoints), a review's 150,000 aliasing tapes with NaN payloads; the
  k1s10 fit's 20 starts identical with trf and ptrf. Callgrind k1s10 start 0 (ptrf): 4,443.6M -> 3,858.0M
  (-13.2%, compile included); pinned starts 0,13 median of 5: 1.645 -> 1.405 s (-14.6%). Compile adds 11 ms to a
  k1s10 load (67 tapes, 48 KB of code), 23 ms to k1 (133 tapes). Review fixes in `036a0e3` (see the commit), and
  the interpreter's safe entry points now check the register file (they read out of bounds on a malformed tape
  before; no caller did). Not done: the 8-lane tapes (Cranelift has 128-bit vectors only), Min/Max/Select natively
  (`s_max` alone is 1.2% of instructions through its shim).
- pkt-trf coverage (`44a39d3`, `9c0c720`): tests for blocks of every size up to `MAX_BLOCK` (64) and above, AVX2
  batch boundaries, and a fuzz of the fallbacks (900 degenerate runs equal to dense bit for bit, 4964 fallen-back
  factorisations; non-finite Jacobians; near-duplicate columns; structure lost mid-run); 38 tests pass. Bug found
  and fixed: the dense path's faer SVD of R does not rescale, so Jacobians with entries above about 1e154 failed
  (`NoConvergence`) and near 1e-200 gave wrong singular values; R is now scaled by a power of two when its largest
  entry is outside 2^-400..2^400 (unchanged inside: all 20 k1s10 starts identical, structure auto and dense).
- Sensitivities, same bits (`b4c3e23`): the tape at one lane on plain f64 (`eval1`), the one-lane LU on plain f64
  (`lu_factor1` / `lu_solve1`, bit for bit `lu_factor_lanes::<1>` on 400 matrices), the broadcast sensitivities
  copying per stage only the primal registers a stage can write (of 829 the tangent tapes read; a debug assertion
  checks the rest every stage), the flattened `dk`. Callgrind Ir, k1s10 `--only 0 --optimizer ptrf`: 5,707.9M ->
  5,272.6M (-7.6%); all 20 starts bit-identical with trf and ptrf; pinned starts 0,13 median 2.045 -> 2.012 s.
  With phase 2 (structured factorisation): 4,669.8M (`AugFactor::factor` 681M -> 79M). G3 with `--optimizer ptrf`
  (Auto) at `caee391`: the same verdict as the dense path, 7 of 8 (k1_combinatorial's start 13, the rate 6/20 vs
  7/20); summed per-start fit time k1 41.9 s vs 54.8 s dense ptrf vs 64.9 s basin TRF (16 threads, indicative).
  Sensitivities compiled for AVX2 behind runtime detection (`f9f0644`): 4,601.1M. The one-lane LU unrolled for
  blocks up to 8 and the per-stage register copy inlined into the AVX2 code (`d0dc374`): 4,441.1M; all 20 starts
  bit-identical with trf and ptrf; pinned starts 0,13 median 1.665 -> 1.632 s. What is left: the tape interpreter
  at one lane (`eval1`, its op dispatch about 7% of instructions), the primal Newton loop's bookkeeping, the
  tangent tapes at 8 lanes; allocation about 3%.
- globax (owner's JAX library, Apache-2.0, read at `1178d88`): no residual / Jacobian solver, so nothing replaces
  TRF. Taken (2026-12-25), each additive (no existing result changes):
  - distinct multistart optima (`pkt_fit::optima`, `cf56bc8`; `optima` / `unconverged_starts` in `pktcore fit`):
    a start joins the first optimum whose lowest start it matches in cost (1e-6 rel) and position (1e-3 e-folds);
    equal cost at a different point is marked `same_cost_as`. k1s10 20 starts: 1 optimum; k1: 3 (9 / 9 / 2 starts,
    gaps 1.6e-4 and 8.1e-4);
  - profile diagnostics (`10e85cc`): per point the jump from the previous point, the error of the linear predictor
    (a branch jump above `jump_tolerance`, which starts a new branch), the refits in agreement (one with restarts:
    unresolved); an opt-in predictor start (off by default: PhosKinTime's walk has none);
  - Laplace on the free block (`3ee094f`): the rank analysis with the at-bound parameters held,
    `Laplace::free_determined()`.
  Not to take: its quasi-random starts (all on one curve in high dimension), its L-BFGS / Newton-Krylov / Anderson
  stopping and step rules, branch-and-bound.

## Handoff (2026-12-25, paused by the owner)

Branch `develop`, pushed to `origin/develop` at this commit. Everything below is on develop unless marked.

Done today (details in "Fit speed" above and the commits):
- Fit default `ptrf` (owner, final): G3 7 of 8 accepted for it; every optimizer / method combination selectable.
- Speed: one-lane LU unrolled + AVX2 register copy (`d0dc374`); Cranelift JIT of the one-lane tapes (merge
  `04dfce4`, `036a0e3`): k1s10 starts 0,13 pinned median 1.645 -> 1.405 s, same bits on all 20 starts with trf and
  ptrf. **The JIT is a default feature of pkt-cli** (owner 2026-12-25); `PKTCORE_JIT=0` or
  `--no-default-features` without it; fit / run outputs record `"jit"`. Library crates opt in (`--features jit`).
- pkt-trf coverage + dense-SVD rescaling (`44a39d3`, `9c0c720`); solver options checked for every method
  (`13f4819`, `036a0e3`); the interpreter's safe tape entry points now check the register file.
- G2 order and goldens: both **fail** (merge `9d8c421`, GATES.md). Owner amendment for the goldens' reference
  (`64ad2ed`, ACCEPTANCE.md 2026-12-25), written before any rerun.

Next, in order:
1. Done 2026-12-25 (merge `591a0b7`): G2 goldens against v0.7.4 rerun: **fail**, 72 pass, 2 fail (the sequential
   rhs-Jacobian entry, which v0.7.4's own Jacobian reproduces; a central difference sides with the core), 5 refused;
   two review rounds, no false pass. Open: an owner decision on the rhs-Jacobian reference if wanted (the amendment
   says v0.7.4's derivative code); the refused noise forms for G2 order.
2. Done 2026-12-26 (merge `d694bb4`): **PyO3 bindings** (`crates/pkt-py`, own workspace; `python/phoskintime_core`:
   `backend.py` reproduces the sbmlsim 0.84.0 / sbmlsim-core 0.99.0 calls PhosKinTime makes). Seven custom review
   rounds, then the harness review (high): two important findings fixed with failing-first tests (`05fa7ab`);
   attribution notes (`bc755be`; their rows now in docs/LICENCES.md's adapted-from table). After the merge, in the
   main checkout: maturin build, pytest 95 passed with the JIT on and 95 with `PKTCORE_JIT=0` (jsonschema
   installed, the `test` extra); without jsonschema 93 passed, 2 failed (the two tests import it; the backend's
   fallback works as documented); pkt-py cargo test 6 passed, clippy `-D warnings` clean, `cargo deny check
   licenses` ok (pkt-py and the workspace).
2b. G5 (merge `d72e567` of the work so far; the agent's worktree `.claude/worktrees/agent-a5d1e5fca39f8241e` goes on):
   `PKTCORE_PORTABLE=1` (scalar native build), `gates/g5_robustness.py` and ACCEPTANCE's G5 protocol (2026-12-25,
   before any measurement, no tolerance changed). Run in tmux `g5` since 2026-12-25 22:19 under `runs/g5/`; its G1
   steady parts still run (2026-12-26 01:45: 15 of 25 mechanisms, on methylation_chain). G5 stays **not run** until
   the run ends and its result file is written; the two wasm builds have no host, so G5 cannot pass yet.
3. Then (G4, G5 and CI done since, 2026-12-26): docs pass; batched lane errors' real failure time (SimResult API); LSODA
   Adams-mode failure at rtol 1e-11 (invented model); native Max/Min/Select in the JIT (`s_max` 1.2%); SBML
   reader (#1), gradient gaps (#9), SIMD gaps (#8); the simulation default flips to KenCarp5 before release.

Measuring: callgrind of `pktcore fit runs/problems/tgfb_net_small_k1s10.problem.json --sbmlsim-runs
runs/g2/ref_tgfb_net_small_k1s10-v0.7.4/optimization/sbmlsim_runs --threads 1 --only 0` (3,858.0M Ir with the
JIT, 4,443.6M without); pinned `taskset -c 40 ... --only 0,13`, 5 interleaved runs, median. Bit identity: all 20
starts vs a saved run (x, cost, iterations, status; ignore timings, isa, threads, jit).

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
  - strongly-connected-component blocks, SDIRK4 (5 stages, L-stable), worst-lane error control, time events, breakpoints;
  - factors of I - g J kept across steps (CVODE-style), faer sparse LU per lane above 16 states.
  - All 25 exported models load and simulate (`cargo run --release --example inspect -- runs/export_examples/*/core/model.core.json`).
  - Measured (8 identical parameter sets, distributive, 8 proteins): W=8 AVX2 45.9 ms, W=4 66.7 ms, scalar 195 ms.
    Interpreter dispatch (~4-10 ns/instruction) dominates, so more lanes per instruction is the lever; AVX2 vs
    SSE2 matters only for compare/select/min/max.

- G1 conformance (4 families x 8 scenarios): pass, worst 1.3e-8 at the 1e-10 reference; rerun at the amended 1e-12
  reference (2026-12-24): pass, worst 4.6e-9 relative of the largest value (`gates/results/g1_conformance.json`).
- Steady-state start (`steady_state_all`) in the core (`steady.rs`): block-wise pseudo-transient continuation,
  PhosKinTime's acceptance rule, max |f| <= 1e-12 reached.
- Methods (`rk.rs`, `multistep.rs`, `lsoda.rs`), all on the lane/block machinery: SDIRK4 (default), diffrax's
  Euler, Heun, Midpoint, Ralston, Bosh3, Tsit5, Dopri5, Dopri8, ImplicitEuler, Kvaerno3/4/5, KenCarp3/4/5, Sil3;
  SciPy's RK23, RK45, DOP853, Radau, BDF, LSODA (re-implemented). Controllers: diffrax PID, SciPy I, classic I,
  constant. Tests: Butcher order conditions to order 8 (b and embedded), observed orders, ROBER for every
  implicit method, LSODE coefficients; the generic SDIRK4 step is bit-identical to the original one.
- Gradients (`adjoint.rs`, `sens.rs`, reverse/forward-mode tapes in `tape.rs`), all on the lanes:
  - discrete adjoint of every RK method (explicit and DIRK; implicit stages by transposed block solves in reverse
    topological order) with checkpoints: every step, every K-th step, recursive bisection (O(log N) states);
  - interpolated continuous adjoint (Hermite forward, implicit DIRK backward) for every method incl. Radau, BDF,
    LSODA; BacksolveAdjoint (diffrax);
  - forward sensitivities = tangent of the discrete RK map.
  - Tests (`tests/adjoints.rs`, invented models): discrete adjoint vs central FD with constant steps ~1e-10 for
    14 methods; schedules agree to 1e-12; adaptive (rtol 1e-10) vs FD of a tight solve: discrete 3e-10,
    interpolated 3e-10..1.5e-9 (incl. Radau/BDF/LSODA), backsolve 9e-8; ROBER (stiff) for implicit discrete
    and interpolated; forward sensitivities vs FD ~1e-10 and J^T seed = adjoint gradient to 1e-14.
  - Measured, not asserted: backsolve after a BDF forward 2.8e-6 (inherits the forward end-state error).
  - Not yet: gradients with events, timed changes, steady-state starts; forward sensitivities for multistep.
    Since then: forward sensitivities through time events and from steady-state starts (`steady_tan`), and for
    BDF (2026-12-26, issue #9): the run records its operations on its differences (`MsOp`: restart, rescale,
    accepted step, interpolated output, output at a point, stop; `SimResult::ms_ops` / `ms_states`) and the sweep
    replays them on the tangents (`bdf_sweep`; each accepted step's corrector tangent is an implicit stage of the
    Runge-Kutta sweep's form, `ms_stage_tan`). Fits, Laplace and the bindings take `bdf` (the problem layer keeps
    its forward records). Tests (`tests/bdf_sens.rs`, invented models): against central differences of a tight
    KenCarp5 solve 3.8e-9 (events) and 1.6e-9 (stiff), against a linear chain's closed form 8.6e-10 (bound 1e-6,
    fixed before running); one-lane / all-lane / W = 1, 4, 8 / recorded forward runs the same bits on 62 models
    (61 solved, 59 with events, 17 steady starts). Removing the rescales or the event jumps fails the difference
    tests, and so do removing the restart's derivative term or the interpolant. LSODA and Radau5 still have none.

- Problem layer and fits (commit 5687b6a + this one):
  - `python/phoskintime_core/petab_import.py`: PhosKinTime's PEtab v1 export -> `phoskintime-core-problem/1`;
    refuses by name what the core does not implement (several conditions, non-normal noise, noise with θ,
    placeholders, other priors).
  - `problem.rs`: residuals (T(y)-T(h))/σ + normal-prior residuals, cost ½Σr², PEtab NLL, per-observable terms;
    Jacobian from forward sensitivities (directions on the lanes, W = 16), now through time events.
  - `fit.rs`: basin TrustRegionReflective, SciPy tolerances; status converged | xtol | limit | failed.
  - `pktcore-fit eval | fit | jaccheck` (jaccheck = the ACCEPTANCE G2 protocol with its trace).
  - Tests on invented problems: objective terms by hand, Jacobian vs FD ~6e-9, TRF recovers, event sensitivities
    vs FD ~5e-10..8.5e-10.
- k1s10 (tgfb_net_small subnetwork, 30 states, 61 estimated ln θ, 210 measurements), see `GATES.md`:
  - G2 objective vs PhosKinTime v0.7.4 at 1e-10: 41/41 points pass, worst 5.9e-9.
  - G2 Jacobian: pass at the reference best (worst 3.4e-8); fail at θ_start (one FD column does not converge,
    FD noise floor 1.7e-7 > 1e-7; core within 1.3e-7 of the FD columns).
  - G3 best + rate: pass (core best 7.5e-8 below the reference's, 20/20 vs 18/20); core multistart wall 72 s on
    20 threads (not a G4 measurement).
  - Same checks on the sequential, combinatorial and saturation runs (PhosKinTime v0.7.4 released): G2 objective
    pass for all; Jacobian at the reference best pass for all; at θ_start sequential/combinatorial fail by FD
    non-convergence (as distributive), saturation pass; G3 pass for all (saturation: core best 4.4e-7 lower,
    rate 20/20 vs 3/20).
  - `.ref-env-074` = `.ref-env` pins + PhosKinTime v0.7.4 (aed9450) for this case only.
- `deny.toml` (permissive licences only; `cargo deny check licenses` ok), `docs/LICENCES.md` generated.

- Fit speed (order item 1), k1s10, each change bit-identical fits (x, cost, iterations on starts 0 and 13),
  side-by-side single measurements on a loaded machine (not G4 numbers):
  - constant assignments out of the per-step tape (`683112a`): 46 -> 34 s per start (sdirk4);
  - Jacobian primal on one lane, one factorisation per stage and block for all directions; tangent tapes without
    the primal tape they differentiate (`1ec48f7`): 34 -> 13.7 s; tangent table, no per-stage allocation
    (`e8308b4`): 13.7 -> 12.1 s. callgrind (sdirk4, W = 16, one Jacobian + evals): 851M -> 428M instructions.
  - Jacobian at the k1s10 best (W = 16): sdirk4 0.27 -> 0.062 s, kvaerno5 0.157 -> 0.036 s, kencarp4 0.141 ->
    0.032 s.
  - Solvers at 1e-8 with TRF, 20 starts, 8 threads, scored by PhosKinTime's objective: kencarp4 15.3 s,
    kvaerno5 18.1 s, sdirk4 36.5 s wall; all G3 pass, best 7.5e-8 below the reference, 20/20 converged.
- Optimizers (`553396a`): `--optimizer trf | blm | lbfgsb | tnc` (L-BFGS-B / TNC on ½Σr² with gradient Jᵀr).
  Smoke (k1s10 start 13, kencarp4): BLM reaches 0.0357690017 in 9 s then basin stops with "non-finite damping"
  (status failed); L-BFGS-B converged 0.0357690021 in 293 s; TNC reaches 0.0357690017 in 62 s then "line search
  failed".
- k1 (multi-site, 68 / 77 states, 132 parameters in both; "141" here before 2026-12-26 was a miscount, the runs'
  PEtab tables and model_spec have 132): distributive G2 objective 41/41 (3.7e-9), G3 pass
  (best -5.9e-8, rate 0.45 vs 0.35); combinatorial G2 objective 41/41 (4.5e-9), G3 pass (best -7.9e-8, rate
  0.35 vs 0.35), core multistart 112 s wall on 20 threads (reference 2001 s; not G4).
- G2/G3 on k1s10 and the four multi-site k1 families with KenCarp5 + TRF and the Newton-floor binary
  (`ca6eaf8`): G2 objective 41/41 each at 1e-6 (worst 2.5e-8), every Jacobian column passes at θ_start and the
  reference best, G3 pass on all five (`GATES.md`; `gates/collect_g23.py` writes the result files).
- Engine (2026-12-24), each reviewed by a subagent before its commit:
  - point evaluation: `rhs`, `state_jacobian`, `values_at`, `initial_state`, `rest_state_at` (`6742281`); tapes
    keep zero tangents zero where a factor is not finite (a state at 0 gave NaN Jacobian rows / sensitivities);
  - Fisher information + Laplace approximation, equilibrated rank decision, negative-curvature flag (`5e4a46d`;
    not a gate: no reference comparison run);
  - reaction rates as outputs, `reg_of(reaction id)` (`34aa561`); derivatives of them refused;
  - fix: an event at t0 assigning a state was integrated from the old value (`d1fb60a`; no gate had one);
  - held-parameter fits (`fit_start_held`) and profile likelihoods, PhosKinTime's restart walk (`f9d65a5`);
  - sample-matrix scans `Compiled::scan`: batches on lanes over threads, per-selection and pooled (Morris target)
    reductions, failure flags, quantile bands (`96d9717`); with it `simulate_changes` names every failing lane
    (two failing samples in one batch failed the whole batch), and lane-less failures (multistep, Radau5, step
    limits) are resolved per sample in a scan;
  - correlated priors (`prior_correlation`, PhosKinTime's fixed_tau export; `c5271b3`, `21cf3b9`): the PEtab
    problem as exported; PhosKinTime's own fixed_tau term keeps mu and the bounds' truncation, so they agree only
    far from the bounds (`docs/INTEGRATION.md`). None of these is a gate: no reference comparison run.
  - several conditions and pre-equilibration (`d7f627f`, review fixes `d3f7f22`): problem `conditions`, a
    measurement's `condition` / `preequilibration`, the PEtab condition table; conflicts with initial assignments
    to constants and compartment sizes refused by name. PhosKinTime's steady export does not load yet (its
    `ev_rna_reference` needs compound event triggers);
  - bands (`7084219`): Laplace draws (`Laplace::factor`) through `scan`, `percentile_band` / `delta_band` as
    PhosKinTime's `sim/bands.py` (to 1e-14 on invented inputs), `posterior_json` in sbmlsim's format (read back by
    sbmlsim and PhosKinTime), prior contraction; review fixes `55a8e64`;
  - global sensitivity (`fc5dcf9`, review fixes `d0dbf38`): Sobol' sequence (SciPy's bit for bit), Saltelli design,
    S1 / ST / S2, Morris design and effects, equal to sbmlsim-core's to 4e-16 on the same values and resamples
    (fixture from `tools/gsa_reference.py`). The direction-number table's BSD licence file is written but not
    committed: its copyright line names the table's authors (owner to decide, see below);
  - compound event triggers `and(time comparison, conditions of constants)` (`93ede0e`), so PhosKinTime's steady
    export shape loads; timed changes of constants an event time reads are refused. Under review.
- G5 robustness (2026-12-26; `PKTCORE_PORTABLE=1` switches the AVX2 kernels and wide JIT off, recorded as `portable`
  in run / fit outputs; `gates/g5_robustness.py`, `examples/g5_seeded.rs`): **fail**, see GATES.md. Findings for the
  owner: BLM marks a start whose x0 simulation fails "converged" (pkt-fit could end such a start `failed`); four G1
  random-θ sets pass G1 in 4-lane batches but not alone (1.01-1.73 of the bound); `PKTCORE_PORTABLE` leaves pkt-trf's
  own AVX2 on; the wasm builds are not run. Wall time about 7 h (G1 twice in parallel 6.3 h, batch 2.6 h alongside).

## Running
- Nothing runs (no tmux session, 2026-12-26). The entries below are the 2026-12-24 runs' notes, kept for their
  findings; their sessions have ended.
- tmux `g1bdf`: G1 default start with the core on BDF (`gates/g1_random.py --method bdf --work runs/g1_074_bdf --out
  gates/results/g1_random_bdf.json`, log `runs/g1_074_bdf.log`), then `bench/sim_methods.py` (sdirk4, kencarp5, bdf,
  lsoda; 7 interleaved rounds; `runs/bench/sim_methods.json`). For the release choice of the simulation default.
  Early: BDF at rtol 1e-8 fails sequential (10 of 101 draws, 1.8e-5), which passes on the default method.
- G1 rule amended (owner, 2026-12-24; `1f6ffe6`, review fixes `4913826`): `max_t |core - ref| <= 1e-6 max_t |ref| + atol_ref`.
  The running gates `g1ss3` and `g1bdf` scored their first mechanisms under the old rule: rescore each result file once
  (`python3 gates/g1_rescore.py FILE`) before reading or committing it. Default start rescored: kinase_complex fail (8
  draws), methylation_chain undetermined (3 draws).
- tmux `g1def`: waits for the timing (`runs/bench/sim_methods.log` done), then G1 default start on `ff65fcc` with the
  current script (`--work runs/g1_074_v2 --out runs/g1_074_v2.json`): settles methylation_chain; replaces
  `gates/results/g1_random.json` if it is the full run.
- (stopped 14:00, invalid: the ff65fcc projection refused 39 kinase_complex draws) tmux `g1ss3`: G1 steady_state_all on `ff65fcc` (binary copy `runs/pktcore-run-ff65fcc` via PKTCORE_GATE_BIN, so
  the BDF gate's `target/release` binary is untouched), work `runs/g1_074_steady_v3`, out
  `gates/results/g1_random_steady.json`, log `runs/g1_074_steady_v3.log`. Replaces `g1ss2` (on `37a7b1a`, stopped at
  15 of 25: every mechanism fail; outliers sequential 110, kinase_complex 0.067, drug_inhibitor 2.5e150).
- drug_inhibitor diagnosis (2026-12-24): 58 of 67 failing draws fail only on the inhibitor sp_I, whose exact rest state
  is 0 (sp_I' = -k_clear sp_I). Core side (fixed in `ff65fcc`): the rest solve stopped at sp_I = 1e-12/k_clear (up to
  1.7e-9) where the reference is identically 0 (22 draws; now <= 1e-12). Reference side (44 draws, for the owner): the
  reference's sp_I is 8.7e-165 .. 1.1e-7 where the exact value is 0 (PhosKinTime stops at max |dy/dt| <= 1e-8, leaving
  up to 1e-8/k_clear); against a non-zero reference max the rule is relative, so a core at ~0 fails. Rest: 9 draws of
  the slow-mode class (1.3e-6 .. 3.3e-5). Rerun: `runs/g1diag_drug.json`.
- tmux `g1diag`: `gates/g1_reference_check.py --work runs/g1_074` (default start; logs `runs/g1diag/`). The
  steady diagnosis there ran on the old binary: rerun after `g1ss2`.
- G1 default start (v0.7.4): fail on 5 of 25 (1e-6..5e-6 of trajectories with absolute differences 1e-12..1e-29;
  methylation_chain up to 0.13 on trajectories of size about 1e-24). Unchanged by `b06d118` (bitwise baselines).

## Next

- 2026-12-26: **G4 measured on `tgfb_net_small_tf`** (owner's choice of problem): pass at 2.74× (median 19.67 s vs
  53.83 s, one pinned CPU per side, 5 rounds), RSS 89 vs 453 MiB (`gates/results/g4_tf.json`); G2 + G3 pass on tf
  first. Per iteration the core is only about 2.7× cheaper than the baseline's grouped finite differences (about 12
  vs 32 ms) and takes more iterations (about 83 vs 65 Jacobians per start): the next step toward the 10× stretch is a
  profile of one tf start (where the sensitivity sweep spends its time).
- 2026-12-26, tf start 0 under callgrind (3,453M Ir): the forward-sensitivity sweep 65%, the recorded forward runs
  23%, setup (parse, JIT) 8%, TRF linear algebra about 1%. Kept: the sweep's two lane updates as loops into a local
  (`from_fn` was not inlined at W = 16, 2.5M calls a start): 3,277M Ir (−5.1%), 20-start tf fit pinned −4.3% between
  forced-alignment builds (median 19.03 → 18.21 s), k1s10 unchanged (7.49 s), bits identical on both. Tried and not
  kept: 8 lanes up to 16 colours (the θ_start timing said 22.9 vs 27.0 ms; inside the fit no change, 18.97 vs 18.90 s).
  G4 was measured before this change (2.74×); rerun it after the next real gain.
  Tests on `229d5db` (run 2026-12-26 after the wrap-up): `cargo test --workspace --release` 202 passed, 0 failed
  (1 ignored); `PKTCORE_JIT=0 cargo test --release -p pkt-sim` 86 passed, 0 failed. Fitted x identical on all 20 tf
  and 20 k1s10 starts against the base binary.

- 2026-12-26, toward 10x on tf: its 59 parameters need **20 lane colours**, and 20 is the bound (one residual row
  depends on 20 parameters; a greedy colouring of the Jacobian's rows also gives 20). At 16 lanes that is 2 sweeps
  (32 slots), at 8 lanes 3 sweeps (24 slots). `Problem::jacobian_width` now takes the width that leaves fewer lane
  slots unused, 16 on a tie (k1: 9 colours, measured equal), 8 up to 8 colours as before. tf 20-start fit pinned,
  forced-alignment builds: median 18.23 -> 16.17 s (−11.3%), x and counts identical; k1s10 and k1 keep their
  widths (7 -> 8, 9 -> 16). 4 lanes (5 sweeps, 20 slots) is slower: 23.9 s.
- 2026-12-26: the Runge-Kutta sweep skips, per direction and block, the blocks none of the direction's constants
  reaches (`unreached_blocks`: no register the block's tangent work writes is in the union of their supports), writing
  the zeros that work would write; and `coloured_lanes` orders the colours into sweeps by support size, so the narrow
  colours share sweeps. tf at 8 lanes: the three sweeps reach 26, 7 and 2 of 26 blocks (in colour order 20, 8, 26).
  20-start fit pinned, forced-alignment builds: median 15.94 -> 14.60 s (−8.4%); x, cost and counts identical on tf,
  k1s10, k1 and k1 combinatorial (80 starts); k1s10 unchanged (one sweep reaches every block). Mutation: without the
  zeroing three sensitivity tests fail (adjoints.rs). The BDF sweep is unchanged.
- G4 rerun at `88112cc` (after both changes): **3.57×** (median 15.13 s vs 53.97 s), was 2.74×.
- G4 rerun at `3a3bb84` (after `e393f1c`): **3.85×** (median 14.08 s vs 54.26 s, rounds 3.79–3.97), pass.
- 2026-12-26 (plan after the research report, items 1+2 as one change): a skipped block zeroes only the registers a
  later block of the stage reads (its tapes' operands, its rates' tangents), not every register it writes; the stage
  sums are kept per direction and computed, like the end-of-step S update, over the states the direction reaches
  only (the others' S, sums and dk stay the zeros they start as). tf 20-start fit, forced-alignment builds, pinned:
  median 14.57 -> 13.46 s (−7.6%); x, cost and counts identical on tf, k1s10, k1, k1 combinatorial (80 starts);
  pkt-sim 86 tests with and without the JIT.
- Tried and not kept (2026-12-26, forced-alignment builds, tf 20 starts pinned, bits identical in each):
  - the register file 64-byte aligned (glibc gave it at 32 mod 64, so every 8-lane register spanned two lines):
    13.48 -> 13.28 s (−1.5%); with the sweep's dk and stage sums aligned too −1.1%. Below 2%.
  - the block tangent tapes' temporaries renumbered by linear-scan slot reuse (stage registers 604 -> 501):
    13.35 -> 13.51 s, no gain. Two misses in a row: the register-layout line of work stops (plan rule).
  - Cache simulation of one tf start (cachegrind, e393f1c): D1 miss rate 14.2%, LL misses ~0; JIT code 23% of
    instructions, 34% of the read and 60% of the write misses (the wide JIT stores every result).
- Experiments (owner 2026-12-26; no default changed, no gate claim; files under runs/exp/):
  - 5, Newton tolerance (`--newton-tol`): tf 1e-3 13.44 s, 1e-2 13.38, 3e-2 12.81 (−4.7%), 1e-1 13.09; 20/20
    converged each, best cost equal to 1e-8 rel; G1/G2 at the looser tolerance not measured.
  - 6, ftol = xtol = gtol on both sides (`G4_EXP_TOL`, 2 rounds): 1e-12 ratio 3.81/4.03 (jac/start baseline
    70.5, core 81.7); 1e-10 3.88/3.88 (62.6, 72.0; best unchanged on both sides); 1e-8 2.65/2.58 (31.1, 64.5):
    the baseline stops early and its best is 1.4% worse, the core's unchanged. Looser settings do not raise the ratio.
  - 7, secant updates in ptrf (`--ptrf-secant k`, Schubert's sparse update): tf k=2 13.59 -> 11.85 s (−12.8%),
    k1s10 k=1 7.81 -> 6.57 s (−15.9%); 20/20 converged, best cost equal to ~1e-12 rel; fewer Jacobians (tf 81.7 ->
    47.5), more residual evaluations (93.5 -> 126). G2/G3 with the option not measured.
- Speed-up candidates after `3640e59` (inspection 2026-12-26; tf one-start callgrind 3,195M Ir: sweep ~64% of a
  fit, forward runs ~26%, pkt-trf ~1.5%, setup ~0.5% of a 20-start process; G4 import 0.6 s = 4%, 0.38 s of it
  loading libsbml). Predictions are estimates, none measured:
  - same bits: zero only the skipped blocks' registers that executed work reads (1-2%); dr sums, S updates and
    seeding over the reached states only (1-2%); a compact register layout for the 8-lane tangent tapes (3-8%,
    uncertain); a Rust PEtab + SBML import, i.e. the SBML reader #1 (-0.55 s, ~4%).
  - change bits (owner decisions, gate reruns): Newton tolerance as SciPy / CVODE scale it (forward -20-30%, fit
    -5-8%); f32 tangents in the sweep (fit -20-28%, G2 Jacobian margin unknown); forward runs of 8 starts in one
    SIMD batch (fit -13-16%, each start then depends on its batch); TRF Jacobian reuse (fewer sweeps, changes the
    optimizer).
  - Realistic at one thread: same-bits items ~3.8-4.1x; with the Newton and f32 decisions ~5-5.5x. 10x at one
    thread needs a different design (or the G4 protocol's threads); the core also does ~83 Jacobians per start to
    the baseline's ~65 because it converges 3.3e-5 further (G4 times to the end of the fits).
- Performance targets (owner, 2026-12-26; they replace "micro-optimise to milli, micro, nanoseconds"):
  1. G4 measured end to end on the real model families (load, all starts, results) against the v0.7.4 reference
     path, RSS no higher: 2x is the contract floor (ACCEPTANCE.md), 10x the stretch. First: measure G4.
  2. A hot-loop change stays only if it saves >= 2% of pinned whole-fit wall time between forced-alignment builds,
     with identical bits; otherwise it is reverted and noted here (heap and code layout move results ~1%).
  3. Measured before assumed: thread scaling across starts, evaluations and Jacobians per start, the 132-parameter
     k1 family, the Python boundary when PhosKinTime calls the core.
  4. If the web app matters: a simulation within a frame, a fit start within a second (wasm).
- **Scale plan (owner notes 2026-12-25: 30-1500 states, 200-1500 estimated parameters; today's G3 problems are
  30 x 61 and 68-77 x 132).** Triage against the code (nothing here is measured at that scale yet):
  - Already in the core: strongly-connected-component blocks in topological order (a block-triangular
    Jacobian, one LU per block, faer sparse LU per lane above 16 states); block Jacobians symbolic and sparse
    from the tapes (no finite differences, so column colouring has nothing to compress); factors of I - g J
    kept across stages and steps (Jacobian reuse); LSODA's Adams/BDF switching; adjoint gradients of a scalar
    loss (`Compiled::gradient`); W parameter sets per SIMD lane (the cross-lane batching).
  - Next, no rule issue: (1) per-step Jacobian instructions (the stage loops, then the tangent tapes); (2) a
    Schur-complement solve for a large block with a sparse feedback (eliminate its near-diagonal part); (3)
    cache-blocked dense LU for blocks above ~64 states; (4) adjoint rows of the least-squares Jacobian when
    parameters outnumber the observed outputs (one backward run per output instead of one forward direction
    per parameter); (5) integer powers above 3 as multiplications (Hill terms; changes bits, G1 rerun).
  - Owner decisions: an iterative TRF subproblem (LSMR, with J v and J^T u only, no dense SVD) or a subspace
    step is an optimizer change (basin's TRF has the exact SVD only; a custom kernel needs a basin change:
    its SVD hook is crate-private); conservation-law reduction changes the integrated state vector (rule 4:
    only inside the solver, outputs in the model's order, G1 rerun); mixed f32 -> f64 fits change the fits
    (G3 rerun); IMEX / multirate partitioning is a new method family (G1 per method).
  - Measured 2026-12-25 (scratch benchmarks outside the repo): the core's exact least-squares Jacobian is 92.9%
    exact zeros on k1s10 (271 x 61) and 96.4% on k1 (608 x 132); the median parameter reaches 15 rows (one
    site's series and its prior). Colouring the parameters by disjoint output rows needs 7 colours on k1s10
    and 9 on k1 (then 64 and 144 lanes): a lower bound for sharing one SIMD lane between parameters whose
    sensitivities never meet. **Done** (`563d413`): the register-level closure reaches the bound (7 and 9). TRF's SVD (332 x 61 with priors and the
    diagonal): faer thin SVD 1.9 ms, a one-sided Jacobi (round-robin pairs, as proposed) 7.2 ms on one
    thread and 29 ms on 16 rayon threads (fork/join per round); fast-svd-3x3 (MIT, f32-tuned 3 x 3, four
    sweeps on A^T A): 4.5x faster than faer per 3 x 3 but the smallest singular value is 4e-2 off at
    condition 1e3 and 0.18 at 1e6 (faer 4e-13, 5e-10), and the core has no 3 x 3 SVD. basin's TRF is dense
    only ("no sparse, LSMR or subspace path"); its sparse support (faer CSC, sparse QR / Cholesky) is in
    bounded LM. An FM-index (a substring index) has no role in the numerics; CSC fits basin's sparse LM.
  - Not for this workload (measured or structural): polar / Newton-Schulz SVD (TRF needs the small singular
    values for its rank cut-off); randomized or top-k SVD (TRF needs all of them); two-stage bidiagonalisation
    (pays at n in the thousands; 61 x 61 is 30 KB). After the faer switch the SVD is 10.8% of a k1s10 fit.
  - Measured 2026-12-27 on invented problems (`bench/synth_problem.py`, seed 1; `bench/README.md`; branch
    `scale-synth`), one CPU, median of 3, KenCarp5 + ptrf defaults. One fit start (full, from the seeded x0):
    28 x 60: 0.08 s (16 Jacobians); 152 x 300: 3.4 s (31); 495 x 800: 31.9 s (24); 1493 x 1500: 328 s (25), all
    converged; peak RSS 17 / 41 / 195 / 807 MiB. Per iteration at 1493 x 1500: Jacobian 2.8 s (295 colours, 37
    sweeps of 8), TRF factorisation 10.4 s (`bench_factor --jac` on the real 8706 x 1500 Jacobian: staircase QR
    6.7 s + SVD of R 3.7 s), residual 0.065 s; setup 2.5 s (1.6 s without the JIT). The factorisation is ~76% of
    the 495 x 800 and 1493 x 1500 fits (O(m n^2): 69 ms, 1.5 s, 10.4 s), the Jacobian ~21% (O(states x colours)),
    so the iterative TRF subproblem is the item with the measured weight. Not in the list: `Compiled::new` seeds
    every input register per block in its forward tapes (`jvp`: 1499 calls x ~7.5k SipHash inserts, half the
    load's instructions at 1493 states, quadratic); a 204-state SCC at 495 states triples the colours (422 vs
    138) and the Jacobian (2.0 s vs 0.3 s); the sparse LU of a 131-state block is ~18% of the Jacobian's
    instructions; W = 16 takes 5.0 s against 2.8 s at W = 8 at 1493 states (the slot rule picks 8 there).
- Owner direction 2026-12-24: everything in Rust/AVX2/SIMD/wasm wherever possible, now. Order by the sizes in
  `docs/INTEGRATION.md`. Cheap engine items first:
  - ~~Morris / Sobol~~ (done; FAST, groups, optimal trajectories not yet);
  - ~~compound event triggers~~ (done);
  - PyO3 bindings;
  - ~~public RHS and Jacobian calls~~ (done); ~~Fisher, Laplace, posterior.json, contraction~~ (done; CLI or
    bindings still to expose them);
  - ~~held-parameter refits, profiles~~ (done); ~~batched sample-matrix scans~~ (done; Morris / Sobol designs and
    indices still to do);
  - ~~posterior draws as lanes~~ (done);
  - ~~correlated priors~~ (done);
  - ~~several conditions~~ (done);
  - ~~reaction-rate outputs~~ (done; their sensitivities not yet).
  - ~~multistep (Radau5 / BDF / LSODA) failures carry no lane~~ (done: the lane that limited the step in its stop
    interval is named; a gap to a stop below the smallest step is moved onto the stop). ~~"too many steps" names no
    lane~~ (done 2026-12-24: RK and multistep name the lane that limited the most steps). The adjoint's backward-step
    failures still name none: the scan's per-sample fallback stays for them.
  Then the wasm host and exporter, then the native SBML reader (#1).
- Web/serve (owner 2026-12-24): OPFS, cross-origin isolation (COOP/COEP/CORP), parallel Web Workers with SIMD, following
  `~/Documents/alignwave` (`cmd_serve.rs`, `alignwave-wasm`, `web/src/lib/{scheduler,opfs,isolation}.ts`, `docs/worker-protocol.md`).
- wasm (from the web study, `runs/study/web_capabilities.md`): ~~`pkt-fit` traps in wasm32~~ (done, `57b5877`:
  `web_time::Instant`, sequential starts on wasm32). simd128 serves W = 2 only; the fit's W = 16 Jacobian falls back
  to portable kernels. G5 needs G1 to pass on the wasm build.
- After the queued work (owner, 2026-12-24): (a) docs: crate-level and item docstrings for every crate, reviewed
  for accuracy against the code (`cargo doc` without warnings); (b) PyO3 + maturin bindings with an
  sbmlsim-compatible surface, so PhosKinTime can use phoskintime-core as its default backend while sbmlsim stays
  available as the fallback. PhosKinTime itself is not changed here: what it needs goes in `docs/INTEGRATION.md`.
- Release checklist: switch the simulation default (`SimOptions`, `pktcore-run`) to KenCarp5 (owner, 2026-12-24),
  then rerun G1 (default and steady) with it for the release's result files.
- Order (owner, 2026-12-23): (1) speed of the PhosKinTime fits, (2) the gradient gaps the fits hit (#9:
  steady-state starts, multistep sensitivities), (3) G4 measured; then general SBML as its own milestone: native
  reader #1, state events #2, DAEs #3, delays #4, remaining features #5, SBML Test Suite #6, benchmark vs
  libroadrunner / sbmlsim-core #7, PEtab benchmark collection #11 (GitHub issues of bibymaths/phoskintime-core).
  SIMD gaps #8, JIT #10.
  Native SBML reader/writer (#1, #6), reference (owner 2026-12-25): `~/Documents/ode2sbml` (Python, MIT, read-only
  here). It is the coverage spec, not code to wrap: `docs/reference/spec-coverage.md` (L3V2 Core matrix),
  `spec-coverage-appendix-a.md` (246 validation rules), golden fixtures for spec §7.1-7.14 / §8.2.3, the pinned
  SBML Test Suite 3.5.0 runner (1533/1533 Core L3V2 cases read and written; round trips 1485/1485). Its reader
  and writer use python-libsbml (LGPL): the Rust XML layer is our own (permissive deps only); libsbml may serve as
  a gate reference outside the package, as libroadrunner does for G1.
- Speed: ~~the forward run's accepted stages kept for the tangents~~ (done, `e27b9e7`). Profile 2026-12-25
  (callgrind, k1s10 start 0, KenCarp5 + TRF, 130 iterations): Jacobians 69% of a fit, basin's dense SVD in TRF
  18.5%, residual evaluations 8%. ~~Constant-assignment tangents per stage, per-stage allocations, bounds checks~~
  (done 2026-12-25: Jacobian 97.3M -> 71.4M instructions, 19.7 -> 15.8 ms; fit starts 0 + 13 7.7 -> 6.6 s, bit-identical).
  ~~`seed_tan` zeroing every tangent register per stage~~ (done 2026-12-25: a stage zeroes only the 71 of 316 it
  reads before writing; 71.4M -> 67.4M, 15.9 -> 14.7 ms), and restores only the 61 of 121 constant tangents it
  reads (64.7M, 13.7 ms; guarded by `tests/stage_tangents.rs`, NaN-poisoned registers on random models). Cachegrind:
  the time is L1 misses as much as instructions (W = 16 register file 4634 x 128 B = 593 KB, beyond L1 and L2);
  building everything for x86-64-v3 cut 14% of instructions but 1.4% of time. ~~tangent_reads per call~~ (done).
  ~~The Jacobian's own forward run~~ (done 2026-12-25: the fit keeps the residual evaluation's recorded forward
  run and the Jacobian at that x starts from it; fit starts 0 + 13 6.04 -> 5.59 s, bit-identical). Code alignment
  moves the Jacobian microbenchmark by +-5%: judge by instructions, misses and the pinned fit time. Left: the
  tangent tapes (interpreter, 26% of a Jacobian), the stage sums, the LU solves; basin's SVD (18.5% of a fit).
- Solver options (`13f4819`): Radau5, BDF and LSODA honour `controller.dtmax` (as SciPy's `max_step`) and refuse
  every other non-default controller setting by name (so `pktcore-run`'s `scipy` / `diffrax` presets now error with
  `radau` / `bdf` / `lsoda`); default results unchanged (2880 runs on invented models, bit for bit). LSODA's Newton
  test keeps the raw `newton_tol`: the RK floor fixed none of the failures at tight rtol and made some runs at 1e-13
  take many times the steps or fail. `Problem::evaluate`'s `time: 0.0` branch is not reached (a one-lane failure is
  already an Err with its time). Open: LSODA's Adams mode fails on an invented Lotka-Volterra-type model at rtol 1e-11
  ("step size below its minimum", order 11, a Nordsieck history that rescaling never repairs; LSODE restarts at
  order 1 after repeated error-test failures: untested). After the JIT merge (its files): the `SimOptions::controller`
  doc, `rk::check` refusing `dtmax` <= 0 or NaN, and the real time in the batched lane errors (`grad/adjoint.rs`,
  `grad/sens.rs`, now `time: 0.0` with the time only in the reason).
- Lane naming, from review (predates `1d2b366`): `implicit_stage` flags every lane above the Newton tolerance and
  its callers name the first flagged one, not the worst. The adjoint's backward failures name no lane; the adjoint
  gradient has no production caller yet (scans and fits use forward sensitivities), so this waits for the bindings.
- ~~G4: finished-run mode for `bench/baseline_scipy.py` under v0.7.4; >= 5 runs per side~~ (done 2026-12-26:
  `--run-dir`, `gates/g4_speed.sh`; G4 pass on tgfb_net_small_tf). G4 on more families: not run.
- Profiles, Laplace, MCMC; PyO3 bindings (in review); G5; CI; wasm; docs. G2 order/goldens: the refused noise forms.
- GSA estimators (owner 2026-12-25: better methods for what is a free choice; literature via OpenAlex). The defaults
  stay SALib's / sbmlsim-core's (PhosKinTime's results). ST is already the estimator a 2021 comparison of total-order
  estimators ranks among the most accurate (doi:10.1615/int.j.uncertaintyquantification.2021038133). Opt-in
  candidates: the first- and total-order pair of doi:10.1016/j.envsoft.2021.105167 (shown more accurate; it uses
  A, B, AB_j and BA_j, which the second-order design already has, so no extra simulations); the three-sample
  estimator for small S1 (doi:10.1145/2457459.2457460); rank-statistics S1 from one sample of n runs whatever d
  (doi:10.3150/21-bej1421). Morris: radial / optimised trajectories not yet searched (OpenAlex budget spent).
- G3 (owner suggestion): KinOpt/TFOpt weights for the TGF-β networks with their latest versions.

## Blockers
- None open. Owner decisions 2026-12-23 (in `ACCEPTANCE.md`): reference PhosKinTime v0.7.4 (aed9450); G1
  reference tolerance unchanged (G1 fails stand, so the core cannot be proposed while G1 fails); FD noise floor
  <= 1e-6 allowed in the G2 Jacobian check; G3 on k1s10 and k1.

## 2026-12-27 workstreams W2, W4, W5 (not kept; branches left for the record, not pushed)

- W3 merged (`2d4d41e`): measured again on develop `701aa50` + W3, forced alignment, tf, threads 1, CPU 13, 5
  interleaved runs, old defaults: 13.68 → 12.81 s (−6.4%); x, cost, Jacobian and residual counts identical on tf,
  k1s10, k1, k1_combinatorial (secant 0 / Newton 1e-3 and secant 2 / Newton 3e-2). JIT and interpreter suites pass.
- W2 f32 tangents (`w2-f32-feasibility`): accuracy holds for f32 operands/results with f64 stage sums (G2 worst
  non-floor column 1.8e-7 on tf θ_start, fits' best within 7e-13, 20/20), but a real 8-lane f32 register file was
  1.13× (k1s10) / 1.24× (tf) slower per Jacobian than today's f64 JIT; the stage tapes are 14% / 22% of a Jacobian,
  so an f32 JIT could save at most 7% / 11%. Not pursued.
- W4 batched forward runs with per-lane step control (`w4-batched-forward`, design in its docs/BATCHED_FORWARD.md):
  lanes bit-identical to solo runs (800 test batches, 912 real lanes), but 1.04–1.25× over 8 solo runs, ~0% of a
  fit; bound 2.2–2.3× per forward run gives ≤12–18% of a fit for an estimated 28–40 h. Not built.
- W5: tf's 59 estimated parameters all enter the ODE rates; none is an observation scale/offset/noise parameter,
  so hierarchical optimisation does not apply.

## 2026-12-27 gate reruns on the new fit defaults (binary `ae3f029`: Newton 3e-2, secant off, W3 merged)

Driver `runs/gates_ae3f029.sh` (ignored); results under `runs/g23/ae3f029_*`, `runs/g5/threads_ae3f029/`,
`runs/g4/tgfb_net_small_tf_ae3f029/`. Not yet collected into `gates/results` / GATES.md (owner decision pending).
- G2 objective: pass on all 9 sets (worst 3.0e-8, k1_saturation; bound 1e-6). G2 Jacobian: pass at θ_start and the
  reference best on all 9.
- G3: pass on 8; **fail on k1_combinatorial**: rate 0.30 vs the reference's 0.35 (best objective passes, 7.9e-8
  below). Start 13 ends in the second optimum (+0.46%). Correction (same day): it does so at Newton 1e-3 too (G3 on
  `6ac53bd`, the known pkt-trf result of `g3_fit_ptrf.json`); the "reached the best" run was basin's TRF.
- G4 (tf, CPU 40, 5 rounds): pass, 4.30× (12.6 s vs 54.1 s; rounds 4.25–4.38); earlier 3.85× (`3a3bb84`).
- G5 threads/seed: pass (both builds, both problems, identical digests at 1/2/4/8 threads and repeated; seeded parts
  exit 0).
- Python tests (scratch venv, `maturin develop`): 90 pass. `test_measurement_rows_have_sbmlsims_sign` fails at
  Newton 3e-2 (one row 1.1e-7 vs atol 1e-7) and passes at 1e-3; `test_simulate_equals_pktcore_run` fails because
  `simulate` takes 3e-2 and `pktcore-run` 1e-3 (settings differ, by design of the defaults); the jsonschema test
  needs jsonschema, not installed in the scratch venv.

## 2026-12-27 G3 k1_combinatorial start 13: pkt-trf follows SciPy (report only, branch `g3-start13-diag`)

- SciPy 1.18.1 `least_squares(method="trf", tr_solver="exact")` on the core's own residuals and Jacobian (through
  pkt-py, the fit defaults) from start 13: 115 evaluations as pkt-trf, every trial cost equal to 2.4e-11 rel, ftol
  stop at the second optimum (0.0354512752 vs the best 0.0352904). SciPy on the reference's own residuals
  (`bench/baseline_scipy.py --starts 13`, FD or engine Jacobian) also ends there. Structured and dense pkt-trf agree.
- Basin's TRF leaves SciPy's path at iteration 11's second trial: its secular solve (fresh start at sqrt(low high),
  first iterate within 1% of the radius) gives alpha 0.13% below the exact root that pkt-trf and SciPy take
  (warm start, Moré update). Both are valid; the paths split for good at evaluation 33 and land in different optima.
- So the rate 6/20 vs 7/20 is which optimum a path lands in (core and reference disagree on 7 starts either way),
  not a pkt-trf defect. No fix proposed: copying basin's solve would leave SciPy's algorithm. The verdict stands.
- Diagnostics on the branch (not merged): `PKT_TRF_TRACE` iteration trace, `bench/diag/g3_start13_*.py`.

## 2026-12-27 speed: profile on `8ea8d54` and the stage seed image (kept)

- callgrind, one tf start (`runs/prof/tf2/`): 3,071M Ir (3,195M before W3); the sensitivity sweep 52%, the forward
  runs 25%, setup 17% (about 1% of a 20-start process); cachegrind D1 miss rate 13.6% (14.2% before). In the sweep:
  per (stage, direction) seeding `seed_tan_stage` 120M and the restore of the constant assignments' tangents 37M;
  `unreached_blocks` recomputed per Jacobian 31M; `eval_at` per stage 155M (shared by the directions).
- Kept: the per-direction stage seeding as a precomputed image (`stage_seed_image`: the registers to zero and the
  full registers to copy, built once per sweep and after events), in place of the per-lane seed writes through two
  index tables and the separate restore. tf 20 starts pinned (CPU 13), forced-alignment builds, 5 interleaved
  rounds: median 12.60 -> 12.21 s (−3.1%; every new round below every base round); output identical on tf, k1s10,
  k1 and k1 combinatorial (every start); pkt-sim 86 tests pass. Files `runs/exp/seedimg/`.
- Not done, by the stop rule of 2026-12-26 (two register-layout misses in a row): the compact register layout of
  the 8-lane tangent tapes that the plan listed.
- G4 rerun at `5236943`: pass, **4.22×** (median 12.82 s vs 54.15 s, rounds 4.19–4.25), was 4.11×. Of the core's
  12.82 s the PEtab import (Python, libsbml) is 0.59 s (4.6%).
- Measured, not done (below 2% on tf): the broadcast stage's `eval_at` runs the whole value tape, of which tf's
  stage reads 786 of 1008 instructions (k1s10 138 of 368, k1 203 of 748): a pruned tape would save about 1% on tf,
  more on the k1 problems. Measured after (patch `runs/exp/stageeval/stage_eval_tape.patch`, pkt-sim 86 tests
  with and without the JIT): 20-start fits pinned, forced-alignment builds, 5 interleaved rounds: tf 12.25 ->
  12.12 s (−1.1%), k1 20.40 -> 20.02 s (−1.9%). Below 2% on both: not kept.
- Docs: `RUSTDOCFLAGS="-W missing_docs" cargo doc --workspace --no-deps` gives 0 warnings (the 15 BDF record fields
  documented). CI's Python job already installs the test extra (jsonschema) and scipy; the jsonschema failure seen
  before was the scratch venv only.
- G5 *failed solve* rerun on `5236943`: pass on both builds (every optimizer, blm included, reports the start
  whose first simulation fails as failed; the fix of `9982a07`). G5 stays fail: *builds* (each build reproduces
  G1, whose steady_state_all policy fails) and *batch* (shared step control), wasm builds not run.
- Setup at scale (from the scale measurements): `Compiled::new`'s tangent passes seeded every input register (about
  7.5k at 1500 states) for every block, twice, quadratic in the size. Now the seed holds only the registers the pass
  looks up (the tape's operands and its outputs; `Builder::tangent` reads its seed at nothing else, so the tapes are
  the same). eval process on the invented problems, CPU 13, 3 runs: s1500 2.65 -> 1.50 s, s150 0.15 -> 0.14 s;
  eval output identical; 20-start fits identical on tf, k1s10, k1 (`runs/exp/seedmap/`).
- Backlog (scale, not same bits): pkt-trf's Auto structure retries detection on every iteration and falls back to
  dense at 500-1500 states (about 5% of a fit there); detection and certification depend on J's values, so
  remembering a fallback changes the path (G3 rerun). tf uses the structured path (82/82), unaffected.

## 2026-12-27 G1 steady_state_all analysed (report only, branch `g1-steady-diag` `e285172`, not merged)

Every draw classified by script (`gates/g1_steady_diag.py` on the branch; outputs in its worktree's runs/):
- 139 of the 207 compared fails: the reference is off. Its rest state is PhosKinTime's own (simulation from the
  data start until max |dy/dt| <= 1e-8 at CVODE 1e-8), which stops about 1e-4 short on slow modes (median slowest
  mode 2e-4/min; residual there median 8.5e-9, the core's 3.7e-11). Against PhosKinTime's own
  `steady_state_method = "simulation+newton"` the core passes 179 of 179 compared draws outside kinase_complex
  (worst 0.05 of the bound). drug_inhibitor's "3e138" is a relative difference on ~1e-160 trajectories, not an
  overflow.
- 68 (kinase_complex): the core is off: its conserved totals drift 6e-7..3.6e-2 (the reference keeps them to
  2.6e-7); the unprojected continuation steps (|J| up to 1e10) leave the conservation class.
- The 48 core failures: 28 site_weighted_activity* continuation stalls / second-round divergence, 9 at the rounding
  floor (1e-8 absolute unreachable at states ~1e8), 1 not settled in 50 rounds, 5 saturating_drive at a
  non-physical (negative) stable rest state, 4 kinase_complex false positive eigenvalues in the stability check.
- 155 not exported: the reference's own steady state rejected (115 site_weighted_activity*).
- Owner decisions: the reference's steady-state method (simulation+newton) as an amendment like G1's default-start
  one; how not-exported draws count. Core fixes, each with a named test set: conserved totals kept exactly; a
  scale-aware stability check; non-negative search or fallback to simulation; integration fallback on stalls.
- G2 on develop `bdff3c8` (after the merge of `g2-estimated-noise`, `461a7d6`): G2 order **pass** 48/48 (was 43 + 5
  refused); G2 goldens fail 77 pass / 2 fail / 0 refused (was 72 / 2 / 5), the 2 the known sequential `rhs.json`
  entries. Fits of tf, k1s10, k1, k1 saturation identical before and after the merge; workspace tests 217 pass.
  Owner review asked: the gate-script changes (σ of a formula noise and noise_prior from the core's rows), scale
  rows only where σ varies (sbmlsim adds them for every row in likelihood mode: a constant shift, which can move a
  relative ftol stop), Laplace and the backend's sbmlsim surface refuse such problems, no fit of the 5 compared.

## 2026-12-27 owner decisions; steady-state fixes merged; LSMR subproblem (an option)

- Owner (ACCEPTANCE.md, `2108dfd`): G1 steady_state_all's reference uses PhosKinTime's
  `--steady-state-method simulation+newton` (a run flag through `api.problem`'s arguments; its config template has
  no line for it); draws PhosKinTime rejects (`SteadyStateError`) are excluded and recorded; G2's gate-script
  changes accepted; pkt-trf gets SciPy's LSMR subproblem as an option, the dense solve stays the default.
  `gates/g1_random.py --steady-method`, used by G5's G1 part too; smoke test (distributive, 2 draws): pass, worst
  6.2e-9 relative (about 1e-5 against the old reference).
- Steady-state fixes merged (`dfa00d8`, branch `steady-fixes` `1c8fb56`; tests `crates/pkt-sim/tests/steady_fixes.rs`,
  each fix mutation-checked by reverting it): bordered step `[I/h - J, sW; sW^T, 0]` (conserved totals kept; laws
  with exact supports), conservation laws eliminated and balanced in the stability check with the small eigenvalues
  from the inverse, steps out of the non-negative region rejected, ROS2 integration when the continuation stalls (at
  most 4 per block), a settled round kept only at its own initial assignments' residual. Against the gate's old
  reference on the four mechanisms (the branch's `gates/g1_steady_rerun.py`, base binary reproducing the gate's
  counts): kinase_complex 25 -> 95 pass (3 fail, 0 core-failed), saturating_drive 91 -> 96 (3 / 0),
  site_weighted_activity 25 -> 41 (0 / 1), fit_beta 26 -> 45 (0 / 0), primed_site 93 -> 94; the remaining fails pass
  against simulation+newton. Totals drift 0.114 -> 1.7e-15. Other mechanisms' core outputs bit-identical
  (methylation_chain on 8 of 99 cases). Open: site_weighted_activity draw021 (initial assignments do not settle in 50
  rounds). No gate problem pre-equilibrates; eval (setup + one evaluation) of s1500 / s500 / tf identical and as fast
  (CPU 13, 3 interleaved: 1.68 / 0.47 / 0.11 s both).
- pkt-trf `tr_solver = lsmr` (`1cdde00`): ports of SciPy 1.18.1's `lsmr`, `solve_trust_region_2d` (Cholesky, else the
  quartic's real roots from faer's eigenvalues of the companion matrix, as `np.roots`), the 2-column Householder QR
  of `[g_h, gn_h]` (LAPACK's `geqr2` / `org2r`), `right_multiplied_operator` / `regularized_lsq_operator` and TRF's
  regularisation; `select_step` generic over the model, so the dense path is the same code. Checked against SciPy
  with `tr_solver="lsmr"` (`tools/gen_trf_refs.py --lsmr`, fixture `scipy_trf_lsmr.json`: the 22 cases + 2 of
  n = 30; SciPy's self-check reruns the residuals reversed): 23 of 24 by the shared criteria (iterates 1e-8 x, 1e-10
  cost, same counts), both kernel sets. `powell_bounded` failed the rounding-decided rule (final cost within 1e-6
  relative): at Powell's singular minimum (cost 9e-14, true 0) the last step amplifies rounding (x off 2.2e-3 AVX2,
  5.9e-4 portable, SciPy's reversed run 6.6e-5; every earlier iterate as close as SciPy's own rerun; every LSMR solve
  runs its full 4 iterations). **After seeing that**, the case is held to the same success, status, nfev, njev and
  iterations, its cost reported (`tests/scipy_lsmr.rs` `REPORTED`); the shared criteria are unchanged for every
  other case. Exact fixture regenerated: byte-identical.
- Identity after both (develop `dfa00d8` vs `2108dfd`, forced-alignment builds, `runs/exp/lsmr/ident.sh`): 20-start
  fits of tf, k1s10, k1, k1_saturation identical (time keys and the new `ptrf_tr_solver` key aside).
- LSMR at scale, first look (s150, one start, CPU 5): per iteration about the dense cost (20 evaluations: 1.7 s vs
  1.9 s; 140 LSMR iterations per solve), but slower convergence (cost 17.1277 vs 17.12642 after 20 evaluations); a
  full fit at `pktcore-fit`'s tolerances 1e-12 ran past 10 min (dense: 3.6 s, 30 iterations) and was stopped. SciPy's
  2-D subspace step is inexact; measured next: 20-evaluation budgets and full fits at 1e-8 at 150 / 500 / 1500 states.
- LSMR at scale (develop `dfa00d8`, forced-alignment build, one start, `runs/exp/lsmr/scale2.sh`, CPUs 5 / 6):

  | states x params | 20 evaluations, dense / lsmr | fit at ftol = xtol = gtol = 1e-8, dense | same, lsmr |
  |---|---|---|---|
  | 152 x 300 | 2.0 s / 1.8 s | 2.2 s, 18 its, cost 17.1264221 | 22.2 s, 433 its, cost 17.1267340 |
  | 495 x 800 | 31.9 s / 20.9 s | 21.0 s, 14 its, cost 54.2528810 | 230.9 s, 582 its, cost 54.2552032 |
  | 1493 x 1500 | 307 s / 116 s (RSS 808 / 639 MiB) | 249 s, 18 its, cost 158.0663814 | (rerun, below) |

  An LSMR iteration is up to 2.6x cheaper at 1500 states, but SciPy's 2-D subspace step needs 25-40x the
  iterations to its ftol stop and stops at a slightly higher cost (4e-5 relative at 500 states): as a fit, about
  10x slower on these problems. The option stays (owner decision); the dense solve stays the default. What would
  help at scale instead (not started, owner's call): the exact trust-region step with the damped least-squares
  solves done iteratively (LSMR with `damp = sqrt(alpha)` inside SciPy's alpha iteration), which keeps the dense
  path's iterates up to the inner tolerance; at 1500 states the Jacobian alone is about 2.8 s of the 13.8 s per
  dense iteration, so the subproblem's share bounds the gain at about 4x per iteration.
- Review (harness `/code-review high` on `2108dfd..` for pkt-trf and the steady fixes): one finding, fixed in
  `3c57d3b`: a lane that switched from continuation to integration ran ROS2's second stage in the same iteration
  with a stale `k1` and the continuation's shift (the accepted step lost, `hi` perturbed). pkt-sim tests 92 / 92
  with and without the JIT. G1 steady_state_all restarted on `3c57d3b` (the run on `dfa00d8` stopped at
  methylation_chain; until then: 11 of 12 mechanisms pass, combinatorial 1 core failure, kinase_complex 98 pass +
  3 excluded).
- **Sparse factorisation (`structure = "sparse"`, an option; `7bbf806`, `0d90ca5`).** Measured first
  (`examples/bench_sparse_qr.rs` on the dumped Jacobians of the invented scale problems, one CPU): faer's sparse
  QR (COLAMD) of `J_aug` takes 0.016 s at 3170 x 800 and 0.157 s at 8706 x 1500 against 1.16 s and 12.3 s for the
  dense QR + SVD. `pkt_trf::sparse`: `J_aug` compressed from the dense Jacobian's exact zeros, faer's supernodal QR
  (symbolic analysis kept per pattern), `R` by rows, `c = (Qᵀ f_aug)[..n]`; SciPy's `solve_lsq_trust_region` on it
  (Gauss-Newton `-P R⁻¹ c`; for `α > 0` the sparse QR of `[R; √α I]`, `φ'` from `R_α⁻ᵀ p`; `α <= 0` after SciPy's
  last update by refinement on `RᵀR`), its control flow kept; full rank only when certain (rigorous bounds from
  `R` and the columns of `R⁻¹`, the block path's margin), else that iteration dense. Tests (the criteria of
  `tests/structured.rs`, fixed there before measuring): `tests/sparse_structured.rs` (subproblems on 400 + 120 +
  60 + 60 invented problems, rank-deficient and zero-row fallbacks bit for bit, 80 whole runs: counts and active
  masks equal, cost within 1e-10, x within 1e-10 relative), `tests/sparse_path.rs`, `tests/scipy_sparse.rs`
  (SciPy's 22 cases with the sparse path forced: all pass the shared criteria). pkt-trf + pkt-fit 105 / 105 before
  the new tests. Defaults unchanged: 20-start fits of tf, k1s10, k1, k1_saturation identical to `dfa00d8`.
  One start, ftol = xtol = gtol = 1e-8, CPU 13, one binary (`runs/exp/sparse/cmp.sh`):

  | states x params | dense | sparse | iterations (both) | final cost (both) |
  |---|---|---|---|---|
  | 28 x 60 | 0.2 s | 0.1 s | 11 | 2.8438785868 |
  | 152 x 300 | 2.0 s | 1.2 s | 18 | 17.1264221265 |
  | 495 x 800 | 21.4 s (192 MiB) | 5.8 s (139 MiB) | 14 | 54.2528809668 |
  | 1493 x 1500 | 277.6 s (790 MiB) | 60.4 s (614 MiB) | 18 | 158.066381365 |

  Same nfev / njev, every factorisation sparse (the certificate held). At 1500 the factor is 0.35 s per iteration
  (QR 0.16 s, the certificate most of the rest) and the subproblem 0.10-0.17 s (3-5 QRs of `[R; √α I]`); the
  Jacobian is now 67% of the fit (profile `runs/exp/sparse/s1500_sparse.folded`: the tangent sweeps 53%). Its 295
  colours equal the largest row count of the Jacobian (295 parameters reach one residual), so the column colouring
  is at its bound there; further gains at scale need fewer sweeps (reverse mode / bicolouring for the dense rows)
  or sweeps on several threads. Not in `auto` (the gate problems have 59-132 parameters, below any threshold
  considered; a default change is the owner's).
- G1 steady_state_all rerun on `3c57d3b` in progress (tmux `g1steady`): until ligand_receptor every mechanism passes
  except combinatorial (draw043 core_failed: block of 2 states near 1.4e9, max |dy/dt| 1.49e-8 = 2^-26, one rounding
  unit of its rate terms, against the absolute 1e-8; the Newton step there is below one ulp of the state; the rule
  is kept, so it is a fail). kinase_complex's worst relative difference 0.95 is at values under the absolute floor
  (its worst draw at 4.2e-5 of the bound).
- **Owner 2026-12-27: `auto` takes the sparse factorisation from 256 parameters** (`SPARSE_MIN_N`; below it, and
  when the sparse path declines, the earlier block / dense choice). Tests 114 / 114 (pkt-trf + pkt-fit, with
  `auto_uses_sparse_from_threshold`); the four 20-start gate-size fits (59-132 parameters) identical to `dfa00d8`;
  s500 with the default options: 14 sparse factorisations, cost 54.2528809668 as with `sparse` forced.

## 2026-12-27 native SBML / PEtab import (crate `pkt-sbml`, `f607f69`; G4 candidate 4.42×)

- G4 speed item 2 (owner "go ahead"): the same-results candidates left in `docs/SPEEDUPS.md` were #4 (the import)
  and register-layout work already stopped (3a, 3b; the private tape temporaries are 709 of 8178 registers, their
  live set at most 85 per tape: no new case for compaction). Done: #4.
- `pkt-sbml`: SBML Level 3 core (V1, V2) and PEtab v1 -> the core's JSON, Python's `json.dumps` byte for byte; one
  dependency (roxmltree, MIT OR Apache-2.0; `cargo deny check licenses` ok). libsbml's behaviour copied where the
  output depends on it, each measured on libsbml 5.20 first: L3 formulas (n-ary `+ * && ||` incl. parenthesised
  left operands, case-insensitive builtins, `log` = ln, e-notation = mantissa x pow(10, e)), MathML defaults
  (`<log/>` base 10, `<root/>` degree 2), `max`/`min` refused in L3V1. Refused by name: Levels 1-2, required
  packages, quoted tables, units in formulas, chained comparisons, `%`, exponents > 308.
- `pktcore-fit import <dir> <problem.json>`; `eval` / `fit` take a PEtab folder too.
- Parity: `tools/check_import_parity.py` over every local export (`data/`, `runs/`): 785 the same bytes, 251 refused
  by both (all PEtab v2), none different or one-sided. Committed checks on invented inputs: `tests/parity.rs`
  (2 models incl. CRLF, 211 formulas, 1 PEtab problem with conditions, placeholders, priors, correlations;
  expected files from the exporter via `tools/gen_sbml_fixtures.py`).
- Two exporter bugs found by the fixtures, fixed in `python/phoskintime_core/sbml_import.py` (test added, 9 pass):
  function definitions were never inlined (every call refused: `functions or {}` replaced the shared empty dict),
  and every L3V2 document was refused (libsbml's `l3v2extendedmath` plugin taken for a required package). No
  PhosKinTime export uses either: their outputs are unchanged (parity above, rerun after the fix).
- Measured, tf export, CPU 13, 3 runs: import 0.62 s / 91 MB (Python, libsbml) -> 0.03 s / 6.4 MB.
- G4 with the native import (`G4_IMPORT=native gates/g4_speed.sh <run> tgfb_net_small_tf 5 40`, byte check
  before round 1; `runs/g4/tgfb_net_small_tf_native_f607f69/g4.json`, binary `f607f69`): **pass, 4.42×** (median
  12.18 s vs 53.81 s, rounds 4.38-4.44; core peak RSS 18.4 MiB vs 456 MiB, was 89 MiB with the Python import;
  best objective 3.3e-5 rel below the baseline's in every round). The committed G4 result (4.22×, Python import)
  is unchanged: switching the gate's import is an owner decision.
- Review (harness /code-review high on `f607f69`, 8 findings, all fixed): a lexer panic on a non-ASCII character
  (now refused; libsbml itself silently cut such formulas off, 'a \u2013 b' -> 'a', so the exporter refuses them
  too), short and long table rows as csv.DictReader reads them (an extra field ignored outside the condition
  table; a short row's missing estimate refused), prior_correlation values converted as str() / float(),
  a YAML quote only opening a scalar where one starts, NaN breakpoints refused on both sides, the parity tool's
  crash verdict (RS_CRASH: any exit but 0 or 2), and the G4 import marker cleared per run. New fixtures:
  petab_b (read by both), petab_refused (3 problems the exporter refuses). Parity rerun (`runs/parity3.log`):
  786 SAME, 253 BOTH_REFUSE, nothing else; every directory of the earlier run with its earlier verdict.
- Not done: the PyO3 bindings still import PEtab through the Python exporter (`backend.load_petab`); exposing
  `pkt_sbml::petab_json` there would drop libsbml from that path. SBML writing (Route B's edits) not started.

## 2026-12-27 owner decisions: G4 native import, G1 rest-state rounding floor

- **G4, native import (owner):** protocol amended in ACCEPTANCE.md (`6ed0eb5`), `gates/g4_speed.sh` defaults to
  `G4_IMPORT=native` (`dc0df08`). Rerun, binary `56c8e62`: **pass, 4.39×** (median 12.25 s vs 53.72 s, rounds
  4.35-4.44, core peak RSS 18.8 MiB vs 456 MiB) -> `gates/results/g4_tf.json` (the Python-import result 4.22× kept
  as `earlier`). The experiment at `f607f69` gave 4.42×: the two are within the rounds' spread.
- **G1 steady, rounding floor (owner):** rule fixed in ACCEPTANCE.md before code or measurement (`6ed0eb5`):
  `|f_i| <= max(tol, 10 eps sum_j |J_ij||y_j|)` over the block's states; the factor from the Newton floor's
  precedent. Implemented in `56c8e62` (`pkt-sim/src/steady.rs`; only acceptance, the iteration unchanged, so rest
  states are the same bits; `rounding_floor` reported by `pktcore run`, counted by `g1_random.py`). Test with no
  floating-point rest state below |f| = 32; pkt-sim 93/93; workspace 246/246 (+3 ignored) on `4f29567`.
  Full steady_state_all rerun on `56c8e62` running (tmux `g1floor`, `runs/g1_steady_floor.log`, CPUs
  5,21,37,53,69,85); the run on `3c57d3b` (tmux `g1steady`) continues and is recorded as superseded.
- **G1 steady on `3c57d3b` (superseded run) ended:** fail — one draw the core failed in each of combinatorial,
  site_weighted_activity and two_site_groups (`runs/g1_steady_nm2.log`). The floor run on `56c8e62` already passes
  combinatorial; it is still running.

## 2026-12-27 per-lane step control (G5 batch, owner option 1); replacement program started

- **Per-lane step control** (`perlane.rs`, `309ee30`; review fixes `7352c0d`; Newton save/branchless `73f61ab`):
  every lane of a batch without step recording is bit for bit its set alone (`tests/lane_independence.rs`, 8352
  lanes; `newton_paths` `four_lanes_are_their_sets_alone`); one-lane, sensitivity and Jacobian bits unchanged
  (golden hashes split by width, the one-lane hashes equal to `881e08e`'s). Review at high found two defects
  (all-lanes-failed error text, pre-equilibration trigger check per lane), fixed with tests that fail before.
- **Keep criterion not met so far**: single pinned runs of G1 default-start batched jobs, per-lane / shared:
  distributive 6.78 / 5.50 s, combinatorial 20.1 / 17.9 s, primed_site 19.9 / 17.7 s (`73f61ab`); the first build
  (`309ee30`) took 1528 / 1411 s per pass vs shared 1248 / 1367 s (noisy machine). Profile: tape and solve work equal,
  the per-lane Newton bookkeeping is the difference, spread thin; per-lane dense 1/2-state paths gained nothing and
  were dropped. Full 3-round measurement on `73f61ab` running (tmux `perlane`, `runs/perlane_keep/`, CPU 45); the
  result goes to the owner (ACCEPTANCE: not kept or dropped silently). G1/G5 reruns wait for that decision.
- **Replacement program** (owner decision): `docs/PHOSKINTIME_REPLACEMENT.md` (`3cee8c0` survey, `90f8a53` full
  replacement), plan approved; owner: PhosKinTime working branch, no PR until the core is released; ports exact, as
  SIMD/AVX2 Rust crates; libroadrunner/AMICI test-only references. ACCEPTANCE section R (`14af397`): parity classes,
  references, oracle freeze, first items. Workers started in worktrees: B0 binding split + call control, X1 SBML
  writer (first increment), A2 `pkt-wasm` engine (first increment).
- **R-X1 SBML writer merged** (`6ed022d`; gate **fail**, `c439e50`): round trip and libSBML validity pass;
  trajectories fail on 11 of 794 Test Suite cases. Ten come from a bug in both importers (Rust `pkt-sbml` reader and
  the Python exporter, checked on 00471): concentration species are converted with the compartment's `size`
  attribute when an initial assignment sets the size. **Owner (2026-12-27): a bug, fix it in both**; worker started
  (tests first, Rust/Python parity, only affected cases may change, X1 trajectories rerun). 00953 (random event
  order by design; the suite checks only S, which matches) and the writer's model annotation wait for the owner.
- **R-B0 merged** (`c08d398`): `crates/pkt-py` is one module per area (`common`, `problem`, `fit`, `laplace`; empty
  `model`, `scan`, `sens`, `profile`, `gsa` for the next items), PyO3 `multiple-pymethods` (adds `inventory`,
  MIT/Apache), `phoskintime_core.Cancelled` (an `Exception`, not a `CoreError`), `common::Control` (progress/cancel,
  not wired yet). Same bits checked by me: `tools/bits_b0.py` gives the same 398-entry hash for the bindings built
  from develop and from the branch; `python/tests` 94 passed, 5 skipped (python-libsbml). Two stale tests fixed
  (`sparse` is a ptrf structure since `7bbf806`). GATES row R-B0 not run as a whole (python/tests output hash; cancel
  and progress behaviour once wired).
- **Owner decisions on X1** (ACCEPTANCE `b218e18`): no model annotation (the writer lists the fields SBML cannot
  hold); Test Suite trajectories judged on the suite's listed variables. Given to the importer-fix worker, whose
  rerun of the X1 checks covers all three changes.
- **R-X1 pass** (`4419915`): importer fix in both importers (a compartment size set by an initial assignment is the
  compartment's symbol: derived initial assignments, extra reaction `<rid>__per_<C>` for rate/C; newly refused: a
  PEtab override of such a derived species), no model annotation (`Written { text, left_out }`), Test Suite on its
  listed variables. Checked by me: pkt-sbml tests, 00471 imported as 1/C, the gate summary (804/804).
- **StepControl** (`82e267a`, owner: keep both): `per_lane` (default) or `shared`; `shared` reproduces the 50 pinned
  4-lane hashes of `881e08e`. The keep measurement now only chooses the default; the running one is disturbed by the
  workers' load (round 1 per-lane 1935 s against 1245 s in round 0) and is redone on a quiet machine with one binary.
- **R-PB** (owner): the whole PEtab benchmark collection (v1 and v2) as a gate (ACCEPTANCE `fd3a900`), collection
  at `49900951a559` in `data/benchmarks/` (ignored); harness worker started. PEtab v2 import: next item for pkt-sbml.
- Owner, 2026-12-27: goal better mathematically, faster, more efficient; the core stays tunable and standalone
  (`063fe66`, `ce4c7e1`). `Model.simulate_batch` brought into B1 (`3baae05`). Random streams: the core's own (`d2ff28f`).
- Workspace test runs `cargo test --workspace` broke twice from two cargo processes sharing `target-floor` (my
  mistake) and stale objects on the NFS home; now run in a fresh local target under the scratchpad.
- **G1 steady_state_all with the rounding floor** (`56c8e62`, ended): **fail**, 24 of 25 mechanisms pass; the one
  failure is site_weighted_activity draw021, core-side: the outer loop (initial assignments re-evaluated from the
  rest state) did not settle in 50 solves (last change 2.6e-8 > 1e-8): a linearly converging fixed point, not a
  wrong state. Candidate fix (better maths, acceptance unchanged): accelerate that outer iteration (Anderson /
  Newton on the combined fixed point) — to be fixed in ACCEPTANCE before code. `gates/results/g1_random_steady_floor.json`.
- **Merged** A2 `pkt-wasm` (`bc1d604`: parity pass, 32 conformance cases + 25 mechanisms, worst 0.256 of the
  bound; simd128 = scalar bit for bit; wasm ≠ native in the last bits from the platform `pow` in step control),
  B6 `Problem.profile` (`0e867ec`: bits = Rust walk for any thread count; SciPy refits within 1e-6 only at rtol
  1e-11, 3.3e-6 at the defaults — recorded as such), PEtab v2 import (`7fed6ba`: v1 output unchanged on 9877 inputs;
  the collection's two v2 problems are SBML L2, refused until the L2 reader).
- **R-PB harness reviewed** (after its first run, which is not cited): defects 1-3, 5-7 sent back for fixing;
  roadrunner's forward sensitivities unreliable; the gradient at the nominal point is a cancellation residue.
  Owner decisions (`aaa6d9d`): AMICI reference gradient (test-only `.ref-env-amici`, being built), gradient at a
  seeded shifted point, priors as the PEtab specification (one method; the objective may change).
- **Owner decisions** also: libm for every transcendental outside the tapes (`19d34ae`, after B1/B5 merge); B5 loss
  check against sbmlsim on least-squares costs with σ = 1 (`382e1c2`, `51de666`; 36/36 pass, 45 not run, SciPy
  comparison fail 169/176 recorded); Chen_MSB2009: upstream issue #175 is about its measurement table, our 0.3 %
  trajectory difference from its `simulations.tsv` is settled by R-PB once L2 imports.
- **Cleanup** (owner: periodic): 14 finished worktrees, 8 merged branches, 4 old target dirs and scratch builds
  removed (~19 GB); their `runs/` kept under `runs/archive/<branch>/`.
- Started: SBML Level 2 reader (+ `Infinity` bounds in `Problem::from_json`), `rest_settle` (anderson, newton).

- PEtab v1 -> v2 writer (`pkt_sbml::petab_v1_to_v2`, `_core.petab_v1_to_v2`), 2026-12-30: gate PW pass (`gates/results/petab_v2_writer.json`). PhosKinTime wiring (`exchange/petab.py convert`) not done; the core v2 import still refuses log-normal / log-uniform priors.

- Solver literature gap search, 2026-12-31: `docs/SOLVER_GAPS.md` (18 ranked gaps against W1-W6 of the solver brief, sources by title and DOI/URL, coverage and unverified items listed in its sections 3-5). Literature only; nothing measured, no code changed.
