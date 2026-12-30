# Solvers of phoskintime-core: specification and brief for a literature gap search

Written 2026-12-30 (develop after `ec18bff`). It does two jobs:
1. It specifies every numerical solver in the core, from the source.
2. It is the brief for a new session that searches the recent literature for what the core lacks against the state of
   the art.

Everything below comes from the code (module docs, enums, defaults) or from a recorded measurement with its file;
nothing is estimated. Where a statement needs the source, the file is named.

## 0. Brief for the new session (read first)

**Task.** Search the literature for each solver area below:
- what the state of the art offers that the core does not;
- where the core's choice is known to be weaker;
- what would fix the measured weaknesses in section 9.

The literature in scope: numerical analysis, systems-biology simulation and parameter-estimation tools, and the
scientific-ML/ODE libraries. Weight the last five years most.

The result is a ranked gap list, each entry giving:
- the gap;
- the evidence (paper or tool, with a DOI or URL);
- why it matters for the core's models: stiff, block-triangular reaction networks of 2-500 states, batches of 10²-10⁵
  parameter sets, fits with 10-1000 parameters;
- the expected gain, stated as the source states it, never invented;
- the effort;
- licence constraints.

**Where to write.** `docs/SOLVER_GAPS.md` on `develop`, committed. Don't push; the owner pushes or asks for it.

**Project rules that bind the session.** All are in `CLAUDE.md` and the memory index; these matter most here:
- No person names in committed text. Cite works by title, venue, year and DOI only, never by author.
- No claim without a source. No timing claim without a measurement (rule 6).
- A licence gap counts as a gap: only BSD/MIT/Apache-compatible code may enter. GPL or source-available
  implementations can be cited as prior art, never ported (rule 7).
- No data in git (rule 3). This task needs none.
- Questions go to the owner through AskUserQuestion. Subagents only if the owner allows them; on 2026-12-30 the
  owner allowed none.
- The tools are WebSearch (standard first, extended for niche or recent work), OpenAlex/Consensus/PubMed/arXiv where
  available, and WebFetch through the web-fetch agent.

**Comparators to cover at least.** SUNDIALS (CVODE/CVODES, IDA/IDAS, ARKODE), DifferentialEquations.jl /
SciMLSensitivity.jl, diffrax/optimistix, AMICI, libroadrunner, COPASI, Data2Dynamics, pyPESTO/PEtab tooling, CasADi,
JAX/Equinox ODE work, Ceres/least-squares literature, and the parallel-in-time literature (Parareal, PFASST).

## 1. Architecture that every solver shares

- **Model → tapes.** A model (`phoskintime-core-model/1`, from SBML/PEtab) is compiled into straight-line register
  tapes, with constant folding, common-subexpression sharing, and generated derivative instructions in forward and
  reverse mode (`pkt-kernels/src/tape.rs`).
- **Execution.** The tapes run on SIMD lanes, one parameter set per lane: AVX2, NEON, wasm simd128, and portable
  code as the bit reference. Optional native code: Cranelift at one lane, hand-written AVX2 at 8 and 16 lanes, both
  bit-identical to the interpreter (`pkt-kernels`).
- **Block structure.** States are grouped into strongly connected components in topological order
  (`pkt-sim/src/structure.rs`). Every implicit solve runs block by block on the exact block Jacobian.
- **Linear algebra.**
  - Blocks up to `DENSE_MAX = 16` states: dense LU per lane with partial pivoting (`pkt-linalg`).
  - Larger blocks: sparse LU (faer's simplicial numeric LU, refilled in place). The pivot order of one factorisation
    is replayed across lanes and steps, and a lane that would pivot otherwise is factored alone (`solver/splu.rs`).
  - Supernodal structures use faer's `solvers::Lu`.
- **Bit reproducibility.**
  - Results don't depend on thread count.
  - With per-lane step control, each lane is bit-identical to its set run alone (`solver/perlane.rs`).
  - With shared step control (the default), a lane is the bits of its batch and within tolerance of its set alone.
- **Defaults** (`SimOptions::default`, `solver/mod.rs`): `rtol 1e-8`, `atol 1e-10`, `newton_max 12`,
  `newton_tol 1e-3`, shared step control, method SDIRK4 (owner decision 54, 2026-12-30). Fits use KenCarp5
  (`FitOptions::default`, `pkt-fit/src/fit.rs`).

## 2. Time integrators (`pkt-sim/src/integrate`, `solver/sdirk.rs`)

`Method::ALL`, 23 methods. The names are as `Method::from_name` reads them.

| Family | Methods | Notes |
|---|---|---|
| SDIRK (own) | `sdirk4` | 5 stages, γ = 1/4, L-stable, stiffly accurate, order 4(3); #110's prototype; simulation default |
| ESDIRK (diffrax tableaux) | `kvaerno3/4/5`, `kencarp3/4/5` (implicit tableau of the IMEX pair only), `sil3`, `implicit_euler` (trapezoidal estimate) | KenCarp5 is the fit default |
| Explicit (diffrax) | `euler`, `heun`, `midpoint`, `ralston`, `bosh3`, `tsit5`, `dopri5`, `dopri8` | Euler has no estimate: constant steps only |
| Explicit (SciPy) | `rk23`, `rk45`, `dop853` | SciPy's error estimates, DOP853's combined 5/3 norm |
| Collocation | `radau` (Radau IIA order 5, after SciPy) | exact Jacobian; the error estimate uses the block-diagonal part of `MU_REAL/h - J`; Newton starts at zero increments |
| Multistep | `bdf` (variable-order BDF/NDF after SciPy), `lsoda` (Adams 1-12 / BDF 1-5 with stiffness switching, Nordsieck, own re-implementation) | interpolate their outputs; lanes share step and order |

- **Implicit stages.**
  - Simplified Newton on the exact block Jacobian.
  - Factors of `I - h a_ii J` are kept across stages and steps.
  - Stopping uses the contraction estimate θ: the error left is at most θ/(1-θ) times the last correction, tested
    against `newton_tol`. A step is declared slow at `newton_max`, or when the worst correction exceeds 0.9 of the
    one before (`rk.rs` ~740-870).
  - Predictors: diffrax's `a_pred` where the tableau has one.
- **Step control** (`Controller`, `rk.rs:332`):
  - Default is the core's classic I-controller: safety 0.9 times err^(-1/order), within [0.2, 5], at most 1 right
    after a rejection.
  - The other presets: diffrax's PID (`pcoeff`, `icoeff`, `dcoeff`; `factormax 10`), SciPy's I-controller, and
    constant steps.
  - `dtmax`; `no_shrink_on_accept` (as diffrax).
  - A Newton failure shrinks the step by 0.25.
  - Error norm: RMS of the scaled error `e_i / (atol + rtol max(|y_i|, |y_i_new|))`, taking the worst lane under
    shared control.
  - Radau, BDF and LSODA take only `dtmax`; any other controller setting is refused.
- **Step control modes.** Shared (worst lane) is the default. Per-lane control applies to one-step methods only; it
  keeps per-lane time, step, history, stops, Newton and factors, with SIMD arithmetic still shared.
- **Outputs.**
  - `OutputMode::Stop` (default): each output time ends a step.
  - `OutputMode::Step`: steps don't depend on the output times, and an output inside a step comes from a side step
    on a fresh work buffer. This is the core's substitute for dense output in one-step methods; no continuous
    extension of the RK tableaux is used.
- **Discontinuities.**
  - Breakpoints: literal ones, switch times of `piecewise` conditions on constants (`solver/switches.rs`), and
    τ-conditioned time-resolved weights.
  - Timed changes of constants and states.
  - A step never crosses a stop.
- **State events** (`solver/stevent.rs`):
  - Run one lane at a time.
  - Each accepted step's trigger is sampled at 1/4, 1/2, 3/4 and 1. RK methods use cubic Hermite from the end
    states and rates; BDF uses its interpolant.
  - The root is located to `EVENT_TOL max(1,|t|)` by Illinois (one relational comparison) or by bisection. For each
    trial point, RK methods take the step again from its start.
  - Two switches of one trigger between two samples are missed (a documented limit).
  - Delays, priorities and persistence follow SBML semantics.
- **`delay(x, d)`** (`solver/delay.rs`): method of steps, on the cubic Hermite interpolant of the accepted steps.
- **DAEs** (`solver/dae.rs`):
  - Semi-explicit index 1 only; algebraic rules give a zero row in the mass matrix.
  - Radau5 and BDF solve them in their Newton iterations and leave the algebraic variables out of the error test.
  - Consistent initialisation (at the start, after events and changes, at outputs) uses damped block Newton.
  - Higher index is not supported.

## 3. Steady states (`pkt-sim/src/steady.rs`)

- Time is held at `t_hold`; blocks are solved in topological order.
- **Per block: pseudo-transient continuation.**
  - The system is `(I/h - J) dy = f(y)` on the exact block Jacobian.
  - `h` grows by switched evolution relaxation (at least doubled after acceptance, quartered after a rejection)
    until the iteration is Newton's.
  - Stop: `max|f| <= 1e-4 tol`, then up to `POLISH` steps more.
- **Conservation laws.** An orthonormal basis W of the laws, with exact supports (one-sided Jacobi SVD, fixed order).
  Each step solves the bordered system `[I/h - J, sW; sW^T, 0]`.
- **Positivity.** A step that takes a state below `-tol` is rejected.
- **Fallback.** On stagnation, the block is integrated in time by ROS2: two stages, one factorisation, embedded
  first-order estimate.
- **Acceptance** (PhosKinTime's rule):
  - `max|dy/dt| <= tol`, with a per-state rounding floor `max(tol, ROUNDING_FLOOR eps Σ_j |J_ij||y_j|)`;
  - all states `>= -tol`;
  - every eigenvalue of the conservation-reduced, balanced block Jacobian has a negative real part. Small
    eigenvalues come from the inverse. The check is skipped and reported above `EIGEN_MAX_STATES`.
- **Rest settle modes** (`RestSettle`): simulation, Newton, simulation+newton.
- Pre-equilibration runs on top of this.

## 4. Sensitivities and adjoints (`pkt-sim/src/grad`)

- **Forward sensitivities** (`sens.rs`):
  - RK methods: the exact tangent of the discretisation, consistent with the discrete adjoint. Per stage and block,
    `(I - g J_bb) dk_b = J_bb dr_b + c_b`; one factor serves all directions, W directions run on the lanes.
  - BDF and LSODA: the tangent of the recorded multistep operations, with the corrector solved directly per direction
    and step and order decisions held (CVODES's staggered direct method).
  - Covered: time-triggered events whose times don't depend on a differentiated constant, timed changes, given start
    states, and steady-state starts (implicit function theorem on the conservation-reduced blocks).
- **Adjoints** (`adjoint.rs`, `Adjoint`):
  - `Discrete(Checkpoint)`: the exact adjoint of the RK discretisation (discretise-then-optimise, like diffrax's
    `RecursiveCheckpointAdjoint`). Transposed block factors are solved in reverse topological order. Checkpoints:
    `All`, `Every(K)`, or `Bisection` (O(log N) stored states, O(N log N) recomputation).
  - `Interpolated`: the continuous adjoint, solved backward by an implicit DIRK on transposed block solves, with the
    forward solution from cubic Hermite (like CVODES).
  - `Backsolve`: like diffrax's `BacksolveAdjoint`, an explicit method backward; unreliable for stiff systems.
  - Common to all three: VJPs on reverse-mode tapes over the lanes. Step sizes are not differentiated. Steady-state
    starts use the implicit function theorem, one transposed solve (like AMICI).
- **Events** (`events.rs`): saltation jump conditions, including the trigger-time sensitivity for state and time
  events.
- **Refused by name:** adjoints with event delays, `delay()`, or timed changes.
- **Second order:** none (no Hessian-vector products or forward-over-adjoint). Laplace and Fisher use J^T J from
  first-order sensitivities.

## 5. Least squares and optimisation (`pkt-trf`, `pkt-fit`)

- **`ptrf`** (default; `pkt-trf`): a port of SciPy 1.18.1's `least_squares(method="trf")`, bounded and unbounded,
  with `x_scale`.
  - **Factorisation:**
    - dense: rows sorted into a staircase, then Householder QR applying reflectors to `f_aug` (no Q), then a
      fixed-order Jacobi SVD of R;
    - block-angular J (local blocks plus global columns, detected from exact zeros): QR per block, then the global
      rows (`Structure::Auto` picks it when worth it);
    - sparse QR from 256 parameters (`Structure::Sparse`; owner, 2026-12-27);
    - LSMR with SciPy's 2-D subspace trust-region model (`tr_solver="lsmr"`).
  - AVX2+FMA kernels with a bit-identical portable path.
  - Losses: linear, Huber, soft_l1, Cauchy, arctan (SciPy's).
  - Tolerances `gtol`/`ftol`/`xtol` = 1e-8; `max_nfev` 100 per parameter.
- **Other optimizers** (`Optimizer`): basin's TRF (faer thin SVD), bounded Levenberg–Marquardt, L-BFGS-B and TNC on
  ½Σr², and differential evolution (threads, bit-identical) with a ptrf polish.
- **Around a fit:**
  - Multistart on threads, with log-uniform, uniform and LHS start designs.
  - Distinct optima.
  - Profile likelihoods: a walk with jittered restarts and step halving/growth, plus branch-jump diagnostics.
  - Laplace (Fisher from J^T J, singular F gives `log_det = -inf` at `rank_tol`).
  - Empirical Bayes; the MCMC target density in lanes and threads.
  - Bands by Laplace draws or the delta method.
  - GSA: Sobol, Morris, FAST and LHS designs with their estimators.
  - Experiment-design matrices.
- **Objective (fixed, rule 4):** PhosKinTime's likelihood and priors, estimated and state-dependent noise, cost
  constants, time-resolved weights (#125).

## 6. Bifurcation (`pkt-bif`, vendored bifurcata-rs `b30aa09`, MIT)

- Equilibrium continuation by pseudo-arclength, with fold, branch-point and Hopf detection, normal forms and branch
  switching.
- Two-parameter fold and Hopf curves: cusp and Bogdanov-Takens points, bialternate products.
- Periodic orbits by collocation, with codim-2 points of cycles.
- Hybrid cycles through events: multi-segment collocation, Floquet multipliers with saltation matrices.
- Derivatives are exact nested tangents from the core's tapes. Conservation reduction treats totals as parameters.
- Gate results: analytic 37/37 pass. BifurcationKit comparison fails (9 pass; see `GATES.md`).

## 7. Other numerical pieces

- Batched scans (`scan.rs`): sample matrices in lanes over threads, with per-sample timed changes.
- Browser: wasm simd128 engine, worker pool, in-page fits (`pkt-wasm`, `web/`).
- No stochastic simulation (SSA/tau-leaping), no SDEs, no PDE/spatial, no parallel-in-time, no GPU, no
  automatic-differentiation interface to outside frameworks (JAX/PyTorch).

## 8. What the core refuses by name

Features outside the format or solver fail with `UnsupportedError` naming the feature. For the solvers:
- DAEs of index above 1;
- adjoints with delays or timed changes;
- per-lane control with state events, `delay()`, legacy SDIRK4 or recorded steps;
- `OutputMode::Step` with state events, per-lane control, `delay()`, legacy SDIRK4 or recorded steps/states/stages;
- controller settings other than `dtmax` for Radau, BDF and LSODA.

The full list comes from `grep -rn Unsupported crates/`.

## 9. Measured weaknesses (each with its source) — the search should explain or fix these

1. **KenCarp5 global error at the default tolerances** (decision 54, `DECISIONS_PENDING.md`).
   - G1 default start fails on two of 25 mechanisms: sequential 21 and combinatorial 5 of 101 draws over the bound,
     worst 6.2×. The bound is `1e-6 max|ref| + 1e-10` against libroadrunner at 1e-12.
   - Per-step errors at tolerance add up over about 300 steps on small states: 1.8e-9 against a bound of about 3e-10
     near 2e-4.
   - SDIRK4 passes (worst 0.18) with about 12× more steps, because its error estimate is conservative.
   - Newton tolerance has no effect. KenCarp4: 9 of 31 fail. KenCarp5 at atol 1e-12 still fails 4 of 31 under the
     gate's floor.
   - KenCarp5 was 5.6× faster than SDIRK4 on the G1 jobs (`docs/BENCHMARKS.md`, 2026-12-24); the revert gives that
     up.
   - Search: tolerance proportionality and global-error control for ESDIRK methods; calibrated tolerances; global
     error estimation (adjoint- or defect-based) and its cost; controllers that bound global rather than local error;
     error estimators of SDIRK/ESDIRK pairs.
2. **PEtab benchmark collection** (PB gate: 30 pass, 7 fail of 37).
   - Four fails (Borghans, Crauste, Fiedler, Fujita) are KenCarp5 global error at 1e-10, the same cause as item 1.
   - Froehlich: not finished within 1 h (large model).
   - Isensee: no accepted pre-equilibration.
   - Giordano: 3.1× the bound.
   - Search: what AMICI/CVODES do on these problems (BDF with sparse KLU, steady-state Newton plus a simulation
     fallback), and the speed of large-model sensitivities.
3. **G5 batch composition.** Under shared step control, 18 of 15150 sets differ from the set alone beyond the G1
   rule (worst 1.70 of the bound). Per-lane control fixes it but is an option. Search: batched or vectorised ODE
   solving with independent step control at SIMD/GPU speed (vmap'd adaptive solvers, ensemble GPU kernels).
4. **G3 combinatorial fit rate.** 6/20 converged against the reference's 7/20 (`GATES.md`). Search: globalisation of
   multistart least squares (hybrid local/global, scatter search, parameter-space reductions).
5. **BifurcationKit comparison** fails on part of the set (`GATES.md`, Bif rows).
6. **Speed.** G4: PhosKinTime end to end 4.39× faster than the reference (median 12.25 s vs 53.72 s). BDF is the
   fastest method on most G1 jobs (`docs/BENCHMARKS.md`).

## 10. Areas to search (questions, not conclusions)

- **Integrators:**
  - Rosenbrock/W-methods (ROS3P, Rodas4/5, Rodas5P) with exact Jacobians for small stiff blocks;
  - IMEX use of the KenCarp pairs (the core uses only the implicit tableaux);
  - exponential integrators;
  - extrapolation methods;
  - variable-order ESDIRK;
  - dense output and continuous extensions of SDIRK/ESDIRK (the core has none; it uses side steps);
  - stage-value predictors;
  - Jacobian reuse and refactorisation heuristics (CVODE's γ-ratio rules);
  - inexact Newton and Newton-Krylov for large blocks;
  - positivity-preserving and conservation-preserving schemes for reaction networks (modified Patankar).
- **Linear algebra:** KLU-style sparse LU with refactorisation; batched small-matrix kernels; mixed precision;
  structure exploitation beyond block triangularity (BTF plus nested dissection).
- **Sensitivities:**
  - adjoints with discontinuities and delays;
  - second-order adjoints and Hessian-vector products for Newton-type fitting and Laplace;
  - checkpointing optimality (revolve);
  - continuous vs discrete adjoint accuracy for stiff systems;
  - steady-state adjoints with singular Jacobians.
- **Steady states:** homotopy continuation for all steady states (polynomial systems); deflation; certified methods;
  reduced Newton on conservation laws vs PTC.
- **Fitting:**
  - hierarchical optimisation (analytic scaling, offset and noise parameters);
  - adjoint-gradient fitting for large parameter counts;
  - Gauss-Newton variants with second-order correction;
  - geodesic acceleration;
  - robust or outlier-aware likelihoods;
  - identifiability-aware reparametrisation;
  - Bayesian inference at scale (NUTS, SMC, ABC; decision 51 for 0.2+).
- **Events:** reliable zero detection (event location with guaranteed detection of double crossings, interval
  methods); Zeno handling.
- **Batching and hardware:** GPU ensemble solvers for stiff systems; vectorised adaptive stepping with lane masking.
- **Verification:** global error estimation as a reported quantity; manufactured solutions; interval/validated
  integration.

## 11. Where the evidence lives in the repository

`ACCEPTANCE.md` (tolerances), `GATES.md` (every gate with its command and result file), `DECISIONS_PENDING.md`
(owner decisions; 52-54 are the release decisions), `docs/BENCHMARKS.md`, `docs/PETAB_BENCHMARKS.md`,
`docs/SPEEDUPS.md`, `docs/ARCHITECTURE.md`, `docs/ENGINE_GAPS_EVENTS.md`, `docs/BIFURCATION_DESIGN.md`,
`docs/SBML_STEADY_STATE.md`, `CHANGELOG.md`, `PROGRESS.md`.

The G1 diagnosis behind decision 54 reran failing and passing draws under method and tolerance variants against
the reference (`pktcore run` jobs now take `newton_tol` for this); its numbers are in decision 54, the script is not
in git.
