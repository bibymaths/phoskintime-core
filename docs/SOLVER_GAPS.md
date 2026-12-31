# Solver gaps against the literature

State at `ec18bff` (develop), search run 2026-12-31. This is the ranked gap list asked for by the solver brief of
2026-12-30: what the literature and the comparator tools offer that the core's solvers lack, and what bears on the
measured weaknesses W1-W6 (section 9 of the brief: W1 KenCarp5 global error, W2 PEtab collection, W3 batch
composition, W4 combinatorial fit rate, W5 BifurcationKit comparison, W6 speed).

How to read it:

- **Evidence** is a paper or tool page from section 6, cited as `[Sn]` by title, venue, year and DOI or URL.
- **Gain** is what the source states for its own setting. No figure below was measured on the core; every one needs
  a core measurement before it counts (rule 6). Where a source gives no figure, the entry says so.
- **Inference** marks reasoning of this document from the brief's numbers or from the code description. It is not a
  measurement and not a source statement.
- **Licence** follows rule 7. A licence marked *unchecked* was not read in this session (section 5).
- Nothing here changes equations, objective, likelihood, priors or bounds (rule 4), and nothing proposes weakening a
  tolerance or a gate (rule 5).

This pass is incomplete. Section 4 lists what was searched without finding a gap, and what was not searched at all.

## 1. Ranked list

Order: first what explains or could fix a measured weakness, then what removes a named refusal or documented limit,
then the rest. Effort: S = within an existing module, M = a new module on existing machinery, L = new machinery.

| # | Gap | Bears on | Effort | Licence | Measured on the core |
|---|---|---|---|---|---|
| G-01 | Global error is neither controlled nor reported; local tolerances are not calibrated to it | W1, W2 (4 fails) | S-M | methods only | partial (2026-12-30): KenCarp5 at k = 0.003 (rtol 3e-11, atol 3e-13) passes G1 on sequential and combinatorial (0/101 each, worst 0.44 / 0.37 of the bound, the rule as written); 3.1x / 3.3x fewer steps and 1.8x / 1.9x less wall time than SDIRK4 at the defaults (one run each, one pinned CPU, loaded host); other 23 mechanisms not run (`runs/g01_calib/sweep/`); options 2 and 3 implemented (opt-in, 28d613a): `Compiled::simulate_global` (estimate by reintegration, control by tolerance rescaling), unit tests only; reported for problems too (opt-in, 2026-12-31): `Problem::evaluate_global` (the outputs `evaluate` scores, every experiment, G1's form of bound; the evaluation at the accepted tolerances bit for bit `evaluate`'s; the estimate within a factor 2 of the true error and the controlled run within the target on an invented closed form, `pkt-problem/tests/global_error.rs`), CLI `pktcore-fit eval --global-error [--ge-rel --ge-abs --ge-refine --ge-passes]`; not a default, no calibration sweep run |
| G-02 | No Rosenbrock-Wanner integrator (Rodas4P/5P class) for the small stiff blocks | W1, W6 | M-L | coefficients from papers | implemented (opt-in, 02d861f): `Method::Rodas4P` / `Rodas5P`; unit tests only, not measured on G1 or W1/W6 |
| G-03 | ESDIRK set stops at the 2001 pairs; no dense output, later pairs or predictors from the reviews | W1 | S-M | coefficients from papers | implemented (opt-in, a5bc2c4, a60ea9e): `OutputMode::Dense`, `KenCarp47` / `KenCarp58`; provenance in section 5; unit tests only, not measured |
| G-04 | Independent step control is an option with exclusions, not the fast default | W3 | M | methods only | partly (opt-in): per-lane control now takes `OutputMode::Step` / `Dense` (each lane alone, like the multistep methods, Rosenbrock, state events and `delay()`); then in the SIMD per-lane loop (lanes step together, each lane's outputs from its own side steps or interpolant on a one-lane work); the Rosenbrock methods in the SIMD loop too (2026-12-31, the shared step's operations per lane, also with time-reading and switching rates); lanes equal their sets alone bit for bit (`tests/perlane_cases.rs`); the multistep methods, state events and `delay()` still run each lane alone; open, recorded and stopped (owner 2026-12-31): sized at 1-2 days (design below); the default is not changed; not measured |
| G-05 | Trust-region least squares has no second-order step correction (geodesic acceleration) | W4 | M | methods only | implemented (opt-in, 862c25e): `pkt_trf::Options::geodesic`, `FitOptions::ptrf_geodesic`; unit tests only, not measured on W4 |
| G-06 | Globalisation is multistart or differential evolution; no hybrid scatter search | W4 | M | reference code unchecked | implemented (opt-in, 4c6646b): `Optimizer::Ess`; unit tests only, not measured on W4 |
| G-07 | No hierarchical (inner analytic) solve for scaling, offset and noise parameters | fits, W4 | M | methods only | implemented (opt-in, 508de69): `FitOptions::inner`, exactness conditions derived and checked in `pkt_problem::problem::hierarchical`; invented problem 34→9 evaluations to the same optimum; not measured on fits |
| G-08 | Large models: fit path is forward-Jacobian least squares; no adjoint-gradient fit path | W2 (Froehlich) | M-L | KLU is LGPL (prior art only) | implemented (opt-in, 7f7f40b): `Problem::gradient_adjoint`, `FitOptions::adjoint` (lbfgsb, tnc); equals Jᵀr to 1e-15 (discrete adjoint); Froehlich profile not run |
| G-09 | Pre-equilibration: comparators' steady-state practice not yet compared case by case | W2 (Isensee) | S (diagnosis) | n/a | diagnosed and fixed opt-in (2026-12-31): Isensee is rejected by the eigenvalue condition alone. Rates fixed at 0 in its pre-equilibration make 12 of 20 states of one block neutral (they keep their start values; no rate depends on two of them: a zero Jacobian column, an exact zero eigenvalue that is no conservation law). AMICI checks the residual only. `SimOptions::neutral_sets` (CLI `--neutral-sets`, C API `neutral_sets`; default false) sets the neutral states of every block aside, exactly (block triangular Jacobian, checked), and judges the rest conservation-reduced; the steady-state sensitivities use the matching basis. Isensee then passes PB's rule against AMICI 1.3.0 (nll 1.3e-4, simulations 6.9e-3 of the bound; `gates/results/g09_isensee_neutral_sets.json`, one case, the option on); its Jacobian matches central differences in 43 of 46 columns (worst 9.4e-8 relative), the other 3 (norms 2e-4 to 1e-3 of ~10) are difference-noise limited (2.4e-6 to 3.9e-6 at h ~ 1e-3, then growing). Invented model: rejected without, accepted with, values and sensitivities (8.8e-10 of central differences) in `pkt-sim/tests/preequilibration_neutral_sets.rs`. The PB gate (default options) is unchanged: Isensee stays fail there |
| G-10 | No second-order sensitivities (Hessian-vector products, second-order adjoints) | Laplace, profiles | M-L | methods only | implemented (opt-in, a336990, fa17870 and this commit): `pkt_model::tangent::tangent_model` (forward over forward), `Problem::hessian_vector` and `Problem::hessian_vector_adjoint` (second-order adjoint, one forward and one backward run per experiment); equal to each other to 4e-15 (discrete adjoint), to central differences of Jᵀr to their truncation error; not measured |
| G-11 | Adjoints refuse timed changes (and delays) | refusal | S-M | methods only | timed changes implemented (opt-in, e1a383b): `Compiled::gradient_changes` (discrete adjoint, no events), within 3e-10 of central differences. delay(): forward mode through the tangent model (`tangent_model` differentiates `delay(x, d)` as `x'(t-d) - ẋ(t-d) d'`, written without nested delays; a `d` that varies in time is refused), within 3e-8 of central differences on invented delay equations (`tests/tangent_delay.rs`); `Problem::jacobian` of delay models by one tangent run per parameter (6e-10 relative of central differences, `pkt-problem/tests/delay_jacobian.rs`); the interpolated continuous adjoint through `delay(state, number or constant)` without events (`grad/delay_adjoint.rs`: the advanced term `z̄(t + d)` from the adjoint already integrated, steps capped below the shortest delay; the delay constants' and the start's shares), within 1.3e-7 relative of central differences for rate constants, two delays and the start values (`tests/delay_adjoint.rs`), `Problem::gradient_adjoint` equal to Jᵀr to 1e-9; general forms since 2026-12-31: `delay(X, d)` with X any expression of time, states, constants and discrete variables and d a number or an expression of constants (each delay's reverse tapes of X and d; the source `(∂X/∂y)ᵀ z̄(t + d)`, the constants' `∫ (∂X/∂p)ᵀ z̄`, the delay's `-∫ z̄ Ẋ(t - d) ∂d/∂p`), and outputs that read a delayed value (a jump of λ at `t_i - d`, or into the start before t0): within 2.5e-7 relative of central differences on an invented model with all three (`tests/delay_adjoint.rs`); the discrete adjoint (`Checkpoint::All`; checkpoints refused, the history needs every step) since 2026-12-31: the forward map with its history differentiated exactly, the Hermite nodes' states and rates and the steps' times, which move with the delays' stops `a + j d` (a = t0 or a knot): within 1.6e-10 / 3.5e-8 / 5.2e-7 relative of central differences on the three invented models (closer than the interpolated adjoint); across events too (the history split at each jump, `jump_back` with what the instant's delayed stops `τ + j d` add to dL/dτ, the mesh's own share at the instant left to the jump conditions): within 4.6e-8 relative of central differences on a delay equation with a time event at a constant's time and a state event (`discrete_delay_adjoint_across_events`), the event time and threshold included; refused: an event whose trigger or values read a delayed value, a delay() of a discrete variable with events, the interpolated adjoint with events; Backsolve refused by design (owner 2026-12-31: a delay equation is not integrated backward from T, it reads the earlier y(t - d); with the forward run stored it is the interpolated adjoint; the message says so); a d that changes in time and an X that reads an assignment are still refused. Noted: `simulate_from` replaces the start but the history before t0 stays the model's initial values (X(0.5) = 1.55 for y0 = 2 in `dX/dt = -0.9 X(t - 0.7)`, where 1.1 follows from history = start); unchanged. Found on the way: `delay()`'s cubic history was never error-controlled, so with steps capped at the delay a run could stay 1.7e-6 off the exact solution whatever rtol (`tests/delay_history.rs`); `SimOptions::delay_history_control` (opt-in) checks each step's interpolant against a half step and brings the error to the order of rtol; not measured |
| G-12 | State events: two switches between samples are missed | documented limit | M | methods only | implemented (opt-in, 453497a): `SimOptions::event_isolation` (Runge-Kutta; margins affine in states and time); unit test finds a switch the four samples miss; other triggers keep the samples; not measured |
| G-13 | Jacobian/factor reuse and Newton limits differ from CVODE's published heuristics | W6 | S | BSD-3 (unchecked) | implemented (opt-in, 48c655c): `SimOptions::reuse`, `FactorReuse::cvode()`; Robertson Jacobian evaluations 25→9 (KenCarp5), 251→33 (SDIRK4) in `tests/reuse.rs`; not measured on W6 |
| G-14 | Checkpointing is all / every K / bisection; no optimal online or multistage schedule | adjoint memory | S-M | methods only | implemented (opt-in, f035d67): `Checkpoint::Binomial(c)` (revolve's split, optimal against the DP to L 80, C 6); same gradient bits as bisection; not measured |
| G-15 | No positivity- or conservation-preserving integration | robustness | M | methods only | implemented (opt-in, 79e3a50): `Compiled::simulate_patankar` with `PatankarForm::Positive` / `Conservative` (MPRK22: mass to 7e-15 on Robertson); unit tests only, not measured |
| G-16 | No within-method parallel extrapolation for a single stiff solve | W6 (single runs) | M | MIT (unchecked) | implemented (opt-in, 5f7c9a9): `Compiled::simulate_extrapolated` (linearly implicit Euler extrapolation on the blocks, rows on threads, the same bits for any thread count); unit tests only, no timing measured |
| G-17 | Steady states: one per start; no all-solutions method for polynomial systems | multistability | L | MIT (unchecked) | implemented (opt-in): `pkt_bif::homotopy::all_steady_states` (polynomial rates, conservation laws as totals, total-degree homotopy with γ, stability on the conservation class); reaches the Bezout bound on invented models, counts diverged and failed paths; rational (Michaelis-Menten, integer Hill) laws cleared of denominators, their roots dropped where a denominator vanishes; not measured |
| G-18 | No GPU ensemble path, no mixed precision | scale | L | see entry | mixed precision implemented (opt-in): `SimOptions::factor_precision = FactorPrecision::Single` (f32 dense block factors, f64 Newton; reproducible bits; tolerances met on Robertson for SDIRK4, KenCarp4/5, Kvaerno5); f64 storage on the CPU, no speed claimed. GPU ensemble path (opt-in crate `pkt-gpu`, wgpu compute): the model written as WGSL (assignments in dependency order, reactions, rate rules, `piecewise` as `select`), one invocation per set, Dormand-Prince 5(4) in f32 with per-set step control, breakpoints as stops; start states from the CPU compiler; events, `delay()`, algebraic rules, steady-state starts and `factorial` refused. The generated shader validates with naga (no device needed); on Mesa llvmpipe (GL backend, a CPU device: the NVIDIA driver here was broken) 512 sets of an invented cascade agree with the CPU core within 1.6e-4 relative at rtol 1e-5 (`crates/pkt-gpu/tests/gpu.rs`, the device test `#[ignore]`d: run with `--ignored`); explicit only (no implicit method on the device), single precision; not run on a real GPU, no speed claimed |

## 2. Entries

### G-01 Global error: control, calibration, reporting

- **Gap.** The controller bounds the local error estimate per step. G1 and the PEtab gate bound the global error.
  Nothing in the core connects the two or reports the second.
- **Evidence.**
  - The relation is known as tolerance proportionality: the global error lies between `c TOL` and `C TOL`, which
    is reached only with a careful implementation of the step-size selection [S18]. The step-size rules
    that give it for explicit pairs are in [S14].
  - A two-pass control built on it: integrate, estimate the global error at the end point, and if it exceeds the
    target rescale the local tolerances by `target / estimate` and integrate again. The second run is needed only
    when the check fails. Tested with a third-order Rosenbrock method; on the stiff test problems the classical
    estimate (first variational equation) stayed near the true error, the adjoint estimate within a factor of about
    2 to 4 [S15].
  - Adjoint-based a posteriori estimation with a condition estimate of the ODE and a control algorithm built on the
    local error estimates [S16].
  - Time-stepping schemes that carry a global error estimate along with the solution, written as general linear
    methods, with explicit self-starting examples [S17].
  - For biological ODE models: tolerances should not be looser than 1e-6, 1e-8 to 1e-14 is reasonable for most
    models, with absolute tolerances stricter than relative ones [S8].
- **Why it matters here.**
  - *Inference from the brief's W1 figures.* The G1 bound is `1e-6 max|ref| + 1e-10`. Its absolute floor equals the
    core's default `atol`. For a state near 2e-4 one step may leave about `atol + rtol |y|` = 1.0e-10, the bound is
    about 3e-10, and the run takes about 300 steps. The gate therefore asks the sum over 300 steps to stay within
    three single-step allowances. The measured 1.8e-9 is about 6e-12 per step, 6% of the allowance. A method passes
    this gate only if its true local error sits far below its allowance. That fits the brief's finding that SDIRK4
    passes because its estimate is conservative, and that Newton tolerance has no effect.
  - The core already has both ingredients of [S15]/[S16]: forward tangents and an interpolated continuous adjoint.
- **Options, cheapest first.**
  1. A calibrated local tolerance per method: user tolerance times a factor fixed on the G1 draws, so that the
     requested tolerance means global error. The user-visible tolerance and the gate stay as they are.
  2. The two-pass rescale of [S15] as an opt-in mode.
  3. A reported global error estimate per output ([S15] classical, [S16] adjoint, or [S17] built in).
- **Gain.** No source gives a speed figure that transfers. The stake is the brief's own: KenCarp5 was 5.6× faster
  than SDIRK4 on the G1 jobs and was given up for accuracy. Whether a calibrated KenCarp5 keeps a margin is not
  known; the brief notes it still fails 4 of 31 at `atol` 1e-12.
- **Effort.** S for option 1 (a measurement plus a constant per method), M for 2 and 3.
- **Licence.** Methods from papers; no code needed.

### G-02 Rosenbrock-Wanner methods for the stiff blocks

- **Gap.** `Method::ALL` has no Rosenbrock method except ROS2 as the steady-state fallback.
- **Evidence.**
  - Rodas5P: fifth order, for stiff ODEs and index-1 DAEs, with new dense output formulas; the paper's tests show it
    "always belongs to the best methods" of its family at higher accuracy [S1]. A sixth-order successor exists [S2].
  - Solver guidance of the Julia suite: Rosenbrock methods for small to medium stiff systems (10 to 1000 equations)
    at tolerances 1e-8 to 1e-2, Rodas5P the most efficient, Rodas4P the more reliable, a variant with a stiffly
    accurate embedded estimate for highly stiff problems; for very stiff systems they avoid Newton divergence from
    bad starting guesses [S3]. At tolerances below 1e-9 the same suite points to Radau methods [S4].
  - A benchmark of 31 + 2 solvers on 29 published models (3 to 500 states): Rosenbrock methods were the most
    efficient on the smaller molecular models, BDF on medium ones, no clear best on large networks [S5]. That
    tool's documented choice is Rodas5P for small models and a BDF method for medium-sized ones [S6].
  - An ensemble implementation runs Rodas5P per trajectory with one factorisation of `I/(h γ) - J` per step and
    only triangular solves in the eight stages, no Newton iteration; it notes that the full order needs the exact
    Jacobian, and uses the method's quartic continuous extension for dense output [S7].
- **Why it matters here.**
  - The core's blocks are small (dense LU up to 16 states), the block Jacobian is exact, and the gate tolerance
    (rtol 1e-8) is at the edge of the range in which [S3] recommends these methods. All three match the conditions
    the sources name.
  - *Inference.* No Newton iteration means every lane does the same work per step: no θ estimates, no per-lane
    iteration counts, no slow-step verdicts. That removes one source of lane coupling (W3) and gives dense output
    without side steps.
  - *Inference, cost side.* A Rosenbrock step needs a fresh Jacobian and factorisation every step; the core's
    ESDIRK path keeps factors across steps. The tangent and the discrete adjoint of a Rosenbrock step differentiate
    `J(y)`, so they need second-derivative tapes (Hessian-vector products) that the core does not have (G-10). The
    continuous adjoint and CVODES-style staggered sensitivities do not.
  - It is a second chance at W1, not a fix by itself: its global error on the G1 draws must be measured the way
    KenCarp5's was.
- **Gain.** Qualitative in [S1], [S3], [S5]. [S7]'s factors (about 770× over a JAX ESDIRK solver on a stiff
  three-state ensemble) are GPU against vmap'd CPU-style code and do not transfer.
- **Effort.** M for the forward method with dense output and DAE support; L with exact discrete sensitivities.
- **Licence.** Coefficients come from the papers ([S1] is open access; its terms unchecked). The Julia
  implementation is prior art only (licence unchecked).

### G-03 ESDIRK: later pairs, dense output, predictors

- **Gap.** The ESDIRK methods are the diffrax tableaux; outputs inside a step use side steps; predictors exist
  only where the tableau ships one.
- **Evidence.**
  - The report that introduced the KenCarp pairs says of its own fifth-order pair that the "results for the
    fifth-order method are disappointing", while the third- and fourth-order pairs are at least as efficient as
    earlier methods, and that error control is best done with a PID controller [S9].
  - A later paper by the same group gives new fourth- and fifth-order additive pairs with PID control and reports
    improvements over existing methods of the class [S10]. (Stage counts and estimator details were not read.)
  - A review of DIRK methods covers dense output, step-size control, iteration control and stage-value predictors,
    and selects 15 schemes for general use [S11]. A further ESDIRK family is built with continuous extensions for
    event location [S12]. Stiffly accurate A-stable DIRK pairs with estimators now reach order eight [S13].
- **Why it matters here.** [S9] is direct evidence on W1: the fifth-order pair was weak by its authors' account. The
  core's default controller for it is the classic I-controller, not the PID that [S9] recommends; the PID preset
  exists. Dense output would replace side steps, feed event location (G-12) and `delay()`, whose cubic Hermite
  interpolant is of lower order than the fourth- and fifth-order methods (*inference*).
- **Gain.** Unquantified in what was read.
- **Effort.** S per tableau (the ESDIRK machinery exists), S-M for dense output and predictors.
- **Licence.** Coefficients from papers. Which report diffrax's KenCarp5 follows was not checked (section 5).

### G-04 Independent step control as the fast default

- **Gap.** Shared (worst-lane) control is the default. Per-lane control covers one-step methods only and is refused
  with state events, `delay()` and `OutputMode::Step`.
- **Evidence.**
  - A batched solver that keeps a separate state per instance (step size, accept/reject, integration bounds)
    reports being robust against within-batch interactions that make other solvers take up to 4 times as many
    steps, and up to 4.3 times faster per step than the solvers it compares with [S19].
  - A GPU ensemble solver gives each trajectory its own step size and accept/reject decision and contrasts this
    with a vmap'd solve that advances all trajectories in lockstep [S7].
  - Model-specific GPU kernels for ensembles are reported as 20-100× faster than the vmap approach in JAX and
    PyTorch [S20].
- **Why it matters here.** W3 is the within-batch interaction of [S19] seen as an accuracy effect: 18 of 15150 sets
  move beyond the G1 rule with the batch. The literature treats independent control as the norm for ensembles.
- **What is missing in the core.** Per-lane control for BDF, LSODA and Radau, with events and delays, and at a cost
  that lets it be the default. Lane regrouping by step size was not found in the sources read.
- **Gain.** Step-count and per-step figures above are for neural-ODE batches on GPU; not transferable.
- **Effort.** M. **Licence.** Methods only ([S19]'s code is MIT).
- **Open part, sized (2026-12-31; owner: record and stop).** The contract is that every lane gives the bits of its
  set run alone. For state events and `delay()` "alone" is the one-lane event path (`stevent.rs`,
  `integrate_state_rk`). A per-lane version has to retrace it lane by lane:
  - each lane keeps its own time, step size, error history, stops (its own event times and delayed
    discontinuities `t + j d`), `EventRun`, fired flags, outputs and history;
  - the lanes that step take one masked SIMD step (`try_step_l`, per-lane `h`);
  - each lane's root location (`find_state_event`, with its retakes of a partial step), cascade and stop run on
    a one-lane work from that lane's registers.

  Two parts carry most of the risk. Retakes change factor reuse (`Work::have` and the factor's age), so the
  lane's `Cache` has to follow the one-lane work exactly, or the next step's bits differ. And `set_delays` needs
  per-lane histories (segments and `step_t` per lane): every delayed read is a lookup per lane, as today.
  Multistep (BDF, LSODA, Radau5) per lane is a separate piece of about the same size: variable order and step
  history per lane, Nordsieck/divided-difference arrays per lane, LSODA's method switch per lane. Estimate: about
  600 lines for events and `delay()`, the same again for multistep. Tests: `tests/lane_independence.rs` and
  `tests/perlane_cases.rs`, bit for bit.

### G-05 Second-order step correction in the trust-region solver

- **Gap.** `ptrf` is a port of SciPy's TRF: Gauss-Newton model, no curvature term.
- **Evidence.**
  - Geodesic acceleration adds a second-order correction to the Levenberg-Marquardt step from one directional
    second derivative of the residuals; it was introduced to improve convergence speed and robustness to starting
    points in narrow canyons [S26]. It can be added "with minimal computational cost" and keeps the convergence
    proofs [S27]. An earlier paper reports that it "dramatically increases the success rate" while lowering
    computation time on its test problems [S28].
  - A trust-region study on biochemical benchmark problems finds limitations of Gauss-Newton, BFGS and SR1 Hessian
    approximations and proposes a hybrid scheme; it names inaccurate gradients from lax integration tolerances and
    saddle points among the causes of failed runs [S22].
  - A general least-squares library offers Levenberg-Marquardt and dogleg, inner iterations and non-monotonic steps
    as standard options [S56].
- **Why it matters here.** W4 is a convergence-rate question on a sloppy problem. The directional second derivative
  is a forward-over-forward tangent; the core already builds nested tangents for bifurcation normal forms.
- **Caution.** *Inference.* 6 of 20 against 7 of 20 is one start; twenty starts cannot separate the two rates.
  [S22] and [S5] use 1000 runs per problem. A larger start count would say whether W4 is a gap at all.
- **Gain.** Qualitative ([S26]-[S28]); none on PEtab problems in what was read.
- **Effort.** M. **Licence.** Methods only. `ptrf` would then differ from SciPy's TRF, so it needs its own option.

### G-06 Hybrid global-local search

- **Gap.** Globalisation is multistart (three designs) or differential evolution with a `ptrf` polish.
- **Evidence.** On seven medium-to-large kinetic problems, multistart of gradient-based local searches is often
  successful, a hybrid metaheuristic does better, and the best performer is a scatter search combined with an
  interior-point local method using adjoint gradients [S23]. A later benchmark on 19 problems measures run time per
  converged start [S5]; a trust-region study finds high variability between implementations of the same
  algorithm [S22].
- **Why it matters here.** W4. The core has the local solver and the thread pool; scatter search adds a reference
  set and a recombination rule around them.
- **Gain.** [S23] reports the ranking; the size of the advantage was not read from the paper itself.
- **Effort.** M. **Licence.** Write from the papers. The reference implementations' licences are unchecked.

### G-07 Hierarchical optimisation of static parameters

- **Gap.** Scaling, offset and noise parameters are optimised with the dynamic ones.
- **Evidence.** For given dynamic parameters the optimal scaling, offset and error-model parameters can be computed
  analytically; combined with adjoint gradients this "improves optimizer performance considerably" on a model with
  more than 1000 states and 4000 parameters, and error-model parameters come at negligible overhead [S21]. One
  comparator estimates error magnitudes together with the dynamics as a standard feature [S54].
- **Why it matters here.** It lowers the dimension the outer solver sees without changing the objective value at
  the optimum.
- **Open point for the owner.** The objective is fixed (rule 4) and includes estimated and state-dependent noise and
  priors. The closed forms of [S21] hold for its noise models; whether they hold for the core's likelihood with
  priors on those parameters has to be derived, not assumed.
- **Gain.** As quoted; no factor read. **Effort.** M. **Licence.** Methods only.

### G-08 Large models

- **Gap.** Froehlich does not finish within 1 h. The fit path computes the full residual Jacobian by forward
  sensitivities.
- **Evidence.**
  - Across 142 published models, BDF with a Newton-type solver and the sparse direct solver KLU is recommended as
    the default; KLU was fastest and scaled best at every tolerance pair, the dense solver was slowest [S8].
  - Forward-mode derivatives become impractical beyond about 100 states plus parameters; adjoints scale better. On
    five larger models the comparator's adjoint path failed in 9.5% of cases against 64% for the best alternative
    setup [S5].
  - Adjoint gradients with hierarchical optimisation are what made the 4000-parameter model tractable [S21].
- **Why it matters here.** The core has BDF, sparse LU with pivot replay and three adjoints. What it lacks is a fit
  path that uses the adjoint gradient (the least-squares solvers need the Jacobian; L-BFGS-B and TNC exist but are
  not the fit default), and a profile of where the hour goes.
- **First step.** Profile the Froehlich run before choosing between linear algebra and sensitivities.
- **Licence.** KLU is LGPL-2.1+ [S52]; under rule 7 it is prior art, not a dependency and not a port source. Its
  algorithm is published [S52]. The core's block triangular form already plays the role of KLU's BTF step.
- **Effort.** M-L.

### G-09 Pre-equilibration

- **Gap.** Isensee has no accepted pre-equilibration; the cause is not diagnosed here.
- **Evidence.** A steady-state adjoint that replaces backward integration by a linear algebraic system applies when
  the data include steady-state measurements and reports a speed-up of total simulation time [S29] (the factor was
  not read: the abstract page could not be fetched, a limit of the fetch service). In the 19-problem benchmark the
  AMICI-based stack did better mainly on models with pre-equilibration [S5].
- **Why it matters here.** The core already uses the implicit function theorem on conservation-reduced blocks, as
  [S29] does. The open question is acceptance, not sensitivity: which of the core's three acceptance conditions
  rejects Isensee, and what the comparator does at that point. No change to the acceptance rule is proposed (rule
  5); the item is a diagnosis.
- **Diagnosis (2026-12-31).** Residual and smallest state pass; the largest real eigenvalue is exactly 0. In the
  pre-equilibration condition the phosphorylation and dephosphorylation constants of adenylyl cyclase and the
  phosphodiesterase, and the drug levels, are 0, so 12 of the 20 states of the block keep their start values for
  ever (the neutral set: rates identically zero once those starting at 0 are 0, proved by zero propagation through
  the tapes). The core set such states aside only when alone in a block. AMICI accepts by the residual. With the
  option the neutral set N is set aside in any block: on the trajectory `df_N/dy_C = 0` (verified exactly at the
  point), `J` is block triangular, and the eigenvalues judged are those of `J_CC` reduced by the conservation laws
  restricted to C. The rest point and every state value are unchanged; only acceptance and the sensitivities'
  basis (`Z null(Z_N)`) differ.
- **Effort.** S.

### G-10 Second-order sensitivities

- **Gap.** No Hessian-vector products, no second-order adjoints; Laplace and Fisher use `J^T J`.
- **Evidence.** Second-order adjoints scale linearly in parameters and states; with them a hybrid profile method
  was more than 2-fold faster than the best competitor [S24]. A discrete second-order adjoint (Hessian-vector
  products) exists as a general time-integration library feature [S25]. Derivatives "to any order" through the
  integrator are standard in an optimal-control framework [S55]. A trust-region Newton method does well when given
  the full Hessian [S6].
- **Why it matters here.** It is the prerequisite for exact Rosenbrock sensitivities (G-02), for geodesic
  acceleration (G-05, one directional derivative only), for Newton-type fitting and for profile integration.
- **Effort.** M for forward-over-forward directional derivatives, L for second-order adjoints. **Licence.** Methods.

### G-11 Adjoints across timed changes and delays

- **Gap.** Adjoints with timed changes, event delays or `delay()` are refused.
- **Evidence.** Adjoint sensitivity for hybrid discrete-continuous systems, extending the forward jump conditions
  and covering systems whose mode dynamics depend on the state at the last transition [S31]; adjoint jump equations
  through a jump sensitivity matrix [S32]; a unified forward formulation [S33].
- **Why it matters here.** *Inference.* A timed change at a fixed time is the simplest hybrid case: no trigger-time
  term, the adjoint jump is the transposed Jacobian of the reset. The core already applies saltation in
  `events.rs`. Delays were not searched (section 4).
- **Effort.** S-M for timed changes. **Licence.** Methods only.

### G-12 Guaranteed event detection

- **Gap.** Triggers are sampled at four points per step; two switches between samples are missed.
- **Evidence.** An algorithm that searches the whole step by solving the interpolation polynomials of the trigger
  functions with interval arithmetic "guarantees detection" even with several transitions in one step [S34]. For
  Taylor integrators, polynomial root isolation gives the same guarantee at modest overhead; the paper lists the
  two failures of sign sampling (an even number of triggers is missed; the first root is not assured) [S35].
- **Why it matters here.** It removes the documented limit, for the interpolant. It needs a polynomial for the
  trigger over the step, so it depends on dense output (G-02, G-03). The guarantee is with respect to the
  interpolant, not the exact solution.
- **Effort.** M. **Licence.** Methods only.

### G-13 Jacobian reuse and Newton limits

- **Gap.** The brief gives `newton_max 12` and reuse of factors across stages and steps; the reuse rule is not one
  of the published ones.
- **Evidence.** CVODE updates the iteration matrix at the start, after 20 steps, when `|γ/γ̄ - 1| > 0.3`, or after
  a convergence failure; it re-evaluates the Jacobian after 50 steps or on a failure with outdated data; it allows
  at most 3 nonlinear iterations by default [S30].
- **Why it matters here.** W6: BDF is the fastest method on most G1 jobs. Whether the one-step methods lose time to
  late refactorisation or to long Newton iterations is a measurement, not a literature question.
- **Effort.** S. **Licence.** Heuristics from documentation; SUNDIALS licence unchecked.

### G-14 Checkpointing schedules

- **Gap.** `All`, `Every(K)`, `Bisection`.
- **Evidence.** Optimal offline schedules need the step count in advance, which adaptive stepping does not give;
  online algorithms keep a fixed number of checkpoints with optimal repetition for an unknown step count [S37],
  [S39]. For multistage schemes, an extension of the classical schedule and a dynamic-programming schedule that
  needs the fewest recomputations among those compared [S38].
- **Why it matters here.** Only for adjoint memory on long runs or large models (G-08). **Effort.** S-M.

### G-15 Positivity and conservation in time integration

- **Gap.** Positivity is enforced in the steady-state solver only.
- **Evidence.** Modified Patankar schemes are unconditionally positive and conservative for production-destruction
  systems, up to third order [S42]. A recent predictor-corrector variant makes SDIRK methods positive and
  invariant-preserving and is tested on stiff reaction systems, among them a MAPK cascade [S40]. CVODE can be
  configured to enforce an implicit constraint `g(t, y) = 0` that the solution satisfies [S30]; conservation laws
  have that form.
- **Why it matters here.** Low: the core runs at tight tolerances, where the orders of [S42] are not competitive.
  The SDIRK correction of [S40] is the variant that fits the existing integrators. **Effort.** M.

### G-16 Within-method parallelism

- **Evidence.** Parallel implicit extrapolation reaches 2×-4× on multicore CPUs for fewer than 200 stiff ODEs at
  low tolerance [S43]. **Why it matters here.** Only for single large solves; batches already fill the threads.
  **Effort.** M.

### G-17 All steady states

- **Evidence.** For mass-action and integer-Hill kinetics the steady-state equations are polynomial and homotopy
  continuation finds all roots reliably [S44]; a 19-equation signalling network with 9 solutions is solved in under
  a second [S45]. **Why it matters here.** The core finds one steady state per start and continues branches in
  `pkt-bif`. SBML rate laws are not always polynomial. **Effort.** L.

### G-18 GPU ensembles and mixed precision

- **Evidence.** [S7], [S20]; batched direct and iterative linear solvers for many independent ODE systems in
  SUNDIALS [S46]; on GPUs, a finite-difference Jacobian in place of an analytical one cost 7× to 240× [S47]. One
  ensemble solver runs its factorisations in single precision [S7].
- **Why it matters here.** The core's analytical Jacobian tapes are what [S47] says a GPU path needs. Against it:
  bit reproducibility across targets is a design rule of the core. **Effort.** L.

## 3. Comparators: what was covered

| Comparator | Covered through | Used in |
|---|---|---|
| SUNDIALS (CVODE/CVODES, batched) | [S8], [S30], [S46] | G-08, G-13, G-15, G-18 |
| DifferentialEquations.jl, SciMLSensitivity.jl | [S1]-[S6], [S20], [S43], [S50] | G-02, G-04, G-16 |
| diffrax | as the source of the core's tableaux; [S51] | G-03, section 4 |
| AMICI, pyPESTO, PEtab tooling | [S5], [S21], [S22], [S24], [S29] | G-05 to G-10 |
| libRoadRunner | [S53]: no delays, no non-linear algebraic equations; Apache-2.0 | no gap found |
| Data2Dynamics | [S54] | G-07 |
| CasADi | [S55] | G-10 |
| Ceres | [S56] | G-05 |
| Parallel in time | [S49a], [S49b] | section 4 |
| optimistix, COPASI, ARKODE, IDA/IDAS | not searched | section 4 |

## 4. Searched without a ranked gap, and not searched

Searched, no gap ranked:

- **Parallel in time.** A thesis on parareal for stiff atmospheric kinetics notes the lack of detailed studies for
  stiff problems [S49a]; an early paper couples parareal with model reduction for stiff kinetics [S49b]. Nothing
  read shows a gain for systems of 2-500 states that are already run in parallel over parameter sets.
- **Exponential integrators.** On stiff combustion kinetics they were slower than implicit integrators on CPU and
  GPU [S47]; a later variable-step variant performs similarly to, at best marginally better than, a BDF code in two
  of three mechanisms [S48].
- **Continuous against discrete adjoints for stiff systems.** A backsolve adjoint fails on stiff problems where
  interpolated and discretise-then-optimise adjoints succeed [S50], [S51]. The core has both of the latter and
  already labels backsolve unreliable. One preprint argues that sensitivities through stiff implicit schemes decay
  with the derivative of the stability function [S60]; not assessed.

Not searched in this session:

- W5 (BifurcationKit comparison): needs the failing rows of `GATES.md` read against that package, not a literature
  search. Giordano at 3.1× the bound (W2) likewise.
- IMEX use of the KenCarp pairs, variable-order ESDIRK, inexact Newton and Newton-Krylov, structure beyond block
  triangular form, mixed-precision theory.
- Adjoints with delays; steady-state adjoints at singular Jacobians beyond [S29]; deflation.
- Robust likelihoods and identifiability-aware reparametrisation (and whether rule 4 admits them); Bayesian
  inference at scale (decision 51).
- Zeno handling; validated integration; manufactured solutions.

## 5. Not verified in this session

- **Licences read:** [S19] MIT, [S22] BSD-3-Clause, [S53] Apache-2.0, KLU LGPL-2.1+ [S52]. **Not read:** SUNDIALS,
  AMICI, pyPESTO, the Julia packages, diffrax, CasADi, Ceres, COPASI, Data2Dynamics, PETSc, and the scatter-search
  reference implementations. Check each before any code is read for porting.
- **Tableau provenance (checked 2026-12-31).** diffrax 0.7.2's `KenCarp3/4/5` are the 2001 pairs of [S9]
  (ARK3(2)4L[2]SA, ARK4(3)6L[2]SA, ARK5(4)8L[2]SA; journal version Appl. Numer. Math. 44:139-181, 2003, which
  diffrax's docstring cites), not the 2019 pairs of [S10]: KenCarp5 has γ = 41/200 and
  c = (0, 41/100, 2935347310677/11292855782101, 1426016391358/7196633302097, 92/100, 24/100, 3/5, 1), the 2001
  coefficients (`/usr/lib/python3/dist-packages/diffrax/_solver/kencarp5.py`, against `tableaux.rs`). [S9]'s own
  verdict on that fifth-order pair ("disappointing") therefore applies to the core's KenCarp5.
- **Papers read only as abstract, summary or search excerpt:** [S10], [S11]-[S14], [S16]-[S18], [S23]-[S28],
  [S31]-[S35], [S37]-[S40], [S42]-[S46], [S48]-[S51], [S54]-[S56], [S60]. [S22] was read up to its methods only.
- **[S29].** The speed-up factor: the abstract page was not fetched (fetch-service limit, tried twice).

## 6. Sources

- [S1] Construction of Rosenbrock-Wanner method Rodas5P and numerical benchmarks within the Julia Differential
  Equations package. BIT Numerical Mathematics 63:27, 2023. doi:10.1007/s10543-023-00967-x
- [S2] Rodas6P and Tsit5DA - two new Rosenbrock-type methods for DAEs. arXiv:2511.21252, 2025.
- [S3] OrdinaryDiffEqRosenbrock, solver documentation. https://docs.sciml.ai/OrdinaryDiffEq/stable/semiimplicit/Rosenbrock/
- [S4] ODE Solvers, DifferentialEquations.jl documentation. https://docs.sciml.ai/DiffEqDocs/dev/solvers/ode_solve/
- [S5] PEtab.jl: advancing the efficiency and utility of dynamic modelling. Bioinformatics 41(9):btaf497, 2025.
  doi:10.1093/bioinformatics/btaf497
- [S6] Choosing the best options for a PEtab problem, PEtab.jl documentation.
  https://docs.juliahub.com/PEtab/XHTvW/1.1.0/Best_options
- [S7] Accelerating massive ensembles of ordinary differential equations. arXiv:2609.35661, 2026.
- [S8] Benchmarking of numerical integration methods for ODE models of biological systems. Scientific Reports
  11:2696, 2021. doi:10.1038/s41598-021-82196-2
- [S9] Additive Runge-Kutta schemes for convection-diffusion-reaction equations. NASA/TM-2001-211038, 2001.
  https://ntrs.nasa.gov/api/citations/20010075154/downloads/20010075154.pdf
- [S10] Higher-order additive Runge-Kutta schemes for ordinary differential equations. Applied Numerical
  Mathematics, 2019. doi:10.1016/j.apnum.2018.10.007
- [S11] Diagonally implicit Runge-Kutta methods for ordinary differential equations. A review. NASA/TM-2016-219173,
  2016. https://ntrs.nasa.gov/citations/20160005923
- [S12] A family of ESDIRK integration methods. arXiv:1803.01613, 2018.
- [S13] Very high-order A-stable stiffly accurate diagonally implicit Runge-Kutta methods with error estimators.
  arXiv:2211.14574, 2022.
- [S14] Stepsize selection for tolerance proportionality in explicit Runge-Kutta codes. 1997.
  https://strathprints.strath.ac.uk/id/eprint/189
- [S15] On global error estimation and control for initial value problems. SIAM Journal on Scientific Computing
  29(4):1460-1475, 2007. https://ir.cwi.nl/pub/11575
- [S16] A posteriori error estimation and global error control for ordinary differential equations by the adjoint
  method. SIAM Journal on Scientific Computing, 2004. doi:10.1137/S1064827503420969
- [S17] Estimating global errors in time stepping. arXiv:1503.05166, 2015. Journal version: Generalizing global
  error estimation for ordinary differential equations by using coupled time-stepping methods, Journal of
  Computational and Applied Mathematics 332. https://www.osti.gov/biblio/1422717
- [S18] Tolerance proportionality and computational stability in adaptive parallel-in-time Runge-Kutta methods.
  arXiv:2609.32881, 2026.
- [S19] torchode: a parallel ODE solver for PyTorch. NeurIPS 2022 workshop. arXiv:2210.12375
- [S20] Automated translation and accelerated solving of differential equations on multiple GPU platforms. Computer
  Methods in Applied Mechanics and Engineering, 2024. arXiv:2304.06835
- [S21] Efficient parameterization of large-scale dynamic models based on relative measurements. Bioinformatics
  36(2):594-602, 2020. doi:10.1093/bioinformatics/btz581
- [S22] Fides: reliable trust-region optimization for parameter estimation of ordinary differential equation
  models. PLoS Computational Biology 18(7):e1010322, 2022. doi:10.1371/journal.pcbi.1010322
- [S23] Benchmarking optimization methods for parameter estimation in large kinetic models. Bioinformatics
  35(5):830-838, 2019. doi:10.1093/bioinformatics/bty736
- [S24] Optimization and profile calculation of ODE models using second order adjoint sensitivity analysis.
  Bioinformatics 34(13):i151-i159, 2018. Preprint doi:10.1101/272005
- [S25] PETSc TSAdjoint: a discrete adjoint ODE solver for first-order and second-order sensitivity analysis.
  arXiv:1912.07696
- [S26] Improvements to the Levenberg-Marquardt algorithm for nonlinear least-squares minimization.
  arXiv:1201.5885, 2012.
- [S27] Geodesic acceleration and the small-curvature approximation for nonlinear least squares. arXiv:1207.4999,
  2012.
- [S28] Why are nonlinear fits so challenging? arXiv:0909.3884, 2009.
- [S29] Efficient computation of adjoint sensitivities at steady-state in ODE models of biochemical reaction
  networks. PLoS Computational Biology 19(1):e1010783, 2023. doi:10.1371/journal.pcbi.1010783
- [S30] CVODE documentation, Mathematical Considerations.
  https://sundials.readthedocs.io/en/latest/cvode/Mathematics_link.html
- [S31] Sensitivity analysis for hybrid systems and systems with memory. Journal of Computational and Nonlinear
  Dynamics 14:091006, 2019. doi:10.1115/1.4044028
- [S32] Adjoint sensitivity analysis of hybrid multibody dynamical systems. Multibody System Dynamics, 2020.
  doi:10.1007/s11044-020-09726-0
- [S33] Modeling and sensitivity analysis methodology for hybrid dynamical system. Nonlinear Analysis: Hybrid
  Systems 31:19-40, 2019. doi:10.1016/j.nahs.2018.07.003
- [S34] State event location in differential-algebraic models. ACM Transactions on Modeling and Computer Simulation
  6(2):137-165, 1996. https://yoric.mit.edu/?p=412
- [S35] Reliable event detection for Taylor methods in astrodynamics. arXiv:2204.09948, 2022.
- [S37] New algorithms for optimal online checkpointing. 2010.
  https://tu-dresden.de/mn/math/wir/ressourcen/dateien/forschung/publikationen/pdf2010/new_algorithms_for_optimal_online_checkpointing.pdf
- [S38] Optimal checkpointing for adjoint multistage time-stepping schemes. arXiv:2106.13879, 2021.
- [S39] Minimal repetition dynamic checkpointing algorithm for unsteady adjoint calculation. SIAM Journal on
  Scientific Computing 31:2549, 2009. http://hdl.handle.net/1721.1/67013
- [S40] A Patankar predictor-corrector approach for positivity-preserving time integration. arXiv:2602.15271, 2026.
- [S42] Unconditionally positive and conservative third order modified Patankar-Runge-Kutta discretizations of
  production-destruction systems. arXiv:1703.05052, 2017.
- [S43] Parallelizing explicit and implicit extrapolation methods for ordinary differential equations. IEEE HPEC
  2022. arXiv:2207.08135
- [S44] Finding steady states through homotopy continuation, Catalyst.jl documentation.
  https://docs.sciml.ai/Catalyst/dev/steady_state_functionality/homotopy_continuation/
- [S45] Solving polynomial systems via homotopy continuation and monodromy. arXiv:1609.08722
- [S46] SUNDIALS time integrators for exascale applications with many independent systems of ordinary differential
  equations. arXiv:2405.01713, 2024.
- [S47] An investigation of GPU-based stiff chemical kinetics integration methods. Combustion and Flame, 2017.
  arXiv:1607.03884
- [S48] Variable time-stepping exponential integrators for chemical reactors with analytical Jacobians.
  arXiv:2307.00136, 2023.
- [S49a] In-time parallelization of atmospheric chemical kinetics. Doctoral thesis, Heidelberg University.
  https://archiv.ub.uni-heidelberg.de/volltextserver/id/eprint/20092/
- [S49b] Parallel in time algorithms with reduction methods for solving chemical kinetics. Communications in
  Applied Mathematics and Computational Science 5(2), 2010. https://msp.org/camcos/2010/5-2/
- [S50] Stiff neural ordinary differential equations. Chaos, 2021. arXiv:2103.15341
- [S51] On neural differential equations. Doctoral thesis. arXiv:2202.02435, 2022.
- [S52] KLU: a direct sparse solver for circuit simulation problems (Algorithm 907). ACM Transactions on
  Mathematical Software, 2010. Licence as recorded by a distribution:
  https://metadata.ftp-master.debian.org/changelogs/main/s/suitesparse/oldoldoldstable_copyright
- [S53] libRoadRunner 2.0: a high performance SBML simulation and analysis library. Bioinformatics 39(1):btac770,
  2023. doi:10.1093/bioinformatics/btac770
- [S54] Data2Dynamics: a modeling environment tailored to parameter estimation in dynamical systems. Bioinformatics
  31(21):3558-3560, 2015. doi:10.1093/bioinformatics/btv405
- [S55] CasADi: a software framework for nonlinear optimization and optimal control. Mathematical Programming
  Computation, 2019. doi:10.1007/s12532-018-0139-4
- [S56] Solving non-linear least squares, Ceres Solver documentation.
  https://ceres-solver.googlesource.com/ceres-solver/+/1.13.0/docs/source/nnls_solving.rst
- [S60] The vanishing gradient problem for stiff neural differential equations. arXiv:2508.01519, 2025.
