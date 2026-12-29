# Bifurcation analysis in phoskintime-core: design study

Status: design only, for the owner to finalise. Nothing here is implemented. No timing was measured; the only runs
were BifurcationKit.jl's on invented analytic models (section 7.3). Proposed tolerances are proposals; `ACCEPTANCE.md`
is not changed.

Scope: bistability (several steady states, fold regions), Hopf bifurcations and the related analysis of ODE models
read from SBML (or the core model format). By the boundary of `docs/PHOSKINTIME_REPLACEMENT.md` Part 3 this is generic
core: it is useful to any SBML user and names no PhosKinTime concept. PhosKinTime would call it through `pkt-capi`;
nothing of it lives in a domain crate.

The owner said "bifurcation.jl". No registered Julia package has that name; the package meant is taken to be
**BifurcationKit.jl** (github.com/bifurcationkit/BifurcationKit.jl), the Julia package for numerical continuation
and bifurcation analysis. This is an assumption (decision D0 below).

## 1. What exists

### 1.1 In the core and in PhosKinTime today

- **PhosKinTime** (read at `4dca548`) has no continuation or bifurcation code: no match for `bistab`, `hopf`,
  `bifurc`, `multistat`, `limit cycle` or `oscillat` in `phoskintime/`. It has steady states (`sim/steady.py`:
  simulation to rest, Newton polish, eigenvalue stability check of `Zᵀ J Z` with a central-difference Jacobian,
  skipped above 1000 states), conservation laws (`model/conservation.py`, left null space of the stoichiometry) and a
  long-horizon steady-state report (`uncertainty/steady_state_analysis.py`).
- **pkt-sim** already has most of the pieces a continuation code needs:
  - `Compiled::rhs`, `state_jacobian` (exact forward mode, `solver/eval.rs`), `values_at`, `rest_state_at`.
  - Blocks: strongly connected components in topological order, so the Jacobian is block triangular and its
    eigenvalues are those of the blocks (`steady.rs` uses this).
  - Conservation laws per block: `range_rank`, `null_basis` (orthonormal basis with exact supports,
    `solver/compile.rs` `range_of`), the elimination `reduction` that keeps the scaling of the states, the bordered
    system `[I/h - J, sW; sWᵀ, 0]` dense and sparse (`SparseBlock::bordered`).
  - Eigenvalues: faer's dense `eigenvalues` after balancing, with the small eigenvalues taken from the inverse
    (`max_real_eig`), which places a slow mode next to fast ones correctly (kinase_complex).
  - Pseudo-transient continuation plus Newton for the rest state; on the `rest_settle` branch
    (`worktree-agent-af9c7934b05ff7588`, read only) a damped Newton on `f(y; c(y)) = 0` and Anderson acceleration.
    Its documentation already notes that where the combined system has several roots Newton can reach another one:
    that is multistationarity, which this design makes explicit.
  - `scan.rs`: batched evaluation of many parameter sets, `W` per batch on the lanes, threads over batches.
- **pkt-kernels** tapes: `Builder::tangent` is forward mode over the builder's own instructions and emits ordinary
  instructions; `Builder::adjoint` is reverse mode over a straight-line range. The tangent instructions are closed
  under the same operation set (`zero_if_zero` is a `Select`), so the tangent of a tangent tape is again a tape.
  This gives exact higher derivatives without a new AD system:
  - `F_λ` (a constant as parameter): the existing constant tangents of the sensitivity tapes;
  - `B(u, v) = D²F[u, v]` and `C(u, v, w) = D³F[u, v, w]`: nested `tangent` on the block's value tape with state seeds
    taken from registers holding `u`, `v`, `w`;
  - `∇_y (wᵀ J v)` (the gradient of a fold test function, all n components in one sweep): `adjoint` over the
    JVP tape.
- **pkt-linalg** has small dense LU over lanes; faer 0.24 (already a dependency, MIT) gives dense LU/QR, the real
  Schur form and `eigen`/`eigenvalues`, the generalized eigenproblem (QZ, `generalized_eigen`), sparse LU, and
  `operator::eigen::partial_eigen` (restarted Krylov-Schur on a `LinOp`, largest-magnitude eigenvalues), which with a
  shift-invert operator gives the eigenvalues nearest a shift.
- **pkt-fit** `profile.rs` is a natural-parameter walk with step halving and a branch-jump diagnostic; it is not a
  pseudo-arclength method and has no singularity tests, so it is not reused beyond its step-control ideas.

### 1.2 Rust crates

Licences were read from each crate's packaged `LICENSE` file or `Cargo.toml` (downloaded from static.crates.io) or
from the repository's licence file; versions as of 2026-12-28.

| crate / repository | version | licence (source) | what it covers | state | verdict |
|---|---|---|---|---|---|
| bifurcata-rs (github.com/sys-bio/bifurcata-rs, not on crates.io) | 0.1.0, commit `b30aa09` (2026-12-04) | MIT (`LICENSE`, `Cargo.toml`) | PALC and Moore-Penrose continuation of equilibria; stability; fold, branch point, Hopf detection and location, neutral saddles told apart; first Lyapunov coefficient, fold coefficient; branch switching; fold and Hopf curves in two parameters (minimally augmented, bialternate product) with CP, BT, ZH, GH, HH and their coefficients; periodic orbits by orthogonal collocation with condensation of parameters and mesh adaptation; Floquet multipliers; LPC, PD, NS, BPC and their two-parameter curves; automatic diagrams; `bifurcata/1` JSON. Checked against AUTO's PP2 demo, MatCont manual values, closed forms. Depends on faer 0.24 and serde_json; optional Antimony reader | created 2026-10-08, one group, 1 star; dense only; scalar `&[f64]` problem trait; normal forms and second derivatives by finite differences of F or J; own dense LU; calls `faer::set_global_parallelism(Par::Seq)` inside its solves (process-wide side effect) | **the closest match; reading reference, and a port with notice is possible (D1)**. Not adoptable as a dependency: a git dependency cannot be published to crates.io |
| Fork (github.com/hinsley/Fork) | `fork_core`, commit `8a2e0ac` (2026-11-19) | MIT (`LICENSE`) | equilibria, maps, limit cycles, codim-1 curves, manifolds; own expression VM; WASM and web UI | nalgebra 0.34 + nalgebra-sparse; codim-2 detection only on codim-1 curves; a debug dependency left in | reading reference only |
| russell_nonlin | 6.2.0 | MIT (`LICENSE`) | natural and pseudo-arclength continuation of `G(u, λ) = 0`, fold passing (Bratu) | maintained (Russell library); no eigenvalues, no bifurcation detection, own vector and sparse types | reading reference (step control) |
| multisolver | 0.11.0 | BSD-3-Clause (`LICENSE`) | affine-invariant damped Newton, PALC with fold location, homotopy, **deflation** of known roots, Beyn contour eigenvalues, in double/quad/octo-double | created 2026-11-15, 24 versions in six weeks, "early, API may change"; built on multidouble (BSD-3-Clause) types | reading reference for deflation; not a dependency while its API moves |
| multishoot | 14.0.0 | BSD-3-Clause (`LICENSE`) | multiple-shooting BVP solver with Taylor steps, extended precision | same author and maturity as multisolver | not needed (periodic orbits use collocation) |
| amari-dynamics | 0.25.0 | MIT OR Apache-2.0 (`Cargo.toml`) | stability, "bifurcation detection", limit cycles on geometric-algebra state types | numerical Jacobians; Hopf type guessed from eigenvalue changes, no location, no normal form | not suitable |
| oldies-auto / oldies-xppaut | 0.1.1 | MIT OR Apache-2.0 | equilibrium continuation / fixed points | their own READMEs state that eigenvalues are wrong for n ≥ 3 (oldies-auto) and computed as if symmetric (oldies-xppaut) | not suitable |
| sim-lib-numbers-continuation | 0.1.1 | MPL-2.0 (`Cargo.toml`) | bounded PALC | 753 lines | excluded by licence (`deny.toml` refuses MPL) |
| faer | 0.24.4 | MIT (already a dependency) | dense `eigen`, real Schur, QZ, sparse LU, `partial_eigen` (Krylov-Schur) | maintained | **use; no new dependency** |
| nalgebra | 0.35.0 | Apache-2.0 | dense Schur/eigenvalues | maintained | not needed (faer in tree) |
| krylov | 0.5.0 | MIT OR Apache-2.0 (`LICENSE-MIT`, `LICENSE-APACHE`) | matrix-free Arnoldi, Lanczos, Davidson over user vector types (KrylovKit.jl design) | created 2026-10-17 | fallback only if faer's `partial_eigen` falls short |
| neco-eigensolve-faer | 0.1.7 | MIT | adapter over faer's eigen | thin wrapper | not needed |
| arpack / arpack-ng | 0.0.3 / 0.2.2 | MIT OR Apache-2.0 / BSD-3-Clause (wrappers; link ARPACK-NG, a C/Fortran system library) | ARPACK | system dependency, no wasm | not used (pure Rust and wasm are required) |
| eigs | 0.0.3 | LGPL-2.1-only | UMFPACK + ARPACK | | excluded by licence |
| numra-ode / numra-ocp | 0.1.5 | LicenseRef-Numra-Academic-Research-NonCommercial | ODE, shooting, collocation | | excluded by licence (source-available) |
| gemmstone-krylov | 0.5.0 | AGPL-3.0-or-later | Krylov methods | | excluded by licence |
| polsys | 0.1.2 | MIT AND LicenseRef-ACM | polynomial homotopy (Fortran binding) | | excluded (ACM licence) |
| pandsysroots | 0.34.0 | MIT | all roots of polynomial systems | polynomial systems only | not suitable for rational rate laws |

Note for the licence review (no action in this study): faer's package carries `COPYING.EIGEN.MPL2` for its ported
divide-and-conquer SVD while its licence field is MIT, so `cargo deny` does not see it.

### 1.3 BifurcationKit.jl and other tools

**BifurcationKit.jl** v0.5.6 (registered General; `LICENSE.md` in the installed package: MIT "Expat"). About 25,000
lines of Julia in `src/`. Parts and their relevance to biochemical ODE/SBML models:

| part | files | for ODE/SBML models |
|---|---|---|
| continuation: natural, PALC (secant or bordered tangent), Moore-Penrose, multiple predictors, automatic switching | `continuation/` | needed: PALC with bordered tangent and Moore-Penrose |
| bordered linear solvers (`MatrixBLS`, `BorderingBLS`, `MatrixFreeBLS`) | `LinearBorderSolver.jl`, `BorderedArrays.jl` | needed: bordering with the block LU and the dense/sparse matrix variant |
| events and bifurcation detection by test functions, location by bisection, user events | `events/` | needed |
| eigensolvers: dense, Arnoldi/Krylov (ArnoldiMethod, KrylovKit), shift-invert | `EigSolver.jl` | dense per block; Krylov-Schur shift-invert for large blocks |
| normal forms of codim-1 equilibria (fold, transcritical, pitchfork, Hopf with first Lyapunov coefficient), branch switching | `NormalForms.jl`, `bifdiagram/` | needed |
| codim-2: minimally augmented fold and Hopf continuation, BT continuation, detection of CP, BT, ZH, GH, HH; codim-2 normal forms and switching from BT/ZH/HH | `codim2/` | needed (phase 2) |
| deflated continuation and deflation operators | `DeflatedContinuation.jl`, `DeflationOperator.jl` | needed for multistationarity |
| periodic orbits: trapezoid, orthogonal collocation (with condensation of parameters, mesh adaptation), standard and Poincaré shooting; Floquet multipliers; PD, NS, LPC, BPC; their normal forms; codim-2 of cycles | `periodicorbit/` | collocation and Floquet needed (phase 3); shooting optional (it needs the integrator: the core has one); trapezoid not needed |
| automatic bifurcation diagrams | `bifdiagram/BifurcationDiagram.jl` | needed (phase 3) |
| matrix-free Newton-Krylov, GPU arrays, preconditioners, PDE examples, travelling waves (`wave/`) | | not needed: SBML models are small to medium, with explicit sparse Jacobians |

Its tests (`test/`) cover normal forms, fold and Hopf codim-2 (CO oxidation model, Lorenz-84), periodic orbits by
each method, condensation of parameters and branch points of cycles; its examples include the CO oxidation model,
the Brusselator and the TM synaptic model. These give reference problems with stored values.

**Other references** (none is a dependency; any can be a test reference in a gates environment):

| tool | licence (from its repository) | role |
|---|---|---|
| AUTO-07p (github.com/auto-07p/auto-07p) | not verified: no licence file at the top level and none reported by GitHub; a BSD-style redistribution text appears in its README | algorithm reference (collocation, test functions, PP2 and other demos with printed values) |
| MatCont | not verified (MATLAB toolbox; MATLAB is installed here, MatCont is not) | algorithm reference: minimally augmented systems, test functions, codim-2 normal forms; its manual's printed values |
| PyDSTool / PyCont (github.com/robclewley/pydstool) | BSD-3-Clause style (`LICENSE.txt`), last push 2023-06-14 | reading reference; not checked to run on Python 3.14 |
| XPPAUT (github.com/Ermentrout/xppaut) | GPL-2.0 | reading reference only (wraps AUTO) |
| COCO, pde2path | MATLAB; not checked | reading reference |
| Catalyst.jl | MIT (`LICENSE.md`) | reference for network structure: deficiency, linkage classes, weak reversibility |
| CRNT Toolbox | freeware, licence not checked | reference for deficiency and injectivity tests |

Standard texts: *Elements of Applied Bifurcation Theory* (normal-form coefficients, codim-2 classification; called EABT
below); *Numerical Methods for Bifurcations of Dynamical Equilibria* (bordered and minimally augmented systems,
bialternate products); *Introduction to Numerical Continuation Methods*; *Lecture Notes on Numerical Analysis of
Nonlinear Equations* (in *Numerical Continuation Methods for Dynamical Systems*, Springer 2007); *MATCONT: a MATLAB
package for numerical bifurcation analysis of ODEs* (ACM TOMS 29, 2003); *Numerical periodic normalization for
codim 1 bifurcations of limit cycles* (SIAM J. Numer. Anal. 43, 2005); *Deflation techniques for finding distinct
solutions of nonlinear partial differential equations* (SIAM J. Sci. Comput. 37, 2015) and *The computation of
disconnected bifurcation diagrams* (arXiv:1603.00809) for deflation and deflated continuation. For
multistationarity: the deficiency zero and deficiency one theorems (*Foundations of Chemical Reaction Network
Theory*, Springer 2019) and the injectivity criterion of *Multiple equilibria in complex chemical reaction networks*
(SIAM J. Appl. Math. 65, 2005).

## 2. Recommendation

1. **Write our own crate, `pkt-bif`, in the generic core**, on the core's compiled model: exact tape derivatives (J,
   F_λ, B, C, gradients of test functions), the block structure, the conservation reduction and faer. This is where
   speed and correctness come from; no existing crate has them.
2. **Do not take a dependency** on any crate found. The closest, bifurcata-rs (MIT), is a git-only crate (a crate
   depending on it cannot be published), is two months old, scalar and dense, uses finite-difference second
   derivatives, and switches faer's parallelism off for the whole process. The others are incomplete, wrong by their
   own READMEs, or excluded by licence.
3. **Use bifurcata-rs, BifurcationKit.jl and MatCont's papers as reading references.** The algorithms are the
   standard ones (PALC, minimally augmented systems, bialternate product, collocation with condensation); we follow
   the texts and check against these programs. Whether parts of bifurcata-rs may be ported with its MIT notice
   (collocation, cycle codim-2, which are large) is owner decision D1; a port weakens bifurcata-rs as an independent
   check of the same code.
4. **No new dependency in phases 1 and 2.** faer 0.24 (dense eigen, QZ, sparse LU, Krylov-Schur `partial_eigen`)
   covers the linear algebra. A Krylov crate is a fallback only.
5. **One method in the long run, everything tunable.** Defaults: PALC with a bordered tangent, minimally augmented
   test functions, dense block eigenvalues. Moore-Penrose correction, natural continuation, the eigen method, step
   control, tolerances and test-function choices are options, as in the rest of the core. The crate needs no
   PhosKinTime code (standalone).
6. **External reference: BifurcationKit.jl v0.5.6**, verified to run here (section 7.3), pinned in a gates
   environment, beside closed forms. bifurcata-rs could be a second reference; building it here was not done (the
   automatic permission check refused building the cloned repository), so its runnability is not verified.

## 3. Crate and placement

- **`pkt-bif`** (generic core, `crates/pkt-bif`), depending on `pkt-model`, `pkt-kernels`, `pkt-linalg`, `pkt-sim`
  and faer. Not on `pkt-fit` or `pkt-problem` (a later option, the posterior-draw diagrams of section 9, would sit in
  `pkt-fit` or `pkt-capi` and call `pkt-bif`). The facade re-exports it as `pktcore::bif`; `pkt-capi` binds it; `pkt-cli`
  gets `pktcore bif`.
- **Changes needed in existing crates** (each its own reviewed step):
  - `pkt-sim`: a `BifModel` view of `Compiled`: states reduced by the conservation laws, totals as parameters, time
    held at `t_hold` (as `steady.rs`), one or two constants as continuation parameters chosen by id, and on-demand
    compilation of the higher-derivative tapes (below). `reduction`, `balance`, `max_real_eig` become crate-public
    helpers (or move to `pkt-linalg`).
  - `pkt-kernels`: no new instruction is needed. A helper that builds the second- and third-order directional tapes
    by nested `Builder::tangent`, and the reverse sweep of a JVP tape for `∇(wᵀ J v)`; both are tested against
    finite differences and against hand-derived second derivatives.
  - `pkt-linalg`: bordered solves (`[A b; cᵀ d]` by block elimination with one extra solve, with a fallback to the
    full bordered matrix when the block is near singular, as BifurcationKit's `BorderingBLS` checks), dense and on
    lanes.
- **Module layout of `pkt-bif`**: `problem` (the model view, parameters by id, reduction), `cont` (PALC,
  Moore-Penrose, step control, the iterator), `eig` (block spectra, shift-invert), `events` (test functions,
  location), `nf` (normal forms), `codim2` (minimally augmented fold and Hopf, BT), `deflate` (deflated Newton and
  continuation), `po` (collocation, Floquet, cycle bifurcations), `diagram` (switching, trees), `out` (branch tables,
  JSON).

## 4. Algorithms by phase

Notation: `F(u, λ)` the reduced right-hand side, `J = F_u`, `B`, `C` the second and third differentials.

### Phase 1: equilibrium continuation and codim-1 points (effort L)

- **Start**: a steady state from `rest_state_at` (or a given state), refined by Newton on the reduced system.
- **Continuation**: PALC with a bordered tangent (solve `[J F_λ; τᵀ]`), a weighted arclength norm (`θ` between state
  and parameter, states scaled by their typical size as `steady.rs` scales them), step control by Newton iterations
  and by the angle between consecutive tangents (refuses a step whose tangent turns sharply: no branch jumping),
  natural continuation as an option, Moore-Penrose correction as an option. Optional log-parameter coordinates for
  parameters spanning decades. Bounds on the parameter and on the states (positivity, below).
- **Stability**: eigenvalues per block, conservation-reduced, by the existing `max_real_eig` method, returning the
  full spectrum (not only the largest real part), the number of unstable directions and of unstable complex pairs.
  Above a block size option (default as `EIGEN_MAX_STATES`), `partial_eigen` on a shift-invert or Cayley operator
  built on the block's sparse LU, `nev` eigenvalues of largest real part.
- **Test functions and detection**: fold by the sign of the tangent's λ-component and by the minimally augmented
  `σ` (bordered `J`); branch point by the sign of `det [J F_λ; τᵀ]` (from the LU of the bordered tangent system);
  Hopf by the change of the count of eigenvalues with positive real part in a complex pair, confirmed by the
  bialternate-product test function on small blocks, with neutral saddles (real pair, sum zero) told apart. A block
  structure makes this cheaper: a bifurcation lives in one block, so only that block's spectrum changes.
- **Location**: secant and bisection on the test function, then Newton on the minimally augmented system (fold:
  `F = 0, σ = 0`; Hopf: `F = 0` with the bialternate or the `(J² + ω² I)` bordered system), to a tolerance the owner
  sets (proposal in section 7).
- **Normal-form coefficients at each point**: fold `a = ½ pᵀ B(q, q)` (EABT's normalisation); transcritical and
  pitchfork coefficients at branch points; Hopf first Lyapunov coefficient `l₁` from `B` and `C` with exact tape
  derivatives (EABT's formula, complex eigenvectors from faer). A coefficient within its own rounding of zero is
  reported as degenerate, not given a sign.
- **Branch switching** at simple branch points (algebraic branching equation from `B`), checked to have left the
  original branch.
- **Core pieces**: exact `F_λ`, `B`, `C`; bordered solves; block spectra with eigenvectors (faer `eigen`); left
  eigenvectors (eigenvectors of `Jᵀ`).

### Phase 2: two-parameter curves, codim-2 points, multistationarity (effort L to XL)

- **Fold and Hopf curves in two parameters** by minimally augmented systems (dimension `n + 2`; the Hopf curve with
  the bialternate product for small blocks or the `ω`-bordered form for large ones), their Jacobians from `B` and the
  `∇(wᵀ J v)` reverse sweep.
- **Codim-2 detection and location** on them: cusp, Bogdanov-Takens, zero-Hopf on fold curves; Bautin (generalised
  Hopf), BT, ZH, double Hopf on Hopf curves; each confirmed from the spectrum before it is reported (a sign change
  through a pole declined), as bifurcata-rs does.
- **Codim-2 normal forms**: cusp `c`, BT `(a, b)`, Bautin `l₂` (needs fourth and fifth derivatives: nested tangents
  again, or a documented finite difference of `C`; decision D4), switching between fold and Hopf curves at BT and ZH.
- **Bistability maps**: the bistable region of two parameters is bounded by fold curves meeting at cusps; the fold
  curves are the exact boundary and are the primary method. A grid map is the cross-check and the general tool:
  for each grid point the number of steady states and of stable ones, by deflated Newton from several starts
  (the found roots deflated), each grid row a lane batch on the existing lanes (the
  states and constants per lane; per-lane step and convergence state as `steady.rs` keeps them), batches over
  threads as `scan.rs` does. A row can also be followed by natural continuation per lane from its left neighbour.
- **Deflated continuation** for branches not connected to the start.
- **Structural pre-check (optional, cheap)**: for mass-action models, the deficiency of the network and weak
  reversibility (a deficiency-zero weakly reversible network has exactly one positive steady state in each
  stoichiometric class, so no bistability for any rate constants), and an injectivity test (sign pattern of the
  Jacobian determinant). Reported as "structurally monostable" or "not decided"; never used to skip the numerical
  analysis unless the user asks. Non-mass-action rate laws: not decided.

### Phase 3: periodic orbits and diagrams (effort XL)

- **Periodic orbits by orthogonal collocation** (Gauss points on a mesh of intervals, integral phase condition), with
  condensation of parameters (the block structure of the collocation Jacobian, eliminated interval by interval) and
  mesh adaptation; started at a Hopf point (the predicted circle) or from a simulated trajectory (the core's
  integrators, KenCarp5 default) that settles on a cycle.
- **Floquet multipliers** from the monodromy matrix of the condensed system (product of the interval blocks, or the
  periodic Schur form for accuracy when multipliers span many decades: decision D5).
- **Cycle bifurcations**: fold of cycles (LPC), period doubling (PD), Neimark-Sacker (NS, told apart from neutral
  saddles of cycles), branch point of cycles (BPC); their normal-form coefficients (*Numerical periodic normalization*, cited in 1.3);
  their two-parameter curves; switching at PD onto the doubled branch.
- **Automatic diagrams**: switch at every branch point to a depth, cycles from every Hopf point, budgets (branches,
  points, wall time read by the caller), duplicate branches recognised, a steppable iterator so a front end can draw
  as it grows.
- **Shooting** (standard, with the core's integrators and forward sensitivities for the monodromy) as an option for
  stiff relaxation oscillators where collocation needs many intervals; decision D6.

## 5. SBML and biochemistry specifics

- **Conservation laws**: moiety conservation makes `J` singular on the full state; every computation runs on the
  conservation-reduced system (independent states, the eliminated ones `y_p = G_p⁻¹ c - L y_keep`), parameterised by
  the totals `c = Wᵀ y`. A total can itself be the continuation parameter (named `total:<k>` with the species of its
  law listed). The laws come from the compiled stoichiometry (`null_basis`), as the rest state already uses. A model
  whose rates conserve something its stoichiometry does not show (a singular reduced `J` along a whole branch) is
  reported with that cause.
- **Compartments, amounts and concentrations**: the states are those of the compiled model (as `pkt-sbml` writes
  them); a compartment size can be a continuation parameter if it is a constant. Outputs can be any assignment id
  (concentrations, totals), as `values_at` allows.
- **Assignment rules** are evaluated in the tapes; **rate rules** are states (they enter the stoichiometry as unit
  columns, as now). **Algebraic rules** are refused (not supported by the core today).
- **Events**: a model with events whose triggers depend on state or time is refused, naming the events; events gated
  only on constants at the start are evaluated once at the chosen parameter values and the model is analysed after
  them, or refused if the parameter changes their outcome (decision D3). Explicit time dependence in rates: analysed
  with time held at `t_hold` (as the rest state), stated in the result.
- **Non-smooth rate laws** (`piecewise`, `min`, `max`, `abs`): continuation proceeds; a change of a `Select` condition
  between two points is reported as a non-smooth point, without classification (non-smooth bifurcations are out of
  scope).
- **Parameters by SBML id**: `parameters=["k1"]` or `["k1", "k2"]`, any model constant (as `constants=` elsewhere in
  `pkt-capi`); bounds per parameter.
- **Positivity**: states below `-tol` stop the branch with the reason "left the physical region" by default (option:
  continue and mark), as the rest-state search refuses negative states; saturating rates can have rest states with
  negative amounts, which are then reported, not followed silently.
- **Stiff, badly scaled systems**: scaled norms; the eigenvalue method that places small eigenvalues next to large
  ones (`max_real_eig`); test functions normalised so their zero is not lost to scale (minimally augmented `σ`
  rather than determinants for large blocks); location tolerances relative to the parameter scale. A test model with
  rates spanning 1e10 is in the validation set.
- **Many parameters and sweeps**: 2-D maps on lanes and threads (phase 2); fold curves as the exact boundary.

## 6. API sketch

Python, in the style of `pkt-capi`'s `Model` (keyword-only options, NumPy arrays, results as plain objects with
`to_dict` and JSON):

```python
m = phoskintime_core.Model.from_sbml(text)
br = m.continue_equilibria(
    "k_on", (0.0, 10.0),                # parameter id and range
    *, start=None, t0=0.0,              # start state; default: the rest state at the current constants
    constants=None, direction="both",
    method="palc", corrector="newton",  # or "moore_penrose"; natural continuation: method="natural"
    ds=None, ds_min=None, ds_max=None, max_points=1000, tol=1e-10,
    detect=("fold", "bp", "hopf"), locate=True, normal_forms=True,
    eig="auto", nev=None,               # "dense" per block, or "krylov" with nev
    positivity="stop", log_parameter=False, selections=None)
br.points        # table: parameter, states (state_order), selections, stability, n_unstable, eigenvalues
br.special       # list: kind, parameter, state, eigenvalues, coefficients ({"a": ...} / {"l1": ...}), located, note
br.to_dict(); br.to_json()

curve = m.continue_curve(br.special[0], "k_off", (0.0, 5.0), *, kind="fold")     # phase 2
grid = m.steady_state_map(("k_on", k_grid), ("k_off", koff_grid), *, starts=8,
                          deflation=True, lanes=8, threads=None)                 # counts per grid point
cyc = m.continue_cycles(br.special[i], *, intervals=40, degree=4, mesh_adapt=True) # phase 3
diag = m.bifurcation_diagram("k_on", (0.0, 10.0), *, depth=3, cycles=True)       # phase 3
```

CLI: `pktcore bif run model.xml --param k_on --range 0:10 [-o branch.json]`, `pktcore bif curve`, `pktcore bif map`,
`pktcore bif cycles`, `pktcore bif diagram`, with the same options. Cancellation and progress through the existing
call-control mechanism (`pkt-capi` `Control`, as profiles use).

## 7. Outputs and validation

### 7.1 Outputs

- Branch table per branch: parameter values, states in `state_order`, requested selections, stability, number of
  unstable eigenvalues, the leading eigenvalues; special points with kind, location, eigenvalues, coefficients,
  whether located, and every declined candidate with its reason.
- JSON schema `phoskintime-core-bif/1` (new, in `schema/`), and CSV of the branch table.
- Plots through the core's planned plot primitives (Part 3, F): a bifurcation diagram (stable solid, unstable
  dashed, special points marked), a two-parameter curve plot, a map heatmap of steady-state counts; plotted data
  equal to the JSON (parity class V).

### 7.2 Proposed acceptance checks (text for the owner to approve; not in `ACCEPTANCE.md`)

Analytic models, all invented or textbook, with closed forms:

| model | known values | checks |
|---|---|---|
| saddle-node normal form `u' = λ - u²` | fold at λ = 0, `a` known | location, coefficient |
| cubic `u' = λ + u - u³` | folds at λ = ±2/(3√3), u = ∓1/√3 | location, folds labelled fold (not branch point) |
| transcritical `u' = λu - u²`, pitchfork `u' = λu - u³` | branch point at 0, tangents | detection, tangent, switching |
| Hopf normal form `x' = μx - ωy - x r²`, `y' = ωx + μy - y r²` | Hopf at μ = 0, frequency ω, `l₁` known; cycles of radius √μ, period 2π/ω, multipliers 1 and exp(-4πμ/ω) | Hopf location, `l₁`, cycles and Floquet multipliers |
| Brusselator (`a` fixed, `b` free) | Hopf at b = 1 + a², ω = a, `l₁` closed form | location, ω, `l₁` |
| Schlögl model | folds from the cubic's discriminant; cusp | folds, bistable interval, cusp |
| toggle switch `u' = a/(1+vⁿ) - u`, `v' = a/(1+uⁿ) - v` (n = 2) | symmetric pitchfork at a = 2, u = v = 1; with an asymmetry, two folds and a cusp | branch point, switching, two-parameter fold curve |
| Selkov | Hopf where the trace of J vanishes (closed form in a, b) | Hopf curve in two parameters |
| cusp `u' = λ₁ + λ₂u - u³` | fold curve 27λ₁² = 4λ₂³, cusp at (0, 0), `c` | fold curve points, cusp location and coefficient |
| Bogdanov-Takens normal form `x' = y`, `y' = β₁ + β₂y + x² + sxy` | BT at (0, 0), `(a, b) = (1, s)`, fold and Hopf curves | BT location, coefficients, switching |
| Bautin normal form | GH at the origin, `l₂`; fold of cycles at m₁ = -m₂²/4 | GH, LPC curve |
| an enzyme model with a conserved total (Edelstein-type) | folds in the total | conservation reduction, total as parameter |
| an invented stiff model (rates spanning 1e10) | fold and Hopf at constructed places | stability and location unaffected by scaling |
| a deficiency-zero weakly reversible network | one positive steady state per class | the structural pre-check and the map agree |

Proposed tolerances (proposals only): special-point location 1e-8 relative to the parameter scale against closed
forms; normal-form coefficients 1e-6 relative with the same sign; branch points on a closed-form curve 1e-8; cycle
radius and period 1e-8 on the Hopf normal form; Floquet multipliers 1e-8; against BifurcationKit the general 1e-6
relative agreement (owner decision 2026-12-27) on located points with both programs located to their tightest
setting, and equality of the kinds and number of special points. A coefficient is compared only after the
normalisation convention is fixed per coefficient (section 7.3 shows BifurcationKit's Hopf `b` is not EABT's
`l₁` unscaled).

Every check has a control that breaks the code on purpose and must fail (as the gates do).

### 7.3 External reference verified here

BifurcationKit.jl 0.5.6 on Julia 1.13.5 was installed in a scratch project and run on four invented analytic models
(script and output kept in the scratchpad, not in git). Results, as printed:

- cubic `u' = λ + u - u³`: both turning points found; located at λ = 0.384899478860 and -0.384900179460 (exact
  ±0.384900179460), so the default bisection left the first 7e-7 off; in one dimension both were labelled `bp`
  (branch point), not `fold`: the reference's labels are not usable as is for one-state models, and our fold/branch
  point separation must be tested on its own.
- Brusselator, a = 1: Hopf at b = 2.000001041965 (exact 2), ω = 1.000000000000; normal form `a = 0.5`,
  `b = -0.50000004 + 0.0556i`, supercritical.
- Hopf normal form `x' = μx - y - x r²`, `y' = x + μy - y r²`: Hopf at μ = 8.9e-5 (exact 0), `b = -2.0`; 29 orbits
  by collocation (30 intervals, degree 4) up to μ = 0.5: max |amplitude - √μ| = 2.6e-10, max |T - 2π| = 9.2e-13.
- cusp `u' = λ₁ + λ₂u - u³`: the fold curve was followed in (λ₁, λ₂); a cusp was reported at (λ₁, λ₂) =
  (-2.2e-5, 1.5e-3) (exact (0, 0)) and a spurious one at the curve's start point (its test function starts at 0).

So it runs here and is usable as a reference, with its location tolerances tightened per run and its start-point
and one-dimension labels handled in the comparison script. Proposed gates environment: `gates/bif-env/` with a
pinned `Project.toml` and `Manifest.toml` (BifurcationKit 0.5.6, ForwardDiff), like `.ref-env`; models given to it
as Julia functions generated from the core model JSON by a small exporter (no SBML reader in BifurcationKit).

Not run here: bifurcata-rs (building the cloned repository was refused by the permission check), AUTO-07p,
MatCont (MATLAB is installed, MatCont is not), PyDSTool.

### 7.4 Speed plan

What to measure (none measured yet; no claim made): wall time per continuation point and per located point; time to
a full branch with stability; time of a two-parameter fold curve; time per grid point of a bistability map at lane
widths 1, 4, 8 and thread counts; time per orbit on a cycle branch. Against: BifurcationKit.jl on the same models
(excluding Julia compilation, reported separately), and bifurcata-rs if it can be built. Models: the analytic set
plus invented networks of 10, 100 and 500 states with conservation laws (no data). Measurement rule as the core's:
pinned CPUs, repeated runs, binaries compared before measuring. Expected sources of speed, to be shown or dropped:
exact derivatives (no finite-difference Jacobians), block-wise spectra and factorizations, JIT tapes, lanes for maps.

## 8. Risks

- **Higher-derivative tapes may be large.** Nested tangents of a large block grow the tape; mitigation: build them
  per block, on demand, only for the block where a bifurcation is located, and use directional (not full tensor)
  forms.
- **Eigenvalue accuracy on stiff blocks.** Test functions built on eigenvalues inherit `eps |J|` errors; mitigated by
  the existing inverse-eigenvalue method and by minimally augmented test functions for location.
- **Labels and conventions differ between references** (section 7.3); comparisons must fix conventions per
  coefficient before tolerances are measured.
- **Block structure and bifurcations**: the reduced system's block triangularity must hold after the conservation
  reduction and the parameter column; a law spanning blocks would join them. To be checked on invented models.
- **Non-smooth rates and events** are common in SBML; refusing them keeps results correct but limits coverage.
- **Phase 3 size.** Collocation with condensation, mesh adaptation and cycle normal forms is the largest part
  (bifurcata-rs needs about 2,800 lines for collocation and condensation and 1,400 for cycle codim-2, before tests).
- **Maturity of the Rust references**: bifurcata-rs and multisolver are weeks old; their checks are their own.

## 9. Later options

- **Bifurcation diagrams across posterior draws** (B7 Laplace or MCMC draws): continue the same branch for each
  draw on the lanes, report the distribution of fold and Hopf locations and the probability that a parameter range
  is bistable. Needs phase 1 and the lane batching of phase 2.
- Homoclinic orbits from BT points (MatCont's HomCont), not planned.
- wasm: `pkt-bif` has no system dependency, so it builds for the browser engine; a diagram panel in the web app is
  a later item.

## 10. Owner decisions needed

- **D0.** "bifurcation.jl" is BifurcationKit.jl.
- **D1.** bifurcata-rs: reading reference only, or permission to port parts with its MIT notice (recorded in
  `docs/LICENCES.md` as derived code). Recommendation: reading only for phases 1 and 2; decide for phase 3.
- **D2.** BifurcationKit.jl 0.5.6 as the external gate reference in a pinned Julia environment; whether a second
  reference (bifurcata-rs built in a gates environment, or MatCont under the installed MATLAB) is wanted.
- **D3.** Events: refuse every model with events, or allow events gated only on constants at the start.
- **D4.** Bautin `l₂` and other coefficients that need fourth and fifth derivatives: nested tangents (exact, larger
  tapes) or finite differences of `C` (documented accuracy).
- **D5.** Floquet multipliers: from the condensed monodromy product, or the periodic Schur form.
- **D6.** Shooting for periodic orbits as an option beside collocation, or collocation only ("one method").
- **D7.** The structural multistationarity pre-check (deficiency, injectivity): include in phase 2 or leave out.
- **D8.** Tolerances of section 7.2, to be written into `ACCEPTANCE.md` before any measurement.
- **D9.** Place in the work order: after the current queue (G1 to G4, Python default backend) or alongside.

## 11. Effort per phase

| phase | content | effort |
|---|---|---|
| 0 | model view (reduction, totals, parameters by id), higher-derivative tapes, bordered solves, tests against finite differences | M |
| 1 | PALC, stability, fold/BP/Hopf detection and location, codim-1 normal forms, branch switching, Python and CLI, JSON | L |
| 2 | fold and Hopf curves, codim-2 points and coefficients, deflation, bistability maps on lanes, structural pre-check | L to XL |
| 3 | collocation, Floquet, cycle bifurcations and their curves, automatic diagrams | XL |
| gates | BifurcationKit environment, exporter, comparison scripts, analytic model suite | M |
