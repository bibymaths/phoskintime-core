# bifurcata

Numerical bifurcation analysis of ODE models `du/dt = F(u, λ)` in pure Rust.
Today it follows **branches of equilibria** as a parameter varies, works out
their **stability** at every point, **detects and locates folds, branch
points and Hopf points** along the way, **classifies** them — is a Hopf point
supercritical (a stable limit cycle is born) or subcritical? — and **switches**
onto the other branch at a branch point. It then follows **folds and Hopf
points in two parameters**, finding the codimension-2 points where they
meet or degenerate, and follows **branches of periodic orbits** (limit
cycles) from a Hopf point or a simulated trajectory, with their Floquet
multipliers and the bifurcations of cycles on them, which it in turn follows
in two parameters. It also draws a whole **bifurcation diagram
automatically**: every branch through every branch point, to a chosen
depth, with the periodic orbits from each Hopf point. It reads biochemical models written
in Antimony, and because it is pure Rust it runs in the browser as well as on
the desktop.

It is a rewrite of the Delphi library **Bifurcata**, written from that
library's specification and checked against its test suite and its stored
results. It is meant as a reusable library for desktop and web front ends
alike; a prototype Bifurcation tab in
[websim](https://github.com/sys-bio/websim) showed it running in the
browser.

## What it can do now

- **Equilibrium continuation** by pseudo-arclength (PALC), so a branch is
  followed round folds rather than stopping at them, with a Moore–Penrose
  corrector as an alternative. Step sizes adapt to the corrector's effort,
  and a step whose tangent turns too sharply is rejected, so the curve cannot
  jump to a neighbouring branch.
- **Stability** at every point: the full spectrum of the Jacobian, and the
  number of unstable directions.
- **Detection and location** of
  - **folds** (limit points, saddle-nodes),
  - **branch points**, where two branches of equilibria cross,
  - **Hopf points**, with their frequency ω, told apart from **neutral
    saddles** (a real pair of eigenvalues summing to zero, which zeroes the
    same test function but is not a bifurcation).

  Each is located by re-walking the bracketing step in short continuation
  steps, then bisecting, which locates them to about eight significant
  figures even at large step sizes.
- **Normal forms** at each located point, from directional derivatives of the
  model (finite differences of F only — no symbolic derivatives, no tensors):
  - a Hopf point's **first Lyapunov coefficient** l1, so it is classified
    **supercritical** (l1 < 0: a stable limit cycle emerges) or
    **subcritical** (l1 > 0: an unstable one; expect hysteresis). Both
    Kuznetsov's normalisation and MatCont's (l1·ω) are reported.
  - a fold's coefficient **a**, which says whether it is a genuine fold or
    hides a cusp.

  A coefficient too close to zero to have a reliable sign is reported as
  *degenerate* (a Bautin point or a cusp is suspected) rather than guessed.
- **Branch switching** at a simple branch point: the algebraic branching
  equation gives the tangent of the crossing branch, the first step is checked
  to have really left the original one, and the new branch is continued both
  ways (`run --switch`, or `EquilibriumRun::run_switching`). A branch
  continued back through a branch point goes straight through on the branch
  it was on.
- **Two-parameter curves** (codimension 2): a fold or Hopf point found on an
  equilibrium branch is followed as a second parameter varies, by minimally
  augmented defining systems (dimension n + 2; the Hopf curve uses the
  bialternate product, so its frequency need not be an unknown). Along them:
  - on a **fold curve**: **cusps** (CP), **Bogdanov-Takens** points (BT) and
    **zero-Hopf** points (ZH);
  - on a **Hopf curve**: **Bautin** points (GH, where the Hopf changes
    between super- and subcritical), BT, ZH and **double-Hopf** points (HH),
    the curve passing on through the neutral saddles beyond a BT;
  - **normal forms** for the cusp (its coefficient c) and the BT point (its
    (a, b)), in MatCont's conventions;
  - **switching** between the fold and Hopf curves where they meet, at ZH and
    BT points (`curve --switch`, or `CurveRun` with `switch`).

  Each candidate is confirmed from the spectrum before it is reported: a
  sign change through a pole (the fold coefficient's at a BT, l1's at a ZH) is
  declined, with the reason, rather than reported as a cusp or a Bautin
  point.
- **Periodic orbits** (limit cycles), by orthogonal collocation (Gauss
  points on a mesh of intervals, an integral phase condition), as AUTO and
  MatCont do:
  - a branch is started **at a Hopf point**, growing out of the equilibrium
    (AUTO's start: the constant orbit there, with the predicted circle as
    its direction), or **from a trajectory** that settles onto an attracting
    cycle (for a degenerate Hopf point, or a cycle no Hopf point leads to);
  - the **Floquet multipliers** of every orbit, and the **bifurcations of
    cycles** detected and located: **folds of cycles** (LPC), **period
    doublings** (PD), **Neimark-Sacker** points (NS, told apart from neutral
    saddles of cycles) and **branch points of cycles** (BPC). The Hopf point
    the branch starts from, and an orbit shrinking back onto an equilibrium,
    are not reported as any of these;
  - the **normal-form coefficients** of a fold of cycles (b), a period
    doubling (c) and a Neimark-Sacker (d), in Kuznetsov's conventions, with
    the classification (super- or subcritical);
  - the **mesh adapts** to the orbit as it changes shape (a relaxation
    oscillator's fast jumps get the intervals), and the linear algebra uses
    **condensation of parameters**, so a branch of a few hundred orbits takes
    seconds;
  - `cycles` on the command line, `CycleRun` from Rust.
- **Bifurcations of cycles in two parameters**: a fold of cycles, a period
  doubling or a Neimark-Sacker found on a cycle branch is followed as a
  second parameter varies, by extended defining systems that carry the null
  vector (complex for a Neimark-Sacker, with its rotation angle as an
  unknown), condensed like the cycle branches. Along them:
  - **multiplier collisions** (LPPD, LPNS, PDNS, NSNS) and the **strong
    resonances** R1-R4, including the 1:2 resonance on a period-doubling
    curve;
  - the **coefficient zeros**: the cusp of cycles (CPC), the generalised
    period doubling (GPD) and the **Chenciner point** (CH), with a guard
    against a coefficient changing sign through a pole rather than a zero;
  - `curve --type lpc|pd|ns` on the command line, `CycleCurveRun` from Rust.

  The Jacobians go through the model's own Jacobian (two optional trait
  methods supply its derivatives, by default as differences of it), so a
  model with an exact Jacobian gets accurate second derivatives for free.
- **Automatic bifurcation diagrams**: continue a branch, switch at every
  branch point on it and continue the other branch both ways, and repeat to
  a chosen depth; optionally grow the branch of periodic orbits from every
  Hopf point found. The result is a tree (each branch records its parent and
  the bifurcation it came from).
  - **Duplicates are recognised** two ways: a branch point already switched
    at (found again from the other curve through it), and a curve already
    traced that is reached again from a different branch point (which the
    Delphi version traced twice).
  - **Budgets**: depth, branches, points, and separately cycle branches and
    orbits; which one stopped a run is reported. The library reads no
    clock: a caller steps the diagram (`step()`, one continuation step at a
    time, so it can be drawn as it grows) and stops it when it likes,
    keeping the branch it was tracing.
  - `diagram` on the command line, `diagram::Diagram` and `DiagramRun`
    from Rust.
- **Antimony models** (feature `antimony`), through websim's model layer:
  conservation laws are found automatically and the analysis runs on the
  reduced system, and conserved totals can themselves be varied (as
  `_CSUM0`, `_CSUM1`, …). A model can carry its own run settings in a
  `[bifurcation]` comment block.
- **Built for interactive use.** The continuation engine is an iterator: each
  call to `step()` adds one point, so a user interface can draw the branch as
  it grows and stop it at any time. Callbacks report every point, every
  corrector attempt (rejected ones included) and every candidate the analysis
  declined, with its reason.
- **Output** in the `bifurcata/1` JSON schema shared with the Delphi version
  (an exact round trip), CSV, and a comparator for regression testing.
- **A console program**, `bifurcata`, with `run`, `curve`, `cycles`,
  `diagram`, `compare` and `models`. It
  also warns when a model's equations conserve something its stoichiometry
  does not show, which would make every point singular.

### Not yet

- **Zero-Hopf and double-Hopf normal forms**: ZH and HH points are found and
  located, but their coefficients are not computed (there is no independent
  value yet to check ZH's against); nor is the Bautin point's second
  Lyapunov coefficient.
- **A range for a curve's second parameter**: only the first is bounded, so a
  curve that runs off in the second ends at the point limit.
- **The 1:2 resonance's normal form** (a, b) on a period-doubling curve: the
  point is located, its coefficients are not computed.
- **Switching at a period doubling** onto the doubled branch, and at a
  branch point of cycles.
- **Starting curves from a BT or ZH point onto the homoclinic or
  Neimark-Sacker curves**.
- **The automatic diagram's reach**: it switches at branch points of
  equilibria and grows cycles from Hopf points; it does not yet launch
  two-parameter curves from the folds and Hopf points it finds, nor switch
  on cycle branches.

## How well it agrees

- **The Delphi version's stored results**: 25 runs (4 built-in models, 20
  Antimony models, one continued in a conserved total) agree in the kinds,
  number and locations of their bifurcations to six significant figures, in
  every normal-form coefficient to 1e-3 with the same sign (and so the same
  super/subcritical calls), and in every sampled point of every branch to
  1e-6. The exception is one branch of PP2's switching run, where the Delphi
  version jumped onto a neighbouring branch and this one does not (checked
  against the closed form).
- **Closed forms**: AUTO's PP2 demo (branch points at 0.6 and
  0.821904345374, a fold at 0.832929322234, a Hopf at 0.671593847479, a
  neutral saddle at 0.4), reached by switching as AUTO does, and MatCont's
  Lab 2 branch point (d = −0.3130208333) to 1e-8; the n-stage Goodwin
  oscillator's Hopf at ω = tan(π/n) for n = 6, 10 and 20; the Brusselator's
  first Lyapunov coefficient l1 = −1/2 (also BifurcationKit's value) and the
  Hopf normal form's l1 = 2L/ω; branch tangents of the transcritical and the
  pitchfork.
- **Published values**: the catalytic oscillator of MatCont's manual
  (August 2019 edition, §8.1.5 and §8.2.5): its Hopf points and folds, and on
  its two-parameter fold and Hopf curves the cusp, both Bogdanov-Takens
  points and both Bautin points, all to the six printed decimals; the cusp
  coefficient c and both BT (a, b) to 3e-6 or better. The Tyson–Novak 2001
  cell-cycle model's two folds and three Hopf points. For periodic orbits,
  the manual's adaptive control system (section 7.7): both period doublings
  at alpha = +-0.6303020 with period 6.364071, the neutral-saddle cycle
  between them recognised as one; and its fast Morris-Lecar equations
  (section 8.4.4): every equilibrium point, and the fold of cycles at
  y = 8.456948e-2 with period 4.222012, all to the printed digits.
- **Periodic orbits against the Delphi version**: its 8 stored cycle runs
  (Selkov, Tyson, Lorenz-84, Goodwin, the catalytic oscillator, Morris-Lecar,
  PP2, and Rossler from a trajectory) agree in their bifurcations (Rossler's
  period doubling at c = 2.8324454, Morris-Lecar's fold of cycles at
  Iapp = 88.293249) and in every orbit's period along the branch, to 1e-5 of
  the branch's extent. The branches start differently (ours at the Hopf
  point itself), so the points are compared as curves, not one by one.
- **Closed forms for periodic orbits**: the Hopf normal form's circles
  (radius sqrt(mu), period 2 pi / omega) to 1e-8 along whole branches, its
  Floquet multipliers, the Bautin normal form's fold of cycles at
  m1 = -m2^2/4, the collocation's convergence order, and Van der Pol's
  relaxation oscillations as the mesh adapts.
- **Bifurcations of cycles in two parameters**:
  - against MatCont's printed examples: the adaptive control system's
    period-doubling curve is a closed loop through its two 1:2 resonances,
    at beta = 1.6987107 and 0.67827831 with periods 4.8418351 and 9.0583182
    (MatCont 1.698711, 0.6782783, 4.841835, 9.058318); the electronic
    circuit's Neimark-Sacker curve reaches MatCont's point E0 at
    nu = -0.5916123, period 8.7935725, cos theta = 0.8224046 (MatCont
    -0.591612, 8.793572, 0.822406); the fold-of-cycles coefficient b to all
    of MatCont's digits on two models (-0.2334578 and 0.1788080);
  - against the Delphi version's two stored curves (Morris-Lecar's fold of
    cycles, Rossler's period doubling), to 4.7e-5 and 2e-10, and against an
    ordinary cycle branch with the second parameter pinned, to 1e-7;
  - closed forms: the Bautin fold-of-cycles curve, with and without a
    period that changes along the family; a Neimark-Sacker curve with its
    angle and resonances exactly known; a cusp of cycles; collisions built
    at exact places; and a Neimark-Sacker coefficient built to exercise
    every term of the formula, matched to 1e-8;
  - the period-doubling coefficient against the period-doubled orbit it
    predicts, computed directly (to O(eps^2)).

  MatCont's printed period-doubling and Neimark-Sacker coefficients
  disagree with ours by factors no single convention explains (7.2 and
  1342 for the period doublings, 83 for the Neimark-Sacker, the signs
  agreeing); ours are the ones checked independently, as above.
- **Two-parameter curves against the Delphi version**: `bistable`'s fold curve
  and Lorenz-84's Hopf curve, with and without switching, agree point for
  point (to 1e-6) and in every codimension-2 point; `bistable`'s cusp also
  matches its closed form (3√3/4, 1/8) to 1e-10.
- **Automatic diagrams**: PP2's against the Delphi version's two stored
  diagrams: the same tree (six branches, each with the same parent and
  origin), four branches point for point, the cycle branch from its Hopf
  point as a curve to 1.3e-6. The fourth branch differs on purpose: the
  Delphi version's stepped onto the trivial branch where the two cross,
  ours stays on its curve. And PP2's whole diagram against its closed
  forms: every branch on one of its three known curves to 1e-8, every
  bifurcation at its closed-form place to 5e-8, the cycle branch's first
  period 2 pi / omega; trees three levels deep with curves reached from
  several branch points, each traced once.
- The Delphi test suites for Newton, continuation, the bialternate product,
  scaling, serialisation, directional derivatives, normal forms, branch
  switching, codimension 2, collocation, cycle codimension 2 and the
  automatic diagram are ported, and each test has been checked by breaking the code
  on purpose and watching it fail.

## Quick start

### From the command line

The models used here are in `models/` (Antimony, each with a comment saying
what it shows and what is known about it):

```text
cargo run --bin bifurcata -- run brusselator          # a built-in model
cargo run --bin bifurcata -- models                   # list the built-in models
cargo run --features antimony --bin bifurcata -- run models/selkov.ant --param v0 --range 0.02:1.2 -o out.json
cargo run --bin bifurcata -- compare out.json baseline.json
cargo run --features antimony --bin bifurcata -- run models/edelstein.ant --param _CSUM0 --range 0.2:3
cargo run --features antimony --bin bifurcata -- curve models/lorenz84.ant --param F --param2 G --type hopf --range 1:2.2 --switch
cargo run --features antimony --bin bifurcata -- cycles models/selkov.ant --param v0 --range 0.02:1.2 --max-points 150
cargo run --features antimony --bin bifurcata -- cycles models/rossler.ant --param c --range 2:4 --seed trajectory
cargo run --features antimony --bin bifurcata -- curve models/rossler.ant --param c --param2 a --type pd --range 2:4 --seed trajectory
cargo run --features antimony --bin bifurcata -- diagram models/pp2.ant --param p1 --range 0:1 --start 0,0 --depth 3 --cycles
```

(`_CSUM0` is edelstein's conserved total, E + C, continued like any other
parameter. The Rossler period-doubling curve takes about 15 s.)

`run` starts from the model's steady state (or `--start v1,v2,...`) and
continues in both directions (`--direction +`, `-` or `both`). A model with a
`[bifurcation]` block needs no `--param` or `--range`. The bifurcations found
are summarised on stderr; the run itself goes to `-o` (or stdout) as JSON, or
as CSV with `--format csv`. `--switch` also follows the other branch at each
branch point. Other options: `--settings file.json`, `--max-points n`,
`--no-detect`, `--no-spectrum`, `--quiet`.

`curve` takes the same options plus `--param2` and `--type fold|hopf`: it
continues the equilibrium branch in `--param` until a fold (or Hopf point)
turns up, then follows that point in both parameters, both ways; `--range`
bounds the first. With `--switch` it also follows the curve of the other kind
through each zero-Hopf and Bogdanov-Takens point found. The output is the
same schema with two active parameters.

`cycles` takes the run options too. By default it continues the equilibrium
branch until a Hopf point turns up and follows the cycles growing out of it
(one way: a Hopf point is the end of a cycle branch). With `--seed
trajectory` it instead integrates the model from its initial conditions (or
`--seed trajectory:x,y,...`) onto an attracting cycle, at the model's
parameter value or `--seed-at v`, and continues that orbit both ways
(`--direction` applies). `--intervals n` [20] and `--coll-points m` [4] set
the mesh; `--seed-settle`, `--seed-search` and `--seed-step` the
integration. `--max-points` bounds the cycle branch only. Each orbit is
written with its period and the range of each state over the cycle.

`curve --type lpc|pd|ns` follows a bifurcation of cycles in two
parameters: the cycle branch is grown as `cycles` grows it (with its
`--seed`, `--intervals` and `--coll-points` options, and `--max-points`
bounding that branch), the first fold of cycles, period doubling or
Neimark-Sacker on it is the start, and the curve is followed both ways in
`--param` and `--param2` (a settings file or the model's block bounds the
curve).

`diagram` draws the automatic bifurcation diagram from the starting point,
both ways, with the run options (`--max-points` bounds each branch):
`--depth n` [3] levels below the starting branch, `--max-branches n|none`
[32], `--max-total-points n|none` [20000], `--max-seconds s` [120; 0 for
none], `--dup-tol x` [1e-4] for recognising a branch point already
explored, `--retrace` to trace a curve reached from two branch points
twice (as the Delphi version did), and `--cycles` (with `--intervals` and
`--coll-points`) to grow the periodic orbits from every Hopf point. The
output is the same schema, with the tree in each branch's parent and
origin; the message says what stopped it.

Exit codes: 0 finished (a diagram closed, or reached the depth asked for),
1 stopped at a parameter or state bound (normal) or by a diagram's budget
(partial, not an error), 2 continuation failed, 3 no starting point, 4 model
error, 5 `compare` found a mismatch.

### From Rust: the examples

```toml
[dependencies]
bifurcata = { git = "https://github.com/sys-bio/bifurcata-rs" }   # features = ["antimony"] for .ant models
```

`examples/` has a small program for each part of the library, each printing
what it finds beside the value known for it (a closed form, or MatCont's
printed result). All but the last use hand-coded models, so they need no
model files and no Antimony; `cargo test` builds them all.

| Example | Shows |
|---|---|
| `equilibria` | A branch stepped one point at a time (`ContinuationEngine::step`), its stability, and a Hopf point with its first Lyapunov coefficient and classification (the Brusselator: exact values) |
| `branch_switching` | Your own `BifurcationProblem`; `EquilibriumRun::run_switching` onto the other branch at each branch point (PP2 against its closed forms) |
| `two_parameter_curves` | `CurveRun`: fold and Hopf curves in two parameters, with the cusp, Bogdanov-Takens and generalised Hopf points and their coefficients; `find_seed` and `run_from` to start from a point of your choosing (MatCont's catalytic oscillator, to its six printed decimals) |
| `periodic_orbits` | Cycles grown from a Hopf point and stepped one orbit at a time with their Floquet multipliers; a cycle branch reached from a simulated trajectory instead (`CycleRun`, `CycleSeed`) |
| `cycle_curves` | `CycleCurveRun`: a fold of cycles followed in two parameters, with its normal-form coefficient (MatCont's fast Morris-Lecar); `PeriodDoubling` and `NeimarkSacker` work the same way |
| `diagram` | The automatic diagram (`DiagramRun`), stepped as a front end would step it, the tree read back, written as `bifurcata/1` JSON (PP2: six branches of equilibria and one of cycles) |
| `antimony` | An Antimony model from `models/`, conservation laws found and reduced automatically, a conserved total continued as a parameter (needs `--features antimony`) |

```text
cargo run --example equilibria
cargo run --features antimony --example antimony
```

The runs (`EquilibriumRun`, `CurveRun`, `CycleRun`, `CycleCurveRun`,
`DiagramRun`) return owned plain data, `RunResult`: the branches, each with
its points and its located bifurcations, and the run's metadata. Each curve
system (`EquilibriumCurve`, `codim2::FoldCurveSystem`,
`codim2::HopfCurveSystem`, `collocation::PeriodicOrbitCurve`, ...) is a
`DefiningSystem` that `ContinuationEngine` steps one point at a time.

### Your own equations, step by step

Implement `BifurcationProblem` (the parameter derivative defaults to finite
differences), then drive the engine yourself — one point per `step()`. This
one is compiled and run by `cargo test`, as a doctest:

```rust
use pkt_bif::continuation::{ContinuationEngine, ContinuationOptions};
use pkt_bif::equilibrium::EquilibriumCurve;
use pkt_bif::matrix::Matrix;
use pkt_bif::problem::BifurcationProblem;
use pkt_bif::types::{BifurcationKind, StepResult};

/// du/dt = λ + u − u³: an S-shaped curve with two folds.
struct Cubic;

impl BifurcationProblem for Cubic {
    fn state_dim(&self) -> usize { 1 }
    fn parameter_count(&self) -> usize { 1 }
    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        r[0] = lambda[0] + u[0] - u[0].powi(3);
    }
    fn jacobian(&self, u: &[f64], _lambda: &[f64], j: &mut Matrix) {
        j.resize_zeroed(1, 1);
        j[(0, 0)] = 1.0 - 3.0 * u[0] * u[0];
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let options = ContinuationOptions { parameter_min: -1.0, parameter_max: 1.0, ..Default::default() };
    let curve = EquilibriumCurve::new(Cubic, &[-1.0], 0, &options)?;
    let x0 = curve.pack(&[-1.3247179572447460], -1.0); // the equilibrium at λ = −1
    let mut engine = ContinuationEngine::new(curve, options);
    engine.initialise(&x0, 1)?; // +1: increasing λ
    while engine.step() == StepResult::Ok {
        // engine.branch().points.last() is the newest point: draw it here
    }
    let folds: Vec<f64> = engine.branch().bifurcations.iter().filter(|b| b.kind == BifurcationKind::Fold).map(|b| b.point.lambda[0]).collect();
    println!("folds at λ = {folds:?}"); // ±2/(3√3) = ±0.3849
    assert_eq!(folds.len(), 2);
    assert!(folds.iter().all(|l| (l.abs() - 2.0 / 27f64.sqrt()).abs() < 1e-6));
    Ok(())
}
```

### Options

`ContinuationOptions` (defaults in brackets): `initial_step` [0.01],
`min_step` [1e-6], `max_step` [0.1], `parameter_min` / `parameter_max`,
`max_points` [1000], `detect_bifurcations` [true], `tol_residual` and
`tol_step` [1e-10], `max_newton_iterations` [10],
`target_newton_iterations` [4], `max_tangent_angle_deg` [30],
`predictor` [tangent] and `corrector` [PALC]. A settings file is the same
record as JSON, as written in a run's `run.options`.

## Building and testing

```text
cargo test                                    # the core library
cargo test --features antimony                # plus Antimony models (fetches websim)
cargo check --target wasm32-unknown-unknown   # the browser build
cargo clippy --all-targets -- -D warnings
```

The baseline tests read the Delphi version's results in place from the Delphi
project (`BIFURCATA_DELPHI_DIR` points elsewhere) and skip when it is absent,
as on CI; the closed-form tests always run.

## Layout

| Module | What it holds |
|---|---|
| `problem` | The `BifurcationProblem` trait: what the library needs from a model |
| `continuation` | Options, the `DefiningSystem` trait, the PALC system and the engine |
| `equilibrium` | The equilibrium curve: stability and the fold, branch-point and Hopf test functions |
| `derivatives` | Directional derivatives and the multilinear forms B and C, by finite differences |
| `normal_forms` | The fold coefficient a and the first Lyapunov coefficient l1 |
| `branch_switch` | The algebraic branching equation and the switch onto the other branch |
| `codim2` | Fold and Hopf curves in two parameters, and the codimension-2 points on them |
| `collocation` | Periodic orbits: the collocation system, cycle branches, Floquet multipliers, mesh adaptation, trajectory seeding |
| `condensation` | Condensation of parameters: the block-structured factorisation behind the cycle solves |
| `cycle_codim2` | Bifurcations of cycles in two parameters, the codimension-2 points on them, and the cycles' normal-form coefficients |
| `newton` | Damped Newton with line search and Levenberg–Marquardt fallback |
| `bialternate` | The bialternate product behind the Hopf test function |
| `linalg`, `matrix`, `bordered`, `complex` | Dense linear algebra over [faer](https://github.com/sarah-quinones/faer-rs) |
| `serialise` | `bifurcata/1` JSON, settings files, CSV, the comparator |
| `run`, `runspec`, `models` | Equilibrium, curve and cycle runs as the harness does them, the `[bifurcation]` block, the built-in models |
| `antimony` | Antimony models through websim's model layer (feature `antimony`) |
| `test_problems` | Problems with known answers, used by the tests |

## Status

The plan and its milestone table are in websim's
[`docs/bifurcation-rust-plan.md`](https://github.com/sys-bio/websim/blob/main/docs/bifurcation-rust-plan.md).

| Milestone | Content | Status |
|---|---|---|
| M1 | Types, complex arithmetic, dense linear algebra, bordered solver, problem trait, test problems | Done |
| M2 | Newton, pseudo-arclength continuation, equilibria, fold/branch-point/Hopf detection, JSON output, Antimony models | Done |
| M3 | Normal forms, branch switching | Done |
| M4 | Codimension-2 fold and Hopf curves | Done |
| M5 | websim's Bifurcation view | Started; low priority |
| M6 | Periodic orbits: collocation, cycle branches, Floquet multipliers, bifurcations of cycles | Done |
| M7 | Bifurcations of cycles in two parameters, their codimension-2 points, the cycles' normal-form coefficients | Done |
| M8 | Automatic bifurcation diagrams | Next |

## License

MIT. See [LICENSE](LICENSE).
