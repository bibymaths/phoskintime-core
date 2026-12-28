//! Models with events (pkt-bif's own code, BSD-3-Clause; bifurcata has no events).
//!
//! The owner's decision (`ACCEPTANCE.md`, bifurcation bullets of 2026-12-28): models with events are allowed;
//! equilibria are computed per **event regime** (the values of the discrete variables and of the constants that
//! events set), **trigger crossings** along a branch are located as special points and the event's assignments
//! applied there, and periodic orbits through events are multi-segment hybrid boundary-value problems
//! ([`crate::hybrid`]).
//!
//! - A trigger must be one comparison, `a > b`, `a >= b`, `a < b` or `a <= b`; its **event function** is `g = a - b`
//!   (for `>`/`>=`) or `b - a` (for `<`/`<=`), so the trigger is true where `g > 0` (the boundary `g = 0` itself is
//!   not told apart: the crossing is where `g` changes sign). Other triggers (`and`, `or`, `time`) are refused with
//!   the event's id.
//! - An event's assignments are evaluated at the state before it fires (SBML's `useValuesFromTriggerTime`, as the
//!   core's integrator does); their targets may be states, discrete variables or constants. A state assignment
//!   that changes a conserved total is reported (the new regime's equilibrium is not searched: its totals are not
//!   the branch's).
//! - Along a branch of equilibria in one regime ([`continue_with_events`]), every sign change of an event function
//!   between consecutive points is located by Newton's method on the augmented system `F(u, λ) = 0, g(u, λ) = 0`
//!   in `(u, λ_active)` (exact Jacobian: the model's tapes and the trigger's tangent), to the corrector's
//!   tolerance. Where the trigger becomes true (`g` increasing along the branch), the event fires: its assignments
//!   give the new regime and the jumped state, the new regime's equilibrium is found by Newton from the jumped
//!   state, and (option [`EventOptions::follow`], default true) its branch is continued in the same direction,
//!   up to [`EventOptions::max_regimes`] regimes.

use std::collections::VecDeque;

use pkt_model::expr::{Expr, Op};

use crate::continuation::ContinuationOptions;
use crate::core_model::{CoreModel, ExprTapes};
use crate::linalg::Lu;
use crate::matrix::Matrix;
use crate::newton::{EquilibriumSystem, NewtonOptions, NewtonSolver};
use crate::problem::BifurcationProblem;
use crate::run::{EquilibriumRun, RunResult};

/// What an event assignment sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// A state (index into the full state).
    State(usize),
    /// A discrete variable (index into `discrete_ids`).
    Discrete(usize),
    /// A constant (index into `const_ids`).
    Constant(usize),
}

/// One event of the model, compiled.
pub struct Event {
    pub id: String,
    pub targets: Vec<Target>,
}

/// The values that define a regime.
#[derive(Debug, Clone, PartialEq)]
pub struct Regime {
    /// The discrete variables' values (`discrete_ids` order).
    pub discrete: Vec<f64>,
    /// Constants set by events: (index into `const_ids`, value), sorted by index.
    pub constants: Vec<(usize, f64)>,
}

/// The model's events: event functions and assignment values as tapes over the model's registers.
pub struct EventLayer {
    pub events: Vec<Event>,
    /// the event functions g (one per event)
    triggers: ExprTapes,
    /// every assignment value, events in order
    values: ExprTapes,
}

fn event_function(e: &Expr, id: &str) -> Result<Expr, String> {
    let reads_time = |x: &Expr| -> bool {
        fn walk(x: &Expr) -> bool {
            match x {
                Expr::Sym(s) => s == "time",
                Expr::Num(_) => false,
                Expr::Op(_, a) => a.iter().any(walk),
            }
        }
        walk(x)
    };
    if reads_time(e) {
        return Err(format!("event {id}: a trigger that reads time is not supported in bifurcation analysis"));
    }
    match e {
        Expr::Op(Op::Gt | Op::Geq, a) if a.len() == 2 => Ok(Expr::Op(Op::Sub, vec![a[0].clone(), a[1].clone()])),
        Expr::Op(Op::Lt | Op::Leq, a) if a.len() == 2 => Ok(Expr::Op(Op::Sub, vec![a[1].clone(), a[0].clone()])),
        _ => Err(format!("event {id}: only a trigger that is one comparison (>, >=, <, <=) is supported")),
    }
}

impl EventLayer {
    /// Compile the events of `model` (the model's own [`CoreModel::model`]).
    pub fn new(model: &CoreModel) -> Result<EventLayer, String> {
        let c = model.compiled();
        let mut gs = Vec::new();
        let mut vals = Vec::new();
        let mut events = Vec::new();
        for ev in &model.model().events {
            gs.push((event_function(&ev.trigger, &ev.id)?, format!("event {} trigger", ev.id)));
            let mut targets = Vec::new();
            for a in &ev.assignments {
                let t = if let Some(i) = c.state_ids.iter().position(|s| s == &a.target) {
                    Target::State(i)
                } else if let Some(k) = c.discrete_ids.iter().position(|s| s == &a.target) {
                    Target::Discrete(k)
                } else if let Some(k) = c.const_ids.iter().position(|s| s == &a.target) {
                    Target::Constant(k)
                } else {
                    return Err(format!("event {}: assignment to {:?}, which is not a state, discrete variable or constant", ev.id, a.target));
                };
                targets.push(t);
                vals.push((a.math.clone(), format!("event {} assignment to {}", ev.id, a.target)));
            }
            events.push(Event { id: ev.id.clone(), targets });
        }
        Ok(EventLayer { events, triggers: model.compile_exprs(&gs)?, values: model.compile_exprs(&vals)? })
    }

    /// No events.
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }

    /// The event functions at a full state, in the model's current regime.
    pub fn g(&self, model: &CoreModel, y: &[f64], lambda: &[f64]) -> Vec<f64> {
        model.eval_exprs(&self.triggers, y, lambda)
    }

    /// The event functions' derivatives in the direction `(dy, dp)`.
    pub fn dg(&self, model: &CoreModel, y: &[f64], lambda: &[f64], dy: &[f64], dp: &[f64]) -> Vec<f64> {
        model.dir_exprs(&self.triggers, y, lambda, dy, dp)
    }

    /// The gradient of event function `e` with respect to the reduced state (n entries) and parameter `k`.
    pub fn gradient(&self, model: &CoreModel, e: usize, u: &[f64], lambda: &[f64], k: usize) -> (Vec<f64>, f64) {
        let y = model.full_state(u, lambda);
        let gu = self.gradient_u(model, e, u, lambda);
        let (dy, dp) = model.param_dir(k);
        (gu, self.dg(model, &y, lambda, &dy, &dp)[e])
    }

    /// The gradient of event function `e` with respect to the reduced state.
    pub fn gradient_u(&self, model: &CoreModel, e: usize, u: &[f64], lambda: &[f64]) -> Vec<f64> {
        let y = model.full_state(u, lambda);
        let n = model.state_dim();
        let mut x = vec![0.0; n];
        let mut gu = vec![0.0; n];
        for j in 0..n {
            x[j] = 1.0;
            let (dy, dp) = model.state_dir(&x);
            x[j] = 0.0;
            gu[j] = self.dg(model, &y, lambda, &dy, &dp)[e];
        }
        gu
    }

    /// The derivative of the jumped full state of event `e` at `y` in the direction `(dy, dp)`: `dy` with the
    /// assigned states' rows replaced by their values' derivatives (exact tangents).
    pub fn fire_tangent(&self, model: &CoreModel, e: usize, y: &[f64], lambda: &[f64], dy: &[f64], dp: &[f64]) -> Vec<f64> {
        let all = model.dir_exprs(&self.values, y, lambda, dy, dp);
        let first: usize = self.events[..e].iter().map(|ev| ev.targets.len()).sum();
        let mut out = dy.to_vec();
        for (k, t) in self.events[e].targets.iter().enumerate() {
            if let Target::State(i) = *t {
                out[i] = all[first + k];
            }
        }
        out
    }

    /// Fire event `e` at the full state `y`: the jumped state and the new regime (from `regime`).
    pub fn fire(&self, model: &CoreModel, e: usize, y: &[f64], lambda: &[f64], regime: &Regime) -> (Vec<f64>, Regime) {
        let all = model.eval_exprs(&self.values, y, lambda);
        let first: usize = self.events[..e].iter().map(|ev| ev.targets.len()).sum();
        let mut y2 = y.to_vec();
        let mut r = regime.clone();
        for (k, t) in self.events[e].targets.iter().enumerate() {
            let v = all[first + k];
            match *t {
                Target::State(i) => y2[i] = v,
                Target::Discrete(d) => r.discrete[d] = v,
                Target::Constant(c) => match r.constants.iter_mut().find(|(i, _)| *i == c) {
                    Some(slot) => slot.1 = v,
                    None => {
                        r.constants.push((c, v));
                        r.constants.sort_by_key(|x| x.0);
                    }
                },
            }
        }
        (y2, r)
    }
}

/// Options of [`continue_with_events`].
#[derive(Debug, Clone)]
pub struct EventOptions {
    /// Continue the new regime's branch after a crossing where an event fires (default true).
    pub follow: bool,
    /// At most this many branches (regimes started) in one run (default 8).
    pub max_regimes: usize,
    /// Newton tolerance of the crossing location, relative (default 1e-13).
    pub tol: f64,
    /// Newton iterations of the crossing location (default 50).
    pub max_iter: usize,
    /// Switch branches at branch points in each regime (bifurcata's `run_switching`; default false).
    pub switching: bool,
}

impl Default for EventOptions {
    fn default() -> Self {
        EventOptions { follow: true, max_regimes: 8, tol: 1e-13, max_iter: 50, switching: false }
    }
}

/// A located trigger crossing on a branch.
#[derive(Debug, Clone)]
pub struct Crossing {
    /// The event's id.
    pub event: String,
    /// The index (into [`EventRun::branches`]) of the branch it lies on.
    pub branch: usize,
    /// The trigger becomes true along the branch (the event fires) or false.
    pub becomes_true: bool,
    /// Located state (reduced) and parameters.
    pub u: Vec<f64>,
    pub lambda: Vec<f64>,
    /// Newton's residual (max norm) at the located point.
    pub residual: f64,
    /// Where the event fires: the regime after it and the jumped full state.
    pub regime_after: Option<Regime>,
    pub jumped: Option<Vec<f64>>,
    /// The new regime's equilibrium (reduced), when Newton found it from the jumped state.
    pub equilibrium_after: Option<Vec<f64>>,
    /// Why no equilibrium is given, where it is not.
    pub note: String,
}

/// One branch in one regime.
pub struct EventBranch {
    pub regime: Regime,
    pub result: RunResult,
}

/// Branches across regimes and the crossings between them.
pub struct EventRun {
    pub branches: Vec<EventBranch>,
    pub crossings: Vec<Crossing>,
}

/// Locate `g_e = 0` on the branch between two points by Newton on `F(u, λ) = 0, g_e(u, λ) = 0` in (u, λ_active).
fn locate(model: &CoreModel, layer: &EventLayer, e: usize, active: usize, a: (&[f64], &[f64], f64), b: (&[f64], &[f64], f64), options: &EventOptions) -> Result<(Vec<f64>, Vec<f64>, f64), String> {
    let n = model.state_dim();
    let t = a.2 / (a.2 - b.2);
    let mut u: Vec<f64> = (0..n).map(|i| a.0[i] + t * (b.0[i] - a.0[i])).collect();
    let mut lambda: Vec<f64> = a.1.iter().zip(b.1).map(|(x, y)| x + t * (y - x)).collect();
    let mut j = Matrix::zeros(n, n);
    let mut f = vec![0.0; n];
    let mut fp = vec![0.0; n];
    for _ in 0..options.max_iter {
        model.residual(&u, &lambda, &mut f);
        let y = model.full_state(&u, &lambda);
        let g = layer.g(model, &y, &lambda)[e];
        model.jacobian(&u, &lambda, &mut j);
        model.parameter_derivative(&u, &lambda, active, &mut fp);
        let (gu, gl) = layer.gradient(model, e, &u, &lambda, active);
        let mut m = Matrix::zeros(n + 1, n + 1);
        for r in 0..n {
            for c in 0..n {
                m[(r, c)] = j[(r, c)];
            }
            m[(r, n)] = fp[r];
            m[(n, r)] = gu[r];
        }
        m[(n, n)] = gl;
        let rhs: Vec<f64> = f.iter().map(|v| -v).chain(std::iter::once(-g)).collect();
        let dx = Lu::new(&m).and_then(|lu| lu.solve(&rhs)).map_err(|e| format!("crossing location: {}", e.detail))?;
        let mut step = 0.0f64;
        for i in 0..n {
            u[i] += dx[i];
            step = step.max(dx[i].abs() / u[i].abs().max(1.0));
        }
        lambda[active] += dx[n];
        step = step.max(dx[n].abs() / lambda[active].abs().max(1.0));
        if step <= options.tol {
            model.residual(&u, &lambda, &mut f);
            let y = model.full_state(&u, &lambda);
            let g = layer.g(model, &y, &lambda)[e];
            let res = f.iter().fold(g.abs(), |m, v| m.max(v.abs()));
            return Ok((u, lambda, res));
        }
    }
    Err(format!("crossing location did not converge in {} iterations", options.max_iter))
}

/// Continue equilibria of `model` in parameter `active` from `(u0, lambda0)` in the model's current regime, locate
/// every trigger crossing on the branch, fire the events whose triggers become true and continue in the regimes
/// they lead to. The model's regime is restored at the end.
pub fn continue_with_events(model: &CoreModel, layer: &EventLayer, lambda0: &[f64], active: usize, u0: &[f64], direction: i32, options: &ContinuationOptions, ev: &EventOptions) -> Result<EventRun, String> {
    let (d0, c0) = model.regime();
    let start = Regime { discrete: d0.clone(), constants: c0.clone() };
    let mut queue: VecDeque<(Regime, Vec<f64>, Vec<f64>)> = VecDeque::from([(start, u0.to_vec(), lambda0.to_vec())]);
    let mut run = EventRun { branches: Vec::new(), crossings: Vec::new() };
    let mut seen: Vec<Regime> = Vec::new();
    while let Some((regime, u, lambda)) = queue.pop_front() {
        if run.branches.len() >= ev.max_regimes {
            break;
        }
        model.set_regime(&regime.discrete, &regime.constants);
        seen.push(regime.clone());
        let er = EquilibriumRun {
            problem: model,
            model_name: model.model().id.clone(),
            model_source: "core".into(),
            lambda0: lambda,
            active,
            u0: u,
            direction,
            options: options.clone(),
        };
        let result = if ev.switching { er.run_switching() } else { er.run() }.map_err(|e| format!("continuation in regime {regime:?}: {}", e.detail))?;
        let bi = run.branches.len();
        let mut found = Vec::new();
        for branch in &result.branches {
            let pts = &branch.points;
            let gs: Vec<Vec<f64>> = pts.iter().map(|p| layer.g(model, &model.full_state(&p.u, &p.lambda), &p.lambda)).collect();
            for k in 1..pts.len() {
                for e in 0..layer.events.len() {
                    let (ga, gb) = (gs[k - 1][e], gs[k][e]);
                    if !(ga.is_finite() && gb.is_finite()) || (ga > 0.0) == (gb > 0.0) {
                        continue;
                    }
                    let (pa, pb) = (&pts[k - 1], &pts[k]);
                    let (lu, ll, res) = locate(model, layer, e, active, (&pa.u, &pa.lambda, ga), (&pb.u, &pb.lambda, gb), ev)?;
                    found.push((e, gb > 0.0, lu, ll, res));
                }
            }
        }
        for (e, becomes_true, lu, ll, res) in found {
            let mut c = Crossing {
                event: layer.events[e].id.clone(),
                branch: bi,
                becomes_true,
                u: lu.clone(),
                lambda: ll.clone(),
                residual: res,
                regime_after: None,
                jumped: None,
                equilibrium_after: None,
                note: String::new(),
            };
            if becomes_true {
                let y = model.full_state(&lu, &ll);
                let (y2, r2) = layer.fire(model, e, &y, &ll, &regime);
                let totals_before = model.totals(&ll);
                let totals_after: Vec<f64> = model.laws().iter().map(|w| w.iter().zip(&y2).map(|(p, q)| p * q).sum()).collect();
                let kept = totals_before.iter().zip(&totals_after).all(|(a, b)| (a - b).abs() <= 1e-12 * a.abs().max(1.0));
                c.regime_after = Some(r2.clone());
                c.jumped = Some(y2.clone());
                if !kept {
                    c.note = "the event changes a conserved total; the new regime's equilibrium is not searched".into();
                } else {
                    model.set_regime(&r2.discrete, &r2.constants);
                    let mut x = model.reduce(&y2);
                    let solver = NewtonSolver::new(NewtonOptions::default());
                    match solver.solve(&EquilibriumSystem::new(model, &ll), &mut x) {
                        Ok(_) => {
                            c.equilibrium_after = Some(x.clone());
                            if ev.follow && !seen.contains(&r2) && !queue.iter().any(|(r, _, _)| r == &r2) {
                                queue.push_back((r2.clone(), x, ll.clone()));
                            }
                        }
                        Err(e) => c.note = format!("no equilibrium found in the new regime from the jumped state: {}", e.detail),
                    }
                    model.set_regime(&regime.discrete, &regime.constants);
                }
            }
            run.crossings.push(c);
        }
        run.branches.push(EventBranch { regime, result });
    }
    model.set_regime(&d0, &c0);
    Ok(run)
}
