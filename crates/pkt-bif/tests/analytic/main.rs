//! Bifurcation gate, analytic suite (`ACCEPTANCE.md`, bifurcation bullets of 2026-12-28; design section 7.2): models
//! with closed forms, every model given to pkt-bif as a core model (the adapter, its exact tapes and conservation
//! reduction under test). Tolerances as fixed there: special-point location 1e-8 relative to the parameter scale
//! (`max(|exact|, 1)`); normal-form coefficients 1e-6 relative with the same sign (conventions below); points on a
//! closed-form curve 1e-8; cycle radius and period 1e-8 (Hopf normal form); Floquet multipliers 1e-8; event
//! trigger crossings and hybrid cycles 1e-8. Every check has a deliberately broken control that must fail.
//!
//! Conventions: fold `a = ½⟨p, B(q,q)⟩` (|q| = 1, largest component of q positive, ⟨p,q⟩ = 1); Hopf `l1` in
//! Kuznetsov's normalisation (⟨q,q⟩ = 1; `l1 = 2L/ω` on the normal form); cusp `c = ⅙⟨p, C(q,q,q) + 3B(q,h2)⟩`;
//! Bogdanov-Takens `a = ½⟨p1, B(q0,q0)⟩`, `b = ⟨p0, B(q0,q0)⟩ + ⟨p1, B(q0,q1)⟩` (|q0| = 1).
//!
//! With `BIF_GATE_OUT=<path>` the results (per check: value, exact, tolerance, fraction = error / tolerance, the
//! control's fraction) are written there as JSON (`gates/results/bif_analytic.json` by `gates/bif_analytic.sh`).

use pkt_bif::collocation::start_cycle_branch_at_hopf;
use pkt_bif::continuation::{ContinuationEngine, ContinuationOptions};
use pkt_bif::core_model::{CoreModel, CoreModelOptions};
use pkt_bif::events::{EventLayer, EventOptions, Regime, continue_with_events};
use pkt_bif::hybrid::{HybridCycle, HybridOptions};
use pkt_bif::matrix::Matrix;
use pkt_bif::normal_forms::NormalFormCalculator;
use pkt_bif::problem::BifurcationProblem;
use pkt_bif::run::{CurveKind, CurveRun, EquilibriumRun};
use pkt_bif::types::{BifurcationInfo, BifurcationKind, StepResult};
use serde_json::{Value, json};

// ---- models ---------------------------------------------------------------------------------------------------

/// A core model of rate rules: states (id, initial), constants (id, value), rates (state id, expression JSON).
fn rr_model(id: &str, states: &[(&str, f64)], consts: &[(&str, f64)], rates: &[(&str, &str)], extra: &str) -> String {
    let st: Vec<String> = states.iter().map(|(s, v)| format!(r#"{{"id":"{s}","initial":{v:?}}}"#)).collect();
    let cs: Vec<String> = consts.iter().map(|(s, v)| format!(r#"{{"id":"{s}","value":{v:?}}}"#)).collect();
    let rr: Vec<String> = rates.iter().map(|(s, e)| format!(r#"{{"target":"{s}","math":{e}}}"#)).collect();
    let (reactions, events) = if extra.is_empty() { ("[]", "[]") } else { (extra, "[]") };
    format!(
        r#"{{"format":"phoskintime-core-model/1","id":"{id}","source":{{}},"constants":[{}],"discrete":[],"states":[{}],
        "assignments":[],"initial_assignments":[],"reactions":{reactions},"rate_rules":[{}],"events":{events},"observables":[],"breakpoints":[]}}"#,
        cs.join(","),
        st.join(","),
        rr.join(",")
    )
}

fn load(json: &str) -> CoreModel {
    CoreModel::from_json(json, CoreModelOptions::default()).unwrap()
}

/// A deliberately broken problem for the controls: the residual shifted by `shift` in its first component and the
/// exact second and third derivatives scaled by `1 + scale`.
struct Broken<'a> {
    m: &'a CoreModel,
    shift: f64,
    scale: f64,
    /// the residual component shifted
    at: usize,
}

impl BifurcationProblem for Broken<'_> {
    fn state_dim(&self) -> usize {
        self.m.state_dim()
    }
    fn parameter_count(&self) -> usize {
        self.m.parameter_count()
    }
    fn residual(&self, u: &[f64], l: &[f64], r: &mut [f64]) {
        self.m.residual(u, l, r);
        r[self.at] += self.shift;
    }
    fn jacobian(&self, u: &[f64], l: &[f64], j: &mut Matrix) {
        self.m.jacobian(u, l, j)
    }
    fn parameter_derivative(&self, u: &[f64], l: &[f64], k: usize, out: &mut [f64]) {
        self.m.parameter_derivative(u, l, k, out)
    }
    fn jacobian_directional_derivative(&self, u: &[f64], l: &[f64], v: &[f64], out: &mut Matrix) {
        self.m.jacobian_directional_derivative(u, l, v, out)
    }
    fn jacobian_parameter_derivative(&self, u: &[f64], l: &[f64], k: usize, out: &mut Matrix) {
        self.m.jacobian_parameter_derivative(u, l, k, out)
    }
    fn exact_derivatives(&self) -> bool {
        true
    }
    fn second_derivative(&self, u: &[f64], l: &[f64], x: &[f64], y: &[f64], out: &mut [f64]) -> bool {
        let ok = self.m.second_derivative(u, l, x, y, out);
        out.iter_mut().for_each(|v| *v *= 1.0 + self.scale);
        ok
    }
    fn third_derivative(&self, u: &[f64], l: &[f64], x: &[f64], y: &[f64], z: &[f64], out: &mut [f64]) -> bool {
        let ok = self.m.third_derivative(u, l, x, y, z, out);
        out.iter_mut().for_each(|v| *v *= 1.0 + self.scale);
        ok
    }
}

// ---- the record -----------------------------------------------------------------------------------------------

struct Gate {
    checks: Vec<Value>,
    failed: Vec<String>,
    not_run: Vec<Value>,
}

impl Gate {
    /// A check: `err` (absolute error already divided by its scale) against `tol`; `control` the broken control's
    /// scaled error (None: the control produced no result, which counts as failing).
    fn check(&mut self, id: &str, what: &str, value: f64, exact: f64, err: f64, tol: f64, control_what: &str, control: Option<f64>) {
        let fraction = err / tol;
        let pass = fraction <= 1.0 && err.is_finite();
        let cfrac = control.map(|c| c / tol);
        let control_fails = cfrac.is_none_or(|f| !(f <= 1.0));
        if !pass {
            self.failed.push(format!("{id}: fraction {fraction:.3e}"));
        }
        if !control_fails {
            self.failed.push(format!("{id}: the broken control passed (fraction {cfrac:?})"));
        }
        eprintln!("{id:<34} {} fraction {fraction:.3e}  control {cfrac:?}", if pass { "pass" } else { "FAIL" });
        self.checks.push(json!({
            "id": id, "what": what, "value": value, "exact": exact, "tolerance": tol, "fraction": fraction,
            "result": if pass { "pass" } else { "fail" },
            "control": { "what": control_what, "fraction": cfrac, "fails": control_fails },
        }));
    }
}

fn rel(v: f64, exact: f64) -> f64 {
    (v - exact).abs() / exact.abs().max(1.0)
}

fn coeff_rel(v: f64, exact: f64) -> f64 {
    if v.signum() != exact.signum() { f64::INFINITY } else { (v - exact).abs() / exact.abs() }
}

fn tight(lo: f64, hi: f64) -> ContinuationOptions {
    ContinuationOptions {
        parameter_min: lo,
        parameter_max: hi,
        max_step: 0.02,
        tol_residual: 1e-13,
        tol_step: 1e-13,
        bisection_tolerance: 1e-14,
        max_bisections: 100,
        ..Default::default()
    }
}

/// The location controls: the model with its first residual shifted by 1e-6, which moves (or destroys) every special
/// point by about 1e-6, so a location check at 1e-8 must fail on it.
fn shifted(m: &CoreModel) -> Broken<'_> {
    Broken { m, shift: 1e-6, scale: 0.0, at: 0 }
}

fn special(problem: &dyn BifurcationProblem, lambda0: Vec<f64>, active: usize, u0: Vec<f64>, dir: i32, o: &ContinuationOptions, kind: BifurcationKind) -> Vec<BifurcationInfo> {
    let run = EquilibriumRun { problem, model_name: "m".into(), model_source: "gate".into(), lambda0, active, u0, direction: dir, options: o.clone() };
    match run.run() {
        Ok(r) => r.branches.iter().flat_map(|b| b.bifurcations.iter().filter(|x| x.kind == kind).cloned()).collect(),
        Err(_) => Vec::new(),
    }
}

/// The scaled location error of the special point nearest `exact` (None: none found).
fn nearest(points: &[BifurcationInfo], active: usize, exact: f64) -> Option<(f64, f64)> {
    points.iter().map(|p| p.point.lambda[active]).map(|v| (v, rel(v, exact))).min_by(|a, b| a.1.total_cmp(&b.1))
}

// ---- the checks -----------------------------------------------------------------------------------------------

fn saddle_node(g: &mut Gate) {
    let m = load(&rr_model("sn", &[("u", 1.0)], &[("lam", 1.0)], &[("u", r#"["-","lam",["*","u","u"]]"#)], ""));
    let o = tight(-1.0, 2.0);
    let pts = special(&m, vec![1.0], 0, vec![1.0], -1, &o, BifurcationKind::Fold);
    let ctl = special(&shifted(&m), vec![1.0], 0, vec![1.0], -1, &o, BifurcationKind::Fold);
    let (v, e) = nearest(&pts, 0, 0.0).unwrap_or((f64::NAN, f64::INFINITY));
    g.check("saddle_node.fold_location", "fold of u' = λ - u² at λ = 0", v, 0.0, e, 1e-8, "residual shifted by 1e-6", nearest(&ctl, 0, 0.0).map(|x| x.1));
    // coefficient a = ½⟨p, B(q,q)⟩ = -1 at (u, λ) = (0, 0)
    let a = NormalFormCalculator::new(&m).fold(&[0.0], &[0.0]).unwrap().a;
    let b = Broken { m: &m, shift: 0.0, scale: 1e-4, at: 0 };
    let ac = NormalFormCalculator::new(&b).fold(&[0.0], &[0.0]).map(|f| coeff_rel(f.a, -1.0)).ok();
    g.check("saddle_node.fold_coefficient", "a = -1", a, -1.0, coeff_rel(a, -1.0), 1e-6, "second derivative scaled by 1 + 1e-4", ac);
}

fn cubic(g: &mut Gate) {
    let m = load(&rr_model("cubic", &[("u", -1.3247179572447460)], &[("lam", -1.0)], &[("u", r#"["-",["+","lam","u"],["*","u","u","u"]]"#)], ""));
    let o = tight(-1.0, 1.0);
    let pts = special(&m, vec![-1.0], 0, vec![-1.3247179572447460], 1, &o, BifurcationKind::Fold);
    let ctl = special(&shifted(&m), vec![-1.0], 0, vec![-1.3247179572447460], 1, &o, BifurcationKind::Fold);
    let lf = 2.0 / (3.0 * 3f64.sqrt());
    for (name, exact, u) in [("plus", lf, -1.0 / 3f64.sqrt()), ("minus", -lf, 1.0 / 3f64.sqrt())] {
        let (v, e) = nearest(&pts, 0, exact).unwrap_or((f64::NAN, f64::INFINITY));
        g.check(&format!("cubic.fold_{name}_location"), "folds of u' = λ + u - u³ at λ = ±2/(3√3), labelled fold", v, exact, e, 1e-8, "residual shifted by 1e-6", nearest(&ctl, 0, exact).map(|x| x.1));
        // a = ½ B(q,q) = -3u
        let want = -3.0 * u;
        let a = NormalFormCalculator::new(&m).fold(&[u], &[exact]).unwrap().a;
        let b = Broken { m: &m, shift: 0.0, scale: 1e-4, at: 0 };
        let ac = NormalFormCalculator::new(&b).fold(&[u], &[exact]).map(|f| coeff_rel(f.a, want)).ok();
        g.check(&format!("cubic.fold_{name}_coefficient"), "a = -3u at the fold", a, want, coeff_rel(a, want), 1e-6, "second derivative scaled by 1 + 1e-4", ac);
    }
    // no branch point reported on the cubic
    let bps = special(&m, vec![-1.0], 0, vec![-1.3247179572447460], 1, &o, BifurcationKind::BranchPoint);
    let ctl_bp = special(&m, vec![-1.0], 0, vec![-1.3247179572447460], 1, &o, BifurcationKind::Fold);
    g.check("cubic.no_branch_point", "folds are not labelled branch points (count of BP)", bps.len() as f64, 0.0, bps.len() as f64, 0.5, "count of folds instead (2)", Some(ctl_bp.len() as f64));
}

fn branch_points(g: &mut Gate) {
    for (name, rate) in [("transcritical", r#"["-",["*","lam","u"],["*","u","u"]]"#), ("pitchfork", r#"["-",["*","lam","u"],["*","u","u","u"]]"#)] {
        let m = load(&rr_model(name, &[("u", 0.0)], &[("lam", -0.5)], &[("u", rate)], ""));
        let o = tight(-0.5, 0.5);
        let pts = special(&m, vec![-0.5], 0, vec![0.0], 1, &o, BifurcationKind::BranchPoint);
        let ctl = special(&shifted(&m), vec![-0.5], 0, vec![0.0], 1, &o, BifurcationKind::BranchPoint);
        let (v, e) = nearest(&pts, 0, 0.0).unwrap_or((f64::NAN, f64::INFINITY));
        g.check(&format!("{name}.bp_location"), "branch point at λ = 0", v, 0.0, e, 1e-8, "residual shifted by 1e-6", nearest(&ctl, 0, 0.0).map(|x| x.1));
        // the switched branch on its closed form (u = λ, or λ = u²)
        let run = EquilibriumRun { problem: &m, model_name: name.into(), model_source: "gate".into(), lambda0: vec![-0.5], active: 0, u0: vec![0.0], direction: 1, options: o.clone() };
        let curve_err = |r: &pkt_bif::run::RunResult| -> f64 {
            r.branches
                .iter()
                .flat_map(|b| b.points.iter())
                // away from the branch point, where the Jacobian is singular and a point is fixed only to the
                // residual tolerance divided by |u|
                .filter(|p| p.u[0].abs() >= 1e-3)
                .map(|p| if name == "transcritical" { (p.u[0] - p.lambda[0]).abs() } else { (p.lambda[0] - p.u[0] * p.u[0]).abs() })
                .fold(f64::NAN, |a: f64, b| a.max(b))
        };
        let e = run.run_switching().map(|r| curve_err(&r)).unwrap_or(f64::INFINITY);
        let b = Broken { m: &m, shift: 1e-6, scale: 0.0, at: 0 };
        let run_b = EquilibriumRun { problem: &b, model_name: name.into(), model_source: "gate".into(), lambda0: vec![-0.5], active: 0, u0: vec![0.0], direction: 1, options: o.clone() };
        let ce = run_b.run_switching().ok().map(|r| curve_err(&r)).filter(|x| x.is_finite());
        g.check(&format!("{name}.switched_branch_on_curve"), "switched branch on its closed form, points with |u| >= 1e-3 (max abs)", e, 0.0, e, 1e-8, "residual shifted by 1e-6", ce);
    }
}

fn hopf_normal_form(g: &mut Gate) {
    let omega = 1.5;
    let r2 = r#"["+",["*","x","x"],["*","y","y"]]"#;
    let fx = format!(r#"["-",["-",["*","mu","x"],["*","om","y"]],["*","x",{r2}]]"#);
    let fy = format!(r#"["-",["+",["*","om","x"],["*","mu","y"]],["*","y",{r2}]]"#);
    let m = load(&rr_model("hopfnf", &[("x", 0.0), ("y", 0.0)], &[("mu", -0.2), ("om", omega)], &[("x", &fx), ("y", &fy)], ""));
    let o = tight(-0.2, 0.5);
    let pts = special(&m, vec![-0.2, omega], 0, vec![0.0, 0.0], 1, &o, BifurcationKind::Hopf);
    // a constant shift moves this Hopf only at second order, so the control shifts μ itself by 1e-6
    let mshift = |e: &str| e.replace(r#"["*","mu","#, r#"["*",["+","mu",1e-6],"#);
    let mb = load(&rr_model("hopfnf", &[("x", 0.0), ("y", 0.0)], &[("mu", -0.2), ("om", omega)], &[("x", &mshift(&fx)), ("y", &mshift(&fy))], ""));
    let ctl = special(&mb, vec![-0.2, omega], 0, vec![0.0, 0.0], 1, &o, BifurcationKind::Hopf);
    let (v, e) = nearest(&pts, 0, 0.0).unwrap_or((f64::NAN, f64::INFINITY));
    g.check("hopf_nf.hopf_location", "Hopf at μ = 0", v, 0.0, e, 1e-8, "μ shifted by 1e-6", nearest(&ctl, 0, 0.0).map(|x| x.1));
    let h = NormalFormCalculator::new(&m).hopf(&[0.0, 0.0], &[0.0, omega]).unwrap();
    let want = -2.0 / omega;
    let b = Broken { m: &m, shift: 0.0, scale: 1e-4, at: 0 };
    let hc = NormalFormCalculator::new(&b).hopf(&[0.0, 0.0], &[0.0, omega]).map(|h| coeff_rel(h.l1, want)).ok();
    g.check("hopf_nf.l1", "l1 = 2L/ω, L = -1", h.l1, want, coeff_rel(h.l1, want), 1e-6, "derivatives scaled by 1 + 1e-4", hc);
    // cycles: radius √μ, period 2π/ω, nontrivial multiplier exp(-4πμ/ω)
    let cycles = |nint: usize, deg: usize| -> Option<(f64, f64, f64)> {
        let hopf = pts.first()?;
        let (curve, x0, tau) = start_cycle_branch_at_hopf(&m, &hopf.point, 0, nint, deg).ok()?;
        let mut engine = ContinuationEngine::new(&curve, ContinuationOptions { max_points: 150, max_step: 0.1, tol_residual: 1e-13, tol_step: 1e-13, ..o.clone() });
        engine.initialise_with_tangent(&x0, &tau).ok()?;
        let (mut er, mut et, mut em) = (0.0f64, 0.0f64, 0.0f64);
        let mut k = 0;
        while engine.step() == StepResult::Ok {
            let p = engine.branch().points.last().unwrap().clone();
            let mu = p.lambda[0];
            if mu < 1e-6 {
                continue;
            }
            let x = engine.current_x();
            let nodes = curve.orbit().node_count();
            for q in 0..nodes {
                let r = (x[2 * q] * x[2 * q] + x[2 * q + 1] * x[2 * q + 1]).sqrt();
                er = er.max(rel(r, mu.sqrt()));
            }
            let t = 2.0 * std::f64::consts::PI / omega;
            et = et.max(rel(p.period, t));
            let (mults, _) = curve.multipliers_at(x).ok()?;
            let want = (-4.0 * std::f64::consts::PI * mu / omega).exp();
            let nontriv = mults.iter().map(|z| (z.re - want).abs() + z.im.abs()).fold(f64::INFINITY, f64::min);
            let triv = mults.iter().map(|z| (z.re - 1.0).abs() + z.im.abs()).fold(f64::INFINITY, f64::min);
            em = em.max(nontriv).max(triv);
            k += 1;
        }
        (k > 0).then_some((er, et, em))
    };
    let (er, et, em) = cycles(20, 4).unwrap_or((f64::INFINITY, f64::INFINITY, f64::INFINITY));
    let c = cycles(3, 1);
    g.check("hopf_nf.cycle_radius", "cycle radius √μ at every node (max rel)", er, 0.0, er, 1e-8, "3 intervals, degree 1", c.map(|x| x.0));
    g.check("hopf_nf.cycle_period", "period 2π/ω (max rel)", et, 0.0, et, 1e-8, "3 intervals, degree 1", c.map(|x| x.1));
    g.check("hopf_nf.floquet", "multipliers 1 and exp(-4πμ/ω) (max abs)", em, 0.0, em, 1e-8, "3 intervals, degree 1", c.map(|x| x.2));
}

fn brusselator(g: &mut Gate) {
    let fx = r#"["+",["-","A",["*",["+","B",1.0],"X"]],["*","X","X","Y"]]"#;
    let fy = r#"["-",["*","B","X"],["*","X","X","Y"]]"#;
    let m = load(&rr_model("bruss", &[("X", 1.0), ("Y", 1.0)], &[("A", 1.0), ("B", 1.0)], &[("X", fx), ("Y", fy)], ""));
    let o = tight(1.0, 3.0);
    let pts = special(&m, vec![1.0, 1.0], 1, vec![1.0, 1.0], 1, &o, BifurcationKind::Hopf);
    let ctl = special(&shifted(&m), vec![1.0, 1.0], 1, vec![1.0, 1.0], 1, &o, BifurcationKind::Hopf);
    let (v, e) = nearest(&pts, 1, 2.0).unwrap_or((f64::NAN, f64::INFINITY));
    g.check("brusselator.hopf_location", "Hopf at B = 1 + A² = 2", v, 2.0, e, 1e-8, "residual shifted by 1e-6", nearest(&ctl, 1, 2.0).map(|x| x.1));
    let h = NormalFormCalculator::new(&m).hopf(&[1.0, 2.0], &[1.0, 2.0]).unwrap();
    let b = Broken { m: &m, shift: 0.0, scale: 1e-4, at: 0 };
    let hc = NormalFormCalculator::new(&b).hopf(&[1.0, 2.0], &[1.0, 2.0]).map(|h| coeff_rel(h.l1, -0.5)).ok();
    g.check("brusselator.l1", "l1 = -1/2 at A = 1", h.l1, -0.5, coeff_rel(h.l1, -0.5), 1e-6, "derivatives scaled by 1 + 1e-4", hc);
    let pb = pts.first().map(|p| p.normal_form.get_or("omega", f64::NAN)).unwrap_or(f64::NAN);
    let pc = ctl.first().map(|p| rel(p.normal_form.get_or("omega", f64::NAN), 1.0));
    g.check("brusselator.omega", "ω = A = 1 at the located Hopf", pb, 1.0, rel(pb, 1.0), 1e-8, "ω at the Hopf of the residual shifted by 1e-6", pc);
}

fn schlogl(g: &mut Gate) {
    // x' = 3x² - x³ - 2x + b: folds where 6x - 3x² - 2 = 0, b = x³ - 3x² + 2x
    let m = load(&rr_model("schlogl", &[("x", 0.1)], &[("b", -0.5)], &[("x", r#"["+",["-",["-",["*",3.0,"x","x"],["*","x","x","x"]],["*",2.0,"x"]],"b"]"#)], ""));
    let x0 = {
        // the equilibrium at b = -0.5 on the low branch
        let mut x = -0.2f64;
        for _ in 0..100 {
            let f = 3.0 * x * x - x * x * x - 2.0 * x - 0.5;
            let d = 6.0 * x - 3.0 * x * x - 2.0;
            x -= f / d;
        }
        x
    };
    let o = tight(-0.5, 0.5);
    let pts = special(&m, vec![-0.5], 0, vec![x0], 1, &o, BifurcationKind::Fold);
    let ctl = special(&shifted(&m), vec![-0.5], 0, vec![x0], 1, &o, BifurcationKind::Fold);
    for (name, x) in [("upper", 1.0 + 1.0 / 3f64.sqrt()), ("lower", 1.0 - 1.0 / 3f64.sqrt())] {
        let bf = x * x * x - 3.0 * x * x + 2.0 * x;
        let (v, e) = nearest(&pts, 0, bf).unwrap_or((f64::NAN, f64::INFINITY));
        g.check(&format!("schlogl.fold_{name}"), "fold from the cubic's critical points", v, bf, e, 1e-8, "residual shifted by 1e-6", nearest(&ctl, 0, bf).map(|x| x.1));
    }
}

fn toggle(g: &mut Gate) {
    let fu = r#"["-",["/","a",["+",1.0,["*","v","v"]]],"u"]"#;
    let fv = r#"["-",["/","a",["+",1.0,["*","u","u"]]],"v"]"#;
    let m = load(&rr_model("toggle", &[("u", 0.5), ("v", 0.5)], &[("a", 1.0)], &[("u", fu), ("v", fv)], ""));
    // symmetric equilibrium at a = 1: u³ + u - 1 = 0
    let mut s = 0.7f64;
    for _ in 0..100 {
        s -= (s * s * s + s - 1.0) / (3.0 * s * s + 1.0);
    }
    let o = tight(1.0, 3.0);
    let pts = special(&m, vec![1.0], 0, vec![s, s], 1, &o, BifurcationKind::BranchPoint);
    let ctl = special(&shifted(&m), vec![1.0], 0, vec![s, s], 1, &o, BifurcationKind::BranchPoint);
    let (v, e) = nearest(&pts, 0, 2.0).unwrap_or((f64::NAN, f64::INFINITY));
    g.check("toggle.pitchfork_location", "symmetric pitchfork at a = 2, u = v = 1", v, 2.0, e, 1e-8, "residual shifted by 1e-6", nearest(&ctl, 0, 2.0).map(|x| x.1));
}

fn curve_check(g: &mut Gate, id: &str, what: &str, m: &CoreModel, lambda0: Vec<f64>, active: usize, second: usize, u0: Vec<f64>, kind: CurveKind, o: &ContinuationOptions, resid: &dyn Fn(&[f64]) -> f64, codim2: Option<(BifurcationKind, [f64; 2])>) {
    let run_on = |p: &dyn BifurcationProblem| -> Option<pkt_bif::run::RunResult> {
        let run = CurveRun { problem: p, model_name: id.into(), model_source: "gate".into(), lambda0: lambda0.clone(), active, second, u0: u0.clone(), direction: 0, kind, switch: false, options: o.clone() };
        let seed = run.find_seed().ok()?;
        run.run_from(&seed).ok()
    };
    let err_of = |r: &pkt_bif::run::RunResult| r.branches.iter().flat_map(|b| b.points.iter()).map(|p| resid(&p.lambda)).fold(0.0f64, f64::max);
    let res = run_on(m);
    let e = res.as_ref().map(err_of).unwrap_or(f64::INFINITY);
    let b = Broken { m, shift: 1e-6, scale: 0.0, at: 0 };
    let ctl = run_on(&b);
    g.check(&format!("{id}.curve_points"), what, e, 0.0, e, 1e-8, "residual shifted by 1e-6", ctl.as_ref().map(err_of));
    if let Some((k, at)) = codim2 {
        let find = |r: &pkt_bif::run::RunResult| {
            r.branches
                .iter()
                .flat_map(|b| b.bifurcations.iter().filter(|x| x.kind == k))
                .map(|x| rel(x.point.lambda[active], at[0]).max(rel(x.point.lambda[second], at[1])))
                .fold(f64::INFINITY, f64::min)
        };
        let v = res.as_ref().map(find).unwrap_or(f64::INFINITY);
        let cv = ctl.as_ref().map(find).filter(|x| x.is_finite());
        g.check(&format!("{id}.{}_location", k.abbreviation()), "codimension-2 point on the curve", v, 0.0, v, 1e-8, "residual shifted by 1e-6", cv);
    }
}

fn cusp(g: &mut Gate) {
    let m = load(&rr_model("cusp", &[("u", -1.3247179572447460)], &[("l1", -1.0), ("l2", 1.0)], &[("u", r#"["-",["+","l1",["*","l2","u"]],["*","u","u","u"]]"#)], ""));
    let o = ContinuationOptions { max_points: 400, ..tight(-1.0, 1.0) };
    curve_check(g, "cusp", "fold curve 27 λ1² = 4 λ2³ (abs)", &m, vec![-1.0, 1.0], 0, 1, vec![-1.3247179572447460], CurveKind::Fold, &o, &|l| (27.0 * l[0] * l[0] - 4.0 * l[1] * l[1] * l[1]).abs(), Some((BifurcationKind::Cusp, [0.0, 0.0])));
    let c = NormalFormCalculator::new(&m).cusp(&[0.0], &[0.0, 0.0]).unwrap().c;
    let b = Broken { m: &m, shift: 0.0, scale: 1e-4, at: 0 };
    let cc = NormalFormCalculator::new(&b).cusp(&[0.0], &[0.0, 0.0]).map(|x| coeff_rel(x.c, -1.0)).ok();
    g.check("cusp.coefficient", "c = ⅙ C(q,q,q) = -1", c, -1.0, coeff_rel(c, -1.0), 1e-6, "derivatives scaled by 1 + 1e-4", cc);
}

fn bogdanov_takens(g: &mut Gate) {
    let s = 0.7;
    let m = load(&rr_model("bt", &[("x", -1.0), ("y", 0.0)], &[("b1", -1.0), ("b2", 0.5), ("s", s)], &[("x", r#""y""#), ("y", r#"["+","b1",["*","b2","y"],["*","x","x"],["*","s","x","y"]]"#)], ""));
    let o = ContinuationOptions { max_points: 400, ..tight(-1.0, 1.0) };
    curve_check(g, "bt", "fold curve β1 = 0 (abs)", &m, vec![-1.0, 0.5, s], 0, 1, vec![-1.0, 0.0], CurveKind::Fold, &o, &|l| l[0].abs(), Some((BifurcationKind::BogdanovTakens, [0.0, 0.0])));
    let c = NormalFormCalculator::new(&m).bogdanov_takens(&[0.0, 0.0], &[0.0, 0.0, s]).unwrap();
    let b = Broken { m: &m, shift: 0.0, scale: 1e-4, at: 0 };
    let cb = NormalFormCalculator::new(&b).bogdanov_takens(&[0.0, 0.0], &[0.0, 0.0, s]).ok();
    g.check("bt.a", "a = 1", c.a, 1.0, coeff_rel(c.a, 1.0), 1e-6, "derivatives scaled by 1 + 1e-4", cb.as_ref().map(|x| coeff_rel(x.a, 1.0)));
    g.check("bt.b", "b = s", c.b, s, coeff_rel(c.b, s), 1e-6, "derivatives scaled by 1 + 1e-4", cb.as_ref().map(|x| coeff_rel(x.b, s)));
}

fn selkov(g: &mut Gate) {
    // x' = -x + a y + x² y, y' = b - a y - x² y; Hopf where b⁴ + (2a - 1) b² + (a + a²) = 0
    let fx = r#"["+",["-",["*","a","y"],"x"],["*","x","x","y"]]"#;
    let fy = r#"["-",["-","b",["*","a","y"]],["*","x","x","y"]]"#;
    let (a, b) = (0.08, 0.3);
    let m = load(&rr_model("selkov", &[("x", b), ("y", b / (a + b * b))], &[("a", a), ("b", b)], &[("x", fx), ("y", fy)], ""));
    let o = ContinuationOptions { max_points: 300, max_step: 0.01, ..tight(0.0, 1.5) };
    curve_check(g, "selkov", "Hopf curve b⁴ + (2a - 1)b² + a + a² = 0 (abs)", &m, vec![a, b], 1, 0, vec![b, b / (a + b * b)], CurveKind::Hopf, &o, &|l| {
        let (a, b) = (l[0], l[1]);
        (b.powi(4) + (2.0 * a - 1.0) * b * b + a + a * a).abs()
    }, None);
}

fn edelstein(g: &mut Gate) {
    // X made autocatalytically (a + X²), bound by enzyme E into C (k X E), released as C -> E (kc C); E + C = T
    let reactions = r#"[{"id":"r1","rate":["+","a",["*","X","X"]],"stoichiometry":[["X",1]]},
        {"id":"r2","rate":["*","k","X","E"],"stoichiometry":[["X",-1],["E",-1],["C",1]]},
        {"id":"r3","rate":["*","kc","C"],"stoichiometry":[["C",-1],["E",1]]}]"#;
    let json = rr_model("edelstein", &[("X", 0.5), ("E", 3.0), ("C", 0.0)], &[("a", 0.1), ("k", 1.0), ("kc", 1.0)], &[], reactions);
    let m = load(&json);
    let t = m.parameter_index("total:0").unwrap();
    let w = m.laws()[0].clone();
    // fold: 2k X³ + kc X² - a kc = 0, T = (a + X²)(kc + k X)/(k kc X)
    let (a, k, kc) = (0.1, 1.0, 1.0);
    let mut x = 0.3f64;
    for _ in 0..100 {
        x -= (2.0 * k * x * x * x + kc * x * x - a * kc) / (6.0 * k * x * x + 2.0 * kc * x);
    }
    let tt = (a + x * x) * (kc + k * x) / (k * kc * x);
    let e = tt * kc / (kc + k * x);
    let c = tt - e;
    let exact = w[1] * e + w[2] * c;
    // start: on the upper branch (large T), continue the total downwards
    let lambda0 = m.parameter_values();
    let start_t = lambda0[t];
    let mut u0 = m.reduce(m.initial_full_state());
    pkt_bif::newton::NewtonSolver::new(Default::default()).solve(&pkt_bif::newton::EquilibriumSystem::new(&m, &lambda0), &mut u0).unwrap();
    let (lo, hi) = if start_t > 0.0 { (0.0, start_t) } else { (start_t, 0.0) };
    let o = tight(lo, hi);
    let dir = if start_t > 0.0 { -1 } else { 1 };
    let pts = special(&m, lambda0.clone(), t, u0.clone(), dir, &o, BifurcationKind::Fold);
    let ctl = special(&shifted(&m), lambda0.clone(), t, u0.clone(), dir, &o, BifurcationKind::Fold);
    let (v, err) = nearest(&pts, t, exact).unwrap_or((f64::NAN, f64::INFINITY));
    g.check("edelstein.fold_in_total", "fold in the conserved total (E + C), reduced system", v, exact, err, 1e-8, "residual shifted by 1e-6", nearest(&ctl, t, exact).map(|x| x.1));
}

fn stiff(g: &mut Gate) {
    // the Brusselator with a fast follower z (rate 1e10) and a slow fold s' = 1e-5 (c - s²)
    let fx = r#"["+",["-","A",["*",["+","B",1.0],"X"]],["*","X","X","Y"]]"#;
    let fy = r#"["-",["*","B","X"],["*","X","X","Y"]]"#;
    let fz = r#"["*",1e10,["-","X","z"]]"#;
    let fs = r#"["*",1e-5,["-","c",["*","s","s"]]]"#;
    let m = load(&rr_model("stiff", &[("X", 1.0), ("Y", 1.0), ("z", 1.0), ("s", 1.0)], &[("A", 1.0), ("B", 1.0), ("c", 1.0)], &[("X", fx), ("Y", fy), ("z", fz), ("s", fs)], ""));
    let o = tight(1.0, 3.0);
    let pts = special(&m, vec![1.0, 1.0, 1.0], 1, vec![1.0, 1.0, 1.0, 1.0], 1, &o, BifurcationKind::Hopf);
    let ctl = special(&shifted(&m), vec![1.0, 1.0, 1.0], 1, vec![1.0, 1.0, 1.0, 1.0], 1, &o, BifurcationKind::Hopf);
    let (v, e) = nearest(&pts, 1, 2.0).unwrap_or((f64::NAN, f64::INFINITY));
    g.check("stiff.hopf_location", "Hopf at B = 2 with eigenvalues spanning 1e10..1e-5", v, 2.0, e, 1e-8, "residual shifted by 1e-6", nearest(&ctl, 1, 2.0).map(|x| x.1));
    let o = tight(-0.5, 1.0);
    let pts = special(&m, vec![1.0, 1.5, 1.0], 2, vec![1.0, 1.5, 1.0, 1.0], -1, &o, BifurcationKind::Fold);
    let ctl = special(&Broken { m: &m, shift: 1e-11, scale: 0.0, at: 3 }, vec![1.0, 1.5, 1.0], 2, vec![1.0, 1.5, 1.0, 1.0], -1, &o, BifurcationKind::Fold);
    let (v, e) = nearest(&pts, 2, 0.0).unwrap_or((f64::NAN, f64::INFINITY));
    g.check("stiff.fold_location", "slow fold at c = 0", v, 0.0, e, 1e-8, "slow residual shifted by 1e-11 (c by 1e-6)", nearest(&ctl, 2, 0.0).map(|x| x.1));
}

/// x' = a² s - x, `up`: x > th sets s = 0 (crossing at a = √th).
const SWITCH: &str = r#"{"format":"phoskintime-core-model/1","id":"switch","source":{},
    "constants":[{"id":"a","value":0.3},{"id":"th","value":0.7}],"discrete":[{"id":"s","value":1.0}],
    "states":[{"id":"x","initial":0.09}],"assignments":[],"initial_assignments":[],
    "reactions":[{"id":"make","rate":["*","a","a","s"],"stoichiometry":[["x",1]]},{"id":"lose","rate":"x","stoichiometry":[["x",-1]]}],
    "rate_rules":[],
    "events":[{"id":"up","trigger":["gt","x","th"],"persistent":true,"initial_value":false,"use_values_from_trigger_time":true,"assignments":[{"target":"s","math":0.0}]}],
    "observables":[],"breakpoints":[]}"#;

/// The relay oscillator: x' = s - x, y' = c (s - y); `up`: x > hi sets s = 0, `down`: x < lo sets s = 1.
const RELAY: &str = r#"{"format":"phoskintime-core-model/1","id":"relay","source":{},
    "constants":[{"id":"hi","value":0.8},{"id":"lo","value":0.3},{"id":"c","value":0.5}],"discrete":[{"id":"s","value":1.0}],
    "states":[{"id":"x","initial":0.5},{"id":"y","initial":0.5}],"assignments":[],"initial_assignments":[],"reactions":[],
    "rate_rules":[{"target":"x","math":["-","s","x"]},{"target":"y","math":["*","c",["-","s","y"]]}],
    "events":[{"id":"up","trigger":["gt","x","hi"],"persistent":true,"initial_value":false,"use_values_from_trigger_time":true,"assignments":[{"target":"s","math":0.0}]},
              {"id":"down","trigger":["lt","x","lo"],"persistent":true,"initial_value":false,"use_values_from_trigger_time":true,"assignments":[{"target":"s","math":1.0}]}],
    "observables":[],"breakpoints":[]}"#;

fn events(g: &mut Gate) {
    let m = load(SWITCH);
    let o = tight(0.3, 1.5);
    let exact = 0.7f64.sqrt();
    let run = |m: &CoreModel| {
        let layer = EventLayer::new(m).unwrap();
        continue_with_events(m, &layer, &m.parameter_values(), 0, &[0.09], 1, &o, &EventOptions::default()).ok().and_then(|r| r.crossings.first().map(|c| c.lambda[0]))
    };
    let v = run(&m).unwrap_or(f64::NAN);
    let c = run(&load(&SWITCH.replace(r#""value":0.7"#, r#""value":0.700001"#))).map(|x| rel(x, exact));
    g.check("events.trigger_crossing", "crossing of x > th on x = a² at a = √th", v, exact, rel(v, exact), 1e-8, "threshold shifted by 1e-6", c);

    let m = load(RELAY);
    let layer = EventLayer::new(&m).unwrap();
    let lambda = m.parameter_values();
    let (hi, lo, cc) = (0.8f64, 0.3f64, 0.5f64);
    let t1 = ((1.0 - lo) / (1.0 - hi)).ln();
    let t2 = (hi / lo).ln();
    let t = t1 + t2;
    let y1 = (1.0 - (-cc * t1).exp()) / (1.0 - (-cc * t).exp());
    let y0 = y1 * (-cc * t2).exp();
    let start = Regime { discrete: vec![1.0], constants: vec![] };
    let measure = |opts: &HybridOptions| -> Option<(f64, f64, f64)> {
        let mut cyc = HybridCycle::from_simulation(&m, &layer, &[0.5, 0.5], &lambda, &start, opts).ok()?;
        let ep = rel(cyc.period(), t);
        let mut es = 0.0f64;
        for s in &cyc.segments {
            let (dur, ys) = if s.regime.discrete[0] == 1.0 { (t1, y0) } else { (t2, y1) };
            es = es.max(rel(s.duration, dur)).max((s.nodes[0][1] - ys).abs());
        }
        let mu = cyc.floquet(&m, &layer, opts).ok()?;
        let mut re: Vec<f64> = mu.iter().map(|z| z.re).collect();
        re.sort_by(|a, b| a.total_cmp(b));
        let em = (re[0] - (-cc * t).exp()).abs().max((re[1] - 1.0).abs());
        Some((ep, es, em))
    };
    let good = measure(&HybridOptions::default()).unwrap_or((f64::INFINITY, f64::INFINITY, f64::INFINITY));
    let bad = measure(&HybridOptions { intervals: 1, degree: 1, ..Default::default() });
    g.check("events.hybrid_period", "relay oscillator period ln((1-lo)/(1-hi)) + ln(hi/lo) (rel)", good.0, 0.0, good.0, 1e-8, "1 interval, degree 1", bad.map(|x| x.0));
    g.check("events.hybrid_segments", "segment durations and start states (max)", good.1, 0.0, good.1, 1e-8, "1 interval, degree 1", bad.map(|x| x.1));
    g.check("events.hybrid_floquet", "multipliers 1 and exp(-cT) (max abs)", good.2, 0.0, good.2, 1e-8, "1 interval, degree 1", bad.map(|x| x.2));
}

#[test]
fn analytic_suite() {
    let mut g = Gate { checks: Vec::new(), failed: Vec::new(), not_run: Vec::new() };
    saddle_node(&mut g);
    cubic(&mut g);
    branch_points(&mut g);
    hopf_normal_form(&mut g);
    brusselator(&mut g);
    schlogl(&mut g);
    toggle(&mut g);
    cusp(&mut g);
    bogdanov_takens(&mut g);
    selkov(&mut g);
    edelstein(&mut g);
    stiff(&mut g);
    events(&mut g);
    g.not_run.push(json!({"id": "bautin", "why": "l2 and the fold of cycles need fourth and fifth derivatives; bifurcata detects GH by the sign change of l1 only and has no l2"}));
    g.not_run.push(json!({"id": "deficiency_zero", "why": "the structural pre-check (deficiency, injectivity) is not implemented in pkt-bif"}));
    let pass = g.checks.iter().filter(|c| c["result"] == "pass").count();
    let fail = g.checks.len() - pass;
    let worst = g.checks.iter().filter_map(|c| c["fraction"].as_f64()).fold(0.0f64, f64::max);
    let controls_ok = g.checks.iter().all(|c| c["control"]["fails"] == true);
    if let Ok(path) = std::env::var("BIF_GATE_OUT") {
        let out = json!({
            "gate": "bif_analytic", "command": "BIF_GATE_OUT=<path> cargo test --release -p pkt-bif --test analytic",
            "tolerances": "ACCEPTANCE.md bifurcation bullets 2026-12-28",
            "result": if fail == 0 && controls_ok { "pass" } else { "fail" },
            "checks_total": g.checks.len(), "pass": pass, "fail": fail, "controls_all_fail": controls_ok,
            "worst_fraction": worst, "not_run": g.not_run, "checks": g.checks,
        });
        std::fs::write(&path, serde_json::to_string_pretty(&out).unwrap() + "\n").unwrap();
    }
    eprintln!("{pass} pass, {fail} fail, worst fraction {worst:.3e}, controls all fail: {controls_ok}");
    assert!(g.failed.is_empty(), "analytic gate:\n{}", g.failed.join("\n"));
}
