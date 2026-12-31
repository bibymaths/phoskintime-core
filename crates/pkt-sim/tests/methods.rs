//! Every Runge-Kutta method against a closed-form nonlinear solution (invented model): observed order with
//! constant steps, and accuracy with error control. Also: the generic SDIRK4 step is bit-identical to the
//! original one.
use pkt_sim::rk::{Controller, Method};
use pkt_sim::solver::{Compiled, SimOptions};

/// x' = -y + x (1 - x^2 - y^2), y' = x + y (1 - x^2 - y^2): in polar form r' = r (1 - r^2), θ' = 1, so
/// r(t) = 1 / sqrt(1 + (1/r0^2 - 1) e^{-2t}), θ(t) = θ0 + t. Two coupled nonlinear states (one block).
fn cycle() -> Compiled {
    let r2 = r#"["+",["*","x","x"],["*","y","y"]]"#;
    let m = format!(
        r#"{{"format":"phoskintime-core-model/1","id":"t","source":{{"sbml_sha256":"0"}},"constants":[],
        "discrete":[],"states":[{{"id":"x","initial":0.2}},{{"id":"y","initial":0.0}}],"assignments":[],
        "initial_assignments":[],"reactions":[],
        "rate_rules":[{{"target":"x","math":["+",["neg","y"],["*","x",["-",1,{r2}]]]}},
                      {{"target":"y","math":["+","x",["*","y",["-",1,{r2}]]]}}],
        "events":[],"observables":[],"breakpoints":[]}}"#
    );
    Compiled::from_json(&m).unwrap()
}

fn exact(t: f64) -> (f64, f64) {
    let r0: f64 = 0.2;
    let r = 1.0 / (1.0 + (1.0 / (r0 * r0) - 1.0) * (-2.0 * t).exp()).sqrt();
    (r * t.cos(), r * t.sin())
}

fn err_at(c: &Compiled, o: &SimOptions, tend: f64) -> f64 {
    let sel = [c.reg_of("x").unwrap(), c.reg_of("y").unwrap()];
    let times: Vec<f64> = (0..=8).map(|i| i as f64 * tend / 8.0).collect(); // grid step tend / 8
    let r = c.simulate::<1>(None, &times, &sel, o).unwrap();
    let mut e = 0.0f64;
    for (i, &t) in times.iter().enumerate() {
        let (ex, ey) = exact(t);
        e = e.max((r.values[i][0][0] - ex).abs()).max((r.values[i][1][0] - ey).abs());
    }
    e
}

fn rk_methods() -> Vec<Method> {
    Method::ALL.iter().copied().filter(|m| m.tableau().is_some()).collect()
}

#[test]
fn forward_sensitivities_for_runge_kutta_and_bdf() {
    for m in Method::ALL {
        let rk = m.tableau().is_some() && !m.rosenbrock();
        assert_eq!(m.has_forward_sensitivities(), rk || matches!(m, Method::Bdf | Method::Lsoda), "{m:?}");
    }
}

#[test]
fn observed_order_constant_steps() {
    let c = cycle();
    let tend = 8.0; // output grid step 1
    let mut report = vec![];
    for m in rk_methods() {
        let tab = m.tableau().unwrap();
        let p = tab.order as f64;
        // steps dividing the output grid (1), errors well above rounding: n steps per output interval
        let n = match tab.order {
            1 => 512.0,
            2 => 128.0,
            3 => 32.0,
            4 => 16.0,
            5 => 8.0,
            _ => 2.0,
        };
        let h = 1.0 / n;
        let o = |h: f64| SimOptions {
            method: m,
            controller: Controller::constant(h),
            // Newton to ~1e-14 absolute (corrections in units of atol + rtol |y|)
            newton_tol: 1e-2,
            newton_max: 50,
            rtol: 1e-12,
            atol: 1e-12,
            ..Default::default()
        };
        eprintln!("{}", m.name());
        let e0 = err_at(&c, &o(h), tend);
        let e1 = err_at(&c, &o(h / 2.0), tend);
        let e2 = err_at(&c, &o(h / 4.0), tend);
        let obs = (e1 / e2).log2();
        let _ = e0;
        report.push(format!("{:15} order {} observed {:.2} (errors {:.2e}, {:.2e})", m.name(), tab.order, obs, e1, e2));
        assert!(obs > p - 0.3 && obs < p + 1.0, "{}: order {p}, observed {obs:.3} ({e1:e}, {e2:e})", m.name());
    }
    println!("{}", report.join("\n"));
}

#[test]
fn adaptive_accuracy() {
    let c = cycle();
    for m in rk_methods() {
        if m.tableau().unwrap().err.is_empty() {
            continue;
        }
        let p = m.tableau().unwrap().order as f64;
        for ctl in [Controller::default(), Controller::pid(0.0, 1.0, 0.0), Controller::pid(0.3, 0.3, 0.0), Controller::pid(0.2, 0.4, 0.0)] {
            let o = SimOptions { method: m, controller: ctl, rtol: 1e-9, atol: 1e-11, ..Default::default() };
            let e = err_at(&c, &o, 5.0);
            // global error of an order-p method with local error control at tol: about tol^(p/(p+1))
            let bound = 100.0 * 1e-9f64.powf(p / (p + 1.0));
            assert!(e < bound, "{} {:?}: error {e:e} > {bound:e}", m.name(), ctl);
        }
    }
}

#[test]
fn generic_sdirk4_is_bit_identical() {
    let c = cycle();
    let sel = [c.reg_of("x").unwrap(), c.reg_of("y").unwrap()];
    let times: Vec<f64> = (0..=20).map(|i| i as f64 * 0.5).collect();
    let sdirk4 = SimOptions { method: Method::Sdirk4, ..Default::default() };
    let new = c.simulate::<4>(None, &times, &sel, &sdirk4).unwrap();
    let old = c.simulate::<4>(None, &times, &sel, &SimOptions { legacy_sdirk4: true, ..sdirk4.clone() }).unwrap();
    assert_eq!(new.steps, old.steps);
    assert_eq!(new.rejected, old.rejected);
    for (a, b) in new.values.iter().zip(&old.values) {
        for (x, y) in a.iter().zip(b) {
            assert_eq!(x.map(f64::to_bits), y.map(f64::to_bits));
        }
    }
}

/// Rooted trees up to order `n` (each a sorted list of children), by order.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct Tree(Vec<Tree>);

fn order(t: &Tree) -> usize {
    1 + t.0.iter().map(order).sum::<usize>()
}

fn trees(n: usize) -> Vec<Vec<Tree>> {
    let mut by: Vec<Vec<Tree>> = vec![vec![], vec![Tree(vec![])]];
    for k in 2..=n {
        // multisets of trees with orders summing to k - 1, children kept in non-decreasing order
        let all: Vec<Tree> = by.iter().flatten().cloned().collect();
        let mut out = vec![];
        fn rec(all: &[Tree], start: usize, left: usize, cur: &mut Vec<Tree>, out: &mut Vec<Tree>) {
            if left == 0 {
                out.push(Tree(cur.clone()));
                return;
            }
            for i in start..all.len() {
                let o = order(&all[i]);
                if o <= left {
                    cur.push(all[i].clone());
                    rec(all, i, left - o, cur, out);
                    cur.pop();
                }
            }
        }
        rec(&all, 0, k - 1, &mut vec![], &mut out);
        by.push(out);
    }
    by
}

fn gamma(t: &Tree) -> f64 {
    order(t) as f64 * t.0.iter().map(gamma).product::<f64>()
}

/// Φ_i(t) for every stage i
fn phi(t: &Tree, a: &[Vec<f64>]) -> Vec<f64> {
    let s = a.len();
    let mut v = vec![1.0; s];
    for ch in &t.0 {
        let pc = phi(ch, a);
        for i in 0..s {
            v[i] *= (0..s).map(|j| a[i][j] * pc[j]).sum::<f64>();
        }
    }
    v
}

#[test]
fn butcher_order_conditions() {
    let ts = trees(9);
    assert_eq!(ts.iter().map(|v| v.len()).collect::<Vec<_>>(), vec![0, 1, 1, 2, 4, 9, 20, 48, 115, 286]);
    // the Rosenbrock methods are not Butcher tableaux (their order is the observed order's test above)
    for m in rk_methods().into_iter().filter(|m| !m.rosenbrock()) {
        let tab = m.tableau().unwrap();
        let s = tab.s;
        let a: Vec<Vec<f64>> = (0..s)
            .map(|i| (0..s).map(|j| if j < i { tab.a[i][j] } else if j == i { tab.diag[i] } else { 0.0 }).collect())
            .collect();
        // row sums are c
        for i in 0..s {
            let rs: f64 = a[i].iter().sum();
            // published coefficients carry ~12 digits (KenCarp5: row sums within 2e-12 of c)
            assert!((rs - tab.c[i]).abs() < 1e-11, "{}: row {i} sums to {rs}, c = {}", m.name(), tab.c[i]);
        }
        let check = |w: &[f64], p: usize, what: &str| {
            for k in 1..=p {
                for t in &ts[k] {
                    let ph = phi(t, &a);
                    let v: f64 = (0..s).map(|i| w[i] * ph[i]).sum();
                    let want = 1.0 / gamma(t);
                    assert!((v - want).abs() < 1e-10 * want.max(1.0) + 1e-11,
                        "{} {what}: order-{k} condition {t:?}: {v} vs {want}", m.name());
                }
            }
            // and the next order fails (the claimed order is the order)
            ts[p + 1].iter().any(|t| {
                let ph = phi(t, &a);
                let v: f64 = (0..s).map(|i| w[i] * ph[i]).sum();
                (v - 1.0 / gamma(t)).abs() > 1e-10
            })
        };
        let exact_order = check(&tab.b, tab.order, "b");
        assert!(exact_order || m == Method::Sil3, "{}: b satisfies order {} too", m.name(), tab.order + 1);
        if tab.err.len() == s {
            let emb: Vec<f64> = (0..s).map(|i| tab.b[i] - tab.err[i]).collect();
            check(&emb, tab.err_order as usize - 1, "embedded");
        }
    }
}

#[test]
fn radau_bdf_accuracy_and_convergence() {
    let c = cycle();
    for m in [Method::Radau5, Method::Bdf, Method::Lsoda] {
        let mut prev = f64::INFINITY;
        for (rtol, bound) in [(1e-6, 1e-3), (1e-8, 1e-5), (1e-10, 1e-7)] {
            let o = SimOptions { method: m, rtol, atol: rtol * 1e-2, ..Default::default() };
            let e = err_at(&c, &o, 5.0);
            println!("{} rtol {rtol:e}: error {e:.3e}", m.name());
            assert!(e < bound, "{} rtol {rtol:e}: error {e:e}", m.name());
            assert!(e < prev, "{}: error does not fall with the tolerance", m.name());
            prev = e;
        }
    }
}

/// The classic three-species stiff chemical kinetics benchmark (ROBER): mass is conserved; reference values at t = 40
/// from the literature (y1 = 0.7158270687, y3 = 0.2841637457).
#[test]
fn stiff_robertson_all_implicit() {
    let m = r#"{"format":"phoskintime-core-model/1","id":"rob","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k1","value":0.04},{"id":"k2","value":3e7},{"id":"k3","value":1e4}],"discrete":[],
        "states":[{"id":"A","initial":1.0},{"id":"B","initial":0.0},{"id":"C","initial":0.0}],"assignments":[],
        "initial_assignments":[],
        "reactions":[{"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]},
                     {"id":"r2","rate":["*","k2","B","B"],"stoichiometry":[["B",-1],["C",1]]},
                     {"id":"r3","rate":["*","k3","B","C"],"stoichiometry":[["B",-1],["C",-1],["A",1],["C",1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#;
    let c = Compiled::from_json(m).unwrap();
    let sel = [c.reg_of("A").unwrap(), c.reg_of("B").unwrap(), c.reg_of("C").unwrap()];
    for meth in Method::ALL.iter().copied().filter(|m| m.implicit()) {
        let o = SimOptions { method: meth, rtol: 1e-8, atol: 1e-12, ..Default::default() };
        let r = c.simulate::<4>(None, &[0.0, 40.0], &sel, &o).unwrap_or_else(|e| panic!("{}: {e}", meth.name()));
        let (a, b, cc) = (r.values[1][0][0], r.values[1][1][0], r.values[1][2][0]);
        println!("{:15} steps {:6} rejected {:4} A {a:.10} C {cc:.10}", meth.name(), r.steps, r.rejected);
        assert!((a + b + cc - 1.0).abs() < 1e-9, "{}: mass {}", meth.name(), a + b + cc);
        // global error of an order-p method at tol: about tol^(p/(p+1)) (Radau 5, BDF up to 5)
        let p = meth.tableau().map(|t| t.order as f64).unwrap_or(5.0);
        let bound = (100.0 * 1e-8f64.powf(p / (p + 1.0))).max(1e-6);
        assert!((a - 0.7158270687).abs() < bound, "{}: A {a}", meth.name());
        assert!((cc - 0.2841637457).abs() < bound, "{}: C {cc}", meth.name());
    }
}

#[test]
fn lsoda_coefficients() {
    use pkt_sim::lsoda::{adams_constants, ell};
    let close = |a: &[f64], b: &[f64]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-14);
    // LSODE's fixed-step ℓ (Hindmarsh 1983)
    assert!(close(&ell(false, 2), &[0.5, 1.0, 0.5]));
    assert!(close(&ell(false, 3), &[5.0 / 12.0, 1.0, 0.75, 1.0 / 6.0]));
    assert!(close(&ell(false, 4), &[3.0 / 8.0, 1.0, 11.0 / 12.0, 1.0 / 3.0, 1.0 / 24.0]));
    assert!(close(&ell(true, 2), &[2.0 / 3.0, 1.0, 1.0 / 3.0]));
    assert!(close(&ell(true, 3), &[6.0 / 11.0, 1.0, 6.0 / 11.0, 1.0 / 11.0]));
    assert!(close(&ell(true, 5), &[60.0 / 137.0, 1.0, 225.0 / 274.0, 85.0 / 274.0, 15.0 / 274.0, 1.0 / 274.0]));
    // Adams-Bashforth / -Moulton error constants
    let (g, gs) = adams_constants(5);
    assert!(close(&g[..6], &[1.0, 0.5, 5.0 / 12.0, 3.0 / 8.0, 251.0 / 720.0, 95.0 / 288.0]));
    assert!(close(&gs[1..6], &[-0.5, -1.0 / 12.0, -1.0 / 24.0, -19.0 / 720.0, -3.0 / 160.0]));
}
