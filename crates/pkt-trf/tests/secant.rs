//! The secant-update experiment (`Options::secant`): off is the default; on, a bounded fit reaches the optimum of
//! the exact-Jacobian run with fewer Jacobian evaluations, and the updates keep the Jacobian's zero pattern (two
//! independent decays: a block-diagonal Jacobian). Invented data.

use pkt_trf::{least_squares, Options, Problem};

/// Two decays `a_k exp(-b_k t) + c_k` fitted to invented samples: rows 0..12 depend on (a0, b0, c0) only, rows
/// 12..24 on (a1, b1, c1) only. Counts the Jacobian evaluations and records whether any was asked for at a point
/// other than the last residual evaluation's.
struct Decays {
    t: Vec<f64>,
    y: Vec<f64>,
    jac_calls: usize,
    last_res: Vec<f64>,
    jac_off_last: usize,
}

fn decays() -> Decays {
    let t: Vec<f64> = (0..12).map(|i| 0.25 * i as f64).collect();
    let truth = [[2.0, 1.3, 0.5], [0.7, 0.4, -0.2]];
    let mut y = Vec::new();
    for (k, p) in truth.iter().enumerate() {
        for (i, &ti) in t.iter().enumerate() {
            // a small invented perturbation, so the optimum has a non-zero residual
            let e = 0.01 * (((i * 7 + k * 3) % 5) as f64 - 2.0);
            y.push(p[0] * (-p[1] * ti).exp() + p[2] + e);
        }
    }
    Decays { t, y, jac_calls: 0, last_res: Vec::new(), jac_off_last: 0 }
}

impl Problem for Decays {
    fn m(&self) -> usize {
        24
    }
    fn n(&self) -> usize {
        6
    }
    fn residual(&mut self, x: &[f64], r: &mut [f64]) -> bool {
        for k in 0..2 {
            for (i, &ti) in self.t.iter().enumerate() {
                let p = &x[3 * k..3 * k + 3];
                r[12 * k + i] = p[0] * (-p[1] * ti).exp() + p[2] - self.y[12 * k + i];
            }
        }
        self.last_res = x.to_vec();
        true
    }
    fn jacobian(&mut self, x: &[f64], j: &mut [f64]) -> bool {
        self.jac_calls += 1;
        if x != self.last_res.as_slice() {
            self.jac_off_last += 1;
        }
        j.fill(0.0);
        for k in 0..2 {
            for (i, &ti) in self.t.iter().enumerate() {
                let p = &x[3 * k..3 * k + 3];
                let e = (-p[1] * ti).exp();
                let row = &mut j[(12 * k + i) * 6..][..6];
                row[3 * k] = e;
                row[3 * k + 1] = -p[0] * ti * e;
                row[3 * k + 2] = 1.0;
            }
        }
        true
    }
}

fn run(secant: usize) -> (pkt_trf::Solution, Decays) {
    let mut p = decays();
    let o = Options { ftol: 1e-12, xtol: 1e-12, gtol: 1e-12, secant, ..Options::default() };
    let lb = [0.0, 0.0, -5.0, 0.0, 0.0, -5.0];
    let ub = [10.0, 10.0, 5.0, 10.0, 10.0, 5.0];
    let s = least_squares(&mut p, &[1.0, 0.5, 0.0, 1.0, 1.0, 0.0], &lb, &ub, &o);
    (s.expect("valid input"), p)
}

#[test]
fn off_by_default() {
    assert_eq!(Options::default().secant, 0);
    let (s, p) = run(0);
    assert_eq!(s.secant_updates, 0);
    assert_eq!(s.njev, p.jac_calls);
    assert_eq!(p.jac_off_last, 0, "without updates the Jacobian is asked for at the last residual point only");
}

#[test]
fn updates_reach_the_same_optimum_with_fewer_evaluations() {
    let (exact, _) = run(0);
    for k in [1, 2, 4] {
        let (s, p) = run(k);
        assert!(s.status.success(), "secant {k}: {:?}", s.status);
        assert!(s.secant_updates > 0, "secant {k}: no update made");
        assert_eq!(s.njev, p.jac_calls, "secant {k}: njev counts the evaluations only");
        let rel = (s.cost - exact.cost).abs() / exact.cost;
        assert!(rel < 1e-8, "secant {k}: cost {} vs {} ({rel:e})", s.cost, exact.cost);
        for (a, b) in s.x.iter().zip(&exact.x) {
            assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "secant {k}: x {:?} vs {:?}", s.x, exact.x);
        }
        assert!(s.njev < exact.njev, "secant {k}: {} evaluations, exact run {}", s.njev, exact.njev);
    }
}
