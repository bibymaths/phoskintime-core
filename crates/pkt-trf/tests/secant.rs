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

// ---- the order of the solver's calls with updates on (686af99: a failed trial on an updated Jacobian) ----

use pkt_trf::{least_squares_with_callback, Status};
use std::cell::RefCell;
use std::rc::Rc;

/// One event of a run, in order: a residual evaluation (whether it succeeded, its cost), a Jacobian evaluation, the
/// end of an outer iteration (the callback: the current point and its cost).
#[derive(Debug, Clone)]
enum Ev {
    Res { ok: bool, cost: f64 },
    Jac { x: Vec<f64> },
    Iter { x: Vec<f64>, cost: f64 },
}

/// [`Decays`] that logs its calls into `log` and fails its `fail_at`-th residual evaluation (1-based).
struct Logged {
    inner: Decays,
    log: Rc<RefCell<Vec<Ev>>>,
    fail_at: Option<usize>,
    res_calls: usize,
}

impl Problem for Logged {
    fn m(&self) -> usize {
        self.inner.m()
    }
    fn n(&self) -> usize {
        self.inner.n()
    }
    fn residual(&mut self, x: &[f64], r: &mut [f64]) -> bool {
        self.res_calls += 1;
        self.inner.residual(x, r);
        let ok = self.fail_at != Some(self.res_calls);
        let cost = if ok { 0.5 * r.iter().map(|v| v * v).sum::<f64>() } else { f64::NAN };
        self.log.borrow_mut().push(Ev::Res { ok, cost });
        ok
    }
    fn jacobian(&mut self, x: &[f64], j: &mut [f64]) -> bool {
        self.log.borrow_mut().push(Ev::Jac { x: x.to_vec() });
        self.inner.jacobian(x, j)
    }
}

/// What a log shows: trials that failed / were rejected while the Jacobian in use was an update, gtol checks that
/// took an exact Jacobian after an update, and whether the run ended on an update.
#[derive(Debug, Default)]
struct Seen {
    failed_on_update: usize,
    rejected_on_update: usize,
    refreshed_without_trial: usize,
    ends_on_update: bool,
    /// the Jacobian in use for the last trial was an update
    last_trial_on_update: bool,
}

/// Walks a log and asserts the rule of `Options::secant`: after a trial that fails, or does not lower the cost,
/// while the Jacobian in use is an update, the next evaluation is an exact Jacobian at the current point (not
/// another trial). An accepted point with no Jacobian evaluated at it before its iteration ends has an update.
fn check(log: &[Ev]) -> Seen {
    let (Ev::Res { cost: c0, .. }, Ev::Jac { x: x0 }) = (&log[0], &log[1]) else { panic!("a run starts with f(x0), J(x0)") };
    let (mut cur_x, mut cur_cost) = (x0.clone(), *c0);
    let (mut updated, mut jac_since_iter, mut expect_jac) = (false, false, false);
    let mut iter_since_trial = false;
    let mut s = Seen::default();
    for (k, ev) in log.iter().enumerate().skip(2) {
        match ev {
            Ev::Res { ok, cost } => {
                assert!(!expect_jac, "event {k}: a trial after a failed or rejected one on an updated Jacobian, without an exact Jacobian first");
                // not lower (a NaN cost, of a failed one, compares as not lower)
                let lower = cost.partial_cmp(&cur_cost) == Some(std::cmp::Ordering::Less);
                if updated && (!ok || !lower) {
                    expect_jac = true;
                    if *ok {
                        s.rejected_on_update += 1;
                    } else {
                        s.failed_on_update += 1;
                    }
                }
                s.last_trial_on_update = updated;
                iter_since_trial = false;
            }
            Ev::Jac { x } => {
                if expect_jac {
                    assert_eq!(x, &cur_x, "event {k}: the exact Jacobian after a failed or rejected trial is at the current point");
                } else if updated && iter_since_trial {
                    // an exact one with no trial since the iteration ended: the gtol check's
                    s.refreshed_without_trial += 1;
                }
                expect_jac = false;
                updated = false;
                jac_since_iter = true;
            }
            Ev::Iter { x, cost } => {
                if x != &cur_x && !jac_since_iter {
                    updated = true;
                }
                cur_x = x.clone();
                cur_cost = *cost;
                jac_since_iter = false;
                iter_since_trial = true;
            }
        }
    }
    s.ends_on_update = updated;
    s
}

fn logged_run(secant: usize, fail_at: Option<usize>, o: Options) -> (pkt_trf::Solution, Vec<Ev>) {
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut p = Logged { inner: decays(), log: log.clone(), fail_at, res_calls: 0 };
    let o = Options { secant, ..o };
    let lb = [0.0, 0.0, -5.0, 0.0, 0.0, -5.0];
    let ub = [10.0, 10.0, 5.0, 10.0, 10.0, 5.0];
    let l2 = log.clone();
    let mut cb = move |it: &pkt_trf::Iterate| {
        l2.borrow_mut().push(Ev::Iter { x: it.x.to_vec(), cost: it.cost });
        false
    };
    let s = least_squares_with_callback(&mut p, &[1.0, 0.5, 0.0, 1.0, 1.0, 0.0], &lb, &ub, &o, &mut cb).expect("valid input");
    let ev = log.borrow().clone();
    (s, ev)
}

fn tight() -> Options {
    Options { ftol: 1e-12, xtol: 1e-12, gtol: 1e-12, ..Options::default() }
}

#[test]
fn a_failed_or_rejected_trial_on_an_update_takes_an_exact_jacobian_first() {
    for k in [1, 2, 4] {
        let (clean, _) = logged_run(k, None, tight());
        let mut total = Seen::default();
        // every residual evaluation after the start's, failed in turn (one per run)
        for at in 2..=clean.nfev {
            let (s, log) = logged_run(k, Some(at), tight());
            assert!(s.status.success(), "secant {k}, failure at {at}: {:?}", s.status);
            let seen = check(&log);
            total.failed_on_update += seen.failed_on_update;
            total.rejected_on_update += seen.rejected_on_update;
        }
        // the paths are exercised, not only allowed
        assert!(total.failed_on_update > 0, "secant {k}: no failure fell on an updated Jacobian");
        assert!(total.rejected_on_update > 0, "secant {k}: no rejected trial on an updated Jacobian");
    }
}

#[test]
fn without_updates_the_calls_are_the_exact_runs() {
    for at in [None, Some(3), Some(5)] {
        let (s, log) = logged_run(0, at, tight());
        assert_eq!(s.secant_updates, 0);
        let seen = check(&log);
        assert_eq!((seen.failed_on_update, seen.rejected_on_update, seen.refreshed_without_trial), (0, 0, 0));
        // every Jacobian at a point whose residuals were the last evaluated: after f(x0) or an accepted trial
        for (k, ev) in log.iter().enumerate() {
            if let Ev::Jac { .. } = ev {
                assert!(matches!(log[k - 1], Ev::Res { ok: true, .. }), "event {k}: a Jacobian not right after its point's residuals");
            }
        }
    }
}

#[test]
fn a_gtol_stop_is_on_an_exact_jacobian() {
    // gtol the binding test; updates allowed in long runs
    let o = Options { ftol: 1e-15, xtol: 1e-15, gtol: 1e-7, ..Options::default() };
    let mut covered = 0;
    for k in [1, 2, 4, 8] {
        let (s, log) = logged_run(k, None, o.clone());
        if s.status == Status::Gtol {
            let seen = check(&log);
            assert!(!seen.ends_on_update, "secant {k}: a gtol stop on an updated Jacobian");
            covered += seen.refreshed_without_trial;
        }
    }
    assert!(covered > 0, "no gtol check fell on an updated Jacobian");
}

#[test]
fn an_ftol_or_xtol_stop_is_decided_on_an_exact_jacobian() {
    // the fit's tolerances (pkt-fit: 1e-8) and tight ones; ftol / xtol the binding tests
    let mut covered = 0;
    for tol in [1e-8, 1e-10, 1e-12] {
        for k in [1, 2, 4, 8] {
            let o = Options { ftol: tol, xtol: tol, gtol: 1e-15, ..Options::default() };
            let (s, log) = logged_run(k, None, o);
            assert!(s.status.success(), "secant {k}, tol {tol:e}: {:?}", s.status);
            if matches!(s.status, Status::Ftol | Status::Xtol | Status::FtolXtol) {
                let seen = check(&log);
                assert!(!seen.last_trial_on_update, "secant {k}, tol {tol:e}: {:?} decided on an updated Jacobian", s.status);
                covered += seen.refreshed_without_trial;
            }
        }
    }
    // a stop test met on an update, then decided on an exact Jacobian, happened
    assert!(covered > 0, "no ftol / xtol test fell on an updated Jacobian");
}
