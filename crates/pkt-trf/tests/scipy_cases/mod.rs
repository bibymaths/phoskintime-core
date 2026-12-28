#![allow(dead_code)]
// pkt-trf against SciPy 1.18.1's `least_squares(method="trf", tr_solver="exact")` on the invented problems of
// `tools/gen_trf_refs.py` (fixture `tests/fixtures/scipy_trf.json`), and with `tr_solver="lsmr"`
// (`tools/gen_trf_refs.py --lsmr`, fixture `tests/fixtures/scipy_trf_lsmr.json`, whose SciPy self-check runs the
// residuals in reversed order instead of the SVD on reversed rows).
//
// Per problem: status, nfev, njev and the number of outer iterations equal; at every outer iteration nfev equal,
// x within 1e-8 relative (1e-10 absolute floor) and the cost within 1e-10 relative (1e-20 absolute floor, for costs
// that reach 0); the same for the final x and cost. For a Jacobian with collinear columns (fixture field
// `identifiable`, rows P) x along the null direction is decided by rounding alone (SciPy's own iterates drift
// there, to x = (-43, 44, ..) in `rank_deficient_unbounded`), so those cases compare P x; the raw x difference is
// printed for every case.
//
// The fixture also holds SciPy's run with the SVD of its trust-region model taken on the reversed rows of J_aug (the
// same decomposition in exact arithmetic, rounded differently). A case where SciPy fails these criteria against
// itself is decided by rounding: for it only the success flag and the final cost (within 1e-6 relative, the same
// minimum) are asserted, and the full comparison is printed. Today these are the rank-deficient cases whose
// trust-region step has a component along a singular value at the rounding level.

use pkt_trf::{least_squares_with_callback, Options, Problem};
use serde_json::Value;

const X_REL: f64 = 1e-8;
const X_ABS: f64 = 1e-10;
const COST_REL: f64 = 1e-10;
const COST_ABS: f64 = 1e-20;

fn num(v: &Value) -> f64 {
    match v {
        Value::String(s) if s == "inf" => f64::INFINITY,
        Value::String(s) if s == "-inf" => f64::NEG_INFINITY,
        _ => v.as_f64().expect("number"),
    }
}

pub fn vecf(v: &Value) -> Vec<f64> {
    v.as_array().expect("array").iter().map(num).collect()
}

/// The problems of tools/gen_trf_refs.py, written again.
pub struct Case {
    problem: String,
    m: usize,
    n: usize,
    t: Vec<f64>,
    y: Vec<f64>,
    a: Vec<Vec<f64>>,
    b: Vec<f64>,
}

impl Case {
    pub fn new(problem: &str, data: &Value, n: usize) -> Case {
        let get = |k: &str| data.get(k).map(vecf).unwrap_or_default();
        let a: Vec<Vec<f64>> =
            data.get("a").map(|a| a.as_array().unwrap().iter().map(vecf).collect()).unwrap_or_default();
        let (t, y, b) = (get("t"), get("y"), get("b"));
        let m = match problem {
            "rosenbrock" => 2,
            "exp_decay" | "sinusoid" => t.len(),
            "rank_deficient" => 4,
            "zero_column" => 4,
            "powell" => 4,
            "sqrt_nan" => 3,
            "box_linear" => a.len(),
            "underdetermined" => 2,
            "quad_lin" => a.len(),
            p => panic!("unknown problem {p}"),
        };
        Case { problem: problem.to_string(), m, n, t, y, a, b }
    }

    /// Residuals and (if `j` is given) the row-major Jacobian; false where the Python version gives NaN.
    fn eval(&self, x: &[f64], r: &mut [f64], j: Option<&mut [f64]>) -> bool {
        let n = self.n;
        let mut jj = vec![0.0; self.m * n];
        match self.problem.as_str() {
            "rosenbrock" => {
                r[0] = 10.0 * (x[1] - x[0] * x[0]);
                r[1] = 1.0 - x[0];
                jj.copy_from_slice(&[-20.0 * x[0], 10.0, -1.0, 0.0]);
            }
            "exp_decay" => {
                for (i, (&t, &y)) in self.t.iter().zip(&self.y).enumerate() {
                    let e = (-x[1] * t).exp();
                    r[i] = x[0] * e + x[2] - y;
                    jj[i * 3] = e;
                    jj[i * 3 + 1] = -x[0] * t * e;
                    jj[i * 3 + 2] = 1.0;
                }
            }
            "rank_deficient" => {
                r[0] = x[0] + x[1] - 1.0;
                r[1] = 2.0 * (x[0] + x[1]) - 2.1;
                r[2] = x[2] * x[2] - 2.0;
                r[3] = x[2] - 1.5;
                jj.copy_from_slice(&[1.0, 1.0, 0.0, 2.0, 2.0, 0.0, 0.0, 0.0, 2.0 * x[2], 0.0, 0.0, 1.0]);
            }
            "zero_column" => {
                r[0] = x[0] - 1.0;
                r[1] = x[0] + x[2] - 2.0;
                r[2] = x[2] * x[2] - 1.2;
                r[3] = 0.5 * x[0] * x[2] - 0.4;
                jj.copy_from_slice(&[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0 * x[2], 0.5 * x[2], 0.0, 0.5 * x[0]]);
            }
            "powell" => {
                let (s5, s10) = (5f64.sqrt(), 10f64.sqrt());
                let a = x[1] - 2.0 * x[2];
                let b = x[0] - x[3];
                r[0] = x[0] + 10.0 * x[1];
                r[1] = s5 * (x[2] - x[3]);
                r[2] = a * a;
                r[3] = s10 * (b * b);
                jj.copy_from_slice(&[
                    1.0, 10.0, 0.0, 0.0, //
                    0.0, 0.0, s5, -s5, //
                    0.0, 2.0 * a, -4.0 * a, 0.0, //
                    2.0 * s10 * b, 0.0, 0.0, -2.0 * s10 * b,
                ]);
            }
            "sinusoid" => {
                for (i, (&t, &y)) in self.t.iter().zip(&self.y).enumerate() {
                    let arg = x[1] * t + x[2];
                    let (s, c) = (arg.sin(), arg.cos());
                    r[i] = x[0] * s + x[3] - y;
                    jj[i * 4..i * 4 + 4].copy_from_slice(&[s, x[0] * t * c, x[0] * c, 1.0]);
                }
            }
            "sqrt_nan" => {
                if x[0] < 0.0 {
                    return false;
                }
                let r0 = x[0].sqrt();
                r[0] = r0 - 0.01;
                r[1] = x[0] - x[1] + 0.3;
                r[2] = x[1] * x[1] - 0.04;
                jj.copy_from_slice(&[0.5 / r0, 0.0, 1.0, -1.0, 0.0, 2.0 * x[1]]);
            }
            "box_linear" => {
                for (i, row) in self.a.iter().enumerate() {
                    // NumPy's `a @ x` for a 5 x 3 matrix: a row dot in order
                    let mut s = 0.0;
                    for k in 0..n {
                        s += row[k] * x[k];
                    }
                    r[i] = s - self.b[i];
                    jj[i * n..(i + 1) * n].copy_from_slice(row);
                }
            }
            "quad_lin" => {
                // (A x - b)_i + 0.05 x_{i mod n}^2
                for (i, row) in self.a.iter().enumerate() {
                    let mut s = 0.0;
                    for k in 0..n {
                        s += row[k] * x[k];
                    }
                    let q = x[i % n];
                    r[i] = s - self.b[i] + 0.05 * (q * q);
                    jj[i * n..(i + 1) * n].copy_from_slice(row);
                    jj[i * n + i % n] += 0.1 * q;
                }
            }
            "underdetermined" => {
                r[0] = x[0] + x[1] * x[1] - 1.0;
                r[1] = x[1] + x[2] - 2.0;
                jj.copy_from_slice(&[1.0, 2.0 * x[1], 0.0, 0.0, 1.0, 1.0]);
            }
            p => panic!("unknown problem {p}"),
        }
        if let Some(j) = j {
            j.copy_from_slice(&jj);
        }
        true
    }
}

impl Problem for Case {
    fn m(&self) -> usize {
        self.m
    }
    fn n(&self) -> usize {
        self.n
    }
    fn residual(&mut self, x: &[f64], r: &mut [f64]) -> bool {
        self.eval(x, r, None)
    }
    fn jacobian(&mut self, x: &[f64], j: &mut [f64]) -> bool {
        let mut r = vec![0.0; self.m];
        self.eval(x, &mut r, Some(j))
    }
}

fn rel(a: f64, b: f64, floor: f64) -> f64 {
    let d = (a - b).abs();
    if d <= floor {
        0.0
    } else {
        d / a.abs().max(b.abs())
    }
}

fn max_rel(a: &[f64], b: &[f64], floor: f64) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| rel(x, y, floor)).fold(0.0, f64::max)
}

struct Row {
    name: String,
    ok: bool,
    line: String,
}

/// A run's record in the fixture's form.
struct Run {
    status: i32,
    success: bool,
    nfev: usize,
    njev: usize,
    x: Vec<f64>,
    cost: f64,
    active_mask: Vec<i64>,
    /// (nit, nfev, x, cost) after every outer iteration
    iterates: Vec<(usize, usize, Vec<f64>, f64)>,
}

impl Run {
    fn from_json(s: &Value) -> Run {
        let status = s["status"].as_i64().unwrap() as i32;
        Run {
            status,
            success: status > 0,
            nfev: s["nfev"].as_u64().unwrap() as usize,
            njev: s["njev"].as_u64().unwrap() as usize,
            x: vecf(&s["x"]),
            cost: num(&s["cost"]),
            active_mask: s["active_mask"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect(),
            iterates: s["iterates"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| (t["nit"].as_u64().unwrap() as usize, t["nfev"].as_u64().unwrap() as usize, vecf(&t["x"]), num(&t["cost"])))
                .collect(),
        }
    }
}

/// How two runs compare (module docs).
struct Cmp {
    ok: bool,
    dx: f64,
    raw_dx: f64,
    dc: f64,
    it_dx: f64,
    it_dc: f64,
    first_bad: Option<usize>,
    active_mask_ok: bool,
}

fn compare(a: &Run, b: &Run, proj: &dyn Fn(&[f64]) -> Vec<f64>) -> Cmp {
    let raw_dx = max_rel(&a.x, &b.x, 0.0);
    let dx = max_rel(&proj(&a.x), &proj(&b.x), X_ABS);
    let dc = rel(a.cost, b.cost, COST_ABS);
    let mut it_ok = a.iterates.len() == b.iterates.len();
    let (mut it_dx, mut it_dc) = (0.0f64, 0.0f64);
    let mut first_bad = None;
    for (k, (p, q)) in a.iterates.iter().zip(&b.iterates).enumerate() {
        let (ddx, ddc) = (max_rel(&proj(&p.2), &proj(&q.2), X_ABS), rel(p.3, q.3, COST_ABS));
        it_dx = it_dx.max(ddx);
        it_dc = it_dc.max(ddc);
        let good = p.0 == q.0 && p.1 == q.1 && ddx <= X_REL && ddc <= COST_REL;
        if !good && first_bad.is_none() {
            first_bad = Some(k);
        }
        it_ok &= good;
    }
    let active_mask_ok = a.active_mask == b.active_mask;
    let ok = a.status == b.status
        && a.nfev == b.nfev
        && a.njev == b.njev
        && dx <= X_REL
        && dc <= COST_REL
        && it_ok
        && active_mask_ok;
    Cmp { ok, dx, raw_dx, dc, it_dx, it_dc, first_bad, active_mask_ok }
}

/// Sanity bound for the cases whose path rounding decides: the same minimum (final cost) and the same success.
const DECIDED_BY_ROUNDING_COST_REL: f64 = 1e-6;

/// Cases SciPy's self-check does not mark but whose iterate costs rounding decides (owner 2026-12-28). Their iterate
/// costs are printed, not asserted; everything else is compared with x at the level of ulps ([`ULP_REL`]).
/// `underdetermined` with the fixed-order Jacobi SVD: rank 2 of 2, condition <= 4.2, s, v and step within 4e-16 of
/// 50-digit values (faer's likewise); at iterate 7 the cost is 1.35e-10 and differs by 2.2e-10 relative, 3e-20
/// absolute, over the 1e-20 floor (faer's passed at 7.5e-11, 1.0e-20); the largest relative x difference is 7.5e-16.
const BY_ROUNDING: &[&str] = &["underdetermined"];

/// The x bound of the [`BY_ROUNDING`] cases: 16 ulps, relative.
const ULP_REL: f64 = 16.0 * f64::EPSILON;

fn run_case(c: &Value, reported: &[&str], structure: Option<pkt_trf::Structure>) -> Row {
    let name = c["name"].as_str().unwrap().to_string();
    let x0 = vecf(&c["x0"]);
    let (lb, ub) = (vecf(&c["lb"]), vecf(&c["ub"]));
    let opts = &c["options"];
    let mut o = Options::default();
    if let Some(v) = opts.get("ftol") {
        o.ftol = num(v);
    }
    if let Some(v) = opts.get("xtol") {
        o.xtol = num(v);
    }
    if let Some(v) = opts.get("gtol") {
        o.gtol = num(v);
    }
    if let Some(v) = opts.get("max_nfev") {
        o.max_nfev = Some(v.as_u64().unwrap() as usize);
    }
    if let Some(v) = opts.get("x_scale") {
        o.x_scale = Some(vecf(v));
    }
    if let Some(v) = c.get("tr_solver") {
        o.tr_solver = pkt_trf::TrSolver::from_name(v.as_str().unwrap()).expect("tr_solver");
    }
    if let Some(v) = opts.get("loss") {
        let kind = pkt_trf::LossKind::from_name(v.as_str().unwrap()).expect("loss");
        o.loss = Some(pkt_trf::Loss::new(kind, num(&opts["f_scale"])));
    }
    if let Some(st) = structure {
        o.structure = st;
    }
    let mut prob = Case::new(c["problem"].as_str().unwrap(), &c["data"], x0.len());
    let mut its: Vec<(usize, usize, Vec<f64>, f64)> = Vec::new();
    let sol = least_squares_with_callback(&mut prob, &x0, &lb, &ub, &o, &mut |it| {
        its.push((it.iteration, it.nfev, it.x.to_vec(), it.cost));
        false
    })
    .expect("valid input");
    let mine = Run {
        status: sol.status.code(),
        success: sol.status.success(),
        nfev: sol.nfev,
        njev: sol.njev,
        x: sol.x.clone(),
        cost: sol.cost,
        active_mask: sol.active_mask.iter().map(|&v| v as i64).collect(),
        iterates: its,
    };
    let scipy = Run::from_json(&c["scipy"]);
    let scipy_rev = Run::from_json(&c["scipy_reversed"]);
    // P x for collinear columns (see the module docs), else x
    let rows_p: Option<Vec<Vec<f64>>> = c["identifiable"].as_array().map(|a| a.iter().map(vecf).collect());
    let proj = |x: &[f64]| -> Vec<f64> {
        match &rows_p {
            None => x.to_vec(),
            Some(p) => p.iter().map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum()).collect(),
        }
    };
    let us = compare(&mine, &scipy, &proj);
    let selfc = compare(&scipy_rev, &scipy, &proj);
    let determined = selfc.ok;
    let at_zero = !determined && reported.contains(&name.as_str());
    let by_rounding = BY_ROUNDING.contains(&name.as_str());
    let ok = if by_rounding {
        mine.status == scipy.status
            && mine.nfev == scipy.nfev
            && mine.njev == scipy.njev
            && mine.iterates.len() == scipy.iterates.len()
            && us.raw_dx <= ULP_REL
            && mine.iterates.iter().zip(&scipy.iterates).all(|(p, q)| p.0 == q.0 && p.1 == q.1 && max_rel(&p.2, &q.2, 0.0) <= ULP_REL)
            && us.dc <= COST_REL
            && us.active_mask_ok
    } else if determined {
        us.ok
    } else if at_zero {
        // a zero-residual minimum whose last step rounding decides (see the caller): the counts, not the cost
        mine.success == scipy.success
            && mine.status == scipy.status
            && mine.nfev == scipy.nfev
            && mine.njev == scipy.njev
            && mine.iterates.len() == scipy.iterates.len()
    } else {
        mine.success == scipy.success && us.dc <= DECIDED_BY_ROUNDING_COST_REL
    };
    // the gradient, where the fixture records it (the loss fixture): at the start and at the solution, within the
    // x tolerance relative to the start gradient's max norm (at a minimum the gradient is a difference of large terms)
    let mut grad_ok = true;
    let mut grad_line = String::new();
    if let Some(g) = c["scipy"].get("grad") {
        let (g, g0) = (vecf(g), vecf(&c["scipy"]["grad0"]));
        let scale = g0.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(f64::MIN_POSITIVE);
        let start = {
            let mut o1 = o.clone();
            o1.max_nfev = Some(1);
            let mut prob = Case::new(c["problem"].as_str().unwrap(), &c["data"], x0.len());
            pkt_trf::least_squares(&mut prob, &x0, &lb, &ub, &o1).expect("valid input")
        };
        let err = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(p, q)| (p - q).abs()).fold(0.0, f64::max) / scale;
        let (e0, e1) = (err(&start.grad, &g0), err(&sol.grad, &g));
        let c0 = rel(start.cost, num(&c["scipy"]["cost0"]), COST_ABS);
        grad_ok = e0 <= X_REL && c0 <= COST_REL && (!determined || e1 <= X_REL);
        grad_line = format!("| start cost {c0:8.1e} grad {e0:8.1e}, final grad {e1:8.1e} ");
    }
    let ok = ok && grad_ok;
    let line = format!(
        "{name:26} {} status {:2}/{:2} nfev {:3}/{:3} njev {:3}/{:3} its {:3}/{:3} x {:8.1e} (raw {:8.1e}{}) \
         cost {:8.1e} iterates x {:8.1e} cost {:8.1e} steps {:?} {}{}{grad_line}| SciPy reversed rows: x {:8.1e} cost {:8.1e}{}",
        if by_rounding { "ROUND@ULP " } else if determined { "determined" } else if at_zero { "ROUND@ZERO" } else { "ROUNDING  " },
        mine.status,
        scipy.status,
        mine.nfev,
        scipy.nfev,
        mine.njev,
        scipy.njev,
        mine.iterates.len(),
        scipy.iterates.len(),
        us.dx,
        us.raw_dx,
        if rows_p.is_some() { ", P x" } else { "" },
        us.dc,
        us.it_dx,
        us.it_dc,
        sol.step_kinds,
        if us.active_mask_ok { "" } else { "ACTIVE-MASK " },
        us.first_bad.map(|k| format!("first differing iterate {k} ")).unwrap_or_default(),
        selfc.dx,
        selfc.dc,
        if selfc.ok { String::new() } else { format!(", counts {}/{} nfev", scipy_rev.nfev, scipy.nfev) },
    );
    Row { name, ok, line }
}

pub fn fixtures() -> Value {
    fixtures_in("scipy_trf.json")
}

/// The fixture `tests/fixtures/<file>`.
pub fn fixtures_in(file: &str) -> Value {
    let p = format!("{}/tests/fixtures/{file}", env!("CARGO_MANIFEST_DIR"));
    serde_json::from_str(&std::fs::read_to_string(p).expect("fixture")).expect("json")
}

pub fn check_all(label: &str) {
    check_all_in("scipy_trf.json", label)
}

/// [`check_all`] on the fixture `file` (`scipy_trf_lsmr.json`: SciPy's `tr_solver = "lsmr"` runs).
pub fn check_all_in(file: &str, label: &str) {
    check_all_reporting(file, label, &[])
}

/// [`check_all_in`], with the cases named in `reported` (when SciPy's self-check finds them decided by rounding)
/// held to the same success, status, nfev, njev and iteration count, their final cost printed, not asserted.
pub fn check_all_reporting(file: &str, label: &str, reported: &[&str]) {
    check_all_structure(file, label, reported, None)
}

/// [`check_all_reporting`] with the factorisation's structure choice forced to `structure` (when `Some`).
pub fn check_all_structure(file: &str, label: &str, reported: &[&str], structure: Option<pkt_trf::Structure>) {
    let f = fixtures_in(file);
    assert_eq!(f["scipy"].as_str(), Some("1.18.1"));
    let rows: Vec<Row> = f["cases"].as_array().unwrap().iter().map(|c| run_case(c, reported, structure)).collect();
    println!("{label} ({})", pkt_trf::kernels::isa_name());
    for r in &rows {
        println!("{} {}", if r.ok { "ok  " } else { "FAIL" }, r.line);
    }
    let bad: Vec<&String> = rows.iter().filter(|r| !r.ok).map(|r| &r.name).collect();
    assert!(bad.is_empty(), "differs from SciPy: {bad:?}");
}

