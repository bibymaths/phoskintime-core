//! Noise that varies with x (an estimated noise parameter, a noise formula of a state), on an invented problem:
//! the scale rows (`crates/pkt-problem/src/problem.rs`, module docs) by hand, `½ Σ r² - nll` a constant of the
//! problem, the Jacobian of every row against central differences, a fit that ends at a stationary point of `nll`,
//! and the Laplace approximation with the Fisher information of the variance (against Richardson-extrapolated
//! central differences of the residuals and of σ).
use pkt_fit::fit::{fit_start, FitOptions, Optimizer};
use pkt_problem::problem::{Problem, SCALE_ROW_OFFSET};
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};
use serde_json::{json, Value};

const TIMES: [f64; 6] = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0];
const LN2PI: f64 = 1.8378770664093453; // ln 2π

/// oa: lin, σ = exp(ls) (ls estimated); ob: log, σ = sb (estimated on its log scale); oc: lin, σ = 0.02 + 0.1 B (a
/// state); od: lin, σ = 0.05 (fixed: no scale row)
fn model() -> Value {
    json!({"format":"phoskintime-core-model/1","id":"t","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k1","value":1.0},{"id":"k2","value":1.0},{"id":"ls","value":-3.0},{"id":"sb","value":0.1}],
        "discrete":[],
        "states":[{"id":"A","initial":2.0},{"id":"B","initial":0.1}],
        "assignments":[{"target":"sc","math":["+",0.02,["*",0.1,"B"]]}],
        "initial_assignments":[],
        "reactions":[{"id":"r1","rate":["/",["*","k1","A"],["+",1,"A"]],"stoichiometry":[["A",-1],["B",1]]},
                     {"id":"r2","rate":["*","k2","B"],"stoichiometry":[["B",-1]]}],
        "rate_rules":[],"events":[],
        "observables":[
            {"id":"oa","math":["/","A",2],"transformation":"lin","noise":["exp","ls"],"distribution":"normal"},
            {"id":"ob","math":"B","transformation":"log","noise":"sb","distribution":"normal"},
            {"id":"oc","math":"B","transformation":"lin","noise":"sc","distribution":"normal"},
            {"id":"od","math":"A","transformation":"lin","noise":0.05,"distribution":"normal"}],
        "breakpoints":[]})
}

/// (A, B) at TIMES
fn states(k1: f64, k2: f64) -> Vec<(f64, f64)> {
    let c = Compiled::from_json(&model().to_string()).unwrap();
    let sel = [c.reg_of("A").unwrap(), c.reg_of("B").unwrap()];
    let consts = [[k1], [k2], [-3.0], [0.1]];
    let o = SimOptions { rtol: 1e-12, atol: 1e-14, ..Default::default() };
    let r = c.simulate::<1>(Some(&consts), &TIMES, &sel, &o).unwrap();
    (0..TIMES.len()).map(|i| (r.values[i][0][0], r.values[i][1][0])).collect()
}

fn document() -> Value {
    let mut meas = vec![];
    for (i, (a, b)) in states(0.8, 0.3).into_iter().enumerate() {
        let e = 0.03 * ((i as f64 * 1.7).sin());
        let t = TIMES[i];
        meas.push(json!({"observable":"oa","time":t,"value":a / 2.0 + e}));
        meas.push(json!({"observable":"ob","time":t,"value":b * (1.0 + 3.0 * e)}));
        meas.push(json!({"observable":"oc","time":t,"value":b - 0.5 * e}));
        meas.push(json!({"observable":"od","time":t,"value":a + 0.2 * e}));
    }
    json!({"format":"phoskintime-core-problem/1","source":{},"model":model(),
        "parameters":[
            {"id":"k1","scale":"log","lower":1e-3,"upper":1e2,"nominal":0.5,"estimate":true,"prior":null,"init_prior":null},
            {"id":"k2","scale":"lin","lower":0.01,"upper":5.0,"nominal":0.5,"estimate":true,"prior":null,"init_prior":null},
            {"id":"ls","scale":"lin","lower":-8.0,"upper":1.0,"nominal":-3.0,"estimate":true,
             "prior":{"type":"normal","parameters":[-3.0, 2.0]},"init_prior":null},
            {"id":"sb","scale":"log","lower":1e-3,"upper":10.0,"nominal":0.1,"estimate":true,"prior":null,"init_prior":null}],
        "measurements":meas,"t0":0.0})
}

fn problem() -> Problem {
    Problem::from_json(&document().to_string()).unwrap()
}

fn tight() -> SimOptions {
    SimOptions { rtol: 1e-12, atol: 1e-14, ..Default::default() }
}

#[test]
fn scale_rows_by_hand() {
    let p = problem();
    let doc = document();
    let meas = doc["measurements"].as_array().unwrap();
    // oa, ob and oc vary with x (an estimated parameter; a state through an assignment), od does not
    assert_eq!(p.n_scale_rows(), 3 * TIMES.len());
    assert_eq!(p.n_residuals(), meas.len() + 3 * TIMES.len() + 1);
    let x = vec![(0.6f64).ln(), 0.4, -2.5, (0.2f64).ln()];
    let e = p.evaluate(&x, &tight()).unwrap();
    assert_eq!(e.residuals.len(), p.n_residuals());
    let st = states(0.6, 0.4);
    let (mut data, mut scale, mut nll) = (0.0, 0.0, 0.0);
    let mut rows = vec![];
    for (k, m) in meas.iter().enumerate() {
        let i = TIMES.iter().position(|&t| t == m["time"].as_f64().unwrap()).unwrap();
        let (a, b) = st[i];
        let y = m["value"].as_f64().unwrap();
        let (r, s, jac, varies) = match m["observable"].as_str().unwrap() {
            "oa" => ((y - a / 2.0) / (-2.5f64).exp(), (-2.5f64).exp(), 0.0, true),
            "ob" => ((y.ln() - b.ln()) / 0.2, 0.2, y.ln(), true),
            "oc" => ((y - b) / (0.02 + 0.1 * b), 0.02 + 0.1 * b, 0.0, true),
            _ => ((y - a) / 0.05, 0.05, 0.0, false),
        };
        assert!((e.residuals[k] - r).abs() <= 1e-9 * r.abs().max(1.0), "row {k}: {} vs {r}", e.residuals[k]);
        assert!((e.sigma[k] - s).abs() <= 1e-9 * s, "sigma {k}: {} vs {s}", e.sigma[k]);
        data += 0.5 * r * r;
        let t = s.ln() + 0.5 * LN2PI + jac;
        nll += 0.5 * r * r + t;
        if varies {
            // sbmlsim's offset: 100, and -2 ln y for a log distribution with y < 1
            let c = SCALE_ROW_OFFSET + if m["observable"] == "ob" { (-2.0 * y.ln()).max(0.0) } else { 0.0 };
            let sr = (2.0 * t + c).sqrt();
            rows.push(sr);
            scale += 0.5 * sr * sr;
        }
    }
    let n = meas.len();
    for (j, &sr) in rows.iter().enumerate() {
        assert!((e.residuals[n + j] - sr).abs() <= 1e-12 * sr, "scale row {j}: {} vs {sr}", e.residuals[n + j]);
    }
    let z = (-2.5 - -3.0) / 2.0;
    let prior = 0.5 * z * z;
    assert!((e.residuals[n + rows.len()] - z).abs() <= 1e-15);
    nll += prior + (2.0f64).ln() + 0.5 * LN2PI + ln_z_ls();
    assert!((e.data_cost - data).abs() <= 1e-9 * data, "{} {}", e.data_cost, data);
    assert!((e.scale_cost - scale).abs() <= 1e-12 * scale, "{} {}", e.scale_cost, scale);
    assert!((e.prior_cost - prior).abs() <= 1e-15);
    assert!((e.nll - nll).abs() <= 1e-9 * nll.abs(), "{} {}", e.nll, nll);
    let sum: f64 = 0.5 * e.residuals.iter().map(|r| r * r).sum::<f64>();
    assert!((e.cost() - sum).abs() <= 1e-12 * sum, "{} {}", e.cost(), sum);
}

/// ln Z of ls's normal(-3, 2) prior truncated to its bounds [-8, 1] (`pkt_problem::prior`): Φ(2) - Φ(-2.5).
fn ln_z_ls() -> f64 {
    let phi = |z: f64| 0.5 * libm::erfc(-z / std::f64::consts::SQRT_2);
    (phi((1.0 - -3.0) / 2.0) - phi((-8.0 - -3.0) / 2.0)).ln()
}

#[test]
fn least_squares_cost_is_nll_plus_a_constant() {
    // ½ Σ r² - nll at two points: the offsets and the normalising constants of the rows without a scale row
    let p = problem();
    let doc = document();
    let o = tight();
    let mut want = 0.0;
    for m in doc["measurements"].as_array().unwrap() {
        let y = m["value"].as_f64().unwrap();
        match m["observable"].as_str().unwrap() {
            "ob" => want += 0.5 * (SCALE_ROW_OFFSET + (-2.0 * y.ln()).max(0.0)),
            "od" => want -= (0.05f64).ln() + 0.5 * LN2PI,
            _ => want += 0.5 * SCALE_ROW_OFFSET,
        }
    }
    want -= (2.0f64).ln() + 0.5 * LN2PI + ln_z_ls(); // the normal prior's normalising constant, truncated
    for x in [vec![(0.6f64).ln(), 0.4, -2.5, (0.2f64).ln()], vec![(1.4f64).ln(), 0.1, -4.0, (0.05f64).ln()]] {
        let e = p.evaluate(&x, &o).unwrap();
        let got = e.cost() - e.nll;
        assert!((got - want).abs() <= 1e-10 * want.abs(), "{got} vs {want}");
    }
}

#[test]
fn every_row_against_central_differences() {
    let p = problem();
    let x = vec![(0.6f64).ln(), 0.4, -2.5, (0.2f64).ln()];
    for m in [Method::KenCarp5, Method::Sdirk4, Method::Bdf] {
        let o = SimOptions { method: m, rtol: 1e-10, atol: 1e-12, newton_tol: 1e-4, ..Default::default() };
        for (label, (e, j)) in [("8", p.jacobian::<8>(&x, &o).unwrap()), ("auto", p.jacobian_auto(&x, &o).unwrap())] {
            let n = p.n_x();
            let rows = e.residuals.len();
            assert_eq!(j.len(), rows * n);
            for k in 0..n {
                let h = 1e-5;
                let (mut a, mut b) = (x.clone(), x.clone());
                a[k] += h;
                b[k] -= h;
                let ra = p.evaluate(&a, &tight()).unwrap().residuals;
                let rb = p.evaluate(&b, &tight()).unwrap().residuals;
                // each block of rows on its own: data, scale, prior
                let nm = p.n_measurements();
                for (block, range) in [("data", 0..nm), ("scale", nm..nm + p.n_scale_rows()), ("prior", nm + p.n_scale_rows()..rows)] {
                    let (mut num, mut den) = (0.0f64, 0.0f64);
                    for i in range {
                        let f = (ra[i] - rb[i]) / (2.0 * h);
                        num += (j[i * n + k] - f).powi(2);
                        den += f * f;
                    }
                    if den == 0.0 {
                        assert!(num == 0.0, "{} {label} {block} column {k}: FD 0, Jacobian {num:e}", m.name());
                        continue;
                    }
                    let rel = (num / den).sqrt();
                    assert!(rel < 1e-6, "{} {label} {block} column {k}: {rel:e}", m.name());
                }
            }
        }
    }
}

/// central-difference gradient of nll at x
fn nll_gradient(p: &Problem, x: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|k| {
            let h = 1e-5;
            let (mut a, mut b) = (x.to_vec(), x.to_vec());
            a[k] += h;
            b[k] -= h;
            (p.evaluate(&a, &tight()).unwrap().nll - p.evaluate(&b, &tight()).unwrap().nll) / (2.0 * h)
        })
        .collect()
}

#[test]
fn fits_end_at_a_stationary_point_of_nll() {
    let p = problem();
    // tight tolerances: the cost carries the offsets ½ Σ c (900 here), so a relative ftol stops earlier than on nll
    let base = FitOptions {
        sim: SimOptions { rtol: 1e-10, atol: 1e-12, ..Default::default() },
        ftol: 1e-14,
        xtol: 1e-14,
        gtol: 1e-12,
        ..Default::default()
    };
    let x0 = [(3.0f64).ln(), 2.0, -1.0, (0.5f64).ln()];
    let mut costs = vec![];
    for opt in [Optimizer::Ptrf, Optimizer::Trf] {
        let o = FitOptions { optimizer: opt, ..base.clone() };
        let r = fit_start(&p, &x0, &o);
        eprintln!("{opt:?}: {} cost {:.15e} nll {:.15e} x {:?}", r.termination, r.cost, r.nll, r.x);
        assert!(r.converged, "{opt:?}: {}", r.termination);
        let g = nll_gradient(&p, &r.x);
        let scale = p.evaluate(&r.x, &tight()).unwrap().nll.abs().max(1.0);
        for (k, gk) in g.iter().enumerate() {
            assert!(gk.abs() <= 1e-5 * scale, "{opt:?}: d nll / d x{k} = {gk:e}");
        }
        // the noise moved off its start: the fit estimates it
        assert!((r.x[2] - x0[2]).abs() > 0.5, "{:?}", r.x);
        costs.push((r.cost, r.nll));
    }
    let ((c0, n0), (c1, n1)) = (costs[0], costs[1]);
    assert!((c0 - c1).abs() <= 1e-8 * c0 && (n0 - n1).abs() <= 1e-8 * n0.abs(), "{costs:?}");
}

/// A central difference of `f` along x_k, Richardson-extrapolated: `D(h) = (f(x + h e_k) - f(x - h e_k)) / 2h`,
/// `R(h) = (4 D(h/2) - D(h)) / 3`, h halved from 1e-2 until two successive R agree to 1e-9 (max norm, relative to
/// max(1, |R|)); panics when they do not within 14 halvings.
fn richardson(f: &dyn Fn(&[f64]) -> Vec<f64>, x: &[f64], k: usize) -> Vec<f64> {
    let d = |h: f64| {
        let (mut a, mut b) = (x.to_vec(), x.to_vec());
        a[k] += h;
        b[k] -= h;
        let (fa, fb) = (f(&a), f(&b));
        fa.iter().zip(&fb).map(|(u, v)| (u - v) / (2.0 * h)).collect::<Vec<f64>>()
    };
    let mut h = 1e-2;
    let mut dh = d(h);
    let mut prev: Option<Vec<f64>> = None;
    for _ in 0..14 {
        let dh2 = d(h / 2.0);
        let r: Vec<f64> = dh2.iter().zip(&dh).map(|(a, b)| (4.0 * a - b) / 3.0).collect();
        if let Some(p) = &prev {
            let scale = r.iter().fold(1.0f64, |m, v| m.max(v.abs()));
            if r.iter().zip(p).all(|(a, b)| (a - b).abs() <= 1e-9 * scale) {
                return r;
            }
        }
        prev = Some(r);
        h /= 2.0;
        dh = dh2;
    }
    panic!("the Richardson differences along x{k} did not converge");
}

/// The Fisher information of the data at x from central differences of the residuals and of σ (Richardson), as
/// the module docs of `pkt_fit::laplace` define it: per measurement whose noise varies, `μ' μ'ᵀ + 2 ℓ' ℓ'ᵀ` with
/// `ℓ' = ∂σ / σ` and `μ' = ∂r + r ℓ'`; per other measurement `∂r ∂rᵀ`. `variance`: false leaves the `2 ℓ' ℓ'ᵀ`
/// term out.
fn fisher_by_differences(p: &Problem, x: &[f64], variance: bool) -> Vec<f64> {
    let n = x.len();
    let nm = p.n_measurements();
    let res = |v: &[f64]| p.evaluate(v, &tight()).unwrap().residuals[..nm].to_vec();
    let sig = |v: &[f64]| p.evaluate(v, &tight()).unwrap().sigma;
    let e = p.evaluate(x, &tight()).unwrap();
    let dr: Vec<Vec<f64>> = (0..n).map(|k| richardson(&res, x, k)).collect();
    let ds: Vec<Vec<f64>> = (0..n).map(|k| richardson(&sig, x, k)).collect();
    let varies: Vec<usize> = p.scale_row_measurements().collect();
    let mut f = vec![0.0; n * n];
    for m in 0..nm {
        let (row, extra): (Vec<f64>, Vec<f64>) = if varies.contains(&m) {
            let l: Vec<f64> = (0..n).map(|k| ds[k][m] / e.sigma[m]).collect();
            ((0..n).map(|k| dr[k][m] + e.residuals[m] * l[k]).collect(), l)
        } else {
            ((0..n).map(|k| dr[k][m]).collect(), vec![0.0; n])
        };
        for a in 0..n {
            for b in 0..n {
                f[a * n + b] += row[a] * row[b] + if variance { 2.0 * extra[a] * extra[b] } else { 0.0 };
            }
        }
    }
    f
}

/// The inverse of a small symmetric positive definite matrix (Gauss-Jordan with partial pivoting).
fn inverse(a: &[f64], n: usize) -> Vec<f64> {
    let mut m = a.to_vec();
    let mut inv: Vec<f64> = (0..n * n).map(|i| if i / n == i % n { 1.0 } else { 0.0 }).collect();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| m[i * n + c].abs().total_cmp(&m[j * n + c].abs())).unwrap();
        for k in 0..n {
            m.swap(c * n + k, p * n + k);
            inv.swap(c * n + k, p * n + k);
        }
        let d = m[c * n + c];
        for k in 0..n {
            m[c * n + k] /= d;
            inv[c * n + k] /= d;
        }
        for r in 0..n {
            if r != c {
                let f = m[r * n + c];
                for k in 0..n {
                    m[r * n + k] -= f * m[c * n + k];
                    inv[r * n + k] -= f * inv[c * n + k];
                }
            }
        }
    }
    inv
}

#[test]
fn noise_rows_are_the_two_terms_of_the_data_rows() {
    let p = problem();
    let x = vec![(0.6f64).ln(), 0.4, -2.5, (0.2f64).ln()];
    let n = p.n_x();
    let nm = p.n_measurements();
    // SDIRK4 (named since the default became KenCarp5): the Richardson references of a structural zero below are
    // solver noise, 1.6e-9 with KenCarp5 at rtol 1e-12 against the 1e-9 floor of the check
    let o = SimOptions { rtol: 1e-11, atol: 1e-13, method: Method::Sdirk4, ..Default::default() };
    let (e, j, rows) = p.jacobian_noise_auto(&x, &o).unwrap();
    let (e0, j0) = p.jacobian_auto(&x, &o).unwrap();
    // the residuals and the Jacobian are jacobian_auto's bits
    assert!(e.residuals.iter().zip(&e0.residuals).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(j.iter().zip(&j0).all(|(a, b)| a.to_bits() == b.to_bits()) && j.len() == j0.len());
    let varies: Vec<usize> = p.scale_row_measurements().collect();
    assert_eq!(rows.measurements, varies);
    assert_eq!(rows.mean.len(), varies.len() * n);
    assert_eq!(rows.log_sigma.len(), varies.len() * n);
    let sig = |v: &[f64]| p.evaluate(v, &SimOptions { method: Method::Sdirk4, ..tight() }).unwrap().sigma;
    let res = |v: &[f64]| p.evaluate(v, &SimOptions { method: Method::Sdirk4, ..tight() }).unwrap().residuals[..nm].to_vec();
    for k in 0..n {
        let ds = richardson(&sig, &x, k);
        let dr = richardson(&res, &x, k);
        for (i, &m) in varies.iter().enumerate() {
            let l = rows.log_sigma[i * n + k];
            let want = ds[m] / e.sigma[m];
            assert!((l - want).abs() <= 1e-6 * want.abs().max(1e-3), "log sigma row {m} column {k}: {l:e} vs {want:e}");
            // the data row is mean - r log_sigma
            let d = rows.mean[i * n + k] - e.residuals[m] * l;
            assert!((d - j[m * n + k]).abs() <= 1e-12 * d.abs().max(1.0), "data row {m} column {k}: {d:e} vs {:e}", j[m * n + k]);
            let wm = dr[m] + e.residuals[m] * want;
            let gm = rows.mean[i * n + k];
            assert!((gm - wm).abs() <= 1e-6 * wm.abs().max(1e-3), "mean row {m} column {k}: {gm:e} vs {wm:e}");
        }
    }
    // a problem without noise that varies has no rows
    let mut doc = document();
    for o in doc["model"]["observables"].as_array_mut().unwrap() {
        o["noise"] = json!(0.07);
    }
    let q = Problem::from_json(&doc.to_string()).unwrap();
    let (_, _, none) = q.jacobian_noise_auto(&x, &o).unwrap();
    assert!(none.measurements.is_empty() && none.mean.is_empty() && none.log_sigma.is_empty());
}

#[test]
fn laplace_of_noise_that_varies_has_the_fisher_term_of_the_variance() {
    use pkt_fit::laplace::{laplace, laplace_with, LaplaceOptions, NoiseFisher, DEFAULT_RANK_TOLERANCE};
    let p = problem();
    let n = p.n_x();
    for x in [vec![(0.6f64).ln(), 0.4, -2.5, (0.2f64).ln()], vec![(1.1f64).ln(), 0.25, -3.5, (0.08f64).ln()]] {
        let l = laplace(&p, &x, &tight(), DEFAULT_RANK_TOLERANCE).unwrap();
        let fd = fisher_by_differences(&p, &x, true);
        for a in 0..n {
            for b in 0..n {
                let scale = (fd[a * n + a] * fd[b * n + b]).sqrt();
                let d = (l.fisher[a * n + b] - fd[a * n + b]).abs();
                assert!(d <= 1e-6 * scale, "fisher[{a}, {b}] = {:e} vs {:e}", l.fisher[a * n + b], fd[a * n + b]);
            }
        }
        // precision: + the normal prior of ls (on its linear scale, sd 2)
        let mut prec = fd.clone();
        prec[2 * n + 2] += 0.25;
        let cov = inverse(&prec, n);
        assert_eq!(l.rank, n);
        for a in 0..n {
            for b in 0..n {
                // relative to the entry; an entry that is 0 by structure (ls is decoupled from k1, k2, sb: no
                // measurement's mean depends on it, and the noise of oa on nothing else) is the differences' rounding
                // there, so the floor of the relative test is 1e-8 of the entry's scale
                let (got, want) = (l.covariance[a * n + b], cov[a * n + b]);
                let floor = 1e-8 * (cov[a * n + a] * cov[b * n + b]).sqrt();
                assert!((got - want).abs() <= 1e-4 * want.abs().max(floor), "covariance[{a}, {b}] = {got:e} vs {want:e}");
            }
        }
        // the mean alone: the variance's term left out
        let o = LaplaceOptions { rank_tolerance: DEFAULT_RANK_TOLERANCE, noise: NoiseFisher::Mean };
        let m = laplace_with(&p, &x, &tight(), &o).unwrap();
        let fm = fisher_by_differences(&p, &x, false);
        for a in 0..n {
            for b in 0..n {
                // the scale of the exact information (ls has none of its own under the mean alone)
                let scale = (fd[a * n + a] * fd[b * n + b]).sqrt();
                let (got, want) = (m.fisher[a * n + b], fm[a * n + b]);
                assert!((got - want).abs() <= 1e-6 * scale, "mean fisher[{a}, {b}] = {got:e} vs {want:e}");
            }
        }
        // exact is the default
        let d = laplace_with(&p, &x, &tight(), &LaplaceOptions::default()).unwrap();
        assert!(d.covariance.iter().zip(&l.covariance).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

#[test]
fn laplace_options_do_not_change_a_problem_whose_noise_is_fixed() {
    use pkt_fit::laplace::{laplace, laplace_with, LaplaceOptions, NoiseFisher, DEFAULT_RANK_TOLERANCE};
    let mut doc = document();
    for o in doc["model"]["observables"].as_array_mut().unwrap() {
        o["noise"] = json!(0.07);
    }
    let p = Problem::from_json(&doc.to_string()).unwrap();
    let x = vec![(0.6f64).ln(), 0.4, -2.5, (0.2f64).ln()];
    let l = laplace(&p, &x, &tight(), DEFAULT_RANK_TOLERANCE).unwrap();
    for noise in [NoiseFisher::Exact, NoiseFisher::Mean] {
        let o = LaplaceOptions { rank_tolerance: DEFAULT_RANK_TOLERANCE, noise };
        let m = laplace_with(&p, &x, &tight(), &o).unwrap();
        for (a, b) in [(&m.fisher, &l.fisher), (&m.precision, &l.precision), (&m.covariance, &l.covariance)] {
            assert!(a.iter().zip(b.iter()).all(|(u, v)| u.to_bits() == v.to_bits()), "{noise:?}");
        }
    }
    assert_eq!(NoiseFisher::from_name("exact"), Some(NoiseFisher::Exact));
    assert_eq!(NoiseFisher::from_name("mean"), Some(NoiseFisher::Mean));
    assert_eq!(NoiseFisher::from_name("gauss"), None);
    for v in NoiseFisher::ALL {
        assert_eq!(NoiseFisher::from_name(v.name()), Some(v));
    }
}

#[test]
fn fixed_noise_has_no_scale_rows() {
    // every noise a number or a fixed parameter: no scale row, the residual count of before
    let mut doc = document();
    for (i, o) in doc["model"]["observables"].as_array_mut().unwrap().iter_mut().enumerate() {
        o["noise"] = if i == 1 { json!("sb") } else { json!(0.07) };
    }
    doc["parameters"][3]["estimate"] = json!(false);
    let p = Problem::from_json(&doc.to_string()).unwrap();
    assert_eq!(p.n_scale_rows(), 0);
    assert_eq!(p.n_residuals(), p.n_measurements() + 1);
    let e = p.evaluate(&[(0.6f64).ln(), 0.4, -2.5], &tight()).unwrap();
    assert_eq!(e.scale_cost, 0.0);
    assert_eq!(e.cost().to_bits(), (e.data_cost + e.prior_cost).to_bits());
}
