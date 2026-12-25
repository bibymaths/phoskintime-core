#![allow(dead_code)]
// Structured against dense, with the a-priori tolerances of `tests/structured.rs`: step
// `‖p_s - p_d‖ / ‖p_d‖ <= 1e-11 + 1e-13 κ`, `alpha` relative `1e-9 + 1e-12 κ`, `n_iter` equal (κ = s_max / s_min
// of J_aug); whole runs: status, nfev, njev, iterations, step kinds and active set equal, cost and x within 1e-10
// relative (1e-12 absolute floor for x).

use crate::structured_cases::{rel, Linear, Rng};
use pkt_trf::common::solve_lsq_trust_region;
use pkt_trf::factor::AugFactor;
use pkt_trf::{Solution, Structure};

/// The dense and the forced structured factorisation of `c`.
pub fn factors(c: &Linear, aug: bool) -> (AugFactor, AugFactor) {
    let dh = if aug { Some(&c.diag[..]) } else { None };
    let mut fd = AugFactor::with_structure(c.m, c.n, aug, Structure::Dense);
    fd.factor(&c.j, &c.d, dh, &c.f).unwrap();
    let mut fs = AugFactor::with_structure(c.m, c.n, aug, Structure::Forced);
    fs.factor(&c.j, &c.d, dh, &c.f).unwrap();
    (fd, fs)
}

/// The largest error seen, as a fraction of its tolerance.
#[derive(Default, Debug)]
pub struct Worst {
    pub p: f64,
    pub alpha: f64,
    pub model: f64,
    pub solves: usize,
    /// solves the structured path handed back (only where SciPy's `alpha` ends at or below zero)
    pub gave_up: usize,
}

/// The subproblem and the quadratic model on a structured factorisation against the dense one (full rank).
pub fn compare(c: &Linear, fd: &AugFactor, fs: &AugFactor, worst: &mut Worst) {
    assert!(fs.is_structured());
    let (m, n, k) = (c.m, c.n, fd.k());
    let s = fd.s();
    assert!(s[k - 1] > f64::EPSILON * m as f64 * s[0], "structured taken where the dense path is rank deficient");
    let kappa = s[0] / s[k - 1];
    let (tol_p, tol_a) = (1e-11 + 1e-13 * kappa, 1e-9 + 1e-12 * kappa);
    let (mut suf, mut w) = (vec![0.0; k], vec![0.0; k]);
    let mut p_gn = vec![0.0; n];
    let gn = solve_lsq_trust_region(n, m, fd, f64::INFINITY, 0.0, &mut p_gn, &mut suf, &mut w).unwrap();
    assert_eq!(gn, (0.0, 0));
    let gn_norm = p_gn.iter().map(|v| v * v).sum::<f64>().sqrt();
    let s0sq = s[0] * s[0];
    for frac in [1e-4, 1e-2, 0.2, 0.9, 1.5] {
        let delta = frac * gn_norm;
        for a0 in [0.0, 1e-6 * s0sq, 10.0 * s0sq] {
            let (mut pd, mut ps) = (vec![0.0; n], vec![0.0; n]);
            let (ad, id) = solve_lsq_trust_region(n, m, fd, delta, a0, &mut pd, &mut suf, &mut w).unwrap();
            let Some((a_s, is)) = solve_lsq_trust_region(n, m, fs, delta, a0, &mut ps, &mut suf, &mut w) else {
                // the documented hand-back: an alpha below zero that the fixed-point iteration cannot take
                assert!(ad <= 0.0, "structured solve gave up: kappa {kappa:.1e} delta {frac} alpha0 {a0:e}, dense {ad:e}");
                worst.gave_up += 1;
                continue;
            };
            let rp = rel(&ps, &pd);
            let ra = if ad == 0.0 { a_s.abs() } else { (a_s - ad).abs() / ad.abs() };
            assert!(rp <= tol_p, "p: {rp:e} > {tol_p:e} (kappa {kappa:.1e}, delta {frac}, alpha0 {a0:e})");
            assert!(ra <= tol_a, "alpha {a_s:e} vs {ad:e}: {ra:e} > {tol_a:e} (kappa {kappa:.1e}, delta {frac})");
            assert_eq!(id, is, "n_iter (delta {frac}, alpha0 {a0:e})");
            worst.p = worst.p.max(rp / tol_p);
            worst.alpha = worst.alpha.max(ra / tol_a);
            worst.solves += 1;
        }
    }
    let mut r = Rng(17);
    for _ in 0..3 {
        let p: Vec<f64> = (0..n).map(|_| r.s()).collect();
        let q: Vec<f64> = (0..n).map(|_| r.s()).collect();
        let (a, b) = (fs.model_sq(&p), fd.model_sq(&p));
        let e1 = (a - b).abs() / b;
        let (a, b) = (fs.model_dot(&p, &q), fd.model_dot(&p, &q));
        let e2 = (a - b).abs() / (fd.model_sq(&p) * fd.model_sq(&q)).sqrt();
        assert!(e1.max(e2) < 1e-12, "model {e1:e} {e2:e}");
        worst.model = worst.model.max(e1).max(e2);
    }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The subproblem and the model on two factorisations bit for bit (a fallback against the dense path).
pub fn same_subproblem_bits(c: &Linear, fd: &AugFactor, fs: &AugFactor) {
    assert!(!fs.is_structured());
    let (m, n, k) = (c.m, c.n, fd.k());
    assert_eq!(bits(fd.s()), bits(fs.s()));
    assert_eq!(bits(fd.uf()), bits(fs.uf()));
    for i in 0..k {
        assert_eq!(bits(fd.v_col(i)), bits(fs.v_col(i)));
        assert_eq!(bits(fd.r_row(i)), bits(fs.r_row(i)));
    }
    let (mut suf, mut w) = (vec![0.0; k], vec![0.0; k]);
    for delta in [1e-3, 0.1, 1.0, 10.0] {
        for a0 in [0.0, 0.1] {
            let (mut pd, mut ps) = (vec![0.0; n], vec![0.0; n]);
            let rd = solve_lsq_trust_region(n, m, fd, delta, a0, &mut pd, &mut suf, &mut w).unwrap();
            let rs = solve_lsq_trust_region(n, m, fs, delta, a0, &mut ps, &mut suf, &mut w).unwrap();
            assert_eq!((rd.0.to_bits(), rd.1), (rs.0.to_bits(), rs.1));
            assert_eq!(bits(&pd), bits(&ps));
        }
    }
}

/// Two whole runs bit for bit, apart from the counts of the two factorisations.
pub fn same_run_bits(d: &Solution, s: &Solution, tag: &str) {
    assert_eq!(d.status, s.status, "{tag}");
    assert_eq!(d.message, s.message, "{tag}");
    assert_eq!((d.nfev, d.njev, d.iterations), (s.nfev, s.njev, s.iterations), "{tag}");
    assert_eq!(d.step_kinds, s.step_kinds, "{tag}");
    assert_eq!(d.active_mask, s.active_mask, "{tag}");
    assert_eq!(bits(&d.x), bits(&s.x), "{tag}: x");
    assert_eq!(bits(&d.fun), bits(&s.fun), "{tag}: fun");
    assert_eq!(bits(&d.grad), bits(&s.grad), "{tag}: grad");
    assert_eq!(d.cost.to_bits(), s.cost.to_bits(), "{tag}: cost");
    assert_eq!(d.optimality.to_bits(), s.optimality.to_bits(), "{tag}: optimality");
}

/// Two whole runs with the same decisions and, within 1e-10, the same cost and x.
pub fn same_run_close(d: &Solution, s: &Solution, tag: &str) -> (f64, f64) {
    assert_eq!(d.status, s.status, "{tag}");
    assert_eq!((d.nfev, d.njev, d.iterations), (s.nfev, s.njev, s.iterations), "{tag}");
    assert_eq!(d.step_kinds, s.step_kinds, "{tag}");
    assert_eq!(d.active_mask, s.active_mask, "{tag}");
    let dc = (s.cost - d.cost).abs() / d.cost.abs().max(1e-300);
    let dx = d.x.iter().zip(&s.x).map(|(a, b)| (a - b).abs() / (1e-10 * a.abs() + 1e-12)).fold(0.0, f64::max);
    assert!(dc <= 1e-10, "{tag}: cost {dc:e}");
    assert!(dx <= 1.0, "{tag}: x {dx:e} of the tolerance");
    (dc, dx)
}
