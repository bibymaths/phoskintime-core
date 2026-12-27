//! The sparse factorisation ([`pkt_trf::sparse`]) against the dense one, with the criteria of `tests/structured.rs`
//! (fixed there before measuring, from the rounding of two backward-stable factorisations amplified by the
//! conditioning `κ` of `J_aug`): step `‖p_s - p_d‖ / ‖p_d‖ <= 1e-11 + 1e-13 κ`, `alpha` relative `1e-9 + 1e-12 κ`,
//! `n_iter` equal, bit for bit where the sparse path declines; whole runs: status, nfev, njev, iterations and active
//! mask equal, the final cost within 1e-10 relative and `x` within 1e-10 relative (1e-12 absolute floor). On the
//! invented problems of `structured_cases` (block-angular, ill-conditioned, rank-deficient, zero rows) and on
//! unstructured random sparse ones.

mod structured_cases;

use pkt_trf::common::solve_lsq_trust_region;
use pkt_trf::factor::AugFactor;
use pkt_trf::{least_squares, Options, Structure};
use structured_cases::*;

fn factors(c: &Linear, aug: bool) -> (AugFactor, AugFactor) {
    let dh = if aug { Some(&c.diag[..]) } else { None };
    let mut fd = AugFactor::with_structure(c.m, c.n, aug, Structure::Dense);
    fd.factor(&c.j, &c.d, dh, &c.f).unwrap();
    let mut fs = AugFactor::with_structure(c.m, c.n, aug, Structure::Sparse);
    fs.factor(&c.j, &c.d, dh, &c.f).unwrap();
    (fd, fs)
}

#[derive(Default, Debug)]
struct Worst {
    p: f64,
    alpha: f64,
    solves: usize,
}

/// Compare the subproblem on both factorisations for many radii and initial alphas; `bitwise`: the sparse
/// workspace fell back to the dense path, so the results must be the dense ones bit for bit.
fn subproblems(c: &Linear, fd: &AugFactor, fs: &AugFactor, bitwise: bool, worst: &mut Worst) {
    let (m, n, k) = (c.m, c.n, fd.k());
    let s = fd.s();
    let kappa = s[0] / s[k - 1];
    let tol_p = 1e-11 + 1e-13 * kappa;
    let tol_a = 1e-9 + 1e-12 * kappa;
    let (mut suf, mut w) = (vec![0.0; k], vec![0.0; k]);
    let full_rank = m >= n && s[k - 1] > f64::EPSILON * m as f64 * s[0];
    assert!(full_rank || bitwise, "the sparse path was taken where the dense path is rank deficient");
    let gn_norm = if full_rank {
        let mut p_gn = vec![0.0; n];
        let gn = solve_lsq_trust_region(n, m, fd, f64::INFINITY, 0.0, &mut p_gn, &mut suf, &mut w).unwrap();
        assert_eq!(gn, (0.0, 0), "full rank: the Gauss-Newton step is accepted for an infinite radius");
        p_gn.iter().map(|v| v * v).sum::<f64>().sqrt()
    } else {
        1.0
    };
    let s0sq = s[0] * s[0];
    for frac in [1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 0.9, 0.999, 1.5, 10.0] {
        let delta = frac * gn_norm;
        for a0 in [0.0, 1e-6 * s0sq, 1e-2 * s0sq, 10.0 * s0sq] {
            let (mut pd, mut ps) = (vec![0.0; n], vec![0.0; n]);
            let (ad, id) = solve_lsq_trust_region(n, m, fd, delta, a0, &mut pd, &mut suf, &mut w).unwrap();
            let Some((as_, is)) = solve_lsq_trust_region(n, m, fs, delta, a0, &mut ps, &mut suf, &mut w) else {
                panic!("sparse solve gave up: kappa {kappa:.1e} delta {frac} * |p_gn| alpha0 {a0:e}; dense ({ad:e}, {id})");
            };
            if bitwise {
                assert_eq!(ad.to_bits(), as_.to_bits());
                assert_eq!(id, is);
                assert!(pd.iter().zip(&ps).all(|(a, b)| a.to_bits() == b.to_bits()));
                continue;
            }
            let rp = rel(&ps, &pd);
            let ra = if ad == 0.0 { as_.abs() } else { (as_ - ad).abs() / ad.abs() };
            assert!(rp <= tol_p, "p: {rp:e} > {tol_p:e} (kappa {kappa:.1e}, delta {frac} * |p_gn|, alpha0 {a0:e})");
            assert!(ra <= tol_a, "alpha {as_:e} vs {ad:e}: {ra:e} > {tol_a:e} (kappa {kappa:.1e}, delta {frac}, a0 {a0:e})");
            assert_eq!(id, is, "n_iter (delta {frac} * |p_gn|, alpha0 {a0:e})");
            worst.p = worst.p.max(rp / tol_p);
            worst.alpha = worst.alpha.max(ra / tol_a);
            worst.solves += 1;
        }
    }
}

fn models(c: &Linear, fd: &AugFactor, fs: &AugFactor) -> f64 {
    let mut r = Rng(17);
    let mut worst = 0.0f64;
    for _ in 0..5 {
        let p: Vec<f64> = (0..c.n).map(|_| r.s()).collect();
        let q: Vec<f64> = (0..c.n).map(|_| r.s()).collect();
        let (a, b) = (fs.model_sq(&p), fd.model_sq(&p));
        worst = worst.max((a - b).abs() / b);
        let (a, b) = (fs.model_dot(&p, &q), fd.model_dot(&p, &q));
        let scale = (fd.model_sq(&p) * fd.model_sq(&q)).sqrt();
        worst = worst.max((a - b).abs() / scale);
    }
    worst
}

#[test]
fn subproblems_match_dense() {
    let (mut sparse, mut dense) = (0usize, 0usize);
    let mut worst = Worst::default();
    let mut worst_model = 0.0f64;
    for seed in 0..400u64 {
        let mut r = Rng(seed * 7919 + 1);
        let nb = r.int(1, 12);
        let ng = r.int(0, 12);
        let aug = r.u() < 0.6;
        let c = linear(seed, nb, 1, 16, ng, Special::None);
        let (fd, fs) = factors(&c, aug);
        if fs.is_sparse() {
            sparse += 1;
            subproblems(&c, &fd, &fs, false, &mut worst);
            worst_model = worst_model.max(models(&c, &fd, &fs));
        } else {
            dense += 1;
            subproblems(&c, &fd, &fs, true, &mut worst);
        }
    }
    println!("sparse {sparse}, declined {dense}; {worst:?} (fractions of the tolerances); model rel {worst_model:.1e}");
    assert!(sparse >= 300, "sparse {sparse}");
    assert!(worst_model < 1e-12, "{worst_model:e}");
}

#[test]
fn ill_conditioned() {
    let mut worst = Worst::default();
    let mut sparse = 0;
    for &cond in &[1e3f64, 1e6, 1e9] {
        for seed in 0..40u64 {
            let mut r = Rng(seed + 1000);
            let ng = r.int(0, 8);
            let aug = seed % 2 == 0;
            let c = linear(seed + (cond.log10() as u64) * 100, r.int(2, 8), 2, 16, ng, Special::IllConditioned(cond));
            let (fd, fs) = factors(&c, aug);
            let sp = fs.is_sparse();
            sparse += sp as usize;
            subproblems(&c, &fd, &fs, !sp, &mut worst);
        }
    }
    println!("ill-conditioned: {sparse} of 120 sparse; {worst:?}");
    assert!(sparse >= 60, "{sparse}");
}

#[test]
fn rank_deficient_falls_back() {
    for seed in 0..60u64 {
        let mut r = Rng(seed + 5000);
        let c = linear(seed + 5000, r.int(2, 8), 2, 12, r.int(0, 6), Special::RankDeficient);
        for aug in [false, true] {
            let (fd, fs) = factors(&c, aug);
            assert!(!fs.is_sparse(), "seed {seed} aug {aug}");
            let s = fd.s();
            assert!(s[s.len() - 1] <= f64::EPSILON * c.m as f64 * s[0], "seed {seed}: dense full rank");
            let mut worst = Worst::default();
            subproblems(&c, &fd, &fs, true, &mut worst);
        }
    }
}

#[test]
fn zero_rows() {
    let mut seen = [0usize; 2];
    for seed in 0..60u64 {
        let mut r = Rng(seed + 9000);
        let c = linear(seed + 9000, r.int(2, 8), 2, 12, r.int(0, 6), Special::ZeroRows);
        let mut worst = Worst::default();
        // without the diagonal block a column is zero: structurally singular, dense path
        let (_fd, fs) = factors(&c, false);
        assert!(!fs.is_sparse(), "seed {seed}");
        let col = c.blocks[0][0];
        let mut c2 = c;
        c2.diag[col] = 0.25;
        let (fd, fs) = factors(&c2, true);
        let sp = fs.is_sparse();
        seen[sp as usize] += 1;
        subproblems(&c2, &fd, &fs, !sp, &mut worst);
    }
    println!("zero rows: sparse {} / dense {}", seen[1], seen[0]);
    assert!(seen[1] >= 30);
}

#[test]
fn non_finite_jacobian_fails_as_dense() {
    use pkt_trf::factor::FactorError;
    for (seed, bad) in [(1u64, f64::NAN), (2, f64::INFINITY), (3, f64::NEG_INFINITY)] {
        let mut c = linear(seed, 4, 2, 8, 2, Special::None);
        let pos = c.n * 3 + 1;
        c.j[pos] = bad;
        for aug in [false, true] {
            let mut fac = AugFactor::with_structure(c.m, c.n, aug, Structure::Sparse);
            let dh = if aug { Some(&c.diag[..]) } else { None };
            assert_eq!(fac.factor(&c.j, &c.d, dh, &c.f), Err(FactorError::NonFinite), "aug {aug}");
        }
    }
}

/// Unstructured random sparse Jacobians (no block structure: every column linked), well conditioned.
#[test]
fn unstructured_sparse() {
    let mut worst = Worst::default();
    let mut sparse = 0;
    for seed in 0..60u64 {
        let mut r = Rng(seed + 31337);
        let n = r.int(8, 60);
        let m = n + r.int(0, 3 * n);
        let mut c = linear(seed + 31337, 1, n, n, 0, Special::None);
        // replace J by a random sparse one with a nonzero per row and column
        c.m = m;
        c.j = vec![0.0; m * n];
        for i in 0..m {
            for k in 0..n {
                if r.u() < 0.12 {
                    c.j[i * n + k] = r.s() * 10f64.powf(r.s());
                }
            }
            c.j[i * n + (i % n)] += 1.0 + r.u();
        }
        c.f = (0..m).map(|_| r.s()).collect();
        let aug = seed % 2 == 1;
        let (fd, fs) = factors(&c, aug);
        let sp = fs.is_sparse();
        sparse += sp as usize;
        subproblems(&c, &fd, &fs, !sp, &mut worst);
        if sp {
            assert!(models(&c, &fd, &fs) < 1e-12);
        }
    }
    println!("unstructured: {sparse} of 60 sparse; {worst:?}");
    assert!(sparse >= 50, "{sparse}");
}

#[test]
fn whole_runs_match_dense() {
    let mut nsparse = 0usize;
    let mut worst = (0.0f64, 0.0f64);
    let mut runs = 0;
    for seed in 0..40u64 {
        let mut r = Rng(seed + 77);
        let nb = r.int(2, 10);
        let ng = r.int(0, 6);
        for bounded in [false, true] {
            let mk = || Sites::new(seed, nb, 1, 8, ng, 3);
            let s = mk();
            let n = s.n;
            let mut rr = Rng(seed ^ 0xABCDEF ^ bounded as u64);
            let x0: Vec<f64> = s.x_true.iter().map(|v| v + 0.8 * rr.s()).collect();
            let (lb, ub): (Vec<f64>, Vec<f64>) = if bounded {
                x0.iter().map(|&v| (v - 0.2 - 2.0 * rr.u(), v + 0.2 + 2.0 * rr.u())).unzip()
            } else {
                (vec![f64::NEG_INFINITY; n], vec![f64::INFINITY; n])
            };
            let mut o = Options { structure: Structure::Dense, ..Options::default() };
            let d = least_squares(&mut mk(), &x0, &lb, &ub, &o).unwrap();
            o.structure = Structure::Sparse;
            let st = least_squares(&mut mk(), &x0, &lb, &ub, &o).unwrap();
            assert_eq!(d.sparse_factorizations, 0);
            nsparse += st.sparse_factorizations;
            let tag = format!("seed {seed} bounded {bounded} n {n}");
            assert_eq!(d.status, st.status, "{tag}");
            assert_eq!((d.nfev, d.njev, d.iterations), (st.nfev, st.njev, st.iterations), "{tag}");
            assert_eq!(d.active_mask, st.active_mask, "{tag}");
            let dc = (st.cost - d.cost).abs() / d.cost.abs().max(1e-300);
            let dx = d.x.iter().zip(&st.x).map(|(a, b)| (a - b).abs() / (1e-10 * a.abs() + 1e-12)).fold(0.0, f64::max);
            assert!(dc <= 1e-10, "{tag}: cost {dc:e}");
            assert!(dx <= 1.0, "{tag}: x {dx:e} of the tolerance");
            worst = (worst.0.max(dc), worst.1.max(dx));
            runs += 1;
        }
    }
    println!("{runs} runs, {nsparse} sparse factorisations; worst cost rel {:.1e}, x {:.1e} of its tolerance", worst.0, worst.1);
    assert!(nsparse > 0);
}

/// `auto` takes the sparse path from `SPARSE_MIN_N` parameters and keeps the earlier choice below.
#[test]
fn auto_uses_sparse_from_threshold() {
    let n_min = pkt_trf::sparse::SPARSE_MIN_N;
    for (n, want) in [(n_min - 1, false), (n_min, true)] {
        let mut r = Rng(n as u64);
        let m = 2 * n;
        let mut c = linear(n as u64, 1, 4, 4, 0, Special::None);
        c.m = m;
        c.d = (0..n).map(|_| 0.5 + r.u()).collect();
        c.diag = (0..n).map(|_| r.u()).collect();
        c.j = vec![0.0; m * n];
        for i in 0..m {
            c.j[i * n + (i % n)] = 1.0 + r.u();
            c.j[i * n + ((i * 7 + 3) % n)] += r.s();
        }
        c.f = (0..m).map(|_| r.s()).collect();
        let mut fac = AugFactor::with_structure(m, n, true, Structure::Auto);
        fac.factor(&c.j, &c.d, Some(&c.diag), &c.f).unwrap();
        assert_eq!(fac.is_sparse(), want, "n {n}");
    }
}
