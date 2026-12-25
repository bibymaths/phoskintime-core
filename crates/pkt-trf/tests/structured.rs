//! The structured factorisation ([`pkt_trf::block`]) against the dense one on invented block-angular problems:
//! SciPy's trust-region subproblem (`p`, `alpha`, `n_iter`) for many radii and initial `alpha`, the quadratic model,
//! the fallbacks (rank-deficient block, a block without rows), and whole `least_squares` runs.
//!
//! Tolerances (fixed before measuring, from the rounding of two backward-stable factorisations amplified by the
//! conditioning `κ = s_max / s_min` of `J_aug`): step `‖p_s - p_d‖ / ‖p_d‖ <= 1e-11 + 1e-13 κ`, `alpha` relative
//! `1e-9 + 1e-12 κ`, `n_iter` equal; whole runs: status, nfev, njev and iterations equal, the final cost within
//! 1e-10 relative and `x` within 1e-10 relative (1e-12 absolute floor).

mod structured_cases;

use pkt_trf::block::Outcome;
use pkt_trf::common::solve_lsq_trust_region;
use pkt_trf::factor::AugFactor;
use pkt_trf::{least_squares, Options, Structure};
use structured_cases::*;

fn factors(c: &Linear, aug: bool) -> (AugFactor, AugFactor) {
    let dh = if aug { Some(&c.diag[..]) } else { None };
    let mut fd = AugFactor::with_structure(c.m, c.n, aug, Structure::Dense);
    fd.factor(&c.j, &c.d, dh, &c.f).unwrap();
    let mut fs = AugFactor::with_structure(c.m, c.n, aug, Structure::Forced);
    fs.factor(&c.j, &c.d, dh, &c.f).unwrap();
    (fd, fs)
}

#[derive(Default, Debug)]
struct Worst {
    p: f64,
    alpha: f64,
    solves: usize,
}

/// Compare the subproblem on both factorisations for many radii and initial alphas; `bitwise`: the structured
/// workspace fell back to the dense path, so the results must be the dense ones bit for bit.
fn subproblems(c: &Linear, fd: &AugFactor, fs: &AugFactor, bitwise: bool, worst: &mut Worst) {
    let (m, n, k) = (c.m, c.n, fd.k());
    let s = fd.s();
    let kappa = s[0] / s[k - 1];
    let tol_p = 1e-11 + 1e-13 * kappa;
    let tol_a = 1e-9 + 1e-12 * kappa;
    let (mut suf, mut w) = (vec![0.0; k], vec![0.0; k]);
    let full_rank = m >= n && s[k - 1] > f64::EPSILON * m as f64 * s[0];
    assert!(full_rank || bitwise, "the structured path was taken where the dense path is rank deficient");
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
                panic!("structured solve gave up: kappa {kappa:.1e} delta {frac} * |p_gn| alpha0 {a0:e}; dense ({ad:e}, {id})");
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
    let mut outcomes = std::collections::BTreeMap::new();
    let mut worst = Worst::default();
    let mut worst_model = 0.0f64;
    let mut sizes = (usize::MAX, 0usize);
    for seed in 0..400u64 {
        let mut r = Rng(seed * 7919 + 1);
        let nb = r.int(1, 12);
        let ng = r.int(0, 12);
        let aug = r.u() < 0.6;
        let c = linear(seed, nb, 1, 16, ng, Special::None);
        let (fd, fs) = factors(&c, aug);
        let o = fs.outcome().unwrap();
        *outcomes.entry(format!("{o:?}")).or_insert(0usize) += 1;
        if o == Outcome::Structured {
            sizes = (sizes.0.min(c.n), sizes.1.max(c.n));
            subproblems(&c, &fd, &fs, false, &mut worst);
            worst_model = worst_model.max(models(&c, &fd, &fs));
        } else {
            subproblems(&c, &fd, &fs, true, &mut worst);
        }
    }
    println!("outcomes {outcomes:?}; n {sizes:?}; {worst:?} (fractions of the tolerances); model rel {worst_model:.1e}");
    assert!(outcomes.get("Structured").copied().unwrap_or(0) >= 300, "{outcomes:?}");
    assert!(worst_model < 1e-12, "{worst_model:e}");
}

#[test]
fn ill_conditioned_blocks() {
    let mut worst = Worst::default();
    let mut structured = 0;
    for &cond in &[1e3f64, 1e6, 1e9] {
        for seed in 0..40u64 {
            let mut r = Rng(seed + 1000);
            let ng = r.int(0, 8);
            let aug = seed % 2 == 0;
            let c = linear(seed + (cond.log10() as u64) * 100, r.int(2, 8), 2, 16, ng, Special::IllConditioned(cond));
            let (fd, fs) = factors(&c, aug);
            let st = fs.is_structured();
            structured += st as usize;
            subproblems(&c, &fd, &fs, !st, &mut worst);
        }
    }
    println!("ill-conditioned: {structured} of 120 structured; {worst:?}");
    assert!(structured >= 60);
}

#[test]
fn rank_deficient_block_falls_back() {
    for seed in 0..60u64 {
        let mut r = Rng(seed + 5000);
        let c = linear(seed + 5000, r.int(2, 8), 2, 12, r.int(0, 6), Special::RankDeficient);
        for aug in [false, true] {
            let (fd, fs) = factors(&c, aug);
            let o = fs.outcome().unwrap();
            assert!(matches!(o, Outcome::RankUncertain | Outcome::Singular), "seed {seed}: {o:?}");
            assert!(!fs.is_structured());
            // the dense decision: rank deficient
            let s = fd.s();
            assert!(s[s.len() - 1] <= f64::EPSILON * c.m as f64 * s[0], "seed {seed}: dense full rank {:e}", s[s.len() - 1] / s[0]);
            // the dense path decides: bit-identical (rank deficient: no Gauss-Newton step)
            let (m, n, k) = (c.m, c.n, fd.k());
            let (mut suf, mut w) = (vec![0.0; k], vec![0.0; k]);
            for delta in [1e-3, 0.1, 1.0, 10.0] {
                for a0 in [0.0, 0.1] {
                    let (mut pd, mut ps) = (vec![0.0; n], vec![0.0; n]);
                    let rd = solve_lsq_trust_region(n, m, &fd, delta, a0, &mut pd, &mut suf, &mut w).unwrap();
                    let rs = solve_lsq_trust_region(n, m, &fs, delta, a0, &mut ps, &mut suf, &mut w).unwrap();
                    assert_eq!((rd.0.to_bits(), rd.1), (rs.0.to_bits(), rs.1));
                    assert!(pd.iter().zip(&ps).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }
    }
}

#[test]
fn non_finite_jacobian_fails_as_dense() {
    use pkt_trf::factor::FactorError;
    for (seed, bad) in [(1u64, f64::NAN), (2, f64::INFINITY), (3, f64::NEG_INFINITY)] {
        let mut c = linear(seed, 4, 2, 8, 2, Special::None);
        // in a chunk of four and in the tail of a row
        for &pos in &[c.n * 3 + 1, c.n * 5 - 1] {
            let keep = c.j[pos];
            c.j[pos] = bad;
            for st in [Structure::Dense, Structure::Auto, Structure::Forced] {
                for aug in [false, true] {
                    let mut fac = AugFactor::with_structure(c.m, c.n, aug, st);
                    let dh = if aug { Some(&c.diag[..]) } else { None };
                    assert_eq!(fac.factor(&c.j, &c.d, dh, &c.f), Err(FactorError::NonFinite), "{st:?} aug {aug} pos {pos}");
                }
            }
            c.j[pos] = keep;
        }
    }
}

#[test]
fn block_with_zero_rows() {
    let mut seen = [0usize; 2];
    for seed in 0..60u64 {
        let mut r = Rng(seed + 9000);
        let c = linear(seed + 9000, r.int(2, 8), 2, 12, r.int(0, 6), Special::ZeroRows);
        let col = c.blocks[0][0];
        assert!((0..c.m).all(|i| c.j[i * c.n + col] == 0.0));
        let mut worst = Worst::default();
        // without the diagonal block the column is zero: structurally singular, dense path
        let (fd, fs) = factors(&c, false);
        assert_eq!(fs.outcome(), Some(Outcome::Singular), "seed {seed}");
        let _ = &fd;
        // with a positive diagonal entry the column is a 1 x 1 block of its diagonal row
        let mut c2 = c;
        c2.diag[col] = 0.25;
        let (fd, fs) = factors(&c2, true);
        let st = fs.is_structured();
        seen[st as usize] += 1;
        if st {
            let blk = fs.block().unwrap();
            let nb = blk.summary().0;
            assert!((0..nb).any(|i| blk.block_columns(i) == [col]), "seed {seed}: the zero column is its own block");
        }
        subproblems(&c2, &fd, &fs, !st, &mut worst);
    }
    println!("zero-row blocks: structured {} / dense {}", seen[1], seen[0]);
    assert!(seen[1] >= 30);
}

#[test]
fn whole_runs_match_dense() {
    let mut nstruct = 0usize;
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
            // SciPy's default tolerances: termination above the rounding floor (see `whole_runs_tight_tolerances`)
            let mut o = Options { structure: Structure::Dense, ..Options::default() };
            let d = least_squares(&mut mk(), &x0, &lb, &ub, &o).unwrap();
            o.structure = Structure::Forced;
            let st = least_squares(&mut mk(), &x0, &lb, &ub, &o).unwrap();
            assert_eq!(d.structured_factorizations, 0);
            nstruct += st.structured_factorizations;
            let tag = format!("seed {seed} bounded {bounded} n {n}");
            assert_eq!(d.status, st.status, "{tag}");
            assert_eq!((d.nfev, d.njev, d.iterations), (st.nfev, st.njev, st.iterations), "{tag}");
            assert_eq!(d.active_mask, st.active_mask, "{tag}");
            let dc = (st.cost - d.cost).abs() / d.cost.abs().max(1e-300);
            // x: |dx| <= 1e-10 |x| + 1e-12 per coordinate, as a fraction of that tolerance
            let dx = d.x.iter().zip(&st.x).map(|(a, b)| (a - b).abs() / (1e-10 * a.abs() + 1e-12)).fold(0.0, f64::max);
            assert!(dc <= 1e-10, "{tag}: cost {dc:e}");
            assert!(dx <= 1.0, "{tag}: x {dx:e} of the tolerance");
            worst = (worst.0.max(dc), worst.1.max(dx));
            runs += 1;
        }
    }
    println!("{runs} runs, {nstruct} structured factorisations; worst cost rel {:.1e}, x {:.1e} of its tolerance", worst.0, worst.1);
    assert!(nstruct > 0);
}

/// With tolerances at the rounding floor (1e-12: the last trial steps change the cost by ~1e-16 relative) the last
/// accept / reject decisions are decided by rounding, in each path differently; asserted: both succeed with the same
/// status class and the same optimum (cost within 1e-10 relative); printed: how many runs differ in nfev.
#[test]
fn whole_runs_tight_tolerances() {
    let (mut differ, mut runs, mut worst) = (0usize, 0usize, 0.0f64);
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
            let mut o = Options { ftol: 1e-12, xtol: 1e-12, gtol: 1e-12, structure: Structure::Dense, ..Options::default() };
            let d = least_squares(&mut mk(), &x0, &lb, &ub, &o).unwrap();
            o.structure = Structure::Forced;
            let st = least_squares(&mut mk(), &x0, &lb, &ub, &o).unwrap();
            let tag = format!("seed {seed} bounded {bounded} n {n}");
            assert!(d.status.success() && st.status.success(), "{tag}: {:?} {:?}", d.status, st.status);
            let dc = (st.cost - d.cost).abs() / d.cost.abs().max(1e-300);
            assert!(dc <= 1e-10, "{tag}: cost {dc:e}");
            worst = worst.max(dc);
            differ += ((d.nfev, d.njev, d.iterations) != (st.nfev, st.njev, st.iterations)) as usize;
            runs += 1;
        }
    }
    println!("tight tolerances: {runs} runs, {differ} with other counts; worst cost rel {worst:.1e}");
}

#[test]
#[ignore]
fn debug_whole_run() {
    let seed: u64 = std::env::var("SEED").unwrap().parse().unwrap();
    let bounded = std::env::var("BOUNDED").map(|v| v == "1").unwrap_or(true);
    let mut r = Rng(seed + 77);
    let nb = r.int(2, 10);
    let ng = r.int(0, 6);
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
    for st in [Structure::Dense, Structure::Forced] {
        let o = Options { ftol: 1e-12, xtol: 1e-12, gtol: 1e-12, structure: st, ..Options::default() };
        let sol = pkt_trf::least_squares_with_callback(&mut mk(), &x0, &lb, &ub, &o, &mut |it| {
            println!("{:?} it {} nfev {} cost {:.17e}", st, it.iteration, it.nfev, it.cost);
            false
        })
        .unwrap();
        println!("{:?}: {:?} nfev {} kinds {:?} struct {} dense {}", st, sol.status, sol.nfev, sol.step_kinds, sol.structured_factorizations, sol.dense_factorizations);
    }
}
