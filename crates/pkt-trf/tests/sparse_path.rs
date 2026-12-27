//! The sparse factorisation's trust-region subproblem against the dense path's (SVD) on invented sparse problems.

use pkt_trf::common::solve_lsq_trust_region;
use pkt_trf::factor::AugFactor;
use pkt_trf::sparse::{SparseFactor, SparseOutcome};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

struct Case {
    m: usize,
    n: usize,
    j: Vec<f64>,
    d: Vec<f64>,
    diag: Vec<f64>,
    f: Vec<f64>,
}

fn case(seed: u64, m: usize, n: usize, density: f64, zero_diag: f64) -> Case {
    let mut r = Rng(seed);
    let mut j = vec![0.0; m * n];
    for i in 0..m {
        for k in 0..n {
            if r.next().abs() < density {
                j[i * n + k] = r.next() * 10f64.powf(2.0 * r.next());
            }
        }
        // every row has an entry
        let k = (i * 7) % n;
        if j[i * n + k] == 0.0 {
            j[i * n + k] = 1.0 + r.next().abs();
        }
    }
    let d: Vec<f64> = (0..n).map(|_| 0.2 + r.next().abs()).collect();
    let diag: Vec<f64> = (0..n).map(|_| if r.next().abs() < zero_diag { 0.0 } else { r.next().abs() * 0.5 }).collect();
    let f: Vec<f64> = (0..m).map(|_| r.next()).collect();
    Case { m, n, j, d, diag, f }
}

fn rel(a: &[f64], b: &[f64]) -> f64 {
    let s = b.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt() / s
}

#[test]
fn sparse_subproblem_matches_dense() {
    let mut compared = 0;
    for seed in 1..=40u64 {
        let (m, n) = (30 + (seed as usize % 5) * 20, 10 + (seed as usize % 7) * 5);
        let c = case(seed, m, n, 0.15, 0.3);
        for augmented in [true, false] {
            let diag = if augmented { Some(&c.diag[..]) } else { None };
            let mut dense = AugFactor::new(c.m, c.n, augmented);
            dense.factor(&c.j, &c.d, diag, &c.f).unwrap();
            let mut sp = SparseFactor::new(c.m, c.n, augmented);
            let out = sp.factor(&c.j, &c.d, diag, &c.f);
            if c.m < c.n {
                assert_eq!(out, SparseOutcome::NotFullRank);
                continue;
            }
            assert_eq!(out, SparseOutcome::Factored, "seed {seed} aug {augmented}: bounds {:?}", sp.bounds);
            let k = dense.k();
            let (mut suf, mut w) = (vec![0.0; k], vec![0.0; k]);
            // the Gauss-Newton norm, then radii inside and outside it
            let (mut p_d, mut p_s) = (vec![0.0; c.n], vec![0.0; c.n]);
            solve_lsq_trust_region(c.n, c.m, &dense, 1e300, 0.0, &mut p_d, &mut suf, &mut w).unwrap();
            let gn = p_d.iter().map(|v| v * v).sum::<f64>().sqrt();
            for (t, &frac) in [2.0, 0.9, 0.5, 0.1, 1e-3].iter().enumerate() {
                let delta = gn * frac;
                let alpha0 = if t % 2 == 0 { 0.0 } else { 1e-3 };
                let (a_d, it_d) = solve_lsq_trust_region(c.n, c.m, &dense, delta, alpha0, &mut p_d, &mut suf, &mut w).unwrap();
                let (a_s, it_s) = sp.solve_lsq_trust_region(delta, alpha0, &mut p_s).unwrap();
                let e = rel(&p_s, &p_d);
                assert!(e < 1e-9, "seed {seed} aug {augmented} frac {frac}: step rel {e:e}");
                assert_eq!(it_s, it_d, "seed {seed} aug {augmented} frac {frac}: iterations");
                let ea = if a_d == 0.0 { a_s.abs() } else { ((a_s - a_d) / a_d).abs() };
                assert!(ea < 1e-8, "seed {seed} aug {augmented} frac {frac}: alpha {a_s:e} vs {a_d:e}");
                let (q_d, q_s) = (dense.model_sq(&p_d), sp.model_sq(&p_d));
                assert!(((q_s - q_d) / q_d).abs() < 1e-11, "model_sq {q_s:e} vs {q_d:e}");
                compared += 1;
            }
        }
    }
    assert!(compared >= 200, "compared {compared}");
}

#[test]
fn sparse_refuses_rank_deficient() {
    // a zero column without a diagonal entry: structurally rank deficient
    let mut c = case(3, 40, 12, 0.2, 0.0);
    for i in 0..c.m {
        c.j[i * c.n + 5] = 0.0;
    }
    c.diag[5] = 0.0;
    let mut sp = SparseFactor::new(c.m, c.n, true);
    assert_ne!(sp.factor(&c.j, &c.d, Some(&c.diag), &c.f), SparseOutcome::Factored);
    // two equal columns: numerically rank deficient
    let mut c = case(4, 40, 12, 0.2, 1.0);
    for i in 0..c.m {
        c.j[i * c.n + 3] = c.j[i * c.n + 2];
    }
    c.d[3] = c.d[2];
    let mut sp = SparseFactor::new(c.m, c.n, true);
    assert_ne!(sp.factor(&c.j, &c.d, Some(&c.diag), &c.f), SparseOutcome::Factored);
}
