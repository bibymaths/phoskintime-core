//! Feasibility measurement (not part of the solver): faer's sparse QR (COLAMD column order) of the augmented,
//! scaled `J_aug = [J diag(d); diag(diag_h^½)]` of a dumped Jacobian, against the dense path's factorisation
//! (`AugFactor`: staircase QR + SVD of R). Same `d` and `diag_h` as `bench_factor`. One thread.
//!
//! cargo run --release -p pkt-trf --example bench_sparse_qr -- <a.jac> [reps]

use faer::sparse::{SparseColMat, Triplet};
use faer::sparse::linalg::solvers::{Qr, SymbolicQr};
use pkt_trf::common::solve_lsq_trust_region;
use pkt_trf::factor::AugFactor;
use pkt_trf::sparse::SparseFactor;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

fn read_jac(path: &str) -> (usize, usize, Vec<f64>, Vec<f64>) {
    let b = std::fs::read(path).expect("jacobian file");
    let u = |i: usize| u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap());
    let (m, n) = (u(0) as usize, u(1) as usize);
    let f = |i: usize| f64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap());
    let j: Vec<f64> = (0..m * n).map(|k| f(2 + k)).collect();
    let r: Vec<f64> = (0..m).map(|k| f(2 + m * n + k)).collect();
    (m, n, j, r)
}

fn time<F: FnMut()>(reps: usize, mut f: F) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    best
}

fn main() {
    faer::set_global_parallelism(faer::Par::Seq);
    let args: Vec<String> = std::env::args().collect();
    let (m, n, j, f) = read_jac(&args[1]);
    let reps: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(3);
    let mut g = vec![0.0; n];
    for i in 0..m {
        for k in 0..n {
            g[k] += j[i * n + k] * f[i];
        }
    }
    let mut r = Rng(7);
    let d: Vec<f64> = (0..n).map(|_| (0.1 + r.next().abs()).sqrt()).collect();
    let diag: Vec<f64> = g.iter().map(|v| v.abs()).collect();

    // dense path
    let mut fac = AugFactor::new(m, n, true);
    let t_dense = time(reps, || {
        fac.factor(&j, &d, Some(&diag), &f).unwrap();
    });

    // sparse: build J_aug (CSC from the exact nonzeros), symbolic (COLAMD) and numeric QR
    let build = || {
        let mut t = Vec::new();
        for i in 0..m {
            for k in 0..n {
                let v = j[i * n + k];
                if v != 0.0 {
                    t.push(Triplet::new(i, k, v * d[k]));
                }
            }
        }
        for k in 0..n {
            if diag[k] != 0.0 {
                t.push(Triplet::new(m + k, k, diag[k].sqrt()));
            }
        }
        SparseColMat::<usize, f64>::try_new_from_triplets(m + n, n, &t).unwrap()
    };
    let mut a = build();
    let t_build = time(reps, || {
        a = build();
    });
    let mut sym = None;
    let t_sym = time(reps, || {
        sym = Some(SymbolicQr::try_new(a.symbolic()).unwrap());
    });
    let sym = sym.unwrap();
    let mut qr = None;
    let t_num = time(reps, || {
        qr = Some(Qr::try_new_with_symbolic(sym.clone(), a.as_ref()).unwrap());
    });
    let nnz = a.compute_nnz();
    println!(
        "m {m} n {n} nnz(J_aug) {nnz} ({:.3}) | dense factor (QR + SVD of R) {t_dense:.3} s | sparse: build {t_build:.3} s, \
         symbolic {t_sym:.3} s, numeric {t_num:.3} s",
        nnz as f64 / ((m + n) * n) as f64
    );
    std::hint::black_box(qr);

    // the solver's sparse factor (QR, R by rows, Qᵀ f, the rank certificate) and its subproblem at radii below the
    // Gauss-Newton step, against the dense path's subproblem
    let mut sp = SparseFactor::new(m, n, true);
    let t_sp = time(reps, || {
        sp.factor(&j, &d, Some(&diag), &f);
    });
    let mut p = vec![0.0; n];
    let (mut suf, mut w) = (vec![0.0; n], vec![0.0; n]);
    solve_lsq_trust_region(n, m, &fac, f64::INFINITY, 0.0, &mut p, &mut suf, &mut w).unwrap();
    let gn = p.iter().map(|v| v * v).sum::<f64>().sqrt();
    for frac in [0.5, 0.05] {
        let a0 = sp.alpha_factorizations();
        let mut res = None;
        let t_solve = time(reps, || {
            res = sp.solve_lsq_trust_region(frac * gn, 0.0, &mut p);
        });
        let per = (sp.alpha_factorizations() - a0) / reps;
        let t_dense = time(reps, || {
            solve_lsq_trust_region(n, m, &fac, frac * gn, 0.0, &mut p, &mut suf, &mut w).unwrap();
        });
        println!("  radius {frac} |p_gn|: sparse subproblem {t_solve:.3} s ({per} QRs of [R; sqrt(a) I], {res:?}), dense {t_dense:.4} s");
    }
    println!("  sparse factor (QR, R, Q^T f, rank certificate) {t_sp:.3} s; bounds {:?}", sp.bounds);
}
