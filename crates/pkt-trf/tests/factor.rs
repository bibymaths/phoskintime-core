//! The factorisation (`AugFactor`) against faer's thin SVD of the explicit `J_aug` on invented matrices: singular
//! values, singular vectors (up to the sign of each pair), `uf = Uᵀ f_aug`, the trust-region steps built from them,
//! and the quadratic model `‖R p‖² = ‖J_aug p‖²`.

use faer::Mat;
use pkt_trf::factor::AugFactor;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        // splitmix64 -> uniform [-1, 1)
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
        2.0 * ((z >> 11) as f64 / (1u64 << 53) as f64) - 1.0
    }
}

/// The explicit augmented matrix (row-major) and right-hand side.
fn augment(j: &[f64], m: usize, n: usize, d: &[f64], diag: Option<&[f64]>, f: &[f64]) -> (Mat<f64>, Vec<f64>) {
    let rows = m + if diag.is_some() { n } else { 0 };
    let a = Mat::from_fn(rows, n, |i, k| {
        if i < m {
            j[i * n + k] * d[k]
        } else if i - m == k {
            diag.unwrap()[k].sqrt()
        } else {
            0.0
        }
    });
    let mut fa = f.to_vec();
    fa.resize(rows, 0.0);
    (a, fa)
}

/// Reference: faer's thin SVD of the explicit matrix -> (s, V columns, uf).
fn reference(a: &Mat<f64>, fa: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>, Vec<f64>) {
    let svd = a.thin_svd().expect("svd");
    let k = a.nrows().min(a.ncols());
    let s: Vec<f64> = (0..k).map(|i| svd.S()[i]).collect();
    let v: Vec<Vec<f64>> = (0..k).map(|i| (0..a.ncols()).map(|r| svd.V()[(r, i)]).collect()).collect();
    let uf: Vec<f64> = (0..k).map(|i| (0..a.nrows()).map(|r| svd.U()[(r, i)] * fa[r]).sum()).collect();
    (s, v, uf)
}

/// The step `-Σ s_i uf_i / (s_i² + alpha) v_i` (alpha = 0: the Gauss-Newton step `-Σ uf_i / s_i v_i`).
fn step(s: &[f64], v: &[Vec<f64>], uf: &[f64], alpha: f64) -> Vec<f64> {
    let n = v[0].len();
    let mut p = vec![0.0; n];
    for i in 0..s.len() {
        let c = if alpha == 0.0 { uf[i] / s[i] } else { s[i] * uf[i] / (s[i] * s[i] + alpha) };
        for r in 0..n {
            p[r] -= c * v[i][r];
        }
    }
    p
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn rel_diff(a: &[f64], b: &[f64]) -> f64 {
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    norm(&d) / norm(b).max(f64::MIN_POSITIVE)
}

struct Check {
    s_rel: f64,
    s_abs_over_s0: f64,
    v_err: f64,
    uf_err: f64,
    steps: Vec<f64>,
    model: f64,
}

fn check(j: &[f64], m: usize, n: usize, d: &[f64], diag: Option<&[f64]>, f: &[f64]) -> Check {
    let mut fac = AugFactor::new(m, n, diag.is_some());
    fac.factor(j, d, diag, f).expect("factor");
    let (a, fa) = augment(j, m, n, d, diag, f);
    let (s_ref, v_ref, uf_ref) = reference(&a, &fa);
    let k = fac.k();
    assert_eq!(k, s_ref.len());
    let s = fac.s().to_vec();
    assert!(s.windows(2).all(|w| w[0] >= w[1]), "singular values not sorted: {s:?}");
    let s0 = s_ref[0];
    let mut s_rel = 0.0f64;
    let mut s_abs = 0.0f64;
    for i in 0..k {
        s_abs = s_abs.max((s[i] - s_ref[i]).abs() / s0);
        if s_ref[i] > 0.0 {
            s_rel = s_rel.max((s[i] - s_ref[i]).abs() / s_ref[i]);
        }
    }
    // singular vectors up to the sign of each (u, v) pair: compare uf_i v_i and v_i v_iᵀ-aligned columns, for the
    // singular values separated from their neighbours
    let (mut v_err, mut uf_err) = (0.0f64, 0.0f64);
    let fnorm = norm(&fa);
    for i in 0..k {
        let gap = (0..k).filter(|&q| q != i).map(|q| (s_ref[q] - s_ref[i]).abs()).fold(f64::INFINITY, f64::min);
        if s_ref[i] == 0.0 || gap < 1e-3 * s0 {
            continue;
        }
        let vi = fac.v_col(i);
        let dotv: f64 = vi.iter().zip(&v_ref[i]).map(|(a, b)| a * b).sum();
        let sg = dotv.signum();
        let e: Vec<f64> = vi.iter().zip(&v_ref[i]).map(|(a, b)| a - sg * b).collect();
        v_err = v_err.max(norm(&e));
        uf_err = uf_err.max((fac.uf()[i] - sg * uf_ref[i]).abs() / fnorm);
    }
    // the trust-region steps (basis invariant)
    let vcols: Vec<Vec<f64>> = (0..k).map(|i| fac.v_col(i).to_vec()).collect();
    let mut steps = Vec::new();
    let full_rank = s_ref[k - 1] > 1e-12 * s0;
    let alphas: &[f64] = if full_rank { &[0.0, 1e-6, 1e-2, 1.0] } else { &[1e-6, 1e-2, 1.0] };
    for &al in alphas {
        let al = if al == 0.0 { 0.0 } else { al * s0 * s0 };
        steps.push(rel_diff(&step(&s, &vcols, fac.uf(), al), &step(&s_ref, &v_ref, &uf_ref, al)));
    }
    // quadratic model
    let mut r = Rng(5);
    let p: Vec<f64> = (0..n).map(|_| r.next()).collect();
    let ap: Vec<f64> = (0..a.nrows()).map(|i| (0..n).map(|k| a[(i, k)] * p[k]).sum()).collect();
    let direct: f64 = ap.iter().map(|v| v * v).sum();
    let model = (fac.model_sq(&p) - direct).abs() / direct;
    Check { s_rel, s_abs_over_s0: s_abs, v_err, uf_err, steps, model }
}

fn dense(m: usize, n: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut r = Rng(seed);
    let j: Vec<f64> = (0..m * n).map(|_| r.next()).collect();
    let d: Vec<f64> = (0..n).map(|_| 0.5 + r.next().abs()).collect();
    let diag: Vec<f64> = (0..n).map(|i| if i % 5 == 0 { 0.0 } else { r.next().abs() }).collect();
    let f: Vec<f64> = (0..m).map(|_| r.next()).collect();
    (j, d, diag, f)
}

/// A Jacobian shaped like a fit's: per-site blocks of rows that reach a few local parameters plus a few shared
/// ones, one prior row per parameter, rows shuffled, exact zeros elsewhere.
fn structured(n_sites: usize, rows_per_site: usize, local: usize, shared: usize, seed: u64) -> (Vec<f64>, usize, usize) {
    let mut r = Rng(seed);
    let n = n_sites * local + shared;
    let m_data = n_sites * rows_per_site;
    let m = m_data + n;
    let mut j = vec![0.0; m * n];
    let mut order: Vec<usize> = (0..m).collect();
    // shuffle rows
    for i in (1..m).rev() {
        let k = ((r.next().abs() * (i + 1) as f64) as usize).min(i);
        order.swap(i, k);
    }
    for site in 0..n_sites {
        for q in 0..rows_per_site {
            let row = order[site * rows_per_site + q];
            for l in 0..local {
                j[row * n + site * local + l] = r.next();
            }
            for s in 0..shared {
                if (site + s) % 3 == 0 {
                    j[row * n + n_sites * local + s] = 0.1 * r.next();
                }
            }
        }
    }
    for k in 0..n {
        let row = order[m_data + k];
        j[row * n + k] = 1.0 + r.next().abs();
    }
    (j, m, n)
}

#[test]
fn dense_well_conditioned() {
    for &(m, n, aug) in &[(40usize, 7usize, true), (271, 61, true), (100, 20, false), (13, 13, true), (5, 9, false), (5, 9, true)] {
        let (j, d, diag, f) = dense(m, n, (m * 31 + n) as u64);
        let c = check(&j, m, n, &d, if aug { Some(&diag) } else { None }, &f);
        println!(
            "{m} x {n} aug {aug}: s rel {:.1e} V {:.1e} uf {:.1e} steps {:?} model {:.1e}",
            c.s_rel, c.v_err, c.uf_err, c.steps, c.model
        );
        if m >= n || aug {
            assert!(c.s_rel < 1e-12, "s rel {}", c.s_rel);
        } else {
            assert!(c.s_abs_over_s0 < 1e-13);
        }
        assert!(c.v_err < 1e-10 && c.uf_err < 1e-12, "V {} uf {}", c.v_err, c.uf_err);
        assert!(c.steps.iter().all(|&e| e < 1e-10), "steps {:?}", c.steps);
        assert!(c.model < 1e-12);
    }
}

#[test]
fn ill_conditioned() {
    // J = Q1 diag(sigma) Q2ᵀ with singular values from 1 down to 1e-8 / 1e-12 (no diagonal block: it would
    // regularise them)
    for &cond in &[1e8f64, 1e12] {
        let (m, n) = (60usize, 12usize);
        let mut r = Rng(cond as u64);
        let q1 = Mat::from_fn(m, n, |_, _| r.next()).qr().compute_thin_Q();
        let q2 = Mat::from_fn(n, n, |_, _| r.next()).qr().compute_thin_Q();
        let sig: Vec<f64> = (0..n).map(|i| cond.powf(-(i as f64) / (n - 1) as f64)).collect();
        let jm = Mat::from_fn(m, n, |i, k| (0..n).map(|q| q1[(i, q)] * sig[q] * q2[(k, q)]).sum::<f64>());
        let j: Vec<f64> = (0..m * n).map(|t| jm[(t / n, t % n)]).collect();
        let d = vec![1.0; n];
        let f: Vec<f64> = (0..m).map(|_| r.next()).collect();
        let c = check(&j, m, n, &d, None, &f);
        println!(
            "cond {cond:.0e}: s rel {:.1e} |ds|/s0 {:.1e} V {:.1e} uf {:.1e} steps {:?}",
            c.s_rel, c.s_abs_over_s0, c.v_err, c.uf_err, c.steps
        );
        // backward-stable bounds: absolute error of s ~ eps s0; the regularised steps (alpha >= 1e-6 s0²) are
        // conditioned by s0² / alpha
        assert!(c.s_abs_over_s0 < 1e-14, "|ds|/s0 {}", c.s_abs_over_s0);
        assert!(c.steps[1..].iter().all(|&e| e < 1e-8), "steps {:?}", c.steps);
    }
}

#[test]
fn structured_with_exact_zeros() {
    for &(sites, rows, local, shared) in &[(8usize, 12usize, 3usize, 4usize), (20, 6, 2, 5), (3, 40, 5, 0)] {
        let (j, m, n) = structured(sites, rows, local, shared, (sites * 7 + rows) as u64);
        let mut r = Rng(99);
        let d: Vec<f64> = (0..n).map(|_| 0.5 + r.next().abs()).collect();
        let diag: Vec<f64> = (0..n).map(|i| if i % 4 == 1 { 0.0 } else { r.next().abs() }).collect();
        let f: Vec<f64> = (0..m).map(|_| r.next()).collect();
        for aug in [true, false] {
            let c = check(&j, m, n, &d, if aug { Some(&diag) } else { None }, &f);
            let mut fac = AugFactor::new(m, n, aug);
            fac.factor(&j, &d, if aug { Some(&diag) } else { None }, &f).unwrap();
            let dense_fmas = (0..n.min(m)).map(|k| 2 * (n - k) as u64 * (m - k) as u64).sum::<u64>();
            println!(
                "structured {m} x {n} aug {aug}: s rel {:.1e} V {:.1e} uf {:.1e} steps {:?}; reflector multiply-adds {} (dense QR of J {})",
                c.s_rel, c.v_err, c.uf_err, c.steps, fac.qr_flops, dense_fmas
            );
            assert!(c.s_rel < 1e-12 && c.v_err < 1e-10 && c.uf_err < 1e-12, "s {} V {} uf {}", c.s_rel, c.v_err, c.uf_err);
            assert!(c.steps.iter().all(|&e| e < 1e-10), "steps {:?}", c.steps);
        }
    }
}

#[test]
fn zero_rows_and_columns() {
    let (m, n) = (30usize, 6usize);
    let (mut j, d, mut diag, f) = dense(m, n, 3);
    for i in [0usize, 7, 29] {
        for k in 0..n {
            j[i * n + k] = 0.0;
        }
    }
    for i in 0..m {
        j[i * n + 2] = 0.0; // a parameter that reaches no residual
    }
    diag[2] = 0.0;
    let mut fac = AugFactor::new(m, n, true);
    fac.factor(&j, &d, Some(&diag), &f).unwrap();
    assert_eq!(fac.rows(), m - 3 + n - diag.iter().filter(|&&v| v == 0.0).count());
    let s = fac.s();
    assert!(s[n - 1] <= 1e-14 * s[0], "the zero column gives a zero singular value: {s:?}");
    let (a, fa) = augment(&j, m, n, &d, Some(&diag), &f);
    let (s_ref, _, _) = reference(&a, &fa);
    for i in 0..n - 1 {
        assert!((s[i] - s_ref[i]).abs() < 1e-12 * s_ref[i]);
    }
}

#[test]
fn rejects_non_finite() {
    let (m, n) = (8usize, 3usize);
    let (mut j, d, diag, f) = dense(m, n, 4);
    j[5] = f64::NAN;
    let mut fac = AugFactor::new(m, n, true);
    assert_eq!(fac.factor(&j, &d, Some(&diag), &f), Err(pkt_trf::factor::FactorError::NonFinite));
}
