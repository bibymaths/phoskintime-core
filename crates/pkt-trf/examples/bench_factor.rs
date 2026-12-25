//! Timing of the TRF factorisation: `AugFactor::factor` (staircase QR of J_aug applied to f_aug, then faer's SVD of
//! the n x n triangle, `uf = U_Rᵀ (Qᵀ f_aug)[..n]`) against faer's thin SVD of the explicit (m + n) x n J_aug with
//! `uf = Uᵀ f_aug` (what a dense SVD-based TRF does per outer iteration). Median of `--reps` repetitions after a
//! warm-up, one thread. Shapes: dense random m x n (`--shape m,n`, repeatable; default 271,61 and 608,132) and
//! Jacobians read from files (`--jac path`, little-endian: u64 m, u64 n, then m*n f64 row-major, then m f64
//! residuals). Prints one JSON line per case.
//!
//! cargo run --release -p pkt-trf --example bench_factor -- --reps 200

use faer::Mat;
use pkt_trf::factor::AugFactor;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
        2.0 * ((z >> 11) as f64 / (1u64 << 53) as f64) - 1.0
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn time<F: FnMut()>(reps: usize, mut f: F) -> (f64, f64) {
    for _ in 0..reps.div_ceil(10).max(3) {
        f();
    }
    let mut t = Vec::with_capacity(reps);
    for _ in 0..reps {
        let s = Instant::now();
        f();
        t.push(s.elapsed().as_secs_f64());
    }
    let min = t.iter().cloned().fold(f64::INFINITY, f64::min);
    (median(t), min)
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

fn bench(label: &str, m: usize, n: usize, j: &[f64], f: &[f64], reps: usize) {
    // scaling and diagonal as in a bounded TRF iteration: d = v^0.5, diag_h = g dv (g = Jᵀ f, every bound finite)
    let mut g = vec![0.0; n];
    for i in 0..m {
        for k in 0..n {
            g[k] += j[i * n + k] * f[i];
        }
    }
    let mut r = Rng(7);
    let d: Vec<f64> = (0..n).map(|_| (0.1 + r.next().abs()).sqrt()).collect();
    let diag: Vec<f64> = g.iter().map(|v| v.abs()).collect();
    let zeros = j.iter().filter(|v| **v == 0.0).count() as f64 / (m * n) as f64;

    // faer thin SVD of the explicit J_aug, uf = Uᵀ f_aug
    let rows = m + n;
    let mut fa = f.to_vec();
    fa.resize(rows, 0.0);
    let mut uf_ref = vec![0.0; n];
    let mut s_ref = vec![0.0; n];
    let (t_faer, t_faer_min) = time(reps, || {
        let a = Mat::from_fn(rows, n, |i, k| if i < m { j[i * n + k] * d[k] } else if i - m == k { diag[k].sqrt() } else { 0.0 });
        let svd = a.thin_svd().unwrap();
        for i in 0..n {
            s_ref[i] = svd.S()[i];
            uf_ref[i] = svd.U().col(i).iter().zip(&fa).map(|(u, v)| u * v).sum();
        }
    });

    let mut fac = AugFactor::new(m, n, true);
    let (t_ours, t_ours_min) = time(reps, || {
        fac.factor(j, &d, Some(&diag), f).unwrap();
    });
    let s_err = fac.s().iter().zip(&s_ref).map(|(a, b)| (a - b).abs() / s_ref[0]).fold(0.0, f64::max);
    let qr_fmas = fac.qr_flops;
    let rows_used = fac.rows();

    // the SVD of R alone (faer, with U and V), to split our time
    let rm = Mat::from_fn(n, n, |i, k| fac.r_row(i)[k]);
    let (t_svd_r, _) = time(reps, || {
        let svd = rm.thin_svd().unwrap();
        std::hint::black_box(svd.S()[0]);
    });

    // portable kernels
    pkt_trf::kernels::force_portable(true);
    let mut fac2 = AugFactor::new(m, n, true);
    let (t_port, _) = time(reps, || {
        fac2.factor(j, &d, Some(&diag), f).unwrap();
    });
    pkt_trf::kernels::force_portable(false);

    let dense_fmas: u64 = (0..n).map(|k| 2 * (n - k) as u64 * (rows - k) as u64).sum();
    println!(
        "{{\"case\": \"{label}\", \"m\": {m}, \"n\": {n}, \"j_aug\": \"{rows} x {n}\", \"exact_zero_fraction\": {zeros:.4}, \
         \"reps\": {reps}, \"kernels\": \"{}\", \
         \"faer_thin_svd_ms\": {:.4}, \"faer_thin_svd_min_ms\": {:.4}, \"ours_ms\": {:.4}, \"ours_min_ms\": {:.4}, \
         \"ours_portable_ms\": {:.4}, \"svd_of_r_ms\": {:.4}, \"speedup\": {:.2}, \"rows_after_dropping_zero_rows\": {rows_used}, \
         \"reflector_fmas\": {qr_fmas}, \"dense_qr_fmas\": {dense_fmas}, \"max_abs_ds_over_s0\": {s_err:.2e}}}",
        pkt_trf::kernels::isa_name(),
        t_faer * 1e3,
        t_faer_min * 1e3,
        t_ours * 1e3,
        t_ours_min * 1e3,
        t_port * 1e3,
        t_svd_r * 1e3,
        t_faer / t_ours
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let reps: usize = get("--reps").map(|s| s.parse().unwrap()).unwrap_or(200);
    let mut shapes: Vec<(usize, usize)> = Vec::new();
    let mut jacs: Vec<String> = Vec::new();
    for (i, a) in args.iter().enumerate() {
        if a == "--shape" {
            let v: Vec<usize> = args[i + 1].split(',').map(|s| s.parse().unwrap()).collect();
            shapes.push((v[0], v[1]));
        }
        if a == "--jac" {
            jacs.push(args[i + 1].clone());
        }
    }
    if shapes.is_empty() && jacs.is_empty() {
        shapes = vec![(271, 61), (608, 132)];
    }
    for (m, n) in shapes {
        let mut r = Rng((m * 1000 + n) as u64);
        let j: Vec<f64> = (0..m * n).map(|_| r.next()).collect();
        let f: Vec<f64> = (0..m).map(|_| r.next()).collect();
        bench(&format!("dense random {m} x {n}"), m, n, &j, &f, reps);
    }
    for p in jacs {
        let (m, n, j, f) = read_jac(&p);
        let name = std::path::Path::new(&p).file_name().unwrap().to_string_lossy().to_string();
        bench(&format!("jacobian {name}"), m, n, &j, &f, reps);
    }
}
