//! The batched one-sided Jacobi SVD ([`pkt_trf::jacobi`]): a matrix's result is bit for bit the same alone and in any
//! lane of a batch with other matrices (larger, needing more sweeps); the AVX2 + FMA kernel equals the portable one
//! with fused multiply-adds bit for bit (on a CPU without them the dispatching kernel is the portable one); the
//! build's portable kernel is close; and the decomposition is accurate (reconstruction, orthogonality, singular
//! values against faer's SVD).

use faer::Mat;
use pkt_trf::jacobi::{svd_batch, Svd, LANES};

struct Rng(u64);
impl Rng {
    fn s(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
        2.0 * ((z >> 11) as f64 / (1u64 << 53) as f64) - 1.0
    }
}

/// Row-major `b x b`: upper triangular (as the blocks' R), optionally graded by columns (`10^(-grade * c / b)`),
/// or diagonal (orthogonal columns: no rotation at all).
fn matrix(r: &mut Rng, b: usize, upper: bool, grade: f64, diagonal: bool) -> Vec<f64> {
    let mut m = vec![0.0; b * b];
    for i in 0..b {
        for c in 0..b {
            if diagonal && i != c || upper && c < i {
                continue;
            }
            let g = if b > 1 { 10f64.powf(-grade * c as f64 / (b - 1) as f64) } else { 1.0 };
            m[i * b + c] = r.s() * g + if i == c { 0.5 } else { 0.0 };
        }
    }
    m
}

fn bits(s: &Svd) -> (Vec<u64>, Vec<u64>, Vec<u64>, u32) {
    let f = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    (f(&s.s), f(&s.u), f(&s.v), s.sweeps)
}

#[test]
fn batched_equals_alone_bit_for_bit() {
    let mut r = Rng(3);
    let mut extra_sweeps_seen = 0;
    for case in 0..300 {
        let b = 1 + case % 16;
        let m = matrix(&mut r, b, case % 3 != 0, if case % 4 == 0 { 8.0 } else { 0.0 }, case % 11 == 0);
        let alone = svd_batch(&[&m], None);
        assert!(alone[0].sweeps > 0, "converged");
        // neighbours: larger and ill-conditioned (more sweeps), a diagonal one (one sweep), an empty one
        let big = matrix(&mut r, 16, false, 12.0, false);
        let mid = matrix(&mut r, (b + 3).min(16), true, 6.0, false);
        let diag = matrix(&mut r, b.max(2), false, 0.0, true);
        let empty: Vec<f64> = Vec::new();
        for lane in 0..LANES {
            let mut mats: Vec<&[f64]> = vec![&big, &mid, &diag, &empty];
            mats[lane] = &m;
            let batch = svd_batch(&mats, None);
            assert_eq!(bits(&batch[lane]), bits(&alone[0]), "case {case} (b {b}) in lane {lane}");
            let most = batch.iter().map(|s| s.sweeps).max().unwrap();
            if most > batch[lane].sweeps {
                extra_sweeps_seen += 1;
            }
        }
    }
    println!("{extra_sweeps_seen} batches in which a neighbour needed more sweeps");
    assert!(extra_sweeps_seen > 500);
}

#[test]
fn simd_equals_fused_portable_bit_for_bit() {
    println!("kernels: {}", pkt_trf::kernels::isa_name());
    let fused = pkt_trf::kernels::has_avx2_fma();
    let mut r = Rng(5);
    for case in 0..200 {
        let mats: Vec<Vec<f64>> =
            (0..LANES).map(|l| matrix(&mut r, 1 + (case + 5 * l) % 16, l % 2 == 0, (case % 5) as f64 * 3.0, false)).collect();
        let refs: Vec<&[f64]> = mats.iter().map(|m| &m[..]).collect();
        let a = svd_batch(&refs, None);
        let p = svd_batch(&refs, Some(fused));
        for l in 0..LANES {
            assert_eq!(bits(&a[l]), bits(&p[l]), "case {case} lane {l}");
        }
    }
}

/// Reconstruction `‖A - U Σ Vᵀ‖_F / ‖A‖_F`, column-wise `max_j ‖(A - U Σ Vᵀ) e_j‖ / ‖A e_j‖` (high relative
/// accuracy on graded columns), and the orthogonality of `U` and `V`.
fn errors(a: &[f64], b: usize, s: &Svd) -> (f64, f64, f64) {
    let (mut num, mut den, mut col_worst, mut orth) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for c in 0..b {
        let (mut cn, mut cd) = (0.0, 0.0);
        for i in 0..b {
            let mut v = 0.0;
            for j in 0..b {
                v += s.u[j * b + i] * s.s[j] * s.v[j * b + c];
            }
            let e = a[i * b + c] - v;
            cn += e * e;
            cd += a[i * b + c] * a[i * b + c];
        }
        num += cn;
        den += cd;
        if cd > 0.0 {
            col_worst = col_worst.max((cn / cd).sqrt());
        }
    }
    for x in [&s.u, &s.v] {
        for p in 0..b {
            for q in 0..b {
                let d: f64 = (0..b).map(|i| x[p * b + i] * x[q * b + i]).sum();
                orth = orth.max((d - if p == q { 1.0 } else { 0.0 }).abs());
            }
        }
    }
    ((num / den).sqrt(), col_worst, orth)
}

#[test]
fn accurate_decomposition() {
    let mut r = Rng(9);
    let (mut worst_rec, mut worst_col, mut worst_orth, mut worst_s) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut worst_port_s, mut sweeps_max) = (0.0f64, 0u32);
    for case in 0..400 {
        let b = 1 + case % 16;
        let grade = [0.0, 4.0, 10.0][case % 3];
        let a = matrix(&mut r, b, case % 2 == 0, grade, false);
        let s = &svd_batch(&[&a], None)[0];
        let sp = &svd_batch(&[&a], Some(false))[0];
        sweeps_max = sweeps_max.max(s.sweeps);
        let (rec, col, orth) = errors(&a, b, s);
        worst_rec = worst_rec.max(rec);
        worst_col = worst_col.max(col);
        worst_orth = worst_orth.max(orth);
        // singular values against faer's (sorted) relative to s_max: faer's SVD is backward stable, accurate to
        // about eps s_max, not relatively for the small values of an ill-conditioned matrix (nor is the portable
        // kernel's rounding against the fused one's); the relative accuracy on graded columns is the column-wise
        // reconstruction above
        let fm = Mat::from_fn(b, b, |i, c| a[i * b + c]);
        let fs = fm.singular_values().unwrap();
        let mut ours = s.s.clone();
        ours.sort_by(|x, y| y.partial_cmp(x).unwrap());
        let mut port = sp.s.clone();
        port.sort_by(|x, y| y.partial_cmp(x).unwrap());
        for i in 0..b {
            worst_s = worst_s.max((ours[i] - fs[i]).abs() / fs[0]);
            worst_port_s = worst_port_s.max((port[i] - ours[i]).abs() / ours[0]);
        }
    }
    println!(
        "reconstruction {worst_rec:.1e}, column-wise {worst_col:.1e}, orthogonality {worst_orth:.1e}, \
         singular values vs faer {worst_s:.1e} of s_max, portable vs dispatch {worst_port_s:.1e} of s_max, sweeps <= {sweeps_max}"
    );
    assert!(worst_rec < 1e-14 && worst_col < 1e-13 && worst_orth < 1e-13, "{worst_rec:e} {worst_col:e} {worst_orth:e}");
    assert!(worst_s < 1e-13, "{worst_s:e}");
    assert!(worst_port_s < 1e-13, "{worst_port_s:e}");
}
