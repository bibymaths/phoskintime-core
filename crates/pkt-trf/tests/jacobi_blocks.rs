//! The batched Jacobi SVD for every size `1..=MAX_BLOCK` and every batch fill (1 to 4 matrices): batched = alone and
//! AVX2 + FMA = fused portable, bit for bit, and the accuracy bounds of `tests/jacobi.rs`.

use pkt_trf::block::MAX_BLOCK;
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

/// Row-major upper triangular `b x b` (a block's R), columns graded down to `10^-grade`.
fn triangle(r: &mut Rng, b: usize, grade: f64) -> Vec<f64> {
    let mut m = vec![0.0; b * b];
    for i in 0..b {
        for c in i..b {
            let g = if b > 1 { 10f64.powf(-grade * c as f64 / (b - 1) as f64) } else { 1.0 };
            m[i * b + c] = r.s() * g + if i == c { 0.5 * g } else { 0.0 };
        }
    }
    m
}

fn bits(s: &Svd) -> (Vec<u64>, Vec<u64>, Vec<u64>, u32) {
    let f = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    (f(&s.s), f(&s.u), f(&s.v), s.sweeps)
}

/// `(max_c ‖(A - U Σ Vᵀ) e_c‖ / ‖A e_c‖, max |UᵀU - I|, |VᵀV - I|)`.
fn errors(a: &[f64], b: usize, s: &Svd) -> (f64, f64) {
    let (mut col, mut orth) = (0.0f64, 0.0f64);
    for c in 0..b {
        let (mut num, mut den) = (0.0, 0.0);
        for i in 0..b {
            let v: f64 = (0..b).map(|j| s.u[j * b + i] * s.s[j] * s.v[j * b + c]).sum();
            num += (a[i * b + c] - v).powi(2);
            den += a[i * b + c].powi(2);
        }
        col = col.max((num / den).sqrt());
    }
    for x in [&s.u, &s.v] {
        for p in 0..b {
            for q in p..b {
                let d: f64 = (0..b).map(|i| x[p * b + i] * x[q * b + i]).sum();
                orth = orth.max((d - if p == q { 1.0 } else { 0.0 }).abs());
            }
        }
    }
    (col, orth)
}

#[test]
fn every_size_and_batch_fill_bit_for_bit() {
    let fused = pkt_trf::kernels::has_avx2_fma();
    println!("kernels: {}", pkt_trf::kernels::isa_name());
    let mut r = Rng(11);
    let (mut worst_col, mut worst_orth, mut sweeps, mut batches) = (0.0f64, 0.0f64, 0u32, 0);
    for b in 1..=MAX_BLOCK {
        let fill = 1 + b % LANES;
        // the size under test first, then neighbours: up to MAX_BLOCK wide, and much smaller ones
        let sizes = [b, MAX_BLOCK, (b / 3).max(1), (b + 5).min(MAX_BLOCK)];
        let mats: Vec<Vec<f64>> =
            (0..LANES).map(|l| triangle(&mut r, sizes[l], [0.0, 6.0, 10.0][(b + l) % 3])).collect();
        for count in [fill, LANES] {
            let mut refs: Vec<&[f64]> = mats[..count].iter().map(|m| &m[..]).collect();
            refs.rotate_right(b % count);
            let batch = svd_batch(&refs, None);
            let portable = svd_batch(&refs, Some(fused));
            for (l, m) in refs.iter().enumerate() {
                assert_eq!(bits(&batch[l]), bits(&portable[l]), "b {b} count {count} lane {l}: portable");
                let alone = svd_batch(&[m], None);
                assert_eq!(bits(&batch[l]), bits(&alone[0]), "b {b} count {count} lane {l}: alone");
                assert!(batch[l].sweeps > 0, "b {b}: converged");
                let n = batch[l].s.len();
                let (col, orth) = errors(m, n, &batch[l]);
                worst_col = worst_col.max(col);
                worst_orth = worst_orth.max(orth);
                sweeps = sweeps.max(batch[l].sweeps);
            }
            batches += 1;
        }
    }
    println!("{batches} batches; column-wise reconstruction {worst_col:.1e}, orthogonality {worst_orth:.1e}, sweeps <= {sweeps}");
    assert!(worst_col < 1e-13 && worst_orth < 1e-13, "{worst_col:e} {worst_orth:e}");
}
