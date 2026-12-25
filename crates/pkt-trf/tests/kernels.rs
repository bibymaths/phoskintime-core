//! The AVX2 + FMA kernels against the portable ones: bit for bit against the portable kernels with fused
//! multiply-adds (`FUSED = true`, the same operation order), and within a few roundings of the build's portable
//! kernels (`FUSED = false`, a multiply and an add). On a CPU without AVX2 + FMA the dispatching kernels are the
//! portable ones and the first check compares portable with itself.

use pkt_trf::kernels::{self, portable};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
        // spread over magnitudes so that rounding differences show
        let u = 2.0 * ((z >> 11) as f64 / (1u64 << 53) as f64) - 1.0;
        u * 10f64.powi(((z & 7) as i32) - 3)
    }
    fn vec(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.next()).collect()
    }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn simd_equals_fused_portable_bit_for_bit() {
    println!("kernels: {}", kernels::isa_name());
    let fused = kernels::has_avx2_fma();
    let mut r = Rng(1);
    for len in (0..40).chain([63, 64, 65, 127, 271, 332, 1001]) {
        let (a, b) = (r.vec(len), r.vec(len));
        let d = kernels::dot(&a, &b);
        let dp = if fused { portable::dot::<true>(&a, &b) } else { portable::dot::<false>(&a, &b) };
        assert_eq!(d.to_bits(), dp.to_bits(), "dot len {len}");

        let c: Vec<Vec<f64>> = (0..4).map(|_| r.vec(len + 3)).collect();
        let w = kernels::dot4(&a, [&c[0], &c[1], &c[2], &c[3]]);
        for q in 0..4 {
            assert_eq!(w[q].to_bits(), kernels::dot(&a, &c[q][..len]).to_bits(), "dot4 = dot, len {len}");
        }

        let alpha = r.next();
        let mut y1 = b.clone();
        let mut y2 = b.clone();
        kernels::axpy(alpha, &a, &mut y1);
        if fused {
            portable::axpy::<true>(alpha, &a, &mut y2)
        } else {
            portable::axpy::<false>(alpha, &a, &mut y2)
        }
        assert_eq!(bits(&y1), bits(&y2), "axpy len {len}");

        let al = [r.next(), r.next(), r.next(), r.next()];
        let mut c1 = c.clone();
        let mut c2 = c.clone();
        {
            let [x0, x1, x2, x3] = &mut c1[..] else { unreachable!() };
            kernels::axpy4(al, &a, [&mut x0[..len], &mut x1[..len], &mut x2[..len], &mut x3[..len]]);
        }
        for q in 0..4 {
            kernels::axpy(al[q], &a, &mut c2[q][..len]);
        }
        assert_eq!(c1.iter().map(|v| bits(v)).collect::<Vec<_>>(), c2.iter().map(|v| bits(v)).collect::<Vec<_>>());

        let (cs, sn) = (0.6, 0.8);
        let (mut x1, mut z1, mut x2, mut z2) = (a.clone(), b.clone(), a.clone(), b.clone());
        kernels::rot(cs, sn, &mut x1, &mut z1);
        if fused {
            portable::rot::<true>(cs, sn, &mut x2, &mut z2)
        } else {
            portable::rot::<false>(cs, sn, &mut x2, &mut z2)
        }
        assert_eq!((bits(&x1), bits(&z1)), (bits(&x2), bits(&z2)), "rot len {len}");
    }
}

#[test]
fn simd_close_to_unfused_portable() {
    let mut r = Rng(2);
    for len in [5usize, 64, 271, 1001] {
        let (a, b) = (r.vec(len), r.vec(len));
        let d = kernels::dot(&a, &b);
        let dp = portable::dot::<false>(&a, &b);
        let scale: f64 = a.iter().zip(&b).map(|(x, y)| (x * y).abs()).sum();
        assert!((d - dp).abs() <= 4.0 * len as f64 * f64::EPSILON * scale, "dot len {len}: {d} vs {dp}");
    }
}

#[test]
fn nrm2_without_overflow_or_underflow() {
    let big = kernels::nrm2(&[3e200, 4e200]);
    assert!((big - 5e200).abs() <= 2.0 * f64::EPSILON * 5e200, "{big}");
    let t = kernels::nrm2(&[3e-200, 4e-200]);
    assert!((t - 5e-200).abs() <= 2.0 * f64::EPSILON * 5e-200, "{t}");
    assert_eq!(kernels::nrm2(&[0.0, 0.0]), 0.0);
    assert!(kernels::nrm2(&[1.0, f64::NAN]).is_nan());
}

#[test]
fn nrm2_of_a_nan_entry_is_nan() {
    assert!(kernels::nrm2(&[f64::NAN]).is_nan());
    assert!(kernels::nrm2(&[0.0, f64::NAN, 0.0]).is_nan());
    assert!(kernels::nrm2(&[1e-200, f64::NAN]).is_nan());
    assert!(kernels::nrm2(&[3.0, f64::NAN, 4.0]).is_nan());
    assert_eq!(kernels::nrm2(&[f64::INFINITY, 1.0]), f64::INFINITY);
    assert_eq!(kernels::nrm2(&[0.0, 0.0]), 0.0);
}
