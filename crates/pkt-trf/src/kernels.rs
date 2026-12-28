//! Vector kernels of the factorisation and the trust-region step, with run-time instruction-set dispatch.
//!
//! Every kernel has one canonical order of operations, written twice:
//!
//! - an AVX2 + FMA version (`__m256d`, x86-64, used when `is_x86_feature_detected!` finds both);
//! - a portable version over `[f64; 4]` that follows the same order. `FUSED = true` makes it use `f64::mul_add`
//!   where the AVX2 version uses a fused multiply-add, and it then reproduces the AVX2 kernel bit for bit
//!   (`tests/kernels.rs` checks this). The build uses `FUSED = true`: an FMA is correctly rounded, so the software
//!   `fma` of a target without the instruction (wasm32) gives the hardware's bits (owner decision 2026-12-28, the same
//!   bits on every target, ACCEPTANCE B9). `FUSED = false` is for comparisons only.
//!
//! The canonical dot product of `a` and `b` (length `L`, `L4 = 4 * (L / 4)`): four partial sums, the `l`-th over the
//! elements `i < L4` with `i % 4 == l`, each accumulated in increasing `i` (`acc = fma(a[i], b[i], acc)`), combined as
//! `(acc0 + acc1) + (acc2 + acc3)`; then the tail `i >= L4` in order (`s = fma(a[i], b[i], s)`). The dot of several
//! columns at once ([`dot4`]) is four such dot products: its results equal [`dot`]'s.

use std::sync::atomic::{AtomicU8, Ordering};

static ISA: AtomicU8 = AtomicU8::new(0); // 0 unknown, 1 portable, 2 avx2 + fma
static FORCE_PORTABLE: AtomicU8 = AtomicU8::new(0);

/// Use the portable kernels even where AVX2 + FMA is available (benchmarks and tests).
pub fn force_portable(on: bool) {
    FORCE_PORTABLE.store(on as u8, Ordering::Relaxed);
}

/// Whether the AVX2 + FMA kernels are used: the CPU has both (detected once) and [`force_portable`] is off.
#[inline]
pub fn has_avx2_fma() -> bool {
    if FORCE_PORTABLE.load(Ordering::Relaxed) == 1 {
        return false;
    }
    match ISA.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            #[cfg(target_arch = "x86_64")]
            let v = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
            #[cfg(not(target_arch = "x86_64"))]
            let v = false;
            ISA.store(if v { 2 } else { 1 }, Ordering::Relaxed);
            v
        }
    }
}

/// Name of the kernels in use.
pub fn isa_name() -> &'static str {
    if has_avx2_fma() {
        "avx2+fma (f64x4)"
    } else {
        "portable"
    }
}

/// `a * b + c`, fused (one rounding) when `FUSED`.
#[inline(always)]
fn madd<const FUSED: bool>(a: f64, b: f64, c: f64) -> f64 {
    if FUSED {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// The portable kernels (the canonical order; see the module docs).
pub mod portable {
    use super::madd;

    /// Canonical dot product of `a` and `b` (equal lengths).
    #[inline]
    pub fn dot<const FUSED: bool>(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        let n4 = n & !3;
        let mut acc = [0.0f64; 4];
        let mut i = 0;
        while i < n4 {
            for l in 0..4 {
                acc[l] = madd::<FUSED>(a[i + l], b[i + l], acc[l]);
            }
            i += 4;
        }
        let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        while i < n {
            s = madd::<FUSED>(a[i], b[i], s);
            i += 1;
        }
        s
    }

    /// Four canonical dot products `v · c_q` at once (all of `v`'s length).
    #[inline]
    pub fn dot4<const FUSED: bool>(v: &[f64], c: [&[f64]; 4]) -> [f64; 4] {
        [dot::<FUSED>(v, c[0]), dot::<FUSED>(v, c[1]), dot::<FUSED>(v, c[2]), dot::<FUSED>(v, c[3])]
    }

    /// `y[i] = fma(alpha, x[i], y[i])`.
    #[inline]
    pub fn axpy<const FUSED: bool>(alpha: f64, x: &[f64], y: &mut [f64]) {
        for (yi, &xi) in y.iter_mut().zip(x) {
            *yi = madd::<FUSED>(alpha, xi, *yi);
        }
    }

    /// `c_q[i] = fma(alpha_q, v[i], c_q[i])` for the four columns.
    #[inline]
    pub fn axpy4<const FUSED: bool>(alpha: [f64; 4], v: &[f64], c: [&mut [f64]; 4]) {
        let [c0, c1, c2, c3] = c;
        axpy::<FUSED>(alpha[0], v, c0);
        axpy::<FUSED>(alpha[1], v, c1);
        axpy::<FUSED>(alpha[2], v, c2);
        axpy::<FUSED>(alpha[3], v, c3);
    }

    /// Plane rotation: `x[i], y[i] = fma(c, x[i], s * y[i]), fma(c, y[i], -(s * x[i]))`.
    #[inline]
    pub fn rot<const FUSED: bool>(c: f64, s: f64, x: &mut [f64], y: &mut [f64]) {
        for (xi, yi) in x.iter_mut().zip(y.iter_mut()) {
            let (a, b) = (*xi, *yi);
            *xi = madd::<FUSED>(c, a, s * b);
            *yi = madd::<FUSED>(c, b, -(s * a));
        }
    }

    /// `x[i] *= alpha`.
    #[inline]
    pub fn scal(alpha: f64, x: &mut [f64]) {
        for xi in x {
            *xi *= alpha;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum(acc: __m256d) -> f64 {
        // (acc0 + acc1) + (acc2 + acc3)
        let lo = _mm256_castpd256_pd128(acc);
        let hi = _mm256_extractf128_pd::<1>(acc);
        let a01 = _mm_add_sd(lo, _mm_unpackhi_pd(lo, lo));
        let a23 = _mm_add_sd(hi, _mm_unpackhi_pd(hi, hi));
        _mm_cvtsd_f64(_mm_add_sd(a01, a23))
    }

    /// SAFETY: AVX2 and FMA available; `a.len() <= b.len()` not required (the shorter length is used).
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        let n4 = n & !3;
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc = _mm256_setzero_pd();
        let mut i = 0;
        while i < n4 {
            acc = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i)), acc);
            i += 4;
        }
        let mut s = hsum(acc);
        while i < n {
            s = (*pa.add(i)).mul_add(*pb.add(i), s);
            i += 1;
        }
        s
    }

    /// SAFETY: AVX2 and FMA available; every `c[q]` at least as long as `v`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot4(v: &[f64], c: [&[f64]; 4]) -> [f64; 4] {
        let n = v.len();
        debug_assert!(c.iter().all(|x| x.len() >= n));
        let n4 = n & !3;
        let pv = v.as_ptr();
        let (p0, p1, p2, p3) = (c[0].as_ptr(), c[1].as_ptr(), c[2].as_ptr(), c[3].as_ptr());
        let (mut a0, mut a1, mut a2, mut a3) =
            (_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd());
        let mut i = 0;
        while i < n4 {
            let x = _mm256_loadu_pd(pv.add(i));
            a0 = _mm256_fmadd_pd(x, _mm256_loadu_pd(p0.add(i)), a0);
            a1 = _mm256_fmadd_pd(x, _mm256_loadu_pd(p1.add(i)), a1);
            a2 = _mm256_fmadd_pd(x, _mm256_loadu_pd(p2.add(i)), a2);
            a3 = _mm256_fmadd_pd(x, _mm256_loadu_pd(p3.add(i)), a3);
            i += 4;
        }
        let mut s = [hsum(a0), hsum(a1), hsum(a2), hsum(a3)];
        while i < n {
            let x = *pv.add(i);
            s[0] = x.mul_add(*p0.add(i), s[0]);
            s[1] = x.mul_add(*p1.add(i), s[1]);
            s[2] = x.mul_add(*p2.add(i), s[2]);
            s[3] = x.mul_add(*p3.add(i), s[3]);
            i += 1;
        }
        s
    }

    /// SAFETY: AVX2 and FMA available.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
        let n = x.len().min(y.len());
        let n4 = n & !3;
        let (px, py) = (x.as_ptr(), y.as_mut_ptr());
        let a = _mm256_set1_pd(alpha);
        let mut i = 0;
        while i < n4 {
            let r = _mm256_fmadd_pd(a, _mm256_loadu_pd(px.add(i)), _mm256_loadu_pd(py.add(i)));
            _mm256_storeu_pd(py.add(i), r);
            i += 4;
        }
        while i < n {
            *py.add(i) = alpha.mul_add(*px.add(i), *py.add(i));
            i += 1;
        }
    }

    /// SAFETY: AVX2 and FMA available; every `c[q]` at least as long as `v`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy4(alpha: [f64; 4], v: &[f64], c: [&mut [f64]; 4]) {
        let n = v.len();
        debug_assert!(c.iter().all(|x| x.len() >= n));
        let n4 = n & !3;
        let pv = v.as_ptr();
        let [c0, c1, c2, c3] = c;
        let (p0, p1, p2, p3) = (c0.as_mut_ptr(), c1.as_mut_ptr(), c2.as_mut_ptr(), c3.as_mut_ptr());
        let (b0, b1, b2, b3) =
            (_mm256_set1_pd(alpha[0]), _mm256_set1_pd(alpha[1]), _mm256_set1_pd(alpha[2]), _mm256_set1_pd(alpha[3]));
        let mut i = 0;
        while i < n4 {
            let x = _mm256_loadu_pd(pv.add(i));
            _mm256_storeu_pd(p0.add(i), _mm256_fmadd_pd(b0, x, _mm256_loadu_pd(p0.add(i))));
            _mm256_storeu_pd(p1.add(i), _mm256_fmadd_pd(b1, x, _mm256_loadu_pd(p1.add(i))));
            _mm256_storeu_pd(p2.add(i), _mm256_fmadd_pd(b2, x, _mm256_loadu_pd(p2.add(i))));
            _mm256_storeu_pd(p3.add(i), _mm256_fmadd_pd(b3, x, _mm256_loadu_pd(p3.add(i))));
            i += 4;
        }
        while i < n {
            let x = *pv.add(i);
            *p0.add(i) = alpha[0].mul_add(x, *p0.add(i));
            *p1.add(i) = alpha[1].mul_add(x, *p1.add(i));
            *p2.add(i) = alpha[2].mul_add(x, *p2.add(i));
            *p3.add(i) = alpha[3].mul_add(x, *p3.add(i));
            i += 1;
        }
    }

    /// SAFETY: AVX2 and FMA available.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn rot(c: f64, s: f64, x: &mut [f64], y: &mut [f64]) {
        let n = x.len().min(y.len());
        let n4 = n & !3;
        let (px, py) = (x.as_mut_ptr(), y.as_mut_ptr());
        let (vc, vs) = (_mm256_set1_pd(c), _mm256_set1_pd(s));
        let neg = _mm256_set1_pd(-0.0);
        let mut i = 0;
        while i < n4 {
            let a = _mm256_loadu_pd(px.add(i));
            let b = _mm256_loadu_pd(py.add(i));
            _mm256_storeu_pd(px.add(i), _mm256_fmadd_pd(vc, a, _mm256_mul_pd(vs, b)));
            _mm256_storeu_pd(py.add(i), _mm256_fmadd_pd(vc, b, _mm256_xor_pd(_mm256_mul_pd(vs, a), neg)));
            i += 4;
        }
        while i < n {
            let (a, b) = (*px.add(i), *py.add(i));
            *px.add(i) = c.mul_add(a, s * b);
            *py.add(i) = c.mul_add(b, -(s * a));
            i += 1;
        }
    }
}

/// Canonical dot product of `a` and `b` (the shorter length).
#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA were detected at run time
        return unsafe { avx2::dot(a, b) };
    }
    portable::dot::<true>(a, b)
}

/// Four dot products `v · c_q` (each `c_q` at least as long as `v`), equal to four calls of [`dot`].
#[inline]
pub fn dot4(v: &[f64], c: [&[f64]; 4]) -> [f64; 4] {
    assert!(c.iter().all(|x| x.len() >= v.len()));
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA were detected at run time; lengths checked above
        return unsafe { avx2::dot4(v, c) };
    }
    portable::dot4::<true>(v, [&c[0][..v.len()], &c[1][..v.len()], &c[2][..v.len()], &c[3][..v.len()]])
}

/// `y += alpha x` (the shorter length).
#[inline]
pub fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA were detected at run time
        unsafe { avx2::axpy(alpha, x, y) };
        return;
    }
    portable::axpy::<true>(alpha, x, y)
}

/// `c_q += alpha_q v` for four columns (each at least as long as `v`), equal to four calls of [`axpy`].
#[inline]
pub fn axpy4(alpha: [f64; 4], v: &[f64], c: [&mut [f64]; 4]) {
    assert!(c.iter().all(|x| x.len() >= v.len()));
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA were detected at run time; lengths checked above
        unsafe { avx2::axpy4(alpha, v, c) };
        return;
    }
    portable::axpy4::<true>(alpha, v, c)
}

/// Plane rotation of two vectors: `(x, y) <- (c x + s y, c y - s x)` (the shorter length).
#[inline]
pub fn rot(c: f64, s: f64, x: &mut [f64], y: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA were detected at run time
        unsafe { avx2::rot(c, s, x, y) };
        return;
    }
    portable::rot::<true>(c, s, x, y)
}

/// `x *= alpha` (one rounding per element in every build).
#[inline]
pub fn scal(alpha: f64, x: &mut [f64]) {
    portable::scal(alpha, x)
}

/// Euclidean norm without overflow or harmful underflow: the canonical dot product when it is safe, else a scaled sum.
pub fn nrm2(x: &[f64]) -> f64 {
    let ss = dot(x, x);
    // safe range: no overflow, and no gradual underflow of the squares (relative accuracy kept)
    if ss.is_finite() && ss > 1e-280 {
        return ss.sqrt();
    }
    // the squares are never negative, so a NaN sum means a NaN entry (the scaled sum below would drop it: max
    // ignores NaN); the norm is NaN, as numpy's
    if ss.is_nan() {
        return f64::NAN;
    }
    if ss == 0.0 && x.iter().all(|&v| v == 0.0) {
        return 0.0;
    }
    let scale = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if scale == 0.0 || !scale.is_finite() {
        return if scale.is_nan() { f64::NAN } else { scale };
    }
    let inv = 1.0 / scale;
    let mut s = 0.0;
    for &v in x {
        let t = v * inv;
        s += t * t;
    }
    scale * s.sqrt()
}
