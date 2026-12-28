//! One-sided (Hestenes) Jacobi SVD of small square matrices, four at a time: one matrix per `f64` lane.
//!
//! For `A` (`b x b`) the columns are orthogonalised by plane rotations from the right, `A V = U Σ`, so that
//! `A = U Σ Vᵀ` with `Σ` the column norms of `A V`. The rotations are taken from the columns themselves (never from
//! `Aᵀ A`, which would square the condition number), which keeps the high relative accuracy of one-sided Jacobi.
//!
//! A batch holds up to [`LANES`] matrices padded with zeros to the largest size `b`, stored lane-interleaved and
//! column-major: entry `(r, c)` of lane `l` at `(c * b + r) * LANES + l`. A sweep visits the pairs `(p, q)`,
//! `p < q < b`, in row-cyclic order; per pair and lane `α = ‖a_p‖²`, `β = ‖a_q‖²`, `γ = a_pᵀ a_q` (each a sum over the
//! rows in increasing order, one fused multiply-add per row), and the lane rotates only if
//! `|γ| > (TOL √α) √β`. A lane that does not rotate keeps its columns unchanged bit for bit (a select, not a
//! rotation by `c = 1, s = 0`), so a pair already orthogonal to tolerance is exactly the identity. Padding rows and
//! columns are zero and every pair that involves a padding column is skipped, so a matrix's result does not depend
//! on the batch it is in, on its lane, or on how many more sweeps its neighbours need (a converged lane only sees
//! identities): `tests/jacobi.rs` checks this bit for bit.
//!
//! The rotation of a pair (Rutishauser): `ζ = (β - α) / (2 γ)`, `t = sign(ζ) / (|ζ| + √(1 + ζ²))` (`t = 0.5 / ζ` for
//! `|ζ| > 1e150`), `c = 1 / √(1 + t²)`, `s = c t`; `a_p <- c a_p - s a_q`, `a_q <- s a_p + c a_q`, the same on `V`.
//!
//! The kernel follows [`crate::kernels`]' convention: an AVX2 version (one block per lane of an `__m256d`) when the
//! CPU has it, and a portable version over `[f64; 4]` in the same order, the same bits (no FMA in either; the portable
//! `FUSED = true` form is for comparisons only).

/// Matrices per batch (the `f64` lanes of an AVX2 register).
pub const LANES: usize = 4;
/// Sweeps before a lane counts as not converged.
pub const MAX_SWEEPS: u32 = 60;
/// Relative orthogonality below which a pair is not rotated: `|γ| <= TOL √α √β`.
pub const TOL: f64 = 32.0 * f64::EPSILON;

#[inline(always)]
fn madd<const FUSED: bool>(a: f64, b: f64, c: f64) -> f64 {
    if FUSED {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// The portable kernel (the canonical order; see the module docs).
pub mod portable {
    use super::{madd, LANES, MAX_SWEEPS, TOL};

    /// Sweeps over the batch `a` (`b x b` per lane, layout in the module docs) accumulating the rotations into `v`
    /// (the identity on entry). Returns per lane the sweep (1-based) that rotated nothing, 0 if every one of the
    /// [`MAX_SWEEPS`] sweeps rotated.
    pub fn sweeps<const FUSED: bool>(b: usize, a: &mut [f64], v: &mut [f64]) -> [u32; LANES] {
        assert!(a.len() >= b * b * LANES && v.len() >= b * b * LANES);
        let mut conv = [0u32; LANES];
        // a column whose squared norm is at most `(b eps)^2` of the matrix's is rounding noise (a dependent direction):
        // it is not rotated (without an FMA such columns can keep the sweeps from converging)
        let mut floor = [0.0f64; LANES];
        for col in a[..b * b * LANES].chunks_exact(LANES) {
            for l in 0..LANES {
                floor[l] += col[l] * col[l];
            }
        }
        for f in &mut floor {
            *f *= (b as f64 * f64::EPSILON) * (b as f64 * f64::EPSILON);
        }
        for sweep in 1..=MAX_SWEEPS {
            let mut rotated = [false; LANES];
            for p in 0..b {
                for q in p + 1..b {
                    let (cp, cq) = (p * b * LANES, q * b * LANES);
                    let (mut al, mut be, mut ga) = ([0.0f64; LANES], [0.0f64; LANES], [0.0f64; LANES]);
                    for r in 0..b {
                        for l in 0..LANES {
                            let x = a[cp + r * LANES + l];
                            let y = a[cq + r * LANES + l];
                            al[l] = madd::<FUSED>(x, x, al[l]);
                            be[l] = madd::<FUSED>(y, y, be[l]);
                            ga[l] = madd::<FUSED>(x, y, ga[l]);
                        }
                    }
                    let mut mask = [false; LANES];
                    let (mut c, mut s) = ([0.0f64; LANES], [0.0f64; LANES]);
                    for l in 0..LANES {
                        let thr = (TOL * al[l].sqrt()) * be[l].sqrt();
                        mask[l] = ga[l].abs() > thr && al[l] > floor[l] && be[l] > floor[l];
                        let zeta = (be[l] - al[l]) / (2.0 * ga[l]);
                        let az = zeta.abs();
                        let t = if az > 1e150 {
                            0.5 / zeta
                        } else {
                            1f64.copysign(zeta) / (az + madd::<FUSED>(zeta, zeta, 1.0).sqrt())
                        };
                        let cc = 1.0 / madd::<FUSED>(t, t, 1.0).sqrt();
                        c[l] = cc;
                        s[l] = cc * t;
                    }
                    if !mask.iter().any(|&m| m) {
                        continue;
                    }
                    for buf in [&mut *a, &mut *v] {
                        for r in 0..b {
                            for l in 0..LANES {
                                if mask[l] {
                                    let (ip, iq) = (cp + r * LANES + l, cq + r * LANES + l);
                                    let (x, y) = (buf[ip], buf[iq]);
                                    buf[ip] = madd::<FUSED>(c[l], x, -(s[l] * y));
                                    buf[iq] = madd::<FUSED>(s[l], x, c[l] * y);
                                }
                            }
                        }
                    }
                    for l in 0..LANES {
                        rotated[l] |= mask[l];
                    }
                }
            }
            for l in 0..LANES {
                if conv[l] == 0 && !rotated[l] {
                    conv[l] = sweep;
                }
            }
            if !rotated.iter().any(|&r| r) {
                break;
            }
        }
        conv
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{LANES, MAX_SWEEPS, TOL};
    use std::arch::x86_64::*;

    /// SAFETY: AVX2 available; `a` and `v` hold `b * b * LANES` entries.
    #[target_feature(enable = "avx2")]
    pub unsafe fn sweeps(b: usize, a: *mut f64, v: *mut f64) -> [u32; LANES] {
        let one = _mm256_set1_pd(1.0);
        let two = _mm256_set1_pd(2.0);
        let half = _mm256_set1_pd(0.5);
        let big = _mm256_set1_pd(1e150);
        let tol = _mm256_set1_pd(TOL);
        let sign = _mm256_set1_pd(-0.0);
        let mut conv = [0u32; LANES];
        // the portable kernel's floor, lane by lane in the same order
        let mut floor = _mm256_setzero_pd();
        for i in 0..b * b {
            let x = _mm256_loadu_pd(a.add(i * LANES));
            floor = _mm256_add_pd(floor, _mm256_mul_pd(x, x));
        }
        let be_eps = b as f64 * f64::EPSILON;
        let floor = _mm256_mul_pd(floor, _mm256_set1_pd(be_eps * be_eps));
        for sweep in 1..=MAX_SWEEPS {
            let mut rotated = 0i32;
            for p in 0..b {
                for q in p + 1..b {
                    let (pp, pq) = (a.add(p * b * LANES), a.add(q * b * LANES));
                    let (mut al, mut be, mut ga) = (_mm256_setzero_pd(), _mm256_setzero_pd(), _mm256_setzero_pd());
                    for r in 0..b {
                        let x = _mm256_loadu_pd(pp.add(r * LANES));
                        let y = _mm256_loadu_pd(pq.add(r * LANES));
                        al = _mm256_add_pd(_mm256_mul_pd(x, x), al);
                        be = _mm256_add_pd(_mm256_mul_pd(y, y), be);
                        ga = _mm256_add_pd(_mm256_mul_pd(x, y), ga);
                    }
                    let thr = _mm256_mul_pd(_mm256_mul_pd(tol, _mm256_sqrt_pd(al)), _mm256_sqrt_pd(be));
                    let above = _mm256_and_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(al, floor), _mm256_cmp_pd::<_CMP_GT_OQ>(be, floor));
                    let mask = _mm256_and_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(_mm256_andnot_pd(sign, ga), thr), above);
                    let bits = _mm256_movemask_pd(mask);
                    if bits == 0 {
                        continue;
                    }
                    let zeta = _mm256_div_pd(_mm256_sub_pd(be, al), _mm256_mul_pd(two, ga));
                    let az = _mm256_andnot_pd(sign, zeta);
                    let sg = _mm256_or_pd(_mm256_and_pd(zeta, sign), one);
                    let t1 = _mm256_div_pd(sg, _mm256_add_pd(az, _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(zeta, zeta), one))));
                    let t2 = _mm256_div_pd(half, zeta);
                    let t = _mm256_blendv_pd(t1, t2, _mm256_cmp_pd::<_CMP_GT_OQ>(az, big));
                    let c = _mm256_div_pd(one, _mm256_sqrt_pd(_mm256_add_pd(_mm256_mul_pd(t, t), one)));
                    let s = _mm256_mul_pd(c, t);
                    for buf in [a, v] {
                        let (bp, bq) = (buf.add(p * b * LANES), buf.add(q * b * LANES));
                        for r in 0..b {
                            let x = _mm256_loadu_pd(bp.add(r * LANES));
                            let y = _mm256_loadu_pd(bq.add(r * LANES));
                            let np = _mm256_add_pd(_mm256_mul_pd(c, x), _mm256_xor_pd(_mm256_mul_pd(s, y), sign));
                            let nq = _mm256_add_pd(_mm256_mul_pd(s, x), _mm256_mul_pd(c, y));
                            _mm256_storeu_pd(bp.add(r * LANES), _mm256_blendv_pd(x, np, mask));
                            _mm256_storeu_pd(bq.add(r * LANES), _mm256_blendv_pd(y, nq, mask));
                        }
                    }
                    rotated |= bits;
                }
            }
            for (l, cv) in conv.iter_mut().enumerate() {
                if *cv == 0 && rotated & (1 << l) == 0 {
                    *cv = sweep;
                }
            }
            if rotated == 0 {
                break;
            }
        }
        conv
    }
}

/// [`portable::sweeps`] with the build's kernels: AVX2 when available (see [`crate::kernels`]), else the
/// portable version; the same bits.
pub fn sweeps(b: usize, a: &mut [f64], v: &mut [f64]) -> [u32; LANES] {
    assert!(a.len() >= b * b * LANES && v.len() >= b * b * LANES);
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::has_avx2() {
        // SAFETY: AVX2 was detected at run time; lengths checked above
        return unsafe { avx2::sweeps(b, a.as_mut_ptr(), v.as_mut_ptr()) };
    }
    portable::sweeps::<false>(b, a, v)
}

/// The SVD of up to [`LANES`] square matrices.
#[derive(Debug, Clone)]
pub struct Svd {
    /// `Σ` (the column norms of `A V`, in column order, not sorted)
    pub s: Vec<f64>,
    /// `U`, `b x b` column-major
    pub u: Vec<f64>,
    /// `V`, `b x b` column-major
    pub v: Vec<f64>,
    /// the sweep that rotated nothing (1-based), 0: not converged in [`MAX_SWEEPS`]
    pub sweeps: u32,
}

/// Pack matrices (row-major, `sizes[l] x sizes[l]` each, at most [`LANES`]) into a batch padded to the largest size,
/// run [`sweeps`] (or the portable kernel when `portable` is `Some(fused)`), and unpack each lane: `σ_j = ‖(A V)_j‖`
/// (a sum over the rows in increasing order), `U_j = (A V)_j / σ_j` (zero where `σ_j = 0`).
pub fn svd_batch(mats: &[&[f64]], portable_kernel: Option<bool>) -> Vec<Svd> {
    assert!(mats.len() <= LANES);
    let sizes: Vec<usize> = mats.iter().map(|m| (m.len() as f64).sqrt() as usize).collect();
    for (m, &b) in mats.iter().zip(&sizes) {
        assert_eq!(b * b, m.len(), "square matrices");
    }
    let b = sizes.iter().copied().max().unwrap_or(0);
    let mut a = vec![0.0; b * b * LANES];
    let mut v = vec![0.0; b * b * LANES];
    pack(mats.iter().copied().zip(sizes.iter().copied()), b, &mut a, &mut v);
    let conv = match portable_kernel {
        None => sweeps(b, &mut a, &mut v),
        Some(true) => portable::sweeps::<true>(b, &mut a, &mut v),
        Some(false) => portable::sweeps::<false>(b, &mut a, &mut v),
    };
    (0..mats.len())
        .map(|l| {
            let bl = sizes[l];
            let mut out = Svd { s: vec![0.0; bl], u: vec![0.0; bl * bl], v: vec![0.0; bl * bl], sweeps: conv[l] };
            unpack(b, l, bl, &a, &v, &mut out.s, &mut out.u, &mut out.v);
            out
        })
        .collect()
}

/// Write the matrices (row-major `b_l x b_l`, upper or full) into lanes `0..` of a zeroed batch of size `b`, and the
/// identity into `v`.
pub(crate) fn pack<'a>(mats: impl Iterator<Item = (&'a [f64], usize)>, b: usize, a: &mut [f64], v: &mut [f64]) {
    a[..b * b * LANES].iter_mut().for_each(|x| *x = 0.0);
    v[..b * b * LANES].iter_mut().for_each(|x| *x = 0.0);
    for c in 0..b {
        for l in 0..LANES {
            v[(c * b + c) * LANES + l] = 1.0;
        }
    }
    for (l, (m, bl)) in mats.enumerate() {
        for r in 0..bl {
            for c in 0..bl {
                a[(c * b + r) * LANES + l] = m[r * bl + c];
            }
        }
    }
}

/// Lane `l` (size `bl`) of a finished batch of size `b`: `s`, `u` and `v` (column-major `bl x bl`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack(b: usize, l: usize, bl: usize, a: &[f64], v: &[f64], s: &mut [f64], u: &mut [f64], vo: &mut [f64]) {
    for j in 0..bl {
        let mut ss = 0.0f64;
        for r in 0..b {
            let x = a[(j * b + r) * LANES + l];
            ss = x.mul_add(x, ss);
        }
        let sj = ss.sqrt();
        s[j] = sj;
        for r in 0..bl {
            u[j * bl + r] = if sj > 0.0 { a[(j * b + r) * LANES + l] / sj } else { 0.0 };
            vo[j * bl + r] = v[(j * b + r) * LANES + l];
        }
    }
}
