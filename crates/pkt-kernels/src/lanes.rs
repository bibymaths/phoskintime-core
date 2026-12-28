//! Lane kernels and their instruction-set dispatch.
//!
//! The solver is generic over the lane count `W` (one parameter set per lane, values `[f64; W]`). The hot loop, tape
//! evaluation, is written once ([`eval_lanes`]) over a small set of lane operations ([`Lanes`]) that each
//! instruction set implements on its own vector type, after the pattern of alignwave's DP kernels:
//!
//! - [`Avx2`]: `__m256d`, four lanes per register (x86-64, detected at run time);
//! - `Neon2x`: two `float64x2_t`, four lanes (aarch64);
//! - `Simd128`: `v128`, two lanes (wasm32 with `simd128`); `Simd128x2` / `Simd128x4`: two and four `v128`, four
//!   and eight lanes, only with the cargo feature `simd128-wide` (off: measured 1.8 % faster than the portable
//!   kernels at 4 lanes, below the 2 % rule; the portable kernels serve 4 and 8 lanes);
//! - [`Portable`]: `[f64; W]` arrays, any `W` (the scalar build is `W = 1`).
//!
//! A token type proves its instructions exist (only `detect` makes one), so the lane methods are safe; all `unsafe`
//! is in the ISA modules below. Every kernel reproduces the portable one bit for bit: the arithmetic is IEEE
//! add/sub/mul/div (no fused multiply-add), comparisons and selections are exact, and the transcendental functions
//! run per lane through `libm` in every build. `tests/kernels.rs` checks this on random tapes, and
//! `tests/wasm_kernels.rs` the simd128 kernels under Node (every opcode on special values, every bit).
//!
//! [`run`] evaluates a [`Tape`]: at one lane with the native code [`crate::jit`] compiled for it (the `jit` feature,
//! x86-64), else with these kernels; the same bits (`tests/jit.rs`).

use pkt_linalg::linalg;
use crate::tape::{apply, Ins, TOp, Tape};
use std::sync::atomic::{AtomicU8, Ordering};

static ISA: AtomicU8 = AtomicU8::new(0); // 0 unknown, 1 none, 2 avx2
static FORCE_PORTABLE: AtomicU8 = AtomicU8::new(0); // 0 unknown (from PKTCORE_PORTABLE at the first query), 1 on, 2 off
/// [`has_avx2`]'s answer, from the two above: 0 not yet known, 1 no, 2 yes. One load on the path every kernel
/// dispatch takes; the switch and the CPU's detection are read out of line. Written once by the first query
/// (only over 0) and then only by [`force_portable`], so an answer from an older switch never replaces a newer one.
static USE_AVX2: AtomicU8 = AtomicU8::new(0);

/// Use the portable kernels even where a SIMD kernel is available (benchmarks and tests). Overrides
/// `PKTCORE_PORTABLE` for the whole process; this thread's next [`has_avx2`] already follows it.
pub fn force_portable(on: bool) {
    FORCE_PORTABLE.store(if on { 1 } else { 2 }, Ordering::SeqCst);
    // the answer for the switch as it now is, written here (not left to a later query): again if another call
    // changed the switch meanwhile, so the last answer written is that of the last switch set
    loop {
        let f = FORCE_PORTABLE.load(Ordering::SeqCst);
        USE_AVX2.store(if f == 2 && cpu_avx2() { 2 } else { 1 }, Ordering::SeqCst);
        if FORCE_PORTABLE.load(Ordering::SeqCst) == f {
            return;
        }
    }
}

/// Whether the portable kernels are forced: by [`force_portable`], or by the environment variable
/// `PKTCORE_PORTABLE` set to `1`, `on`, `true` or `yes` before the first query (the scalar native build of G5:
/// [`has_avx2`] is then false, so neither the AVX2 kernels nor the wide JIT code run).
#[inline]
pub fn portable_forced() -> bool {
    match FORCE_PORTABLE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => portable_from_env(),
    }
}

/// The switch from `PKTCORE_PORTABLE`, at the first query.
#[cold]
#[inline(never)]
fn portable_from_env() -> bool {
    let on = std::env::var("PKTCORE_PORTABLE")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
        .unwrap_or(false);
    // only if still unknown: a `force_portable` that ran meanwhile wins
    match FORCE_PORTABLE.compare_exchange(0, if on { 1 } else { 2 }, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => on,
        Err(now) => now == 1,
    }
}

/// Whether the AVX2 kernels are used: the CPU has AVX2 (detected once) and the portable kernels are not forced
/// ([`portable_forced`]).
#[inline(always)]
pub fn has_avx2() -> bool {
    match USE_AVX2.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => use_avx2_slow(),
    }
}

/// The first [`has_avx2`]: worked out from the switch and the CPU, and cached only if nothing is cached yet (a
/// [`force_portable`] that ran meanwhile wrote its own answer, which stands and is returned).
#[cold]
#[inline(never)]
fn use_avx2_slow() -> bool {
    let v = !portable_forced() && cpu_avx2();
    match USE_AVX2.compare_exchange(0, if v { 2 } else { 1 }, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => v,
        Err(now) => now == 2,
    }
}

/// Whether the CPU has AVX2 (detected once).
fn cpu_avx2() -> bool {
    match ISA.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            #[cfg(target_arch = "x86_64")]
            let v = std::is_x86_feature_detected!("avx2");
            #[cfg(not(target_arch = "x86_64"))]
            let v = false;
            ISA.store(if v { 2 } else { 1 }, Ordering::Relaxed);
            v
        }
    }
}

/// Name of the tape kernel used for `W` lanes.
pub fn isa_name(w: usize) -> &'static str {
    if w == 4 && has_avx2() {
        return "avx2 (f64x4)";
    }
    if w == 8 && has_avx2() {
        return "avx2 (2 x f64x4)";
    }
    if (w == 16 || w == 32) && has_avx2() {
        return if w == 16 { "avx2 (4 x f64x4)" } else { "avx2 (8 x f64x4)" };
    }
    #[cfg(target_arch = "aarch64")]
    if w == 4 && !portable_forced() {
        return "neon (2 x f64x2)";
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if !portable_forced() {
        match w {
            2 => return "simd128 (f64x2)",
            #[cfg(feature = "simd128-wide")]
            4 => return "simd128 (2 x f64x2)",
            #[cfg(feature = "simd128-wide")]
            8 => return "simd128 (4 x f64x2)",
            _ => {}
        }
    }
    if w == 1 {
        "scalar"
    } else {
        "portable"
    }
}

/// Lane operations on `W` doubles. Implementations are zero-sized tokens that prove the instructions exist.
pub trait Lanes<const W: usize>: Copy {
    /// the vector type holding the `W` lanes of one register
    type V: Copy;
    /// The `W` lanes of a register as a vector.
    fn load(self, x: &[f64; W]) -> Self::V;
    /// Write the vector `v` into the register `d`.
    fn store(self, d: &mut [f64; W], v: Self::V);
    /// `a + b` per lane.
    fn add(self, a: Self::V, b: Self::V) -> Self::V;
    /// `a - b` per lane.
    fn sub(self, a: Self::V, b: Self::V) -> Self::V;
    /// `a * b` per lane.
    fn mul(self, a: Self::V, b: Self::V) -> Self::V;
    /// `a / b` per lane.
    fn div(self, a: Self::V, b: Self::V) -> Self::V;
    /// `-a` per lane.
    fn neg(self, a: Self::V) -> Self::V;
    /// Absolute value per lane.
    fn abs(self, a: Self::V) -> Self::V;
    /// `op` one of Lt, Leq, Gt, Geq, Eq, Neq, And, Or, Xor, Not, Sign, Min, Max, Select, with the portable
    /// semantics of [`apply`] (1.0 true, 0.0 false; NaN-propagating min/max).
    fn logic(self, op: TOp, a: Self::V, b: Self::V, c: Self::V) -> Self::V;
}

/// The tape over a register file, written once for every instruction set.
///
/// # Safety
/// Every register index of `ins` (`d`, `a`, `b`, `c`) must be below `r.len()` ([`check_tape`] when a model is
/// compiled; the safe entry points [`run`], [`eval`] and [`eval_portable`] check it).
#[inline(always)]
pub unsafe fn eval_lanes<const W: usize, L: Lanes<W>>(l: L, ins: &[Ins], r: &mut [[f64; W]]) {
    let n = r.len();
    let p = r.as_mut_ptr();
    for i in ins {
        debug_assert!((i.a as usize) < n && (i.b as usize) < n && (i.c as usize) < n && (i.d as usize) < n);
        // SAFETY: indices are below r.len() (the caller's precondition); one register is read before it is written
        let (ra, rb, rc) = unsafe { (&*p.add(i.a as usize), &*p.add(i.b as usize), &*p.add(i.c as usize)) };
        let out: Option<L::V> = match i.op {
            TOp::Copy => Some(l.load(ra)),
            TOp::Add => Some(l.add(l.load(ra), l.load(rb))),
            TOp::Sub => Some(l.sub(l.load(ra), l.load(rb))),
            TOp::Mul => Some(l.mul(l.load(ra), l.load(rb))),
            TOp::Div => Some(l.div(l.load(ra), l.load(rb))),
            TOp::Neg => Some(l.neg(l.load(ra))),
            TOp::Abs => Some(l.abs(l.load(ra))),
            op @ (TOp::Lt
            | TOp::Leq
            | TOp::Gt
            | TOp::Geq
            | TOp::Eq
            | TOp::Neq
            | TOp::And
            | TOp::Or
            | TOp::Xor
            | TOp::Not
            | TOp::Sign
            | TOp::Min
            | TOp::Max
            | TOp::Select) => Some(l.logic(op, l.load(ra), l.load(rb), l.load(rc))),
            _ => None,
        };
        match out {
            Some(v) => {
                // SAFETY: as above; the operands were read into `v` before this write
                let rd = unsafe { &mut *p.add(i.d as usize) };
                l.store(rd, v)
            }
            None => {
                // transcendental functions: per lane, through libm, in every build
                let (a, b, c) = (*ra, *rb, *rc);
                let mut o = [0.0; W];
                for q in 0..W {
                    o[q] = apply(i.op, a[q], b[q], c[q]);
                }
                // SAFETY: as above
                unsafe { p.add(i.d as usize).write(o) };
            }
        }
    }
}

/// Every register index of a tape is below `n`.
pub fn check_tape(ins: &[Ins], n: u32) -> bool {
    ins.iter().all(|i| i.a < n && i.b < n && i.c < n && i.d < n)
}

// ---------------------------------------------------------------- portable

/// `[f64; W]` arrays: the reference kernel and the fallback.
#[derive(Clone, Copy)]
pub struct Portable;

impl<const W: usize> Lanes<W> for Portable {
    type V = [f64; W];
    #[inline(always)]
    fn load(self, x: &[f64; W]) -> [f64; W] {
        *x
    }
    #[inline(always)]
    fn store(self, d: &mut [f64; W], v: [f64; W]) {
        *d = v;
    }
    #[inline(always)]
    fn add(self, a: [f64; W], b: [f64; W]) -> [f64; W] {
        std::array::from_fn(|q| a[q] + b[q])
    }
    #[inline(always)]
    fn sub(self, a: [f64; W], b: [f64; W]) -> [f64; W] {
        std::array::from_fn(|q| a[q] - b[q])
    }
    #[inline(always)]
    fn mul(self, a: [f64; W], b: [f64; W]) -> [f64; W] {
        std::array::from_fn(|q| a[q] * b[q])
    }
    #[inline(always)]
    fn div(self, a: [f64; W], b: [f64; W]) -> [f64; W] {
        std::array::from_fn(|q| a[q] / b[q])
    }
    #[inline(always)]
    fn neg(self, a: [f64; W]) -> [f64; W] {
        std::array::from_fn(|q| -a[q])
    }
    #[inline(always)]
    fn abs(self, a: [f64; W]) -> [f64; W] {
        std::array::from_fn(|q| a[q].abs())
    }
    #[inline(always)]
    fn logic(self, op: TOp, a: [f64; W], b: [f64; W], c: [f64; W]) -> [f64; W] {
        std::array::from_fn(|q| apply(op, a[q], b[q], c[q]))
    }
}

// ---------------------------------------------------------------- AVX2

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::Lanes;
    use crate::tape::{Ins, TOp};
    use std::arch::x86_64::*;

    /// Proof that the CPU has AVX2.
    #[derive(Clone, Copy)]
    pub struct Avx2(());

    impl Avx2 {
        /// The token, if [`has_avx2`](super::has_avx2) holds.
        pub fn detect() -> Option<Avx2> {
            if super::has_avx2() {
                Some(Avx2(()))
            } else {
                None
            }
        }
    }

    #[inline(always)]
    fn one() -> __m256d {
        unsafe { _mm256_set1_pd(1.0) }
    }
    #[inline(always)]
    fn truth(m: __m256d) -> __m256d {
        // mask (all ones / zero) -> 1.0 / 0.0
        unsafe { _mm256_and_pd(m, one()) }
    }
    #[inline(always)]
    fn nonzero(a: __m256d) -> __m256d {
        // a != 0.0 (NaN counts as non-zero, as in Rust)
        unsafe { _mm256_cmp_pd::<_CMP_NEQ_UQ>(a, _mm256_setzero_pd()) }
    }

    // SAFETY (every method): `self` proves AVX2 is available; loads and stores use whole [f64; 4] references.
    impl Lanes<4> for Avx2 {
        type V = __m256d;
        #[inline(always)]
        fn load(self, x: &[f64; 4]) -> __m256d {
            unsafe { _mm256_loadu_pd(x.as_ptr()) }
        }
        #[inline(always)]
        fn store(self, d: &mut [f64; 4], v: __m256d) {
            unsafe { _mm256_storeu_pd(d.as_mut_ptr(), v) }
        }
        #[inline(always)]
        fn add(self, a: __m256d, b: __m256d) -> __m256d {
            unsafe { _mm256_add_pd(a, b) }
        }
        #[inline(always)]
        fn sub(self, a: __m256d, b: __m256d) -> __m256d {
            unsafe { _mm256_sub_pd(a, b) }
        }
        #[inline(always)]
        fn mul(self, a: __m256d, b: __m256d) -> __m256d {
            unsafe { _mm256_mul_pd(a, b) }
        }
        #[inline(always)]
        fn div(self, a: __m256d, b: __m256d) -> __m256d {
            unsafe { _mm256_div_pd(a, b) }
        }
        #[inline(always)]
        fn neg(self, a: __m256d) -> __m256d {
            unsafe { _mm256_xor_pd(a, _mm256_set1_pd(-0.0)) }
        }
        #[inline(always)]
        fn abs(self, a: __m256d) -> __m256d {
            unsafe { _mm256_andnot_pd(_mm256_set1_pd(-0.0), a) }
        }
        #[inline(always)]
        fn logic(self, op: TOp, a: __m256d, b: __m256d, c: __m256d) -> __m256d {
            unsafe {
                match op {
                    TOp::Lt => truth(_mm256_cmp_pd::<_CMP_LT_OQ>(a, b)),
                    TOp::Leq => truth(_mm256_cmp_pd::<_CMP_LE_OQ>(a, b)),
                    TOp::Gt => truth(_mm256_cmp_pd::<_CMP_GT_OQ>(a, b)),
                    TOp::Geq => truth(_mm256_cmp_pd::<_CMP_GE_OQ>(a, b)),
                    TOp::Eq => truth(_mm256_cmp_pd::<_CMP_EQ_OQ>(a, b)),
                    TOp::Neq => truth(_mm256_cmp_pd::<_CMP_NEQ_UQ>(a, b)),
                    TOp::And => truth(_mm256_and_pd(nonzero(a), nonzero(b))),
                    TOp::Or => truth(_mm256_or_pd(nonzero(a), nonzero(b))),
                    TOp::Xor => truth(_mm256_xor_pd(nonzero(a), nonzero(b))),
                    TOp::Not => truth(_mm256_cmp_pd::<_CMP_EQ_OQ>(a, _mm256_setzero_pd())),
                    TOp::Sign => {
                        let z = _mm256_setzero_pd();
                        _mm256_sub_pd(
                            truth(_mm256_cmp_pd::<_CMP_GT_OQ>(a, z)),
                            truth(_mm256_cmp_pd::<_CMP_LT_OQ>(a, z)),
                        )
                    }
                    TOp::Min | TOp::Max => {
                        let pick_a = if op == TOp::Min {
                            _mm256_cmp_pd::<_CMP_LE_OQ>(a, b)
                        } else {
                            _mm256_cmp_pd::<_CMP_GE_OQ>(a, b)
                        };
                        let r = _mm256_blendv_pd(b, a, pick_a);
                        let nan = _mm256_cmp_pd::<_CMP_UNORD_Q>(a, b);
                        _mm256_blendv_pd(r, _mm256_set1_pd(f64::NAN), nan)
                    }
                    TOp::Select => _mm256_blendv_pd(c, b, nonzero(a)),
                    _ => unreachable!("not a logic op"),
                }
            }
        }
    }

    /// Eight lanes: two `__m256d` per value (more parameter sets per interpreted instruction).
    #[derive(Clone, Copy)]
    pub struct Avx2x2(pub Avx2);

    #[derive(Clone, Copy)]
    pub struct Y2(__m256d, __m256d);

    impl Lanes<8> for Avx2x2 {
        type V = Y2;
        #[inline(always)]
        fn load(self, x: &[f64; 8]) -> Y2 {
            unsafe { Y2(_mm256_loadu_pd(x.as_ptr()), _mm256_loadu_pd(x.as_ptr().add(4))) }
        }
        #[inline(always)]
        fn store(self, d: &mut [f64; 8], v: Y2) {
            unsafe {
                _mm256_storeu_pd(d.as_mut_ptr(), v.0);
                _mm256_storeu_pd(d.as_mut_ptr().add(4), v.1);
            }
        }
        #[inline(always)]
        fn add(self, a: Y2, b: Y2) -> Y2 {
            Y2(self.0.add(a.0, b.0), self.0.add(a.1, b.1))
        }
        #[inline(always)]
        fn sub(self, a: Y2, b: Y2) -> Y2 {
            Y2(self.0.sub(a.0, b.0), self.0.sub(a.1, b.1))
        }
        #[inline(always)]
        fn mul(self, a: Y2, b: Y2) -> Y2 {
            Y2(self.0.mul(a.0, b.0), self.0.mul(a.1, b.1))
        }
        #[inline(always)]
        fn div(self, a: Y2, b: Y2) -> Y2 {
            Y2(self.0.div(a.0, b.0), self.0.div(a.1, b.1))
        }
        #[inline(always)]
        fn neg(self, a: Y2) -> Y2 {
            Y2(self.0.neg(a.0), self.0.neg(a.1))
        }
        #[inline(always)]
        fn abs(self, a: Y2) -> Y2 {
            Y2(self.0.abs(a.0), self.0.abs(a.1))
        }
        #[inline(always)]
        fn logic(self, op: TOp, a: Y2, b: Y2, c: Y2) -> Y2 {
            Y2(self.0.logic(op, a.0, b.0, c.0), self.0.logic(op, a.1, b.1, c.1))
        }
    }

    /// `K` registers of four lanes per value: 16 and 32 lanes.
    macro_rules! wide {
        ($name:ident, $w:literal, $k:literal, $eval:ident) => {
            #[derive(Clone, Copy)]
            pub struct $name(pub Avx2);
            impl Lanes<$w> for $name {
                type V = [__m256d; $k];
                #[inline(always)]
                fn load(self, x: &[f64; $w]) -> [__m256d; $k] {
                    std::array::from_fn(|j| unsafe { _mm256_loadu_pd(x.as_ptr().add(4 * j)) })
                }
                #[inline(always)]
                fn store(self, d: &mut [f64; $w], v: [__m256d; $k]) {
                    for j in 0..$k {
                        unsafe { _mm256_storeu_pd(d.as_mut_ptr().add(4 * j), v[j]) }
                    }
                }
                #[inline(always)]
                fn add(self, a: Self::V, b: Self::V) -> Self::V {
                    std::array::from_fn(|j| self.0.add(a[j], b[j]))
                }
                #[inline(always)]
                fn sub(self, a: Self::V, b: Self::V) -> Self::V {
                    std::array::from_fn(|j| self.0.sub(a[j], b[j]))
                }
                #[inline(always)]
                fn mul(self, a: Self::V, b: Self::V) -> Self::V {
                    std::array::from_fn(|j| self.0.mul(a[j], b[j]))
                }
                #[inline(always)]
                fn div(self, a: Self::V, b: Self::V) -> Self::V {
                    std::array::from_fn(|j| self.0.div(a[j], b[j]))
                }
                #[inline(always)]
                fn neg(self, a: Self::V) -> Self::V {
                    std::array::from_fn(|j| self.0.neg(a[j]))
                }
                #[inline(always)]
                fn abs(self, a: Self::V) -> Self::V {
                    std::array::from_fn(|j| self.0.abs(a[j]))
                }
                #[inline(always)]
                fn logic(self, op: TOp, a: Self::V, b: Self::V, c: Self::V) -> Self::V {
                    std::array::from_fn(|j| self.0.logic(op, a[j], b[j], c[j]))
                }
            }
            #[target_feature(enable = "avx2")]
            pub unsafe fn $eval(tok: Avx2, ins: &[Ins], r: &mut [[f64; $w]]) {
                super::eval_lanes::<$w, $name>($name(tok), ins, r)
            }
        };
    }
    wide!(Avx2x4, 16, 4, eval16);
    wide!(Avx2x8, 32, 8, eval32);

    /// Dense block LU compiled with AVX2 for any lane count.
    #[target_feature(enable = "avx2")]
    pub unsafe fn factor_w<const W: usize>(n: usize, m: &mut [[f64; W]], piv: &mut [[f64; W]]) -> [bool; W] {
        pkt_linalg::linalg::lu_factor_lanes::<W>(n, m, piv)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn lu_solve_w<const W: usize>(n: usize, m: &[[f64; W]], piv: &[[f64; W]], b: &mut [[f64; W]]) {
        pkt_linalg::linalg::lu_solve_lanes::<W>(n, m, piv, b)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn eval8(tok: Avx2, ins: &[Ins], r: &mut [[f64; 8]]) {
        super::eval_lanes::<8, Avx2x2>(Avx2x2(tok), ins, r)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn factor8(n: usize, m: &mut [[f64; 8]], piv: &mut [[f64; 8]]) -> [bool; 8] {
        pkt_linalg::linalg::lu_factor_lanes::<8>(n, m, piv)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn lu_solve8(n: usize, m: &[[f64; 8]], piv: &[[f64; 8]], b: &mut [[f64; 8]]) {
        pkt_linalg::linalg::lu_solve_lanes::<8>(n, m, piv, b)
    }

    /// Compiled with AVX2 enabled so the lane operations inline into it.
    #[target_feature(enable = "avx2")]
    pub unsafe fn eval(tok: Avx2, ins: &[Ins], r: &mut [[f64; 4]]) {
        super::eval_lanes::<4, Avx2>(tok, ins, r)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn factor(n: usize, m: &mut [[f64; 4]], piv: &mut [[f64; 4]]) -> [bool; 4] {
        pkt_linalg::linalg::lu_factor_lanes::<4>(n, m, piv)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn lu_solve(n: usize, m: &[[f64; 4]], piv: &[[f64; 4]], b: &mut [[f64; 4]]) {
        pkt_linalg::linalg::lu_solve_lanes::<4>(n, m, piv, b)
    }
}
#[cfg(target_arch = "x86_64")]
pub use avx2::Avx2;

// ---------------------------------------------------------------- NEON

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::Lanes;
    use crate::tape::{Ins, TOp};
    use std::arch::aarch64::*;

    /// NEON is part of every aarch64 target Rust supports; the token keeps the pattern of the other kernels.
    #[derive(Clone, Copy)]
    pub struct Neon2x(());

    impl Neon2x {
        pub fn detect() -> Option<Neon2x> {
            if !super::portable_forced() && std::arch::is_aarch64_feature_detected!("neon") {
                Some(Neon2x(()))
            } else {
                None
            }
        }
    }

    #[derive(Clone, Copy)]
    pub struct V2(float64x2_t, float64x2_t);

    #[inline(always)]
    fn map2(a: V2, b: V2, f: impl Fn(float64x2_t, float64x2_t) -> float64x2_t) -> V2 {
        V2(f(a.0, b.0), f(a.1, b.1))
    }
    #[inline(always)]
    fn truth(m: uint64x2_t) -> float64x2_t {
        unsafe { vreinterpretq_f64_u64(vandq_u64(m, vreinterpretq_u64_f64(vdupq_n_f64(1.0)))) }
    }
    #[inline(always)]
    fn nonzero(a: float64x2_t) -> uint64x2_t {
        // a != 0.0: not (a == 0) (NaN counts as non-zero)
        unsafe { vmvnq_u32_u64(vceqq_f64(a, vdupq_n_f64(0.0))) }
    }
    #[inline(always)]
    unsafe fn vmvnq_u32_u64(m: uint64x2_t) -> uint64x2_t {
        vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(m)))
    }

    // SAFETY (every method): NEON is available on aarch64 (token from detect).
    impl Lanes<4> for Neon2x {
        type V = V2;
        #[inline(always)]
        fn load(self, x: &[f64; 4]) -> V2 {
            unsafe { V2(vld1q_f64(x.as_ptr()), vld1q_f64(x.as_ptr().add(2))) }
        }
        #[inline(always)]
        fn store(self, d: &mut [f64; 4], v: V2) {
            unsafe {
                vst1q_f64(d.as_mut_ptr(), v.0);
                vst1q_f64(d.as_mut_ptr().add(2), v.1);
            }
        }
        #[inline(always)]
        fn add(self, a: V2, b: V2) -> V2 {
            map2(a, b, |x, y| unsafe { vaddq_f64(x, y) })
        }
        #[inline(always)]
        fn sub(self, a: V2, b: V2) -> V2 {
            map2(a, b, |x, y| unsafe { vsubq_f64(x, y) })
        }
        #[inline(always)]
        fn mul(self, a: V2, b: V2) -> V2 {
            map2(a, b, |x, y| unsafe { vmulq_f64(x, y) })
        }
        #[inline(always)]
        fn div(self, a: V2, b: V2) -> V2 {
            map2(a, b, |x, y| unsafe { vdivq_f64(x, y) })
        }
        #[inline(always)]
        fn neg(self, a: V2) -> V2 {
            unsafe { V2(vnegq_f64(a.0), vnegq_f64(a.1)) }
        }
        #[inline(always)]
        fn abs(self, a: V2) -> V2 {
            unsafe { V2(vabsq_f64(a.0), vabsq_f64(a.1)) }
        }
        #[inline(always)]
        fn logic(self, op: TOp, a: V2, b: V2, c: V2) -> V2 {
            let one = |x: float64x2_t, y: float64x2_t, z: float64x2_t| -> float64x2_t {
                unsafe {
                    match op {
                        TOp::Lt => truth(vcltq_f64(x, y)),
                        TOp::Leq => truth(vcleq_f64(x, y)),
                        TOp::Gt => truth(vcgtq_f64(x, y)),
                        TOp::Geq => truth(vcgeq_f64(x, y)),
                        TOp::Eq => truth(vceqq_f64(x, y)),
                        TOp::Neq => truth(vmvnq_u32_u64(vceqq_f64(x, y))),
                        TOp::And => truth(vandq_u64(nonzero(x), nonzero(y))),
                        TOp::Or => truth(vorrq_u64(nonzero(x), nonzero(y))),
                        TOp::Xor => truth(veorq_u64(nonzero(x), nonzero(y))),
                        TOp::Not => truth(vceqq_f64(x, vdupq_n_f64(0.0))),
                        TOp::Sign => {
                            let zz = vdupq_n_f64(0.0);
                            vsubq_f64(truth(vcgtq_f64(x, zz)), truth(vcltq_f64(x, zz)))
                        }
                        TOp::Min | TOp::Max => {
                            let pick = if op == TOp::Min { vcleq_f64(x, y) } else { vcgeq_f64(x, y) };
                            let r = vbslq_f64(pick, x, y);
                            // unordered: neither x == x nor y == y
                            let ord = vandq_u64(vceqq_f64(x, x), vceqq_f64(y, y));
                            vbslq_f64(ord, r, vdupq_n_f64(f64::NAN))
                        }
                        TOp::Select => vbslq_f64(nonzero(x), y, z),
                        _ => unreachable!("not a logic op"),
                    }
                }
            };
            V2(one(a.0, b.0, c.0), one(a.1, b.1, c.1))
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn eval(tok: Neon2x, ins: &[Ins], r: &mut [[f64; 4]]) {
        super::eval_lanes::<4, Neon2x>(tok, ins, r)
    }
}
#[cfg(target_arch = "aarch64")]
pub use neon::Neon2x;

// ---------------------------------------------------------------- wasm simd128

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd128 {
    use super::Lanes;
    use crate::tape::{Ins, TOp};
    use core::arch::wasm32::*;

    /// simd128 is a compile-time feature on wasm (an engine without it refuses the module).
    #[derive(Clone, Copy)]
    pub struct Simd128(());

    impl Simd128 {
        pub fn detect() -> Option<Simd128> {
            if super::portable_forced() {
                None
            } else {
                Some(Simd128(()))
            }
        }
    }

    #[inline(always)]
    fn truth(m: v128) -> v128 {
        v128_and(m, f64x2_splat(1.0))
    }
    #[inline(always)]
    fn nonzero(a: v128) -> v128 {
        f64x2_ne(a, f64x2_splat(0.0))
    }

    impl Lanes<2> for Simd128 {
        type V = v128;
        #[inline(always)]
        fn load(self, x: &[f64; 2]) -> v128 {
            f64x2(x[0], x[1])
        }
        #[inline(always)]
        fn store(self, d: &mut [f64; 2], v: v128) {
            d[0] = f64x2_extract_lane::<0>(v);
            d[1] = f64x2_extract_lane::<1>(v);
        }
        #[inline(always)]
        fn add(self, a: v128, b: v128) -> v128 {
            f64x2_add(a, b)
        }
        #[inline(always)]
        fn sub(self, a: v128, b: v128) -> v128 {
            f64x2_sub(a, b)
        }
        #[inline(always)]
        fn mul(self, a: v128, b: v128) -> v128 {
            f64x2_mul(a, b)
        }
        #[inline(always)]
        fn div(self, a: v128, b: v128) -> v128 {
            f64x2_div(a, b)
        }
        #[inline(always)]
        fn neg(self, a: v128) -> v128 {
            f64x2_neg(a)
        }
        #[inline(always)]
        fn abs(self, a: v128) -> v128 {
            f64x2_abs(a)
        }
        #[inline(always)]
        fn logic(self, op: TOp, a: v128, b: v128, c: v128) -> v128 {
            match op {
                TOp::Lt => truth(f64x2_lt(a, b)),
                TOp::Leq => truth(f64x2_le(a, b)),
                TOp::Gt => truth(f64x2_gt(a, b)),
                TOp::Geq => truth(f64x2_ge(a, b)),
                TOp::Eq => truth(f64x2_eq(a, b)),
                TOp::Neq => truth(f64x2_ne(a, b)),
                TOp::And => truth(v128_and(nonzero(a), nonzero(b))),
                TOp::Or => truth(v128_or(nonzero(a), nonzero(b))),
                TOp::Xor => truth(v128_xor(nonzero(a), nonzero(b))),
                TOp::Not => truth(f64x2_eq(a, f64x2_splat(0.0))),
                TOp::Sign => {
                    let z = f64x2_splat(0.0);
                    f64x2_sub(truth(f64x2_gt(a, z)), truth(f64x2_lt(a, z)))
                }
                TOp::Min | TOp::Max => {
                    let pick = if op == TOp::Min { f64x2_le(a, b) } else { f64x2_ge(a, b) };
                    let r = v128_bitselect(a, b, pick);
                    let ord = v128_and(f64x2_eq(a, a), f64x2_eq(b, b));
                    v128_bitselect(r, f64x2_splat(f64::NAN), ord)
                }
                TOp::Select => v128_bitselect(b, c, nonzero(a)),
                _ => unreachable!("not a logic op"),
            }
        }
    }

    /// # Safety
    /// As [`super::eval_lanes`].
    pub unsafe fn eval(tok: Simd128, ins: &[Ins], r: &mut [[f64; 2]]) {
        super::eval_lanes::<2, Simd128>(tok, ins, r)
    }

    /// `K` f64x2 registers per value: 4 lanes (K = 2) and 8 lanes (K = 4), each pair of lanes through the 2-lane
    /// operations above (the same instructions per lane, so the same bits as the portable kernel). Feature
    /// `simd128-wide` only.
    #[cfg(feature = "simd128-wide")]
    macro_rules! wide {
        ($name:ident, $w:literal, $k:literal, $eval:ident) => {
            #[derive(Clone, Copy)]
            pub struct $name(pub Simd128);
            // SAFETY (load, store): the 16 bytes at lane 2j of a [f64; W] reference are in bounds (j < K = W / 2);
            // v128_load and v128_store need no alignment
            impl Lanes<$w> for $name {
                type V = [v128; $k];
                #[inline(always)]
                fn load(self, x: &[f64; $w]) -> [v128; $k] {
                    std::array::from_fn(|j| unsafe { v128_load(x.as_ptr().add(2 * j) as *const v128) })
                }
                #[inline(always)]
                fn store(self, d: &mut [f64; $w], v: [v128; $k]) {
                    for j in 0..$k {
                        unsafe { v128_store(d.as_mut_ptr().add(2 * j) as *mut v128, v[j]) }
                    }
                }
                #[inline(always)]
                fn add(self, a: Self::V, b: Self::V) -> Self::V {
                    std::array::from_fn(|j| self.0.add(a[j], b[j]))
                }
                #[inline(always)]
                fn sub(self, a: Self::V, b: Self::V) -> Self::V {
                    std::array::from_fn(|j| self.0.sub(a[j], b[j]))
                }
                #[inline(always)]
                fn mul(self, a: Self::V, b: Self::V) -> Self::V {
                    std::array::from_fn(|j| self.0.mul(a[j], b[j]))
                }
                #[inline(always)]
                fn div(self, a: Self::V, b: Self::V) -> Self::V {
                    std::array::from_fn(|j| self.0.div(a[j], b[j]))
                }
                #[inline(always)]
                fn neg(self, a: Self::V) -> Self::V {
                    std::array::from_fn(|j| self.0.neg(a[j]))
                }
                #[inline(always)]
                fn abs(self, a: Self::V) -> Self::V {
                    std::array::from_fn(|j| self.0.abs(a[j]))
                }
                #[inline(always)]
                fn logic(self, op: TOp, a: Self::V, b: Self::V, c: Self::V) -> Self::V {
                    std::array::from_fn(|j| self.0.logic(op, a[j], b[j], c[j]))
                }
            }

            /// # Safety
            /// As [`super::eval_lanes`].
            pub unsafe fn $eval(tok: Simd128, ins: &[Ins], r: &mut [[f64; $w]]) {
                super::eval_lanes::<$w, $name>($name(tok), ins, r)
            }
        };
    }
    #[cfg(feature = "simd128-wide")]
    wide!(Simd128x2, 4, 2, eval4);
    #[cfg(feature = "simd128-wide")]
    wide!(Simd128x4, 8, 4, eval8);
}
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub use simd128::Simd128;

// ---------------------------------------------------------------- dispatch

/// Reinterpret `[[f64; W]]` as `[[f64; K]]` when `W == K` (a no-op cast used by the dispatch).
#[inline(always)]
#[allow(dead_code)]
fn as_k<const W: usize, const K: usize>(r: &mut [[f64; W]]) -> &mut [[f64; K]] {
    assert_eq!(W, K);
    // SAFETY: W == K, so both element types are the same type
    unsafe { std::slice::from_raw_parts_mut(r.as_mut_ptr() as *mut [f64; K], r.len()) }
}

#[inline(always)]
#[allow(dead_code)]
fn as_k_ref<const W: usize, const K: usize>(r: &[[f64; W]]) -> &[[f64; K]] {
    assert_eq!(W, K);
    // SAFETY: W == K
    unsafe { std::slice::from_raw_parts(r.as_ptr() as *const [f64; K], r.len()) }
}

/// The native code [`run`] uses for a tape at `W` lanes.
enum Native<'a> {
    One(&'a crate::jit::Code),
    Wide(&'a crate::jit::WideCode),
}

/// The code `run` takes for `t` at `W` lanes: the tape has code for `W` lanes (one lane: `jit::compile`; 8 and 16:
/// `jit::compile_wide`, and only while the AVX2 kernels are used, [`has_avx2`] / [`force_portable`]) and the JIT is
/// on ([`crate::jit::set_enabled`]); None: the interpreter. The one decision of [`run`] and [`runs_code`].
#[inline(always)]
fn native<const W: usize>(t: &Tape) -> Option<Native<'_>> {
    if W == 1 {
        if let Some(c) = &t.jit {
            if crate::jit::enabled() {
                return Some(Native::One(c));
            }
        }
    } else if W == 8 || W == 16 {
        if let Some(c) = &t.wide[usize::from(W == 16)] {
            if crate::jit::enabled() && has_avx2() {
                return Some(Native::Wide(c));
            }
        }
    }
    None
}

/// Whether [`run`] evaluates `t` at `W` lanes with native code (else with the interpreter): see `native`, the
/// decision `run` itself makes.
pub fn runs_code<const W: usize>(t: &Tape) -> bool {
    native::<W>(t).is_some()
}

/// Evaluate a [`Tape`]: with its native code when [`runs_code`] (the same bits as the interpreter), else as
/// [`eval`].
#[inline(always)]
pub fn run<const W: usize>(t: &Tape, r: &mut [[f64; W]]) {
    if r.len() < t.regs() {
        short_file(r.len(), t.regs());
    }
    // SAFETY: r.len() >= t.regs() (checked above)
    unsafe { run_unchecked::<W>(t, r) }
}

/// [`run`] without its check of the register file, for a caller that checked it once for several runs.
///
/// # Safety
/// `r.len() >= t.regs()`.
#[inline(always)]
pub unsafe fn run_unchecked<const W: usize>(t: &Tape, r: &mut [[f64; W]]) {
    debug_assert!(r.len() >= t.regs());
    match native::<W>(t) {
        // SAFETY: the code uses the tape's registers (its register count is `t.regs()`, made from the same
        // instructions), and r.len() >= t.regs() (the precondition); `native` gives One only at W = 1
        Some(Native::One(c)) => unsafe { c.run_unchecked(as_k::<W, 1>(r)) },
        // SAFETY: `native` gives Wide only at W = 8 or 16 from the slot of W, which holds code made for W lanes
        // (`jit::compile_wide`, only where the CPU has AVX2, and only while the AVX2 kernels are used); it uses the
        // tape's registers, and r.len() >= t.regs() (the precondition)
        Some(Native::Wide(c)) => unsafe { c.run_unchecked::<W>(r) },
        // SAFETY: every register index of `t` is below `t.regs()` <= r.len() (the precondition)
        None => unsafe { eval_unchecked::<W>(t, r) },
    }
}

#[cold]
#[inline(never)]
fn short_file(len: usize, need: usize) -> ! {
    panic!("register file of {len} for a tape that uses {need} registers")
}

/// Evaluate a tape with the best kernel for `W` lanes on this machine.
#[inline]
pub fn eval<const W: usize>(ins: &[Ins], r: &mut [[f64; W]]) {
    let need = crate::tape::regs_used(ins);
    if r.len() < need {
        short_file(r.len(), need);
    }
    // SAFETY: every register index of `ins` is below `need` <= r.len() (checked above)
    unsafe { eval_unchecked::<W>(ins, r) }
}

/// [`eval`] without the register check (the hot paths reach it through [`run`], which checks once per tape).
///
/// # Safety
/// As [`eval_lanes`].
#[inline(always)]
pub(crate) unsafe fn eval_unchecked<const W: usize>(ins: &[Ins], r: &mut [[f64; W]]) {
    if W == 1 {
        // SAFETY: the caller's precondition
        unsafe { eval1(ins, as_k::<W, 1>(r)) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if W == 4 {
        if let Some(tok) = Avx2::detect() {
            // SAFETY: the token proves AVX2; the registers: the caller's precondition
            unsafe { avx2::eval(tok, ins, as_k::<W, 4>(r)) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if W == 8 {
        if let Some(tok) = Avx2::detect() {
            // SAFETY: the token proves AVX2; the registers: the caller's precondition
            unsafe { avx2::eval8(tok, ins, as_k::<W, 8>(r)) };
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if W == 16 || W == 32 {
        if let Some(tok) = Avx2::detect() {
            // SAFETY: the token proves AVX2
            unsafe {
                if W == 16 {
                    avx2::eval16(tok, ins, as_k::<W, 16>(r))
                } else {
                    avx2::eval32(tok, ins, as_k::<W, 32>(r))
                }
            };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if W == 4 {
        if let Some(tok) = Neon2x::detect() {
            // SAFETY: the token proves NEON
            unsafe { neon::eval(tok, ins, as_k::<W, 4>(r)) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if W == 2 {
        if let Some(tok) = Simd128::detect() {
            // SAFETY: the caller's precondition
            unsafe { simd128::eval(tok, ins, as_k::<W, 2>(r)) };
            return;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", feature = "simd128-wide"))]
    if W == 4 || W == 8 {
        if let Some(tok) = Simd128::detect() {
            // SAFETY: the caller's precondition
            unsafe {
                if W == 4 {
                    simd128::eval4(tok, ins, as_k::<W, 4>(r))
                } else {
                    simd128::eval8(tok, ins, as_k::<W, 8>(r))
                }
            };
            return;
        }
    }
    // SAFETY: the caller's precondition
    unsafe { eval_lanes::<W, Portable>(Portable, ins, r) }
}

/// One lane, without the lane abstraction: per instruction exactly `apply(op, a, b, c)`, which is what the portable
/// kernel computes per lane, so the bits are those of `eval_lanes::<1, Portable>` (`tests` compare them); only the
/// operands an operation reads are loaded, and the result is stored directly.
///
/// # Safety
/// As [`eval_lanes`].
unsafe fn eval1(ins: &[Ins], r: &mut [[f64; 1]]) {
    let n = r.len();
    let p = r.as_mut_ptr() as *mut f64;
    for i in ins {
        debug_assert!((i.a as usize) < n && (i.b as usize) < n && (i.c as usize) < n && (i.d as usize) < n);
        // SAFETY: indices are below r.len() (the caller's precondition); `[f64; 1]` is laid out as `f64`; the
        // operands are read before the destination is written
        unsafe {
            let a = *p.add(i.a as usize);
            let v = match i.op {
                TOp::Copy => a,
                TOp::Add => a + *p.add(i.b as usize),
                TOp::Sub => a - *p.add(i.b as usize),
                TOp::Mul => a * *p.add(i.b as usize),
                TOp::Div => a / *p.add(i.b as usize),
                TOp::Neg => -a,
                op => apply_cold(op, a, *p.add(i.b as usize), *p.add(i.c as usize)),
            };
            *p.add(i.d as usize) = v;
        }
    }
}

/// `dst[r] = [src[r][0]; W]` for every register `r` of `regs`. The broadcast sensitivities copy the one-lane primal
/// values into the W lanes with it; inlined, so a caller compiled for AVX2 gets the AVX2 stores.
#[inline(always)]
pub fn broadcast_regs<const W: usize>(dst: &mut [[f64; W]], src: &[[f64; 1]], regs: &[u32]) {
    let (len, need) = (dst.len().min(src.len()), regs_bound(regs));
    if need > len as u64 {
        reg_out_of_range(need - 1, len);
    }
    // SAFETY: every register of `regs` is below need <= len of both (checked above)
    unsafe { broadcast_regs_unchecked::<W>(dst, src, regs) }
}

/// One more than the largest register of `regs` (0 for none): the register file length a copy of them needs. In
/// u64, so register u32::MAX gives 2^32 on every target (a usize would wrap to 0 on 32-bit ones). A vectorised
/// maximum (`fold` with `u32::max` vectorises; `Iterator::max` keeps the last of equal elements and does not).
#[inline]
pub fn regs_bound(regs: &[u32]) -> u64 {
    if regs.is_empty() {
        0
    } else {
        u64::from(regs.iter().fold(0u32, |m, &r| m.max(r))) + 1
    }
}

/// [`broadcast_regs`] without its check, for a caller that checked the register list once ([`regs_bound`]) and
/// copies it many times.
///
/// # Safety
/// Every register of `regs` is below `dst.len()` and `src.len()` (`regs_bound(regs)` <= both).
#[inline(always)]
pub unsafe fn broadcast_regs_unchecked<const W: usize>(dst: &mut [[f64; W]], src: &[[f64; 1]], regs: &[u32]) {
    debug_assert!(regs_bound(regs) <= dst.len().min(src.len()) as u64);
    let (d, s) = (dst.as_mut_ptr(), src.as_ptr());
    for &r in regs {
        let r = r as usize;
        // SAFETY: r < both lengths (the precondition)
        unsafe { *d.add(r) = [(*s.add(r))[0]; W] };
    }
}

#[cold]
#[inline(never)]
fn reg_out_of_range(r: u64, len: usize) -> ! {
    panic!("register {r} out of range (register files of {len})")
}

/// [`apply`] out of line: the rarer operations stay out of [`eval1`]'s loop.
#[inline(never)]
fn apply_cold(op: TOp, a: f64, b: f64, c: f64) -> f64 {
    apply(op, a, b, c)
}

/// Evaluate a tape with the portable kernel (the reference of the kernel tests).
pub fn eval_portable<const W: usize>(ins: &[Ins], r: &mut [[f64; W]]) {
    let need = crate::tape::regs_used(ins);
    if r.len() < need {
        short_file(r.len(), need);
    }
    // SAFETY: every register index of `ins` is below `need` <= r.len() (checked above)
    unsafe { eval_lanes::<W, Portable>(Portable, ins, r) }
}

/// Factor `m` in place (see `linalg::lu_factor_lanes`).
#[inline]
pub fn factor<const W: usize>(n: usize, m: &mut [[f64; W]], piv: &mut [[f64; W]]) -> [bool; W] {
    if W == 1 {
        let (m1, p1) = (as_k::<W, 1>(m).as_flattened_mut(), as_k::<W, 1>(piv).as_flattened_mut());
        // the common block sizes inline, the others by call (the same body: the same bits)
        let ok = match n {
            1 => linalg::lu_factor1_small::<1>(m1, p1),
            2 => linalg::lu_factor1_small::<2>(m1, p1),
            _ => linalg::lu_factor1(n, m1, p1),
        };
        return [ok; W];
    }
    #[cfg(target_arch = "x86_64")]
    if W == 4 && has_avx2() {
        // SAFETY: AVX2 was detected at run time
        let ok = unsafe { avx2::factor(n, as_k::<W, 4>(m), as_k::<W, 4>(piv)) };
        let mut out = [true; W];
        out.copy_from_slice(&ok[..W]);
        return out;
    }
    #[cfg(target_arch = "x86_64")]
    if W == 8 && has_avx2() {
        // SAFETY: AVX2 was detected at run time
        let ok = unsafe { avx2::factor8(n, as_k::<W, 8>(m), as_k::<W, 8>(piv)) };
        let mut out = [true; W];
        out.copy_from_slice(&ok[..W]);
        return out;
    }
    #[cfg(target_arch = "x86_64")]
    if W >= 16 && has_avx2() {
        // SAFETY: AVX2 was detected at run time
        return unsafe { avx2::factor_w::<W>(n, m, piv) };
    }
    linalg::lu_factor_lanes::<W>(n, m, piv)
}

/// Solve with factors of [`factor`].
#[inline]
pub fn lu_solve<const W: usize>(n: usize, m: &[[f64; W]], piv: &[[f64; W]], b: &mut [[f64; W]]) {
    if W == 1 {
        let (m1, p1, b1) = (as_k_ref::<W, 1>(m).as_flattened(), as_k_ref::<W, 1>(piv).as_flattened(), as_k::<W, 1>(b).as_flattened_mut());
        // the common block sizes inline, the others by call (the same body: the same bits)
        match n {
            1 => linalg::lu_solve1_small::<1>(m1, p1, b1),
            2 => linalg::lu_solve1_small::<2>(m1, p1, b1),
            _ => linalg::lu_solve1(n, m1, p1, b1),
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if W == 4 && has_avx2() {
        // SAFETY: AVX2 was detected at run time
        unsafe { avx2::lu_solve(n, as_k_ref::<W, 4>(m), as_k_ref::<W, 4>(piv), as_k::<W, 4>(b)) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if W == 8 && has_avx2() {
        // SAFETY: AVX2 was detected at run time
        unsafe { avx2::lu_solve8(n, as_k_ref::<W, 8>(m), as_k_ref::<W, 8>(piv), as_k::<W, 8>(b)) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if W >= 16 && has_avx2() {
        // SAFETY: AVX2 was detected at run time
        unsafe { avx2::lu_solve_w::<W>(n, m, piv, b) };
        return;
    }
    linalg::lu_solve_lanes::<W>(n, m, piv, b)
}
