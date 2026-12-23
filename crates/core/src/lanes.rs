//! Lane kernels and their instruction-set dispatch.
//!
//! The solver is written once, generic over the lane count `W` (one parameter set per lane, `[f64; W]` values).
//! The hot kernels (tape evaluation, the block solves) are compiled twice on x86-64: a portable body and the same
//! body inside `#[target_feature(enable = "avx2")]`, chosen at run time (`std::is_x86_feature_detected`). With
//! `W = 4` the AVX2 body runs one 256-bit register per value (f64x4); without AVX2 the same code runs on two SSE2
//! registers. On ARM64 a `W = 4` value is two NEON f64x2 registers; on WebAssembly with `simd128`, `W = 2` is one
//! v128 register. `W = 1` is the scalar build. No fused multiply-add is used, so every variant rounds alike.

use crate::linalg;
use crate::tape::{eval_body, Ins};
use std::sync::atomic::{AtomicU8, Ordering};

static ISA: AtomicU8 = AtomicU8::new(0); // 0 unknown, 1 portable, 2 avx2
static FORCE_PORTABLE: AtomicU8 = AtomicU8::new(0);

/// Use the portable kernels even where AVX2 is available (for the scalar-against-SIMD benchmarks).
pub fn force_portable(on: bool) {
    FORCE_PORTABLE.store(on as u8, Ordering::Relaxed);
}

#[inline]
pub fn has_avx2() -> bool {
    if FORCE_PORTABLE.load(Ordering::Relaxed) == 1 {
        return false;
    }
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

/// Name of the kernel set in use for `W` lanes.
pub fn isa_name(w: usize) -> &'static str {
    if w == 1 {
        "scalar"
    } else if has_avx2() {
        "avx2"
    } else if cfg!(target_arch = "wasm32") {
        if cfg!(target_feature = "simd128") {
            "simd128"
        } else {
            "wasm-scalar-lanes"
        }
    } else if cfg!(target_arch = "aarch64") {
        "neon"
    } else {
        "sse2"
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn eval_avx2<const W: usize>(ins: &[Ins], r: &mut [[f64; W]]) {
    eval_body::<W>(ins, r)
}

/// Evaluate a tape.
#[inline]
pub fn eval<const W: usize>(ins: &[Ins], r: &mut [[f64; W]]) {
    #[cfg(target_arch = "x86_64")]
    {
        if W > 1 && has_avx2() {
            // SAFETY: AVX2 was detected at run time.
            unsafe { eval_avx2::<W>(ins, r) };
            return;
        }
    }
    eval_body::<W>(ins, r)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn newton_avx2<const W: usize>(n: usize, m: &mut [[f64; W]], rhs: &mut [[f64; W]]) -> [bool; W] {
    linalg::solve_lanes::<W>(n, m, rhs)
}

/// Solve `m x = rhs` in place (`m` row-major `n x n`, overwritten), every lane with its own partial pivoting.
/// Returns per lane whether the matrix was regular.
#[inline]
pub fn solve<const W: usize>(n: usize, m: &mut [[f64; W]], rhs: &mut [[f64; W]]) -> [bool; W] {
    #[cfg(target_arch = "x86_64")]
    {
        if W > 1 && has_avx2() {
            // SAFETY: AVX2 was detected at run time.
            return unsafe { newton_avx2::<W>(n, m, rhs) };
        }
    }
    linalg::solve_lanes::<W>(n, m, rhs)
}
