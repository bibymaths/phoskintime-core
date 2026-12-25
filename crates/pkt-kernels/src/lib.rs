//! Register tapes and the lane kernels that evaluate them (AVX2, NEON, simd128, portable).
//!
//! Part of phoskintime-core; the `phoskintime-core` crate (library `pktcore`) re-exports every module.

pub mod tape;
pub mod lanes;
pub mod jit;
