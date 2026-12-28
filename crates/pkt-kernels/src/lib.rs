//! Register tapes and the lane kernels that evaluate them (AVX2, NEON, simd128, portable).
//!
//! - [`tape`]: the formulas of a model as straight-line instructions ([`tape::Ins`], [`tape::TOp`]) over a register
//!   file with one value per lane. [`tape::Builder`] makes them from expressions, folding constants, sharing common
//!   subexpressions and generating derivative instructions; [`tape::Tape`] is the finished result.
//! - [`lanes`]: [`lanes::run`] evaluates a tape at `W` lanes, choosing the instruction set; the [`lanes::Lanes`]
//!   trait is what each one implements, and [`lanes::Portable`] is the scalar reference. [`lanes::factor`] and
//!   [`lanes::lu_solve`] dispatch the block solves of `pkt-linalg`. `PKTCORE_PORTABLE=1` (or
//!   [`lanes::force_portable`]) forces the portable kernels.
//! - [`jit`]: native code for the tapes, at one lane through Cranelift and at 8 and 16 lanes as AVX2 code written
//!   directly. `PKTCORE_JIT=0` (or [`jit::set_enabled`]) switches it off.
//!
//! The portable kernels are the reference: the other kernels and the native code are written to give the same bits
//! (the exceptions and the tests that check this are described in [`lanes`] and [`jit`]).
//!
//! # In the workspace
//!
//! Uses `pkt-model` (expressions, errors) and `pkt-linalg`. Used by `pkt-sim`, `pkt-problem`, `pkt-fit`, `pkt-bif`, `pkt-wasm` and the
//! facade `phoskintime-core` (library `pktcore`), which re-exports every module.
//!
//! # Cargo features
//!
//! - `jit` (off by default): builds the Cranelift dependencies and the native code; x86-64 only. Without it, or on
//!   another architecture, [`jit::AVAILABLE`] is false and tapes are interpreted.
//! - `simd128-wide` (off by default): the 4- and 8-lane simd128 kernels on wasm32, the feature of `pkt-wasm` of the
//!   same name. Without it the portable kernels serve those lane counts.

pub mod tape;
pub mod lanes;
pub mod jit;
