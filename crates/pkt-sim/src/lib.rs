//! Compiling a model into state blocks, and integrating it.
//!
//! - [`solver`]: [`solver::Compiled`], the model compiled once (its formulas as tapes from `pkt-kernels`, its states
//!   split into blocks by [`structure`]); [`solver::Compiled::simulate`] runs it with [`solver::SimOptions`] and gives
//!   a [`solver::SimResult`].
//! - [`integrate`]: the time integrators, chosen by [`integrate::rk::Method`]: Runge-Kutta (explicit, diagonally
//!   implicit, ESDIRK), Radau5, BDF and LSODA ([`integrate::lsoda`], [`integrate::multistep`]).
//! - [`scan`]: batches of parameter samples; [`steady`]: rest states; [`grad`]: forward sensitivities
//!   ([`grad::sens`]) and adjoints ([`grad::adjoint`]).
//!
//! # In the workspace
//!
//! Uses `pkt-model`, `pkt-linalg` and `pkt-kernels`, and `faer`. Used by `pkt-problem`, `pkt-fit`, `pkt-bif` and
//! `pkt-wasm`, and by the facade `phoskintime-core` (library `pktcore`), which re-exports the modules.
//!
//! # Cargo features
//!
//! - `jit` (off by default): `pkt-kernels/jit`, native code for the one-lane tapes on x86-64.

pub mod grad;
pub mod integrate;
pub mod solver;
pub mod scan;
pub mod steady;
pub mod structure;

pub use grad::{adjoint, sens};
pub use integrate::{extrapolation, lsoda, multistep, patankar, rk, tableaux};
