//! Compiling a model into blocks, and integrating it: Runge-Kutta, Radau5, BDF and LSODA, events, steady states, forward sensitivities and adjoints.
//!
//! Part of phoskintime-core; the `phoskintime-core` crate (library `pktcore`) re-exports every module.

pub mod grad;
pub mod integrate;
pub mod solver;
pub mod scan;
pub mod steady;
pub mod structure;

pub use grad::{adjoint, sens};
pub use integrate::{lsoda, multistep, rk, tableaux};
