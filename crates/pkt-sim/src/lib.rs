//! Compiling a model into blocks, and integrating it: Runge-Kutta, Radau5, BDF and LSODA, events, steady states, forward sensitivities and adjoints.
//!
//! Part of phoskintime-core; the `phoskintime-core` crate (library `pktcore`) re-exports every module.

pub mod structure;
pub mod solver;
pub mod rk;
pub mod tableaux;
pub mod multistep;
pub mod lsoda;
pub mod steady;
pub mod sens;
pub mod adjoint;
