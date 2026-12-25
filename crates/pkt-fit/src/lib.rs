//! Least-squares fits of a problem: phoskintime-core's TRF (`pkt-trf`) by default, or basin's optimizers.
//!
//! Part of phoskintime-core; the `phoskintime-core` crate (library `pktcore`) re-exports every module.

pub mod bands;
pub mod fit;
pub mod gsa;
pub mod laplace;
pub mod optima;
pub mod profile;
mod rng;
