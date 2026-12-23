//! phoskintime-core: a block solver and optimizer for PTM cascade models (PhosKinTime issue #110).
//!
//! A model in the plain-data format `phoskintime-core-model/1` (written from PhosKinTime's plan) is compiled once:
//! its formulas become register tapes evaluated over SIMD lanes (one parameter set per lane), its states are split
//! into blocks (the strongly connected components of the state dependency graph) solved in their topological order,
//! each with an exact block Jacobian; a block that is linear in its own states takes one direct solve per stage.
//! The integrator is an L-stable SDIRK method with error control over the worst lane.
//!
//! The crate knows no model family: what the format cannot express is refused by name at load time
//! ([`CoreError::Unsupported`]).

pub mod adjoint;
pub mod error;
pub mod expr;
pub mod fit;
pub mod lanes;
pub mod lsoda;
pub mod model;
pub mod multistep;
pub mod problem;
pub mod rk;
pub mod sens;
pub mod solver;
pub mod tableaux;
pub mod steady;
pub mod structure;
pub mod tape;
pub mod linalg;

pub use error::CoreError;
pub use model::Model;
pub use solver::{Compiled, SimOptions, SimResult};

/// Version of the crate (and of the formats it reads).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
