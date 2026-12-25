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

pub use pkt_sim::adjoint;
pub use pkt_fit::bands;
pub use pkt_model::error;
pub use pkt_model::expr;
pub use pkt_fit::fit;
pub use pkt_fit::gsa;
pub use pkt_kernels::jit;
pub use pkt_kernels::lanes;
pub use pkt_fit::laplace;
pub use pkt_linalg::linalg;
pub use pkt_sim::lsoda;
pub use pkt_model::model;
pub use pkt_fit::optima;
pub use pkt_sim::multistep;
pub use pkt_fit::profile;
pub use pkt_problem::problem;
pub use pkt_sim::rk;
pub use pkt_sim::scan;
pub use pkt_sim::sens;
pub use pkt_sim::solver;
pub use pkt_sim::steady;
pub use pkt_sim::structure;
pub use pkt_sim::tableaux;
pub use pkt_kernels::tape;

pub use error::CoreError;
pub use model::Model;
pub use solver::{Compiled, SimOptions, SimResult};

/// Version of the crate (and of the formats it reads).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
