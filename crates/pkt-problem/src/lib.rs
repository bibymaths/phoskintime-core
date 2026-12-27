//! The problem `phoskintime-core-problem/1`: a model, its parameter table and its measurements, and the objective
//! on them.
//!
//! - [`problem::Problem`]: loaded with [`problem::Problem::from_json`], which compiles the model;
//! - [`problem::Problem::evaluate`]: residuals, cost terms and negative log-likelihood ([`problem::Eval`]) at a
//!   parameter vector, and [`problem::Problem::evaluate_lanes`] for several vectors in one batch;
//! - [`problem::Problem::jacobian_auto`]: the residuals with their Jacobian from forward sensitivities.
//!
//! The format, the residuals, the priors (correlated ones included) and the handling of PEtab conditions are
//! specified in [`problem`].
//!
//! # In the workspace
//!
//! Uses `pkt-model`, `pkt-kernels` and `pkt-sim` (compilation, simulation, sensitivities). Used by `pkt-fit` and the
//! facade `phoskintime-core` (library `pktcore`), which re-exports the module. No cargo features.

pub mod prior;
pub mod problem;
