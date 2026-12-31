//! phoskintime-core: a block solver and optimizer for PTM cascade models (PhosKinTime issue #110).
//!
//! This is the facade crate (package `phoskintime-core`, library `pktcore`): the code lives in the `pkt-*` crates
//! of the workspace and every module of the model, linear-algebra, kernel, solver, problem and fit crates is
//! re-exported here, so a host needs this one dependency.
//!
//! # Pipeline
//!
//! - A model in the plain-data format `phoskintime-core-model/1` ([`Model::from_json`], written from PhosKinTime's
//!   plan) is compiled once ([`Compiled::new`]): its formulas become register tapes ([`tape`]) evaluated over SIMD
//!   lanes ([`lanes`], one parameter set per lane), and its states are split into blocks, the strongly connected
//!   components of the state dependency graph ([`structure`]), solved in their topological order.
//! - [`Compiled::simulate`] integrates it ([`solver`]). [`SimOptions::method`](solver::SimOptions::method) selects
//!   an [`rk::Method`]: Runge-Kutta methods (explicit, diagonally implicit, ESDIRK), Radau5, BDF or LSODA. The
//!   default of [`SimOptions`] is the L-stable SDIRK4; implicit stages are solved block by block on the exact block
//!   Jacobian, and lanes share the step control, which follows the worst lane.
//! - Around a run: batches of parameter samples ([`scan`]), rest states ([`steady`]), forward sensitivities
//!   ([`sens`]) and adjoints ([`adjoint`]).
//! - An estimation problem `phoskintime-core-problem/1` ([`problem::Problem`]) adds parameters, measurements and
//!   priors and gives residuals and their Jacobian.
//! - On a problem: least-squares fits ([`fit`]), distinct optima of a multistart ([`optima`]), profile likelihoods
//!   ([`profile`]), the Laplace approximation ([`laplace`]), the log density at many points ([`density`]) and bands
//!   of curves ([`bands`]). Global sensitivity designs and estimators are in [`gsa`].
//!
//! The crate knows no model family: what the format cannot express is refused by name at load time
//! ([`CoreError::Unsupported`]).
//!
//! # In the workspace
//!
//! Depends on `pkt-model`, `pkt-linalg`, `pkt-kernels`, `pkt-sim`, `pkt-problem` and `pkt-fit` (which uses
//! `pkt-trf`). Used by `pkt-cli` (the command-line tools) and `pkt-capi` (the Python bindings). `pkt-bif`, `pkt-sbml`, `pkt-report` and `pkt-wasm` are
//! separate crates and are not re-exported here.
//!
//! # Cargo features
//!
//! - `jit` (off by default): native code for the tapes, see [`jit`]. It enables the `jit` features of `pkt-sim` and
//!   `pkt-kernels`; x86-64 only.

pub use pkt_sim::adjoint;
pub use pkt_sim::extrapolation;
pub use pkt_sim::grad::global_error;
pub use pkt_sim::patankar;
pub use pkt_model::tangent;
pub use pkt_fit::bands;
pub use pkt_fit::density;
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
pub use pkt_fit::starts;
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
pub use solver::{Compiled, SimOptions, SimResult, OutputMode, StepControl, Y0Mode};

/// The rest state a model with a `steady_state` start begins at (its constants, t0 = 0), one value per state in the
/// order of [`Model::states`]: what `pkt_sbml::write::to_sbml_at_rest` puts into the initial values.
///
/// # Errors
///
/// A model that does not compile, or without an accepted rest state.
pub fn rest_state(model: &Model) -> Result<Vec<f64>, CoreError> {
    let (rest, info) = Compiled::new(model)?.rest_state_at::<1>(None, 0.0)?;
    if !info.accepted[0] {
        let why = info.reason[0].clone().unwrap_or_default();
        return Err(CoreError::unsupported("a steady_state start without an accepted rest state", &why));
    }
    Ok(rest.iter().map(|y| y[0]).collect())
}

/// Version of the crate (and of the formats it reads).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
