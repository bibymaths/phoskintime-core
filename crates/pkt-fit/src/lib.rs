//! Least-squares fits of a problem, and what is computed around a fit: phoskintime-core's TRF (`pkt-trf`) by
//! default, or basin's optimizers.
//!
//! - [`fit`]: [`fit::fit_start`] (one start), [`fit::fit_start_held`] (some parameters held) and
//!   [`fit::fit_starts`] (a multistart on threads; one after another on wasm32), with [`fit::FitOptions`] and
//!   [`fit::Optimizer`];
//! - [`de`]: the settings of the differential evolution (opt-in);
//! - [`ess`]: the enhanced scatter search, a global-local hybrid (opt-in);
//! - [`optima`]: the converged starts grouped into distinct optima ([`optima::distinct_optima`]);
//! - [`profile`](mod@profile): profile likelihoods ([`profile::profile`](fn@profile::profile));
//! - [`laplace`](mod@laplace): Fisher information and the Laplace approximation at a point
//!   ([`laplace::laplace`](fn@laplace::laplace), [`laplace::laplace_with`]);
//! - [`density`]: the log density of the posterior at many points in one call, in lanes and on threads
//!   ([`density::log_density`]);
//! - [`starts`]: start designs of a multistart (log-uniform, uniform, Latin hypercubes);
//! - [`bands`]: bands of a fitted model's curves, from Laplace draws or the delta method;
//! - [`gsa`]: Sobol, Morris and FAST designs and their index estimators, Latin hypercube and random designs.
//!
//! # In the workspace
//!
//! Uses `pkt-model`, `pkt-kernels`, `pkt-sim`, `pkt-problem` and `pkt-trf`, and the crates `basin` and `faer`. Used
//! by the facade `phoskintime-core` (library `pktcore`), which re-exports every public module. No cargo features.

pub mod bands;
pub mod de;
pub mod ess;
pub mod density;
pub mod fit;
pub mod gsa;
pub mod laplace;
pub mod optima;
pub mod profile;
mod rng;
pub mod starts;
