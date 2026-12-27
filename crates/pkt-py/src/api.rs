//! What the bindings do, in plain Rust (no Python types), so that `cargo test` in `crates/pkt-py` checks it without an
//! interpreter: options from the keyword arguments, input checks, simulations per experiment, fits.
//!
//! Every call here is a call of the core's public API ([`pktcore::problem::Problem`], [`pktcore::fit`],
//! [`pktcore::optima`], [`pktcore::laplace`]) with the options the caller gave; nothing is recomputed, so the bindings
//! give the bits the Rust API (and the CLI, `pktcore eval | fit`) gives for the same options.
//!
//! The items live in the module of their area; this names them in one place.

pub use crate::common::{check_x, method_names, optimizer_names, SimArgs};
pub use crate::fit::{fit_multistart, fit_one, thread_count, FitArgs, MultiFit};
pub use crate::problem::{linear_table, scale_name, selection_registers, simulate, Trajectory};
