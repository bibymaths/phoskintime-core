//! Small dense LU solves over SIMD lanes: the block systems of an integrator stage. A matrix is a row-major
//! `n x n` slice, one value per lane in every entry, and each lane pivots on its own.
//!
//! In [`linalg`]:
//!
//! - [`linalg::lu_factor_lanes`] and [`linalg::lu_solve_lanes`]: factor once with partial pivoting, then solve;
//! - [`linalg::lu_factor1`] and [`linalg::lu_solve1`]: the same operations for one lane on plain `f64`, with
//!   [`linalg::lu_factor1_small`] and [`linalg::lu_solve1_small`] for a size fixed at compile time;
//! - [`linalg::lu_solve_bcast`]: one scalar factorisation, right-hand sides on the lanes;
//! - [`linalg::solve_lanes`]: elimination and solve in one call.
//!
//! In [`svd`]: a one-sided Jacobi SVD with one fixed order of operations (the conservation bases of `pkt-sim` and the
//! dense trust-region factorisation of `pkt-trf`).
//!
//! The factorisations report a zero or non-finite pivot in their return value (per lane) instead of failing.
//!
//! # In the workspace
//!
//! Uses no other crate. Used by `pkt-trf`, `pkt-kernels` (whose `lanes::factor` and `lanes::lu_solve` dispatch to it by
//! instruction set), `pkt-sim`, `pkt-bif` and the facade `phoskintime-core` (library `pktcore`), which re-exports the module.
//! No cargo features.

pub mod linalg;
pub mod svd;
