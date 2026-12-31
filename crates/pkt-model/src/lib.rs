//! The plain-data formats of phoskintime-core: the model `phoskintime-core-model/1`, its expressions, and the
//! workspace-wide error type.
//!
//! - [`Model`] ([`model`]): the document, read with [`Model::from_json`]. It holds constants, discrete variables,
//!   states, assignments, reactions, rate rules, events and observables; its JSON Schema is
//!   `schema/phoskintime-core-model-1.schema.json`. Reading checks the structure and the format tag; names and
//!   consistency are checked when the model is compiled (in `pkt-sim`).
//! - [`expr::Expr`]: a formula, a number, a symbol or `[op, arg, ...]` with an [`expr::Op`].
//! - [`CoreError`] ([`error`]): what every fallible part of the core returns; `Unsupported` names the construct it
//!   refuses.
//!
//! # In the workspace
//!
//! Uses no other workspace crate (only `serde` and `serde_json`). Used by `pkt-kernels`, `pkt-sim`, `pkt-problem`,
//! `pkt-fit`, `pkt-sbml`, `pkt-bif` and the facade `phoskintime-core` (library `pktcore`), which re-exports every module. No cargo
//! features.

/// The crate-wide error type.
pub mod error;
pub mod expr;
pub mod model;
/// JSON with Python's non-finite number tokens.
pub mod pyjson;
pub mod tangent;

pub use error::CoreError;
pub use model::Model;
