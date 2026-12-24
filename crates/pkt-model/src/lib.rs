//! The plain-data formats of phoskintime-core: the model `phoskintime-core-model/1`, its expressions, and the crate-wide error type.
//!
//! Part of phoskintime-core; the `phoskintime-core` crate (library `pktcore`) re-exports every module.

/// The crate-wide error type.
pub mod error;
pub mod expr;
pub mod model;

pub use error::CoreError;
pub use model::Model;
