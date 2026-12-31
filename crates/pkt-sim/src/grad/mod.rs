//! Derivatives of a run with respect to its constants: forward sensitivities on the lanes (`sens`) and adjoints
//! with checkpoints (`adjoint`).

pub mod adjoint;
pub mod sens;
mod events;
pub mod global_error;
