//! Declarations of a model's interactive app and the bundle the web front end (`web/`) opens.
//!
//! - [`types`]: [`types::App`] (pages, panels, curves, data series, knobs, scenarios, variants, parameter draws,
//!   figure) and the [`limits`]. Nothing here knows about any particular model or project.
//! - [`bundle`]: the contract [`CONTRACT`] (`schema/pktbundle-1.schema.json`): [`bundle::build`] checks a
//!   declaration against its model documents and applies the derived targets of the panels, [`bundle::write`]
//!   writes the folder, [`bundle::read`] reads and checks one.
//!
//! A bundle holds declarations, data and `phoskintime-core-model/1` documents; it holds no code. The front end
//! runs the documents on the engine of `pkt-wasm`. `docs/APP.md` says what is left out.
//!
//! # In the workspace
//!
//! Uses `pkt-model` and `pkt-sim` (to compile the documents, so that a curve or knob that names nothing is refused
//! when the bundle is written). Used by `pkt-capi` (`phoskintime_core.app`).

pub mod bundle;
pub mod types;
mod validate;

pub use bundle::{build, read, write, Bundle, Manifest, CONTRACT};
pub use types::{limits, App};

/// Why a declaration or a bundle was refused.
#[derive(Debug)]
pub enum Error {
    /// The declaration or the bundle is wrong; the message says where.
    Invalid(String),
    /// A file could not be read or written.
    Io(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Invalid(m) | Error::Io(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for Error {}

pub(crate) fn invalid<T>(message: impl Into<String>) -> Result<T, Error> {
    Err(Error::Invalid(message.into()))
}
