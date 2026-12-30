//! COMBINE/OMEX archives ([`omex`]) and SED-ML Level 1 Version 3 and 4 ([`sedml`]): read, write and run on the
//! core ([`run`]). What is not covered is refused by name ([`Error::Unsupported`]); nothing is dropped silently.
//!
//! - OMEX: the zip, `manifest.xml` (formats checked against the COMBINE specification URIs and the media type
//!   URIs) and the OMEX metadata (`metadata.rdf`: description, creators, dates).
//! - SED-ML: models with XPath changes, uniform time courses, one-step and steady-state simulations, tasks and
//!   repeated tasks, data generators (MathML), reports and plots (as tables).
//!
//! Uses `phoskintime-core` and `pkt-sbml`. Used by `pkt-capi` and `pkt-cli`.

pub mod omex;
pub mod run;
pub mod sedml;
mod xml;
mod xpath;

/// Why a document was not read, written or run.
#[derive(Clone, Debug, PartialEq)]
pub enum Error {
    /// An element, attribute, algorithm or construct that is not covered, named by `feature`; `at` says where.
    Unsupported { feature: String, at: String },
    /// A document or archive that cannot be read.
    Invalid(String),
    /// A simulation that failed.
    Solve(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Unsupported { feature, at } if at.is_empty() => write!(f, "unsupported: {feature}"),
            Error::Unsupported { feature, at } => write!(f, "unsupported: {feature} ({at})"),
            Error::Invalid(m) | Error::Solve(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<pkt_sbml::Error> for Error {
    fn from(e: pkt_sbml::Error) -> Self {
        match e {
            pkt_sbml::Error::Unsupported { feature, at } => Error::Unsupported { feature, at },
            other => Error::Invalid(other.to_string()),
        }
    }
}

impl From<pktcore::CoreError> for Error {
    fn from(e: pktcore::CoreError) -> Self {
        use pktcore::CoreError as C;
        match e {
            C::Unsupported { .. } => Error::Unsupported { feature: e.to_string(), at: String::new() },
            C::SolveFailed { .. } => Error::Solve(e.to_string()),
            _ => Error::Invalid(e.to_string()),
        }
    }
}

pub(crate) fn unsupported(feature: impl Into<String>, at: impl Into<String>) -> Error {
    Error::Unsupported { feature: feature.into(), at: at.into() }
}

pub(crate) fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}
