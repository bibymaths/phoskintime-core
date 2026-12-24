use std::fmt;

/// Errors of the core. `Unsupported` names the feature it refuses.
#[derive(Debug, Clone, PartialEq)]
pub enum CoreError {
    /// A construct of the model the core does not support, by name, and where it is.
    Unsupported { feature: String, at: String },
    /// The model document is invalid (unknown symbol, wrong arity, ...).
    Invalid(String),
    /// A solve failed (step size underflow, Newton divergence, non-finite values); never scored.
    SolveFailed { lane: Option<usize>, reason: String, time: f64 },
    /// Input of a call is wrong (sizes, ...).
    Input(String),
}

impl CoreError {
    pub fn unsupported(feature: impl Into<String>, at: impl Into<String>) -> Self {
        CoreError::Unsupported { feature: feature.into(), at: at.into() }
    }
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CoreError::Unsupported { feature, at } => {
                write!(f, "unsupported: {feature}")?;
                if !at.is_empty() {
                    write!(f, " ({at})")?;
                }
                Ok(())
            }
            CoreError::Invalid(m) => write!(f, "invalid model: {m}"),
            CoreError::SolveFailed { lane, reason, time } => match lane {
                Some(l) => write!(f, "solve failed in lane {l} at t = {time}: {reason}"),
                None => write!(f, "solve failed at t = {time}: {reason}"),
            },
            CoreError::Input(m) => write!(f, "input: {m}"),
        }
    }
}

impl std::error::Error for CoreError {}
