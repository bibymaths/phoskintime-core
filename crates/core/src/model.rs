//! The plain-data model `phoskintime-core-model/1` (see `schema/phoskintime-core-model-1.schema.json`).

use crate::error::CoreError;
use crate::expr::Expr;
use serde::{Deserialize, Serialize};

pub const FORMAT: &str = "phoskintime-core-model/1";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Valued {
    pub id: String,
    pub value: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateDef {
    pub id: String,
    pub initial: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Assign {
    pub target: String,
    pub math: Expr,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reaction {
    pub id: String,
    pub rate: Expr,
    pub stoichiometry: Vec<(String, f64)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EventDef {
    pub id: String,
    pub trigger: Expr,
    pub persistent: bool,
    pub initial_value: bool,
    pub use_values_from_trigger_time: bool,
    pub assignments: Vec<Assign>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observable {
    pub id: String,
    pub math: Expr,
    #[serde(default)]
    pub transformation: Option<String>,
    #[serde(default)]
    pub noise: Option<Expr>,
    #[serde(default)]
    pub distribution: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub format: String,
    pub id: String,
    pub source: serde_json::Value,
    pub constants: Vec<Valued>,
    pub discrete: Vec<Valued>,
    pub states: Vec<StateDef>,
    pub assignments: Vec<Assign>,
    pub initial_assignments: Vec<Assign>,
    pub reactions: Vec<Reaction>,
    pub rate_rules: Vec<Assign>,
    pub events: Vec<EventDef>,
    pub observables: Vec<Observable>,
    pub breakpoints: Vec<f64>,
    #[serde(default)]
    pub state_order: Option<Vec<String>>,
}

impl Model {
    pub fn from_json(text: &str) -> Result<Model, CoreError> {
        let m: Model = serde_json::from_str(text).map_err(|e| CoreError::Invalid(format!("JSON: {e}")))?;
        if m.format != FORMAT {
            return Err(CoreError::Invalid(format!("format {:?}, expected {FORMAT}", m.format)));
        }
        Ok(m)
    }
}
