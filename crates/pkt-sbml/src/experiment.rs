//! The simulation of an experiment as sbmlsim 0.84 defines it: `Simulation.to_dict` / `Simulation.from_dict`
//! (`sbmlsim/simulation/definition.py`, the reference of this module), with serde.
//!
//! A simulation is the interval of a simulation, the changes applied before the model is initialized
//! (`preinit_changes`), the changes at times (`changes`), an optional pre-equilibration (`presimulation`) and the
//! output (`times` or `steps`, `time_shift`, `seed`). Its JSON is the dictionary of `to_dict`: every field is
//! written (`null` for an absent `time_unit`, `times`, `steps`, `presimulation`), except `seed`, written only when
//! the simulation has one.
//!
//! Values (`start`, `end`, `time_shift`, the times, the values of changes, the tolerances) are kept as the JSON
//! they are: a number, a formula (a string), a quantity `{"value", "unit"}`, or an uncertain value
//! `{"uncertain": {...}}`. The core does not evaluate them, so a dictionary written by sbmlsim reads back equal
//! to itself, and an uncertain value keeps its distribution as sbmlsim wrote it.
//!
//! What is checked is the shape sbmlsim's `from_dict` needs, plus the seed range `[0, 2^64)`. sbmlsim's semantic
//! checks (`start < end`, `times` and `steps` both given, `steps >= 1`) are not repeated here.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// The class name sbmlsim writes as `type`.
pub const TYPE: &str = "Simulation";

/// A simulation (sbmlsim's `Simulation`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Simulation {
    /// Always `"Simulation"`; sbmlsim's `from_dict` ignores it.
    #[serde(rename = "type", default = "type_name")]
    pub kind: String,
    /// The unit of the times given as numbers, `null` for the time unit of the model.
    #[serde(default)]
    pub time_unit: Option<String>,
    /// The start of the simulation (default `0.0`).
    #[serde(default = "zero")]
    pub start: Value,
    /// The end of the simulation.
    pub end: Value,
    /// The changes before the initialization of the model: target -> value.
    #[serde(default)]
    pub preinit_changes: Map<String, Value>,
    /// The changes at times in `[start, end]`.
    #[serde(default)]
    pub changes: Vec<Change>,
    /// A pre-equilibration before `start`, `null` without one.
    #[serde(default)]
    pub presimulation: Option<SteadyState>,
    /// The exact output times, `null` for the output of the integrator.
    #[serde(default)]
    pub times: Option<Vec<Value>>,
    /// An equidistant output of `steps + 1` points, excludes `times`.
    #[serde(default)]
    pub steps: Option<i64>,
    /// Added to the time of the result (default `0.0`).
    #[serde(default = "zero")]
    pub time_shift: Value,
    /// The seed of the draws of the model, an integer in `[0, 2^64)`; absent without one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
}

/// A change of the model at one or several times (sbmlsim's `Change`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Change {
    /// The times, numbers in the time unit of the simulation or quantities.
    pub times: Vec<Value>,
    /// Target -> value.
    pub values: Map<String, Value>,
}

/// A pre-equilibration (sbmlsim's `SteadyState`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SteadyState {
    /// The changes before the initialization of the pre-equilibration.
    #[serde(default)]
    pub preinit_changes: Map<String, Value>,
    /// Absolute tolerance of the rates of change (default `1e-8`).
    #[serde(default = "absolute_default")]
    pub absolute_tolerance: Value,
    /// Relative tolerance of the rates of change (default `1e-6`).
    #[serde(default = "relative_default")]
    pub relative_tolerance: Value,
    /// The longest pre-equilibration (default `1e8`).
    #[serde(default = "max_time_default")]
    pub max_time: Value,
}

fn type_name() -> String {
    TYPE.to_string()
}

fn zero() -> Value {
    Value::from(0.0)
}

fn absolute_default() -> Value {
    Value::from(1e-8)
}

fn relative_default() -> Value {
    Value::from(1e-6)
}

fn max_time_default() -> Value {
    Value::from(1e8)
}

impl Simulation {
    /// The simulation of its JSON (sbmlsim's `Simulation.from_dict`).
    ///
    /// # Errors
    /// A field of the wrong shape, a missing `end`, or a seed outside `[0, 2^64)`.
    pub fn from_json(text: &str) -> Result<Simulation, String> {
        let sim: Simulation = serde_json::from_str(text).map_err(|e| format!("simulation: {e}"))?;
        if sim.kind != TYPE {
            return Err(format!("simulation: type is '{}', not '{TYPE}'", sim.kind));
        }
        Ok(sim)
    }

    /// The JSON of the simulation (sbmlsim's `Simulation.to_dict`, as JSON).
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("a simulation serializes")
    }
}

/// The round trip the Python wrapper calls: the simulation of `text`, as JSON again.
///
/// # Errors
/// As [`Simulation::from_json`].
pub fn roundtrip(text: &str) -> Result<String, String> {
    Ok(Simulation::from_json(text)?.to_json())
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = include_str!("../tests/fixtures/sbmlsim_0_84_simulations.json");

    fn fixtures() -> Map<String, Value> {
        serde_json::from_str::<Value>(FIXTURE).unwrap().as_object().unwrap().clone()
    }

    /// Every simulation sbmlsim 0.84 wrote reads back to the same dictionary, value for value.
    #[test]
    fn sbmlsim_dictionaries_round_trip_equal() {
        let all = fixtures();
        assert_eq!(all.len(), 4);
        for (name, expected) in &all {
            let text = expected.to_string();
            let sim = Simulation::from_json(&text).unwrap_or_else(|e| panic!("{name}: {e}"));
            let back: Value = serde_json::from_str(&sim.to_json()).unwrap();
            assert_eq!(&back, expected, "{name}");
        }
    }

    #[test]
    fn fields_are_read_as_sbmlsim_writes_them() {
        let all = fixtures();
        let sim = Simulation::from_json(&all["all_fields"].to_string()).unwrap();
        assert_eq!(sim.time_unit.as_deref(), Some("hour"));
        assert_eq!(sim.changes.len(), 3);
        assert_eq!(sim.seed, Some(42));
        assert_eq!(sim.times.as_ref().map(Vec::len), Some(3));
        let pre = sim.presimulation.as_ref().unwrap();
        assert!(pre.preinit_changes.contains_key("u"));
        assert_eq!(sim.preinit_changes["kf"], Value::from("2*k1"));
        assert!(sim.preinit_changes["kx"].get("uncertain").is_some());
    }

    #[test]
    fn seed_is_absent_without_one_and_full_range_is_kept() {
        let all = fixtures();
        let minimal = Simulation::from_json(&all["minimal"].to_string()).unwrap();
        assert!(!minimal.to_json().contains("seed"));
        let max = Simulation::from_json(&all["seed_max"].to_string()).unwrap();
        assert_eq!(max.seed, Some(u64::MAX));
    }

    #[test]
    fn refuses_what_sbmlsim_refuses_in_shape() {
        assert!(Simulation::from_json(r#"{"type":"Simulation","start":0.0}"#).is_err());
        assert!(Simulation::from_json(r#"{"type":"Simulation","end":1.0,"seed":-1}"#).is_err());
        assert!(Simulation::from_json(r#"{"type":"Simulation","end":1.0,"seed":18446744073709551616}"#).is_err());
        assert!(Simulation::from_json(r#"{"type":"Other","end":1.0}"#).is_err());
        assert!(Simulation::from_json(r#"{"type":"Simulation","end":1.0,"changes":[{"times":[0]}]}"#).is_err());
    }
}
