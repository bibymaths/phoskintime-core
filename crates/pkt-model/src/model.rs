//! The plain-data model `phoskintime-core-model/1` (see `schema/phoskintime-core-model-1.schema.json`).

use crate::error::CoreError;
use crate::expr::Expr;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};

/// The value of [`Model::format`] that this version reads.
pub const FORMAT: &str = "phoskintime-core-model/1";

/// A named variable with its value: a constant or a discrete variable.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Valued {
    /// Symbol that expressions use for it.
    pub id: String,
    /// Its value. None (null) is allowed only where an initial assignment sets it.
    pub value: Option<f64>,
}

/// A state: a variable integrated over time.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StateDef {
    /// Symbol that expressions use for it.
    pub id: String,
    /// Value at the start. None (null) is allowed only where an initial assignment sets it.
    pub initial: Option<f64>,
}

/// `target = math`. What it means depends on the list it is in: see the fields of [`Model`] and
/// [`EventDef::assignments`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Assign {
    /// Id of the variable that is set (of the state whose derivative is given, in a rate rule).
    pub target: String,
    /// The expression for it.
    pub math: Expr,
}

/// A reaction: a rate and the states it changes.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reaction {
    /// Symbol under which the reaction rate can be selected as an output.
    pub id: String,
    /// Rate expression.
    pub rate: Expr,
    /// `(state id, coefficient)` pairs: each adds `coefficient * rate` to d(state)/dt.
    pub stoichiometry: Vec<(String, f64)>,
}

/// An event, with SBML's attributes: assignments made when the trigger becomes true. A time event (a comparison of
/// `time` with an expression that does not change during a run, alone or in an `and` with such conditions) stops
/// the integration at its exact time; any other trigger is located during the run.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EventDef {
    /// Event id, used in error messages.
    pub id: String,
    /// Condition; the event fires when it changes from false to true.
    pub trigger: Expr,
    /// SBML's `persistent` trigger attribute: without a delay it matters only among events of one instant.
    pub persistent: bool,
    /// SBML's trigger `initialValue`: the value the trigger is taken to have before the start. False lets an
    /// event whose trigger is true at the start fire there.
    pub initial_value: bool,
    /// SBML's `useValuesFromTriggerTime`: false takes an event's values when it runs, after the earlier events of
    /// the same instant.
    pub use_values_from_trigger_time: bool,
    /// SBML's `delay`: time from the trigger to the execution (evaluated at trigger time; not negative).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delay: Option<Expr>,
    /// SBML's `priority`: the order among executions of one instant (higher first; events without one come after
    /// those with one, in declaration order; equal priorities in a pseudo-random order of fixed seed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub priority: Option<Expr>,
    /// What the event sets (states, discrete variables or constants).
    pub assignments: Vec<Assign>,
}

/// A model output that measurements are compared with.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observable {
    /// Id that measurements name.
    pub id: String,
    /// The observed quantity.
    pub math: Expr,
    /// Scale on which data and prediction are compared: `lin` (the default when None), `log` (natural) or
    /// `log10`.
    #[serde(default)]
    pub transformation: Option<String>,
    /// Standard deviation of the noise, on the transformed scale. An estimation problem requires it.
    #[serde(default)]
    pub noise: Option<Expr>,
    /// Noise distribution, `normal` (the default when None) or `laplace`; an estimation problem accepts only
    /// `normal`.
    #[serde(default)]
    pub distribution: Option<String>,
}

/// A `phoskintime-core-model/1` document. Unknown fields are refused.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    /// Format tag, [`FORMAT`].
    pub format: String,
    /// Model id.
    pub id: String,
    /// Provenance (in the schema: the SHA-256 of the SBML file, versions, exporter). Kept as given; loading does
    /// not check it.
    pub source: serde_json::Value,
    /// Constants: parameters and other values fixed during a run unless an initial assignment or an event sets
    /// them.
    pub constants: Vec<Valued>,
    /// Variables changed only by events.
    pub discrete: Vec<Valued>,
    /// The integrated variables.
    pub states: Vec<StateDef>,
    /// Assignment rules, which hold at every time.
    pub assignments: Vec<Assign>,
    /// Assignments made at the start. With a steady-state start or pre-equilibration, those that set constants
    /// or discrete variables are evaluated again from the rest state until it settles.
    pub initial_assignments: Vec<Assign>,
    /// Reactions.
    pub reactions: Vec<Reaction>,
    /// Rate rules: d(target)/dt = math. A state has a rate rule or reactions, not both.
    pub rate_rules: Vec<Assign>,
    /// Algebraic rules, `0 = math`, of an index-1 DAE: `target` is the state the rule determines (the matching of
    /// rules to variables is made by whoever writes the document; it has no rate rule and no reactions).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub algebraic_rules: Vec<Assign>,
    /// Events.
    pub events: Vec<EventDef>,
    /// Model outputs compared with data; may be empty.
    pub observables: Vec<Observable>,
    /// Times where an input is not smooth (for example drive knots); the integrator stops there.
    pub breakpoints: Vec<f64>,
    /// PhosKinTime's state order, when the model was exported from its plan. The Rust solver does not read it.
    #[serde(default)]
    pub state_order: Option<Vec<String>>,
    /// Start from the rest state (PhosKinTime's initial_condition_policy "steady_state_all"): the states' initial
    /// values are the guess, every reference to time is read at `t_hold`.
    #[serde(default)]
    pub steady_state: Option<SteadyStateSpec>,
}

/// Settings of the rest-state start, [`Model::steady_state`].
#[derive(Debug, Clone, serde::Deserialize, serde::Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SteadyStateSpec {
    /// model time the rest state is computed at (time held there)
    pub t_hold: f64,
    /// accepted when max |dy/dt| <= tol and every state >= -tol (and the Jacobian is stable)
    pub tol: f64,
}

impl Model {
    /// Read a model from JSON and check its format tag. Whether names resolve and the rest of the model is
    /// consistent is checked when it is compiled, not here.
    ///
    /// # Errors
    ///
    /// [`CoreError::Invalid`] for JSON that does not match the structure or has another format tag.
    pub fn from_json(text: &str) -> Result<Model, CoreError> {
        // (the tokens `Infinity`, `-Infinity` and `NaN` for the non-finite numbers SBML allows)
        let m: Model = crate::pyjson::from_str(text).map_err(|e| CoreError::Invalid(format!("JSON: {e}")))?;
        if m.format != FORMAT {
            return Err(CoreError::Invalid(format!("format {:?}, expected {FORMAT}", m.format)));
        }
        Ok(m)
    }

    /// Every symbol the values of `outputs` can depend on structurally, `outputs` included: the backwards closure
    /// over the model's formulas. A constant that is not in the result cannot change any of the outputs at any
    /// time, whatever its value, so their derivatives with respect to it are exactly zero.
    ///
    /// The closure over-approximates (a symbol in it may still have no effect): every symbol a formula names counts,
    /// also in an untaken branch or a product with zero. A variable reads the formulas of its assignment, initial
    /// assignment, rate rule or observable; a state those of every reaction that lists it; an event's targets read
    /// its trigger and its assignments' formulas; a timed change (not part of the model) sets a value that reads
    /// nothing. With a rest-state start ([`Model::steady_state`]) the states of a reaction read each other too,
    /// since conservation laws carry one state's initial value into another's rest value.
    pub fn dependencies(&self, outputs: &[&str]) -> BTreeSet<String> {
        fn read<'a>(edges: &mut HashMap<&'a str, Vec<&'a str>>, target: &'a str, math: &'a Expr) {
            math.symbols(edges.entry(target).or_default());
        }
        let mut edges: HashMap<&str, Vec<&str>> = HashMap::new();
        for a in self.assignments.iter().chain(&self.initial_assignments).chain(&self.rate_rules).chain(&self.algebraic_rules) {
            read(&mut edges, &a.target, &a.math);
        }
        for r in &self.reactions {
            read(&mut edges, &r.id, &r.rate);
            for (state, _) in &r.stoichiometry {
                read(&mut edges, state, &r.rate);
                if self.steady_state.is_some() {
                    edges.entry(state).or_default().extend(r.stoichiometry.iter().map(|(s, _)| s.as_str()));
                }
            }
        }
        for e in &self.events {
            for a in &e.assignments {
                read(&mut edges, &a.target, &a.math);
                read(&mut edges, &a.target, &e.trigger);
            }
        }
        for o in &self.observables {
            read(&mut edges, &o.id, &o.math);
        }
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut todo: Vec<&str> = outputs.to_vec();
        while let Some(s) = todo.pop() {
            if seen.insert(s.to_string()) {
                todo.extend(edges.get(s).into_iter().flatten());
            }
        }
        seen
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(steady: bool) -> Model {
        let steady = if steady { r#","steady_state":{"t_hold":0,"tol":1e-9}"# } else { "" };
        Model::from_json(&format!(
            r#"{{"format":"phoskintime-core-model/1","id":"m","source":null,
            "constants":[{{"id":"k1","value":1}},{{"id":"k2","value":1}},{{"id":"b0","value":1}},
                         {{"id":"ke","value":1}},{{"id":"te","value":1}},{{"id":"w","value":1}},{{"id":"un","value":1}}],
            "discrete":[{{"id":"d","value":0}}],
            "states":[{{"id":"A","initial":1}},{{"id":"B","initial":0}},{{"id":"C","initial":0}},{{"id":"E","initial":0}}],
            "assignments":[{{"target":"z","math":["*","w","C"]}}],
            "initial_assignments":[{{"target":"B","math":"b0"}}],
            "reactions":[{{"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]}},
                         {{"id":"r2","rate":["*","k2","B"],"stoichiometry":[["C",1]]}}],
            "rate_rules":[{{"target":"E","math":"d"}}],
            "events":[{{"id":"e","trigger":["geq","time","te"],"persistent":true,"initial_value":true,
                        "use_values_from_trigger_time":true,"assignments":[{{"target":"d","math":"ke"}}]}}],
            "observables":[],"breakpoints":[]{steady}}}"#
        ))
        .unwrap()
    }

    fn params(m: &Model, out: &str) -> Vec<String> {
        let d = m.dependencies(&[out]);
        m.constants.iter().filter(|c| d.contains(&c.id)).map(|c| c.id.clone()).collect()
    }

    #[test]
    fn dependencies_follow_reactions_initial_assignments_rules_and_events() {
        let m = model(false);
        assert_eq!(params(&m, "A"), ["k1"]);
        assert_eq!(params(&m, "B"), ["k1", "b0"]);
        assert_eq!(params(&m, "C"), ["k1", "k2", "b0"]);
        assert_eq!(params(&m, "z"), ["k1", "k2", "b0", "w"]);
        assert_eq!(params(&m, "E"), ["ke", "te"]);
        assert_eq!(params(&m, "r2"), ["k1", "k2", "b0"]);
    }

    #[test]
    fn a_rest_state_start_links_the_states_of_a_reaction() {
        assert_eq!(params(&model(true), "A"), ["k1", "b0"]);
    }
}
