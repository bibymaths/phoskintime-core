//! Modeling practice (8xxxx): recommendations, all warnings (libSBML 5.22's `ModelingPracticeConstraints.cpp` and
//! `LocalParameterShadowsIdInModel.cpp`).
//!
//! - 80501: a compartment (Level 2+, spatial dimensions not 0) has no size, and no initial assignment or assignment
//!   rule sets it;
//! - 80601: a species has no initial amount or concentration, and no initial assignment or assignment rule sets it;
//! - 80701: a parameter or local parameter has no units (reported only when the units checks run too);
//! - 80702: a parameter has no value and nothing sets it initially; a local parameter has no value;
//! - 81121: a local parameter has the id of a function, compartment, species, parameter or reaction of the model.
//!
//! "An assignment rule sets it" is libSBML's `getAssignmentRuleByVariable`: the first rule whose variable is the id
//! is an assignment rule (a rate rule listed before an assignment rule for the same id hides it). "An initial
//! assignment sets it": an initial assignment has the id as its symbol. An algebraic rule does not count. A Level 1/2
//! kinetic-law `<parameter>` is a parameter for libSBML: 80702 looks its id up in the model's initial assignments
//! and rules.

use std::collections::{HashMap, HashSet};

use super::doc::{Doc, RuleKind};
use super::Log;

pub const RULES: &[u32] = &[80501, 80601, 80701, 80702, 81121];

/// Ids with an initial value from an initial assignment or an assignment rule (libSBML's lookups).
struct SetInitially<'a> {
    initial: HashSet<&'a str>,
    /// The kind of the first rule per variable.
    first_rule: HashMap<&'a str, RuleKind>,
}

impl<'a> SetInitially<'a> {
    fn new(d: &Doc<'a>) -> SetInitially<'a> {
        let mut s = SetInitially { initial: HashSet::new(), first_rule: HashMap::new() };
        if let Some(m) = &d.model {
            s.initial.extend(m.initial_assignments.iter().filter_map(|ia| ia.el.attr("symbol")));
            for r in &m.rules {
                // an algebraic rule's variable is empty: it is found only by an empty id, which has no component
                let v = if r.kind == RuleKind::Algebraic { "" } else { r.variable.unwrap_or("") };
                s.first_rule.entry(v).or_insert(r.kind);
            }
        }
        s
    }

    fn get(&self, id: Option<&str>) -> bool {
        id.is_some_and(|id| self.initial.contains(id) || self.first_rule.get(id) == Some(&RuleKind::Assignment))
    }
}

pub fn check(d: &Doc, log: &mut Log, units: bool) {
    let Some(m) = &d.model else { return };
    let set = SetInitially::new(d);
    for c in &m.compartments {
        if d.level > 1 && d.dims_uint(c) != 0 && !c.el.has("size") && c.el.id.is_some() && !set.get(c.el.id) {
            log.add(80501, c.el.pos(), format!("compartment '{}' has no size, nor is it set initially", c.el.id()));
        }
    }
    for s in &m.species {
        if !s.el.has("initialAmount") && !s.el.has("initialConcentration") && s.el.id.is_some() && !set.get(s.el.id) {
            log.add(80601, s.el.pos(), format!("species '{}' has no initial amount or concentration", s.el.id()));
        }
    }
    // the practice validator visits parameters, then local parameters (and Level 1/2 kinetic-law parameters)
    for p in &m.parameters {
        if units && !p.el.has("units") {
            log.add(80701, p.el.pos(), format!("parameter '{}' has no units", p.el.id()));
        }
        if !p.el.has("value") && p.el.id.is_some() && !set.get(p.el.id) {
            log.add(80702, p.el.pos(), format!("parameter '{}' has no value, nor is it set initially", p.el.id()));
        }
    }
    let model_ids: HashSet<&str> = m
        .function_defs
        .iter()
        .map(|x| x.el.id())
        .chain(m.compartments.iter().map(|x| x.el.id()))
        .chain(m.species.iter().map(|x| x.el.id()))
        .chain(m.parameters.iter().map(|x| x.el.id()))
        .chain(m.reactions.iter().map(|x| x.el.id()))
        .collect();
    for r in &m.reactions {
        let Some(kl) = &r.kinetic_law else { continue };
        for p in &kl.parameters {
            if units && !p.has("units") {
                log.add(80701, p.pos(), format!("local parameter '{}' has no units", p.id()));
            }
            if !p.has("value") {
                if d.level < 3 {
                    // a Level 1/2 kinetic-law parameter is a parameter: an initial assignment or rule cannot set it
                    // by its local id, but libSBML looks the id up in the model
                    if p.id.is_some() && !set.get(p.id) {
                        log.add(80702, p.pos(), format!("parameter '{}' has no value", p.id()));
                    }
                } else {
                    log.add(80702, p.pos(), format!("local parameter '{}' has no value", p.id()));
                }
            }
        }
    }
    for r in &m.reactions {
        let Some(kl) = &r.kinetic_law else { continue };
        for p in &kl.parameters {
            let id = p.id();
            if !id.is_empty() && model_ids.contains(id) {
                log.add(81121, p.pos(), format!("local parameter '{id}' shadows a model component of the same id"));
            }
        }
    }
}
