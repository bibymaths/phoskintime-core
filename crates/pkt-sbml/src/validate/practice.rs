//! Modeling practice (8xxxx): recommendations, all warnings.
//!
//! - 80501: a compartment (Level 2+, spatial dimensions not 0) has no size, and no initial assignment or assignment
//!   rule sets it;
//! - 80601: a species has no initial amount or concentration, and no initial assignment or assignment rule sets it;
//! - 80701: a parameter or local parameter has no units (reported only when the units checks run too);
//! - 80702: a parameter has no value and nothing sets it initially; a local parameter has no value;
//! - 81121: a local parameter has the id of a function, compartment, species, parameter or reaction of the model.

use super::doc::Doc;
use super::Log;

pub const RULES: &[u32] = &[80501, 80601, 80701, 80702, 81121];

fn set_initially(d: &Doc, id: Option<&str>) -> bool {
    id.is_some_and(|id| d.initial_assignment(id).is_some() || d.assignment_rule(id).is_some())
}

pub fn check(d: &Doc, log: &mut Log, units: bool) {
    let Some(m) = &d.model else { return };
    for c in &m.compartments {
        if d.level > 1 && d.dims_uint(c) != 0 && !c.el.has("size") && c.el.id.is_some() && !set_initially(d, c.el.id) {
            log.add(80501, c.el.pos(), format!("compartment '{}' has no size, nor is it set initially", c.el.id()));
        }
    }
    for s in &m.species {
        if !s.el.has("initialAmount") && !s.el.has("initialConcentration") && s.el.id.is_some() && !set_initially(d, s.el.id) {
            log.add(80601, s.el.pos(), format!("species '{}' has no initial amount or concentration", s.el.id()));
        }
    }
    // the practice validator visits parameters, then local parameters (and Level 1/2 kinetic-law parameters)
    for p in &m.parameters {
        if units && !p.el.has("units") {
            log.add(80701, p.el.pos(), format!("parameter '{}' has no units", p.el.id()));
        }
        if !p.el.has("value") && p.el.id.is_some() && !set_initially(d, p.el.id) {
            log.add(80702, p.el.pos(), format!("parameter '{}' has no value, nor is it set initially", p.el.id()));
        }
    }
    let model_ids: Vec<&str> = m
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
                    if p.id.is_some() && !set_initially(d, p.id) {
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
            if !id.is_empty() && model_ids.contains(&id) {
                log.add(81121, p.pos(), format!("local parameter '{id}' shadows a model component of the same id"));
            }
        }
    }
}
