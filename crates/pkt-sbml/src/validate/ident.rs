//! Identifier consistency (libSBML's category "SBML identifier consistency"): unique ids in the model's namespace
//! (10301), among unit definitions (10302) and among a kinetic law's local parameters (10303), unique rule and event
//! assignment variables (10304-10306), unique metaids (10307), units that name a unit kind, a built-in unit or a unit
//! definition (10313; 99303 where libSBML has it). The duplicate reported is the later one, in libSBML's order of
//! components.

use std::collections::HashSet;

use super::doc::{Doc, El, RuleKind, N};
use super::units::{builtin, is_unit_kind};
use super::Log;

pub const RULES: &[u32] = &[10301, 10302, 10303, 10304, 10305, 10306, 10307, 10313, 99303];

/// One of libSBML's `UniqueIdBase` checks: the first use of an id is kept, every later use is reported.
struct Unique<'a> {
    rule: u32,
    seen: HashSet<&'a str>,
}

impl<'a> Unique<'a> {
    fn new(rule: u32) -> Unique<'a> {
        Unique { rule, seen: HashSet::new() }
    }
    fn check(&mut self, log: &mut Log, id: Option<&'a str>, n: N<'a>, what: &str) {
        if let Some(id) = id {
            if !self.seen.insert(id) {
                log.add(self.rule, super::doc::pos(n), format!("the {what} '{id}' of <{}> is used before", n.tag_name().name()));
            }
        }
    }
}

/// The child list element `name` of `n`, if present.
fn list<'a>(d: &Doc<'a>, n: N<'a>, name: &str) -> Option<N<'a>> {
    n.children().find(|c| d.core(*c) && c.tag_name().name() == name)
}

fn id<'a>(u: &mut Unique<'a>, log: &mut Log, e: &El<'a>) {
    u.check(log, e.id, e.node, "id");
}

fn any<'a>(u: &mut Unique<'a>, log: &mut Log, n: Option<N<'a>>) {
    if let Some(n) = n {
        u.check(log, n.attribute("id"), n, "id");
    }
}

pub fn check<'a>(d: &Doc<'a>, log: &mut Log) {
    let (l, v) = (d.level, d.version);
    let Some(m) = &d.model else { return };
    // 10301
    let mut u = Unique::new(10301);
    if l == 3 && v > 1 {
        // every element's id attribute (unit definitions and local parameters have namespaces of their own)
        any(&mut u, log, Some(d.sbml));
        any(&mut u, log, Some(m.el.node));
        let lists = |name| list(d, m.el.node, name);
        any(&mut u, log, lists("listOfFunctionDefinitions"));
        for f in &m.function_defs {
            any(&mut u, log, Some(f.el.node));
        }
        any(&mut u, log, lists("listOfUnitDefinitions"));
        for ud in &m.unit_defs {
            any(&mut u, log, list(d, ud.el.node, "listOfUnits"));
            for x in &ud.units {
                any(&mut u, log, Some(x.node));
            }
        }
        any(&mut u, log, lists("listOfCompartments"));
        for c in &m.compartments {
            any(&mut u, log, Some(c.el.node));
        }
        any(&mut u, log, lists("listOfSpecies"));
        for s in &m.species {
            any(&mut u, log, Some(s.el.node));
        }
        any(&mut u, log, lists("listOfParameters"));
        for p in &m.parameters {
            any(&mut u, log, Some(p.el.node));
        }
        any(&mut u, log, lists("listOfInitialAssignments"));
        for x in &m.initial_assignments {
            any(&mut u, log, Some(x.el.node));
        }
        any(&mut u, log, lists("listOfRules"));
        for x in &m.rules {
            any(&mut u, log, Some(x.el.node));
        }
        any(&mut u, log, lists("listOfConstraints"));
        for x in &m.constraints {
            any(&mut u, log, Some(x.el.node));
        }
        any(&mut u, log, lists("listOfReactions"));
        for r in &m.reactions {
            any(&mut u, log, Some(r.el.node));
            if let Some(kl) = &r.kinetic_law {
                any(&mut u, log, Some(kl.el.node));
                any(&mut u, log, list(d, kl.el.node, "listOfLocalParameters"));
            }
            for (name, srs) in [("listOfReactants", &r.reactants), ("listOfProducts", &r.products), ("listOfModifiers", &r.modifiers)] {
                any(&mut u, log, list(d, r.el.node, name));
                for s in srs {
                    any(&mut u, log, Some(s.el.node));
                }
            }
        }
        any(&mut u, log, lists("listOfEvents"));
        for e in &m.events {
            any(&mut u, log, Some(e.el.node));
            for x in [&e.trigger, &e.delay, &e.priority].into_iter().flatten() {
                any(&mut u, log, Some(x.el.node));
            }
            any(&mut u, log, list(d, e.el.node, "listOfEventAssignments"));
            for x in &e.assignments {
                any(&mut u, log, Some(x.el.node));
            }
        }
    } else {
        id(&mut u, log, &m.el);
        for f in &m.function_defs {
            id(&mut u, log, &f.el);
        }
        for c in &m.compartments {
            id(&mut u, log, &c.el);
        }
        for s in &m.species {
            id(&mut u, log, &s.el);
        }
        for p in &m.parameters {
            id(&mut u, log, &p.el);
        }
        for r in &m.reactions {
            id(&mut u, log, &r.el);
            for s in r.reactants.iter().chain(&r.products).chain(&r.modifiers) {
                id(&mut u, log, &s.el);
            }
        }
        for e in &m.events {
            id(&mut u, log, &e.el);
        }
        for x in m.compartment_types.iter().chain(&m.species_types) {
            id(&mut u, log, x);
        }
    }
    // 10302
    let mut u = Unique::new(10302);
    for ud in &m.unit_defs {
        u.check(log, ud.el.id, ud.el.node, "id");
    }
    // 10303, per kinetic law
    for r in &m.reactions {
        if let Some(kl) = &r.kinetic_law {
            let mut u = Unique::new(10303);
            for p in &kl.parameters {
                u.check(log, p.id, p.node, "id");
            }
        }
    }
    // 10304: assignment and rate rule variables
    let mut u = Unique::new(10304);
    for r in &m.rules {
        if r.kind != RuleKind::Algebraic {
            u.check(log, r.variable, r.el.node, "variable");
        }
    }
    // 10305: per event
    for e in &m.events {
        let mut u = Unique::new(10305);
        for a in &e.assignments {
            u.check(log, a.el.attr("variable"), a.el.node, "variable");
        }
    }
    // 10306: an event assignment's variable against the assignment rules (libSBML checks, per assignment, the
    // assignment first and then every assignment rule, so a variable two assignment rules share is reported too)
    for e in &m.events {
        for a in &e.assignments {
            let mut u = Unique::new(10306);
            u.check(log, a.el.attr("variable"), a.el.node, "variable");
            for r in &m.rules {
                if r.kind == RuleKind::Assignment {
                    u.check(log, r.variable, r.el.node, "variable");
                }
            }
        }
    }
    // 10307: metaids of the document's elements (not inside notes, annotations or math)
    let mut seen = HashSet::new();
    metaids(d, d.sbml, &mut seen, log);
    // 10313, 99303: model units, then the components'
    let ok = |units: &str| is_unit_kind(units, l, v) || builtin(units, l) || d.unit_def(units).is_some();
    let model_units = ["extentUnits", "timeUnits", "lengthUnits", "areaUnits", "volumeUnits", "substanceUnits"];
    if l > 2 {
        for a in model_units {
            if let Some(units) = m.el.attr(a) {
                if !ok(units) {
                    log.add(10313, m.el.pos(), format!("the model's {a} '{units}' are not a unit kind, built-in unit or unit definition"));
                }
            }
        }
        let bad = model_units.iter().any(|a| m.el.attr(a).is_some_and(|u| !(is_unit_kind(u, l, v) || d.unit_def(u).is_some())));
        if bad {
            log.add(99303, m.el.pos(), "the model's units are not a unit kind or unit definition");
        }
    }
    let not_l2v5 = !(l == 2 && v == 5);
    let units_of = |log: &mut Log, e: &El, attrs: &[&str], what: &str, r10313: bool| {
        let bad: Vec<&str> = attrs.iter().filter_map(|a| e.attr(a)).filter(|u| !ok(u)).collect();
        if let Some(units) = bad.first() {
            if r10313 {
                log.add(10313, e.pos(), format!("the units '{units}' of <{what}> '{}' are not defined", e.id()));
            }
        }
        if !bad.is_empty() && not_l2v5 {
            log.add(99303, e.pos(), format!("the units '{}' of <{what}> '{}' are not defined", bad[0], e.id()));
        }
    };
    for c in &m.compartments {
        units_of(log, &c.el, &["units"], "compartment", true);
    }
    for s in &m.species {
        if let Some(units) = s.el.attr("substanceUnits") {
            if !ok(units) {
                log.add(10313, s.el.pos(), format!("the substanceUnits '{units}' of <species> '{}' are not defined", s.el.id()));
            }
        }
        units_of(log, &s.el, &["substanceUnits", "spatialSizeUnits"], "species", false);
    }
    for p in &m.parameters {
        units_of(log, &p.el, &["units"], "parameter", true);
    }
    for r in &m.reactions {
        if let Some(kl) = &r.kinetic_law {
            if let Some(units) = ["substanceUnits", "timeUnits"].iter().filter_map(|a| kl.el.attr(a)).find(|u| !ok(u)) {
                log.add(99303, kl.el.pos(), format!("the units '{units}' of the kinetic law of '{}' are not defined", r.el.id()));
            }
            for p in &kl.parameters {
                units_of(log, p, &["units"], if l > 2 { "localParameter" } else { "parameter" }, true);
            }
        }
    }
    for e in &m.events {
        if let Some(units) = e.el.attr("timeUnits") {
            if !ok(units) {
                log.add(99303, e.el.pos(), format!("the timeUnits '{units}' of <event> are not defined"));
            }
        }
    }
}

fn metaids<'a>(d: &Doc<'a>, n: N<'a>, seen: &mut HashSet<&'a str>, log: &mut Log) {
    if let Some(id) = n.attribute("metaid") {
        if !seen.insert(id) {
            log.add(10307, super::doc::pos(n), format!("the metaid '{id}' of <{}> is used before", n.tag_name().name()));
        }
    }
    for c in n.children().filter(|c| d.core(*c)) {
        if !matches!(c.tag_name().name(), "notes" | "annotation") {
            metaids(d, c, seen, log);
        }
    }
}
