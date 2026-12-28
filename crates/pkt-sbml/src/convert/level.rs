//! The document-level Level 2 <-> Level 3 converter that the cobra, fbc-to-cobra and layout converters use
//! (libSBML's `SBMLLevelVersionConverter::performConversion` without `strict`, and its `Model::convertL2ToL3` /
//! `convertL3ToL2`). It edits the XML tree, so notes, annotations, metaids, ids and names stay as they are.
//!
//! Where libSBML drops what the target level cannot say (sboTerm in Level 2 Version 1, `outside`, `charge`,
//! priorities, conversion factors, ...), the conversion is refused by name instead.

use std::collections::{BTreeMap, BTreeSet};

use super::doc::{core_ns, Sbml, MATHML, MODEL_ORDER};
use super::math;
use super::xml::{Element, Node};
use super::{refuse, Refusal, Refused};

const BUILTIN: [(&str, &str, &str); 5] =
    [("volume", "litre", "1"), ("substance", "mole", "1"), ("area", "metre", "2"), ("length", "metre", "1"), ("time", "second", "1")];

fn cannot(what: impl std::fmt::Display, level: u32, version: u32) -> Refused {
    refuse(Refusal::Unsupported, format!("conversion to Level {level} Version {version} would lose {what}"))
}

/// The elements `item` of list `list` under `m`.
fn list<'a>(m: &'a Element, ns: &str, list: &str) -> Vec<&'a Element> {
    m.child(ns, list).map(|l| l.elements().filter(|e| e.ns.as_deref() == Some(ns) && !matches!(e.name.as_str(), "notes" | "annotation")).collect()).unwrap_or_default()
}

fn each(m: &mut Element, ns: &str, list: &str, mut f: impl FnMut(&mut Element)) {
    if let Some(l) = m.child_mut(ns, list) {
        for e in l.elements_mut().filter(|e| e.ns.as_deref() == Some(ns) && !matches!(e.name.as_str(), "notes" | "annotation")) {
            f(e);
        }
    }
}

/// Every reactant and product.
fn each_reference(m: &mut Element, ns: &str, mut f: impl FnMut(&mut Element)) {
    each(m, ns, "listOfReactions", |r| {
        each(r, ns, "listOfReactants", &mut f);
        each(r, ns, "listOfProducts", &mut f);
    });
}

fn default(e: &mut Element, k: &str, v: &str) {
    if e.attr(k).is_none() {
        e.set_attr(k, v);
    }
}

/// Removes attribute `k` where it says the Level 2 default `v` (numbers compared as numbers).
fn drop_default(e: &mut Element, k: &str, v: &str) {
    let same = e.attr(k).is_some_and(|x| x.trim() == v || matches!((x.trim().parse::<f64>(), v.parse::<f64>()), (Ok(a), Ok(b)) if a == b));
    if same {
        e.remove_attr(k);
    }
}

/// The core namespace `from` replaced by `to`; content of notes and annotations that inherits it follows, as it does
/// where libSBML writes it.
fn rename_core(e: &mut Element, from: &str, to: &str) {
    if e.ns.as_deref() == Some(from) {
        e.ns = Some(to.to_string());
    }
    for d in &mut e.decls {
        if d.1 == from {
            d.1 = to.to_string();
        }
    }
    for a in &mut e.attrs {
        if a.ns.as_deref() == Some(from) {
            a.ns = Some(to.to_string());
        }
    }
    for c in e.elements_mut() {
        rename_core(c, from, to);
    }
}

fn set_level(s: &mut Sbml, level: u32, version: u32) {
    let ns = core_ns(level, version).expect("a level and version");
    let from = s.core.clone();
    rename_core(&mut s.xml.root, &from, &ns);
    s.xml.root.set_attr("level", &level.to_string());
    s.xml.root.set_attr("version", &version.to_string());
    s.core = ns;
    s.level = level;
    s.version = version;
}

fn unit_definition(ns: &str, id: &str, kind: &str, exponent: &str) -> Element {
    let mut unit = Element::new(ns, "unit");
    for (k, v) in [("kind", kind), ("exponent", exponent), ("scale", "0"), ("multiplier", "1")] {
        unit.set_attr(k, v);
    }
    let mut units = Element::new(ns, "listOfUnits");
    units.children.push(Node::El(unit));
    let mut d = Element::new(ns, "unitDefinition");
    d.set_attr("id", id);
    d.children.push(Node::El(units));
    d
}

fn add(m: &mut Element, ns: &str, name: &str, item: Element) {
    m.child_or_insert(ns, name, MODEL_ORDER).children.push(Node::El(item));
}

fn has_definition(m: &Element, ns: &str, id: &str) -> bool {
    list(m, ns, "listOfUnitDefinitions").iter().any(|d| d.attr("id") == Some(id))
}

/// Level 2 (any version) to Level 3 Version 1: the attributes Level 3 requires written with Level 2's defaults,
/// Level 2's built-in units declared, `stoichiometryMath` as assignment rules, kinetic-law parameters as local
/// parameters. A species in a zero-dimensional compartment gets `hasOnlySubstanceUnits="true"` (Level 2's meaning,
/// which libSBML leaves out).
pub(super) fn to_l3v1(s: &mut Sbml) -> Result<(), Refused> {
    let ns = s.core.clone();
    let refused = |w: String| cannot(w, 3, 1);
    let Some(m) = s.model() else {
        set_level(s, 3, 1);
        return Ok(());
    };
    let mut why = None;
    m.walk(&mut |e| {
        if why.is_some() || e.ns.as_deref() != Some(ns.as_str()) {
            return;
        }
        let gone: &[&str] = match e.name.as_str() {
            "compartment" => &["outside", "compartmentType"],
            "species" => &["charge", "spatialSizeUnits", "speciesType"],
            "kineticLaw" => &["timeUnits", "substanceUnits"],
            "event" => &["timeUnits"],
            "unit" => &["offset"],
            _ => &[],
        };
        for k in gone {
            if e.attr(k).is_some_and(|v| !(*k == "offset" && v.trim().parse::<f64>() == Ok(0.0))) {
                why = Some(format!("the {k} of {} '{}'", e.name, e.attr("id").or(e.attr("kind")).unwrap_or("")));
            }
        }
        if e.name == "unit" && e.attr("kind") == Some("Celsius") {
            why = Some("the unit Celsius".into());
        }
    });
    if let Some(w) = why {
        return Err(refused(w));
    }
    let zero_d: BTreeSet<String> = list(m, &ns, "listOfCompartments")
        .iter()
        .filter(|c| c.attr("spatialDimensions").is_some_and(|v| v.trim().parse::<f64>() == Ok(0.0)))
        .filter_map(|c| c.attr("id").map(str::to_string))
        .collect();
    let taken: BTreeSet<String> = {
        let mut t = BTreeSet::new();
        m.walk(&mut |e| {
            if let Some(id) = e.attr("id") {
                t.insert(id.to_string());
            }
        });
        t
    };

    let model = s.model_mut().expect("model");
    // Level 2's built-in units: the model's units, with a definition where something uses one
    let dims = |c: &Element| c.attr("spatialDimensions").and_then(|v| v.trim().parse::<f64>().ok()).unwrap_or(3.0);
    let mut used: BTreeSet<String> = BTreeSet::new();
    each(model, &ns, "listOfCompartments", |c| {
        if c.attr("units").is_none() {
            let d = dims(c);
            if let Some(u) = [(3.0, "volume"), (2.0, "area"), (1.0, "length")].iter().find(|x| x.0 == d) {
                c.set_attr("units", u.1);
            }
        }
        default(c, "spatialDimensions", "3");
        default(c, "constant", "true");
    });
    each(model, &ns, "listOfSpecies", |sp| {
        default(sp, "substanceUnits", "substance");
        if sp.attr("compartment").is_some_and(|c| zero_d.contains(c.trim())) {
            sp.set_attr("hasOnlySubstanceUnits", "true");
        }
        default(sp, "hasOnlySubstanceUnits", "false");
        default(sp, "boundaryCondition", "false");
        default(sp, "constant", "false");
    });
    each(model, &ns, "listOfParameters", |p| default(p, "constant", "true"));
    model.walk(&mut |e| {
        for k in ["units", "substanceUnits"] {
            if let Some(u) = e.attr(k) {
                used.insert(u.trim().to_string());
            }
        }
    });
    let mut model_units = BTreeMap::new();
    for (id, kind, exponent) in BUILTIN {
        let attr = match id {
            "substance" => "substanceUnits",
            "volume" => "volumeUnits",
            "area" => "areaUnits",
            "length" => "lengthUnits",
            _ => "timeUnits",
        };
        let value = if has_definition(model, &ns, id) {
            id
        } else if used.contains(id) || id == "area" {
            add(model, &ns, "listOfUnitDefinitions", unit_definition(&ns, id, kind, exponent));
            id
        } else {
            match id {
                "substance" => "mole",
                "volume" => "litre",
                "length" => "metre",
                _ => "second",
            }
        };
        model_units.insert(attr, value.to_string());
    }
    for (k, v) in &model_units {
        model.set_attr(k, v);
    }
    model.set_attr("extentUnits", &model_units["substanceUnits"]);
    each(model, &ns, "listOfUnitDefinitions", |d| {
        each(d, &ns, "listOfUnits", |u| {
            u.remove_attr("offset");
            default(u, "exponent", "1");
            default(u, "scale", "0");
            default(u, "multiplier", "1");
        });
    });

    // stoichiometryMath -> assignment rules on the species reference
    let mut rules = vec![];
    let mut count = 0usize;
    let mut bad = None;
    each_reference(model, &ns, |sr| {
        if let Some(sm) = sr.child(&ns, "stoichiometryMath").cloned() {
            let id = match sr.attr("id") {
                Some(id) => id.to_string(),
                None => {
                    let id = loop {
                        let id = format!("generatedId_{count}");
                        count += 1;
                        if !taken.contains(&id) {
                            break id;
                        }
                    };
                    sr.set_attr("id", &id);
                    id
                }
            };
            let mut rule = Element::new(&ns, "assignmentRule");
            rule.set_attr("variable", &id);
            rule.children.extend(sm.elements().filter(|e| e.is(MATHML, "math")).cloned().map(Node::El));
            rules.push(rule);
            sr.remove_children(|e| e.is(&ns, "stoichiometryMath"));
            sr.remove_attr("stoichiometry");
            sr.set_attr("constant", "false");
        } else {
            if let Some(d) = sr.attr("denominator").and_then(|d| d.trim().parse::<i64>().ok()) {
                let n = sr.attr("stoichiometry").map_or(Some(1.0), |v| v.trim().parse::<f64>().ok());
                match n {
                    Some(n) if d != 0 && (n / d as f64) * d as f64 == n => sr.set_attr("stoichiometry", &math::shortest(n / d as f64)),
                    _ => bad = Some("a stoichiometry's denominator".to_string()),
                }
                sr.remove_attr("denominator");
            }
            default(sr, "stoichiometry", "1");
            default(sr, "constant", "true");
        }
    });
    if let Some(w) = bad {
        return Err(refused(w));
    }
    for r in rules {
        add(model, &ns, "listOfRules", r);
    }
    each(model, &ns, "listOfReactions", |r| {
        default(r, "reversible", "true");
        default(r, "fast", "false");
        if let Some(kl) = r.child_mut(&ns, "kineticLaw") {
            if let Some(l) = kl.child_mut(&ns, "listOfParameters") {
                l.name = "listOfLocalParameters".into();
                for p in l.elements_mut().filter(|e| e.is(&ns, "parameter")) {
                    p.name = "localParameter".into();
                    p.remove_attr("constant");
                }
            }
        }
    });
    each(model, &ns, "listOfEvents", |e| {
        default(e, "useValuesFromTriggerTime", "true");
        if let Some(t) = e.child_mut(&ns, "trigger") {
            t.set_attr("persistent", "true");
            t.set_attr("initialValue", "true");
        }
    });
    set_level(s, 3, 1);
    Ok(())
}

/// Brings a Level 3 model into what [`to_l2`] takes (which refuses the rest), as libSBML's level converter without
/// `strict` does, and names in `dropped` what is lost: what Level 2 Version `version` cannot say and libSBML's writer
/// leaves out; a unit definition of a built-in unit's id that is not the model's unit (renamed `<id>FromOriginal`)
/// or that the model does not name (kept, so Level 2 reads it as the built-in unit); a stoichiometry that is not set
/// (1 in Level 2); elements without math (libSBML writes them, which is invalid in Level 2). Only
/// `convert fbc to cobra` uses it.
pub(super) fn drop_for_l2(s: &mut Sbml, version: u32, dropped: &mut Vec<String>) {
    let ns = s.core.clone();
    let l3v2 = s.l3v2();
    let Some(m) = s.model_mut() else { return };
    let name = |e: &Element| e.attr("id").or(e.attr("species")).or(e.attr("variable")).or(e.attr("symbol")).unwrap_or("").to_string();
    let math_less = |e: &Element| {
        l3v2
            && e.ns.as_deref() == Some(ns.as_str())
            && matches!(e.name.as_str(), "functionDefinition" | "assignmentRule" | "rateRule" | "algebraicRule" | "eventAssignment" | "delay")
            && e.child(MATHML, "math").is_none()
    };
    m.walk_mut(&mut |e| {
        if e.ns.as_deref() == Some(MATHML) {
            if e.name == "cn" && e.attrs.iter().any(|a| a.name == "units") {
                dropped.push(format!("the units of the number '{}' in the math", e.text().trim()));
                e.attrs.retain(|a| a.name != "units");
            }
            return;
        }
        if e.ns.as_deref() != Some(ns.as_str()) {
            return;
        }
        let id = name(e);
        let mut attrs: Vec<&str> = match e.name.as_str() {
            "model" | "species" => vec!["conversionFactor"],
            "reaction" => vec!["compartment"],
            _ => vec![],
        };
        if version == 1 {
            attrs.push("sboTerm");
            if e.name == "speciesReference" {
                attrs.push("name");
            }
        }
        if l3v2 && matches!(e.name.as_str(), "assignmentRule" | "rateRule" | "algebraicRule" | "kineticLaw" | "eventAssignment" | "delay" | "trigger") {
            attrs.extend(["id", "name"]);
        }
        for k in attrs {
            if e.remove_attr(k) {
                dropped.push(format!("the {k} of the {} '{id}'", e.name));
            }
        }
        for (element, k) in [("trigger", "persistent"), ("trigger", "initialValue"), ("event", "useValuesFromTriggerTime")] {
            if e.name == element && (element == "trigger" || version == 1) && e.attr(k).is_some_and(|v| matches!(v.trim(), "false" | "0")) {
                e.remove_attr(k);
                dropped.push(format!("{k}=false of the {element} '{id}'"));
            }
        }
        for c in e.elements() {
            let gone = math_less(c)
                || (c.name == "priority" && c.ns.as_deref() == Some(ns.as_str()))
                || (version == 1 && c.ns.as_deref() == Some(ns.as_str()) && matches!(c.name.as_str(), "initialAssignment" | "constraint"));
            if gone {
                dropped.push(format!("the {} '{}'", c.name, name(c)));
            }
        }
        e.remove_children(|c| {
            math_less(c)
                || (c.ns.as_deref() == Some(ns.as_str())
                    && (c.name == "priority" || (version == 1 && matches!(c.name.as_str(), "initialAssignment" | "constraint"))))
        });
    });
    // a stoichiometry that is not set (and no rule's): libSBML gives it a parameter without value, `parameterId_<n>`,
    // as its stoichiometryMath
    let ruled: BTreeSet<String> = list(m, &ns, "listOfRules").iter().filter_map(|r| r.attr("variable").map(str::to_string)).collect();
    let mut parameters = vec![];
    each_reference(m, &ns, |sr| {
        if sr.attr("stoichiometry").is_some() || sr.attr("id").is_some_and(|i| ruled.contains(i)) {
            return;
        }
        let id = format!("parameterId_{}", parameters.len());
        let mut sm = Element::new(&ns, "stoichiometryMath");
        sm.children.push(Node::El(math::math(math::ci(&id))));
        sr.children.push(Node::El(sm));
        dropped.push(format!("that the stoichiometry of '{}' is not set (now the parameter '{id}', without value)", sr.attr("species").unwrap_or("")));
        parameters.push(id);
    });
    for id in parameters {
        let mut p = Element::new(&ns, "parameter");
        p.set_attr("id", &id);
        p.set_attr("constant", "false");
        add(m, &ns, "listOfParameters", p);
    }
    // a list this emptied goes
    for l in ["listOfInitialAssignments", "listOfConstraints", "listOfRules", "listOfFunctionDefinitions"] {
        m.remove_children(|e| e.is(&ns, l) && e.elements().next().is_none());
    }

    let substance = m.attr("substanceUnits").map(|v| v.trim().to_string());
    if m.attr("extentUnits").is_some_and(|x| Some(x.trim()) != substance.as_deref()) {
        dropped.push("the extentUnits of the model".into());
    }
    m.remove_attr("extentUnits");
    for (id, _, _) in BUILTIN {
        let attr = format!("{id}Units");
        let defined = has_definition(m, &ns, id);
        match m.attr(&attr).map(str::trim) {
            Some(v) if v != id && defined => {
                let new = format!("{id}FromOriginal");
                m.walk_mut(&mut |e| {
                    for k in ["units", "substanceUnits"] {
                        if e.attr(k).is_some_and(|u| u.trim() == id) {
                            e.set_attr(k, &new);
                        }
                    }
                });
                if let Some(l) = m.child_mut(&ns, "listOfUnitDefinitions") {
                    for d in l.elements_mut().filter(|d| d.attr("id") == Some(id)) {
                        d.set_attr("id", &new);
                        dropped.push(format!("the id of the unit definition '{id}', renamed '{new}'"));
                    }
                }
            }
            None if defined => {
                m.set_attr(&attr, id);
                dropped.push(format!("the meaning of the unit definition '{id}' (a built-in unit of Level 2)"));
            }
            _ => {}
        }
    }
}

/// Level 3 to Level 2 Version `version` (1 or 4): the model's units as Level 2's built-in ones, local parameters as
/// kinetic-law parameters, assignment rules of stoichiometries as `stoichiometryMath`, Level 2's defaults left out.
/// Package content has to be converted or removed by the caller first; any left is refused.
pub(super) fn to_l2(s: &mut Sbml, version: u32) -> Result<(), Refused> {
    let ns = s.core.clone();
    let refused = |w: String| cannot(w, 2, version);
    // package declarations without content go with their required flags
    let packages: Vec<String> = s.packages().into_iter().map(|p| p.1).collect();
    for uri in &packages {
        let mut content = false;
        if let Some(m) = s.model() {
            m.walk(&mut |e| content |= e.ns.as_deref() == Some(uri) || e.attrs.iter().any(|a| a.ns.as_deref() == Some(uri)));
        }
        if content {
            return Err(refused(format!("package content ({uri})")));
        }
        s.xml.root.decls.retain(|d| d.1 != *uri);
        s.xml.root.attrs.retain(|a| a.ns.as_deref() != Some(uri.as_str()));
    }
    let Some(m) = s.model() else {
        set_level(s, 2, version);
        return Ok(());
    };
    let l3v2 = s.l3v2();
    let mut why: Option<String> = None;
    let mut names: BTreeSet<String> = BTreeSet::new();
    m.walk(&mut |e| {
        if e.ns.as_deref() == Some(MATHML) {
            if e.name == "ci" {
                names.insert(e.text().trim().to_string());
            }
            if why.is_some() {
                return;
            }
            if e.name == "cn" && e.attrs.iter().any(|a| a.name == "units") {
                why = Some("the units of a number in the math".into());
            }
            if matches!(e.name.as_str(), "max" | "min" | "quotient" | "rem" | "implies") {
                why = Some(format!("the MathML operator {}", e.name));
            }
            if e.name == "csymbol" && e.attr("definitionURL").is_some_and(|u| u.ends_with("avogadro") || u.ends_with("rateOf")) {
                why = Some("the csymbol avogadro or rateOf".into());
            }
            return;
        }
        if why.is_some() || e.ns.as_deref() != Some(ns.as_str()) {
            return;
        }
        let what = || format!("{} '{}'", e.name, e.attr("id").or(e.attr("species")).or(e.attr("variable")).unwrap_or(""));
        let gone: &[&str] = match e.name.as_str() {
            "model" => &["conversionFactor"],
            "species" => &["conversionFactor"],
            "reaction" => &["compartment"],
            _ => &[],
        };
        for k in gone {
            if e.attr(k).is_some() {
                why = Some(format!("the {k} of the {}", what()));
            }
        }
        if version == 1 {
            if e.attr("sboTerm").is_some() {
                why = Some(format!("the sboTerm of the {}", what()));
            }
            if matches!(e.name.as_str(), "initialAssignment" | "constraint") {
                why = Some(format!("the {}", what()));
            }
            if e.name == "speciesReference" && e.attr("name").is_some() {
                why = Some(format!("the name of the {}", what()));
            }
            if e.name == "event" && e.attr("useValuesFromTriggerTime").is_some_and(|v| matches!(v.trim(), "false" | "0")) {
                why = Some(format!("useValuesFromTriggerTime=false of the {}", what()));
            }
        }
        match e.name.as_str() {
            "priority" => why = Some("an event's priority".into()),
            "trigger" => {
                for k in ["persistent", "initialValue"] {
                    if e.attr(k).is_some_and(|v| matches!(v.trim(), "false" | "0")) {
                        why = Some(format!("{k}=false of an event's trigger"));
                    }
                }
                if e.child(MATHML, "math").is_none() {
                    why = Some("an event's trigger without math".into());
                }
            }
            "compartment" => {
                if e.attr("spatialDimensions").is_some_and(|v| !matches!(v.trim().parse::<f64>(), Ok(d) if [0.0, 1.0, 2.0, 3.0].contains(&d))) {
                    why = Some(format!("the spatialDimensions of the {}", what()));
                }
            }
            "functionDefinition" | "assignmentRule" | "rateRule" | "algebraicRule" | "initialAssignment" | "constraint" | "kineticLaw"
            | "eventAssignment" | "delay" => {
                if l3v2 && e.child(MATHML, "math").is_none() {
                    why = Some(format!("the {} without math", what()));
                }
                if l3v2 && !matches!(e.name.as_str(), "functionDefinition") && (e.attr("id").is_some() || e.attr("name").is_some()) {
                    why = Some(format!("the id or name of the {}", what()));
                }
            }
            "event" => {
                if e.child(&ns, "trigger").is_none() {
                    why = Some(format!("the {} without a trigger", what()));
                }
            }
            _ => {}
        }
    });
    if let Some(w) = why {
        return Err(refused(w));
    }

    // the model's units
    let attrs = [("volume", "volumeUnits"), ("area", "areaUnits"), ("length", "lengthUnits"), ("substance", "substanceUnits"), ("time", "timeUnits")];
    let substance = m.attr("substanceUnits").map(str::trim);
    if m.attr("extentUnits").map(str::trim) != substance && m.attr("extentUnits").is_some() {
        return Err(refused("extentUnits that are not the substanceUnits".into()));
    }
    let mut new_units = vec![];
    for (id, attr) in attrs {
        let defined = list(m, &ns, "listOfUnitDefinitions").into_iter().find(|d| d.attr("id") == Some(id));
        match m.attr(attr).map(str::trim) {
            Some(v) if v == id => {}
            Some(v) => {
                if defined.is_some() {
                    return Err(refused(format!("the unit definition '{id}', which is not the model's {attr}")));
                }
                let d = match list(m, &ns, "listOfUnitDefinitions").into_iter().find(|d| d.attr("id") == Some(v)) {
                    Some(d) => {
                        let mut d = d.clone();
                        d.set_attr("id", id);
                        d.remove_attr("metaid");
                        d
                    }
                    None => unit_definition(&ns, id, v, "1"),
                };
                new_units.push(d);
            }
            None => {
                if defined.is_some() {
                    return Err(refused(format!("the meaning of the unit definition '{id}' (a built-in unit of Level 2)")));
                }
            }
        }
    }

    // species references: ids used in math, and stoichiometries a rule or initial assignment determines
    let rules: BTreeMap<String, Element> = list(m, &ns, "listOfRules")
        .into_iter()
        .filter_map(|r| Some((r.attr("variable")?.to_string(), r.clone())))
        .collect();
    let assigned: BTreeSet<String> = list(m, &ns, "listOfInitialAssignments")
        .iter()
        .filter_map(|r| r.attr("symbol"))
        .chain(list(m, &ns, "listOfEvents").into_iter().flat_map(|e| list(e, &ns, "listOfEventAssignments")).filter_map(|a| a.attr("variable")))
        .map(str::to_string)
        .collect();

    let model = s.model_mut().expect("model");
    for (_, attr) in attrs {
        model.remove_attr(attr);
    }
    model.remove_attr("extentUnits");
    for d in new_units {
        add(model, &ns, "listOfUnitDefinitions", d);
    }
    let mut ruled = BTreeSet::new();
    let mut bad = None;
    each_reference(model, &ns, |sr| {
        sr.remove_attr("constant");
        if let Some(id) = sr.attr("id").map(str::to_string) {
            if let Some(rule) = rules.get(&id).filter(|r| r.name == "assignmentRule") {
                let mut sm = Element::new(&ns, "stoichiometryMath");
                sm.children.extend(rule.elements().filter(|e| e.is(MATHML, "math")).cloned().map(Node::El));
                sr.children.push(Node::El(sm));
                sr.remove_attr("stoichiometry");
                ruled.insert(id.clone());
                if names.contains(&id) {
                    bad = Some(format!("the species reference id '{id}', which the math names"));
                }
            } else if rules.contains_key(&id) || assigned.contains(&id) || names.contains(&id) {
                bad = Some(format!("the species reference id '{id}', which a rule, assignment or formula uses"));
            }
        }
        if version == 1 {
            sr.remove_attr("id");
        }
        if sr.attr("stoichiometry").is_none() && sr.child(&ns, "stoichiometryMath").is_none() {
            bad = Some(format!("that the stoichiometry of '{}' is not set", sr.attr("species").unwrap_or("")));
        }
        drop_default(sr, "stoichiometry", "1");
    });
    if let Some(w) = bad {
        return Err(refused(w));
    }
    if let Some(l) = model.child_mut(&ns, "listOfRules") {
        l.remove_children(|r| r.attr("variable").is_some_and(|v| ruled.contains(v)));
    }
    super::doc::drop_empty_list(model, &ns, "listOfRules");

    each(model, &ns, "listOfUnitDefinitions", |d| {
        each(d, &ns, "listOfUnits", |u| {
            drop_default(u, "exponent", "1");
            drop_default(u, "scale", "0");
            drop_default(u, "multiplier", "1");
            if version == 1 {
                u.set_attr("offset", "0");
            }
        });
    });
    each(model, &ns, "listOfCompartments", |c| {
        drop_default(c, "spatialDimensions", "3");
        drop_default(c, "constant", "true");
    });
    each(model, &ns, "listOfSpecies", |sp| {
        for k in ["hasOnlySubstanceUnits", "boundaryCondition", "constant"] {
            drop_default(sp, k, "false");
        }
    });
    each(model, &ns, "listOfParameters", |p| drop_default(p, "constant", "true"));
    each(model, &ns, "listOfReactions", |r| {
        drop_default(r, "reversible", "true");
        drop_default(r, "fast", "false");
        if let Some(kl) = r.child_mut(&ns, "kineticLaw") {
            if let Some(l) = kl.child_mut(&ns, "listOfLocalParameters") {
                l.name = "listOfParameters".into();
                for p in l.elements_mut().filter(|e| e.is(&ns, "localParameter")) {
                    p.name = "parameter".into();
                }
            }
        }
    });
    each(model, &ns, "listOfEvents", |e| {
        drop_default(e, "useValuesFromTriggerTime", "true");
        if let Some(t) = e.child_mut(&ns, "trigger") {
            t.remove_attr("persistent");
            t.remove_attr("initialValue");
        }
    });
    set_level(s, 2, version);
    Ok(())
}
