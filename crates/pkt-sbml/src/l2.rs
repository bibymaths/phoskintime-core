//! What differs for an SBML Level 2 document (versions 1-5). [`crate::sbml`] reads it into the same model as a
//! Level 3 document; this module holds the namespaces, a check that the document holds nothing Level 2 does not
//! have (the reader looks up what it knows by name, so anything else would be dropped without a word), and the
//! value of a `stoichiometryMath`.
//!
//! Level 2's defaults (`constant` true on compartments and parameters, false on species; `boundaryCondition` and
//! `hasOnlySubstanceUnits` false; stoichiometry 1; events persistent, not firing at the start,
//! `useValuesFromTriggerTime` true) are applied by the reader. Unit definitions, `speciesType`s,
//! `compartmentType`s and constraints do not change the mathematics and are not read, as for Level 3.

use roxmltree::Node;

use crate::json::J;
use crate::mathml::MATHML;
use crate::{unsupported, Error};

/// The Level 2 version whose core namespace `ns` is.
pub fn version_of(ns: &str) -> Option<i128> {
    match ns.strip_prefix("http://www.sbml.org/sbml/level2")? {
        "" => Some(1),
        "/version2" => Some(2),
        "/version3" => Some(3),
        "/version4" => Some(4),
        "/version5" => Some(5),
        _ => None,
    }
}

/// Subtrees that are not read.
const IGNORED: &[&str] = &["listOfUnitDefinitions", "listOfCompartmentTypes", "listOfSpeciesTypes", "listOfConstraints"];

/// The attributes (beyond `id`, `name`, `metaid`, `sboTerm`) and the elements (beyond `notes` and `annotation`)
/// of `<element>` in Level 2 version `v`.
fn content(element: &str, v: i128) -> (Vec<&'static str>, Vec<&'static str>) {
    let mut attrs: Vec<&str> = vec![];
    let mut children: Vec<&str> = vec![];
    match element {
        "sbml" => {
            attrs.extend(["level", "version"]);
            children.push("model");
        }
        "model" => {
            children.extend([
                "listOfFunctionDefinitions",
                "listOfUnitDefinitions",
                "listOfCompartments",
                "listOfSpecies",
                "listOfParameters",
                "listOfRules",
                "listOfReactions",
                "listOfEvents",
            ]);
            if v >= 2 {
                children.extend(["listOfCompartmentTypes", "listOfSpeciesTypes", "listOfInitialAssignments", "listOfConstraints"]);
            }
        }
        "listOfFunctionDefinitions" => children.push("functionDefinition"),
        "listOfCompartments" => children.push("compartment"),
        "listOfSpecies" => children.push("species"),
        "listOfParameters" => children.push("parameter"),
        "listOfInitialAssignments" => children.push("initialAssignment"),
        "listOfRules" => children.extend(["assignmentRule", "rateRule", "algebraicRule"]),
        "listOfReactions" => children.push("reaction"),
        "listOfReactants" | "listOfProducts" => children.push("speciesReference"),
        "listOfModifiers" => children.push("modifierSpeciesReference"),
        "listOfEvents" => children.push("event"),
        "listOfEventAssignments" => children.push("eventAssignment"),
        "functionDefinition" | "algebraicRule" | "trigger" | "delay" | "stoichiometryMath" => children.push("math"),
        "compartment" => {
            attrs.extend(["spatialDimensions", "size", "units", "outside", "constant"]);
            if v >= 2 {
                attrs.push("compartmentType");
            }
        }
        "species" => {
            attrs.extend(["compartment", "initialAmount", "initialConcentration", "substanceUnits"]);
            attrs.extend(["hasOnlySubstanceUnits", "boundaryCondition", "charge", "constant"]);
            if v >= 2 {
                attrs.push("speciesType");
            }
            if v <= 2 {
                attrs.push("spatialSizeUnits");
            }
        }
        "parameter" => attrs.extend(["value", "units", "constant"]),
        "initialAssignment" => {
            attrs.push("symbol");
            children.push("math");
        }
        "assignmentRule" | "rateRule" => {
            attrs.push("variable");
            children.push("math");
        }
        "reaction" => {
            attrs.extend(["reversible", "fast"]);
            children.extend(["listOfReactants", "listOfProducts", "listOfModifiers", "kineticLaw"]);
        }
        "speciesReference" => {
            attrs.extend(["species", "stoichiometry"]);
            children.push("stoichiometryMath");
        }
        "modifierSpeciesReference" => attrs.push("species"),
        "kineticLaw" => {
            children.extend(["math", "listOfParameters"]);
            if v <= 2 {
                attrs.extend(["timeUnits", "substanceUnits"]);
            }
        }
        "event" => {
            children.extend(["trigger", "delay", "listOfEventAssignments"]);
            if v <= 2 {
                attrs.push("timeUnits");
            }
            if v >= 4 {
                attrs.push("useValuesFromTriggerTime");
            }
        }
        "eventAssignment" => {
            attrs.push("variable");
            children.push("math");
        }
        _ => {}
    }
    (attrs, children)
}

/// An error if the element `n` of a Level 2 version `v` document, or one below it, holds an attribute, an element
/// or a MathML construct that this version does not have.
pub fn check(n: Node, v: i128) -> Result<(), Error> {
    let element = n.tag_name().name();
    let at = n.attribute("id").map_or_else(|| element.to_string(), |id| format!("{element} {id}"));
    let (attrs, children) = content(element, v);
    for a in n.attributes() {
        if a.namespace().is_none() && !["id", "name", "metaid", "sboTerm"].contains(&a.name()) && !attrs.contains(&a.name()) {
            return Err(unsupported(&format!("attribute '{}' on <{element}> (not in SBML Level 2 Version {v})", a.name()), &at));
        }
    }
    let mut seen: Vec<&str> = vec![];
    for c in n.children().filter(Node::is_element) {
        let name = c.tag_name().name();
        if name == "math" && c.tag_name().namespace() == Some(MATHML) && children.contains(&"math") {
            check_math(c, &at)?;
        } else if c.tag_name().namespace() != n.tag_name().namespace() {
            return Err(unsupported(&format!("<{name}> of another namespace in <{element}>"), &at));
        } else if matches!(name, "notes" | "annotation") {
            continue;
        } else if !children.contains(&name) {
            return Err(unsupported(&format!("<{name}> in <{element}> (not in SBML Level 2 Version {v})"), &at));
        } else if !IGNORED.contains(&name) {
            check(c, v)?;
        }
        // the items of a list repeat; everything else is looked up once, a second one would be dropped
        if !element.starts_with("listOf") {
            if seen.contains(&name) {
                return Err(unsupported(&format!("a second <{name}> in <{element}>"), &at));
            }
            seen.push(name);
        }
    }
    Ok(())
}

/// MathML that Level 3 has and Level 2 does not (what neither has is refused when the expression is translated).
fn check_math(math: Node, at: &str) -> Result<(), Error> {
    for c in math.descendants().filter(|c| c.is_element() && c.tag_name().namespace() == Some(MATHML)) {
        match c.tag_name().name() {
            x @ ("max" | "min" | "quotient" | "rem" | "implies") => {
                return Err(unsupported(&format!("MathML <{x}> (not in SBML Level 2)"), at));
            }
            "csymbol" => {
                let url = c.attribute("definitionURL").unwrap_or("");
                if let Some(x) = ["avogadro", "rateOf"].iter().find(|x| url.ends_with(&format!("/symbols/{x}"))) {
                    return Err(unsupported(&format!("csymbol {x} (not in SBML Level 2)"), at));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// The value of an expression of numbers only (`+ * - / neg`); `None` if it reads a symbol or calls anything else.
pub fn number(e: &J) -> Option<f64> {
    match e {
        J::Float(x) => Some(*x),
        J::Arr(v) => {
            let op = v.first()?.as_str()?;
            let x: Vec<f64> = v[1..].iter().map(number).collect::<Option<_>>()?;
            match (op, x.as_slice()) {
                ("neg", [a]) => Some(-a),
                ("-", [a, b]) => Some(a - b),
                ("/", [a, b]) => Some(a / b),
                ("+", _) => x.into_iter().reduce(|a, b| a + b),
                ("*", _) => x.into_iter().reduce(|a, b| a * b),
                _ => None,
            }
        }
        _ => None,
    }
}
