//! SBML Level 1 (versions 1-2). A document is checked against what its version has and rewritten as the Level 3
//! document it stands for, which [`crate::sbml`] reads: `name` is the id; a species symbol is its concentration;
//! a compartment's `volume` is 1 where absent; stoichiometry is `stoichiometry / denominator`; formulas are infix
//! ([`crate::infix`]); a parameter a rule targets is a variable. Version 1 spells `specie`; version 2 accepts both.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use roxmltree::Node;

use crate::expr::walk;
use crate::infix;
use crate::{unsupported, Error};

/// The Level 1 namespace (both versions).
pub const NAMESPACE: &str = "http://www.sbml.org/sbml/level1";

/// The attributes and the elements (beyond `notes` and `annotation`) of `<element>` in Level 1 version `v`.
fn content(element: &str, v: i128) -> (Vec<&'static str>, Vec<&'static str>) {
    let both = |a: &'static str, b: &'static str| if v == 1 { vec![a] } else { vec![a, b] };
    match element {
        "sbml" => (vec!["level", "version"], vec!["model"]),
        "model" => (
            vec!["name"],
            vec!["listOfUnitDefinitions", "listOfCompartments", "listOfSpecies", "listOfParameters", "listOfRules", "listOfReactions"],
        ),
        "listOfCompartments" => (vec![], vec!["compartment"]),
        "listOfSpecies" => (vec![], both("specie", "species")),
        "listOfParameters" => (vec![], vec!["parameter"]),
        "listOfRules" => {
            let mut c = vec!["algebraicRule", "compartmentVolumeRule", "parameterRule"];
            c.extend(both("specieConcentrationRule", "speciesConcentrationRule"));
            (vec![], c)
        }
        "listOfReactions" => (vec![], vec!["reaction"]),
        "listOfReactants" | "listOfProducts" => (vec![], both("specieReference", "speciesReference")),
        "compartment" => (vec!["name", "volume", "units", "outside"], vec![]),
        "specie" | "species" => (vec!["name", "compartment", "initialAmount", "units", "boundaryCondition", "charge"], vec![]),
        "parameter" => (vec!["name", "value", "units"], vec![]),
        "algebraicRule" => (vec!["formula"], vec![]),
        "specieConcentrationRule" | "speciesConcentrationRule" => {
            let mut a = vec!["formula", "type"];
            a.extend(both("specie", "species"));
            (a, vec![])
        }
        "compartmentVolumeRule" => (vec!["formula", "type", "compartment"], vec![]),
        "parameterRule" => (vec!["formula", "type", "name", "units"], vec![]),
        "reaction" => (vec!["name", "reversible", "fast"], vec!["listOfReactants", "listOfProducts", "kineticLaw"]),
        "specieReference" | "speciesReference" => {
            let mut a = vec!["stoichiometry", "denominator"];
            a.extend(both("specie", "species"));
            (a, vec![])
        }
        "kineticLaw" => (vec!["formula", "timeUnits", "substanceUnits"], vec!["listOfParameters"]),
        _ => (vec![], vec![]),
    }
}

/// An error if `n` or an element below it holds what Level 1 version `v` does not have.
fn check(n: Node, v: i128) -> Result<(), Error> {
    let element = n.tag_name().name();
    let at = n.attribute("name").map_or_else(|| element.to_string(), |x| format!("{element} {x}"));
    let (attrs, children) = content(element, v);
    let not = |what: String| unsupported(&format!("{what} (not in SBML Level 1 Version {v})"), &at);
    if let Some(a) = n.attributes().find(|a| a.namespace().is_none() && !attrs.contains(&a.name())) {
        return Err(not(format!("attribute '{}' on <{element}>", a.name())));
    }
    let mut seen: Vec<&str> = vec![];
    for c in n.children().filter(Node::is_element) {
        let name = c.tag_name().name();
        if c.tag_name().namespace() != Some(NAMESPACE) {
            return Err(unsupported(&format!("<{name}> of another namespace in <{element}>"), &at));
        }
        if matches!(name, "notes" | "annotation" | "annotations") {
            continue;
        }
        if !children.contains(&name) {
            return Err(not(format!("<{name}> in <{element}>")));
        }
        if name != "listOfUnitDefinitions" {
            check(c, v)?;
        }
        if !element.starts_with("listOf") {
            if seen.contains(&name) {
                return Err(unsupported(&format!("a second <{name}> in <{element}>"), &at));
            }
            seen.push(name);
        }
    }
    Ok(())
}

fn child<'a, 'i>(n: Node<'a, 'i>, name: &str) -> Option<Node<'a, 'i>> {
    n.children().find(|c| c.is_element() && c.tag_name().name() == name)
}

fn items<'a, 'i>(n: Node<'a, 'i>, list: &str) -> impl Iterator<Item = Node<'a, 'i>> {
    child(n, list).into_iter().flat_map(|l| l.children().filter(|c| c.is_element() && !matches!(c.tag_name().name(), "notes" | "annotation" | "annotations")))
}

fn req<'a>(n: Node<'a, '_>, k: &str) -> Result<&'a str, Error> {
    n.attribute(k).ok_or_else(|| Error::Invalid(format!("missing attribute '{k}' on <{}>", n.tag_name().name())))
}

/// The `species` attribute, in either spelling.
fn species_of<'a>(n: Node<'a, '_>) -> Result<&'a str, Error> {
    n.attribute("species").or_else(|| n.attribute("specie")).ok_or_else(|| Error::Invalid(format!("missing attribute 'species' on <{}>", n.tag_name().name())))
}

/// An `SName`, which is an `SId` too (and needs no escaping in XML).
fn name(s: &str) -> Result<&str, Error> {
    let mut c = s.chars();
    if c.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_') && c.all(|c| c.is_ascii_alphanumeric() || c == '_') {
        Ok(s)
    } else {
        Err(Error::Invalid(format!("{s:?} is no SBML name")))
    }
}

fn boolean(v: &str) -> Result<&str, Error> {
    match v.trim() {
        t @ ("true" | "false" | "1" | "0") => Ok(t),
        o => Err(Error::Invalid(format!("not a boolean: {o:?}"))),
    }
}

/// A double attribute, checked and kept as its text (which Level 3 reads the same way).
fn number(v: &str) -> Result<&str, Error> {
    let t = v.trim();
    if matches!(t, "INF" | "+INF" | "-INF" | "NaN") {
        return Ok(t);
    }
    crate::mathml::real(t, "a number")?;
    Ok(t)
}

fn positive(n: Node, k: &str) -> Result<u32, Error> {
    match n.attribute(k) {
        None => Ok(1),
        Some(v) => v.trim().parse().ok().filter(|&x| x > 0).ok_or_else(|| Error::Invalid(format!("{k} {v:?} is no positive integer"))),
    }
}

/// The formula of `n` as MathML.
fn formula(n: Node, v: i128, at: &str) -> Result<String, Error> {
    let a = infix::parse(req(n, "formula")?, v, at)?;
    crate::write::mathml(&walk(&a, at, &HashMap::new(), &HashMap::new())?)
}

/// The Level 3 document a Level 1 `<sbml>` element stands for, and the Level 1 version.
pub fn to_level3(root: Node) -> Result<(String, i128), Error> {
    let level: i128 = req(root, "level")?.trim().parse().map_err(|_| Error::Invalid("sbml level".into()))?;
    let v: i128 = req(root, "version")?.trim().parse().map_err(|_| Error::Invalid("sbml version".into()))?;
    if level != 1 || !(1..=2).contains(&v) {
        return Err(Error::Invalid(format!("sbml: level {level} version {v} in the namespace of Level 1")));
    }
    check(root, v)?;
    let m = child(root, "model").ok_or_else(|| Error::Invalid("cannot read the SBML document: no model".into()))?;

    // the variables rules set: (assignment or rate rule, what the target must be)
    let mut rules = String::new();
    let mut targets: HashMap<&str, &str> = HashMap::new();
    // the names algebraic rules read: any of them may be what a rule determines, so none is constant
    let mut in_algebraic: std::collections::HashSet<String> = Default::default();
    for r in items(m, "listOfRules") {
        let kind = r.tag_name().name();
        if kind == "algebraicRule" {
            let words = req(r, "formula")?.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'));
            in_algebraic.extend(words.filter(|w| !w.is_empty()).map(String::from));
            let math = formula(r, v, "algebraic rule")?;
            let _ = write!(rules, "<algebraicRule>{math}</algebraicRule>");
            continue;
        }
        let (target, is) = match kind {
            "parameterRule" => (req(r, "name")?, "parameter"),
            "compartmentVolumeRule" => (req(r, "compartment")?, "compartment"),
            _ => (species_of(r)?, "species"),
        };
        let tag = match r.attribute("type").unwrap_or("scalar") {
            "scalar" => "assignmentRule",
            "rate" => "rateRule",
            o => return Err(Error::Invalid(format!("rule of '{target}': type {o:?}"))),
        };
        if targets.insert(target, is).is_some() {
            return Err(Error::Invalid(format!("two rules for '{target}'")));
        }
        let math = formula(r, v, &format!("rule {target}"))?;
        let _ = write!(rules, "<{tag} variable=\"{}\">{math}</{tag}>", name(target)?);
    }

    let mut defined: HashSet<(&str, &str)> = HashSet::new();
    let mut compartments = String::new();
    for c in items(m, "listOfCompartments") {
        let id = name(req(c, "name")?)?;
        defined.insert((id, "compartment"));
        let size = number(c.attribute("volume").unwrap_or("1"))?;
        let _ = write!(compartments, "<compartment id=\"{id}\" size=\"{size}\" constant=\"{}\"/>", !targets.contains_key(id) && !in_algebraic.contains(id));
    }
    let mut species = String::new();
    for s in items(m, "listOfSpecies") {
        let id = name(req(s, "name")?)?;
        defined.insert((id, "species"));
        let _ = write!(
            species,
            "<species id=\"{id}\" compartment=\"{}\" initialAmount=\"{}\" hasOnlySubstanceUnits=\"false\" boundaryCondition=\"{}\" constant=\"false\"/>",
            name(req(s, "compartment")?)?,
            number(req(s, "initialAmount")?)?,
            boolean(s.attribute("boundaryCondition").unwrap_or("false"))?,
        );
    }
    let parameter = |p: Node, local: bool| -> Result<String, Error> {
        let id = name(req(p, "name")?)?;
        let mut out = format!("<{} id=\"{id}\"", if local { "localParameter" } else { "parameter" });
        match p.attribute("value") {
            Some(x) => {
                let _ = write!(out, " value=\"{}\"", number(x)?);
            }
            None if v == 1 => return Err(Error::Invalid(format!("parameter '{id}' without value (required in Level 1 Version 1)"))),
            None => {}
        }
        if !local {
            let _ = write!(out, " constant=\"{}\"", !targets.contains_key(id) && !in_algebraic.contains(id));
        }
        out.push_str("/>");
        Ok(out)
    };
    let mut parameters = String::new();
    for p in items(m, "listOfParameters") {
        defined.insert((name(req(p, "name")?)?, "parameter"));
        parameters.push_str(&parameter(p, false)?);
    }
    if let Some((t, is)) = targets.iter().find(|(t, is)| !defined.contains(&(**t, **is))) {
        return Err(Error::Invalid(format!("a rule sets the {is} '{t}', which the model does not define")));
    }

    let mut reactions = String::new();
    for r in items(m, "listOfReactions") {
        let rid = name(req(r, "name")?)?;
        let _ = write!(
            reactions,
            "<reaction id=\"{rid}\" reversible=\"{}\" fast=\"{}\">",
            boolean(r.attribute("reversible").unwrap_or("true"))?,
            boolean(r.attribute("fast").unwrap_or("false"))?,
        );
        for list in ["listOfReactants", "listOfProducts"] {
            let mut refs = String::new();
            for s in items(r, list) {
                let x = f64::from(positive(s, "stoichiometry")?) / f64::from(positive(s, "denominator")?);
                let _ = write!(refs, "<speciesReference species=\"{}\" stoichiometry=\"{x:?}\" constant=\"true\"/>", name(species_of(s)?)?);
            }
            if !refs.is_empty() {
                let _ = write!(reactions, "<{list}>{refs}</{list}>");
            }
        }
        if let Some(kl) = child(r, "kineticLaw") {
            let math = formula(kl, v, &format!("reaction {rid}"))?;
            let locals: String = items(kl, "listOfParameters").map(|p| parameter(p, true)).collect::<Result<_, _>>()?;
            let _ = write!(reactions, "<kineticLaw>{math}<listOfLocalParameters>{locals}</listOfLocalParameters></kineticLaw>");
        }
        reactions.push_str("</reaction>");
    }

    let id = match m.attribute("name") {
        Some(n) => name(n)?,
        None => "model",
    };
    Ok((
        format!(
            "<sbml xmlns=\"http://www.sbml.org/sbml/level3/version1/core\" level=\"3\" version=\"1\"><model id=\"{id}\">\
<listOfCompartments>{compartments}</listOfCompartments><listOfSpecies>{species}</listOfSpecies>\
<listOfParameters>{parameters}</listOfParameters><listOfRules>{rules}</listOfRules>\
<listOfReactions>{reactions}</listOfReactions></model></sbml>"
        ),
        v,
    ))
}
