//! The SBML document as the converters edit it: the XML tree ([`super::xml`]) with its level, version and core
//! namespace, and helpers for SBML's lists, ids and element order.

use super::xml::{parse, Element, Node, Xml};

pub const L1: &str = "http://www.sbml.org/sbml/level1";
pub const L2V1: &str = "http://www.sbml.org/sbml/level2";
pub const L3V1: &str = "http://www.sbml.org/sbml/level3/version1/core";
pub const L3V2: &str = "http://www.sbml.org/sbml/level3/version2/core";
pub const MATHML: &str = "http://www.w3.org/1998/Math/MathML";
pub const XHTML: &str = "http://www.w3.org/1999/xhtml";

/// The core namespace of a level and version.
pub fn core_ns(level: u32, version: u32) -> Option<String> {
    Some(match (level, version) {
        (1, 1 | 2) => L1.into(),
        (2, 1) => L2V1.into(),
        (2, v @ 2..=5) => format!("http://www.sbml.org/sbml/level2/version{v}"),
        (3, 1) => L3V1.into(),
        (3, 2) => L3V2.into(),
        _ => return None,
    })
}

/// The order of a model's children (SBML Level 3 Version 2, 4.2; Level 2's lists in their place).
pub const MODEL_ORDER: &[&str] = &[
    "notes",
    "annotation",
    "listOfFunctionDefinitions",
    "listOfUnitDefinitions",
    "listOfCompartmentTypes",
    "listOfSpeciesTypes",
    "listOfCompartments",
    "listOfSpecies",
    "listOfParameters",
    "listOfInitialAssignments",
    "listOfRules",
    "listOfConstraints",
    "listOfReactions",
    "listOfEvents",
];

/// The order of the children of any SBML element: notes, annotation, then the rest.
pub const SBASE_ORDER: &[&str] = &["notes", "annotation"];

/// A read SBML document.
#[derive(Clone, Debug)]
pub struct Sbml {
    pub xml: Xml,
    pub level: u32,
    pub version: u32,
    /// The core namespace.
    pub core: String,
}

impl Sbml {
    /// Reads an SBML document (any level and version).
    pub fn read(text: &str) -> Result<Sbml, String> {
        let xml = parse(text)?;
        let root = &xml.root;
        if root.name != "sbml" {
            return Err("not an SBML document (no <sbml> root)".into());
        }
        let num = |k: &str| root.attr(k).and_then(|v| v.trim().parse::<u32>().ok());
        let (level, version) = match (num("level"), num("version")) {
            (Some(l), Some(v)) => (l, v),
            _ => return Err("the <sbml> element has no level and version".into()),
        };
        let core = core_ns(level, version).ok_or_else(|| format!("SBML Level {level} Version {version} does not exist"))?;
        if root.ns.as_deref() != Some(core.as_str()) {
            return Err(format!("the <sbml> element's namespace is not that of Level {level} Version {version}"));
        }
        Ok(Sbml { xml, level, version, core })
    }

    /// The document as text.
    pub fn write(&self) -> String {
        self.xml.write()
    }

    pub fn model(&self) -> Option<&Element> {
        self.xml.root.child(&self.core, "model")
    }

    pub fn model_mut(&mut self) -> Option<&mut Element> {
        let core = self.core.clone();
        self.xml.root.child_mut(&core, "model")
    }

    /// The namespace URI declared for `prefix` on the `<sbml>` element.
    pub fn package_uri(&self, prefix: &str) -> Option<&str> {
        self.xml.root.decls.iter().find(|(p, _)| p.as_deref() == Some(prefix)).map(|(_, u)| u.as_str())
    }

    /// The Level 3 packages declared on the `<sbml>` element: (prefix, uri).
    pub fn packages(&self) -> Vec<(String, String)> {
        self.xml
            .root
            .decls
            .iter()
            .filter_map(|(p, u)| p.as_ref().map(|p| (p.clone(), u.clone())))
            .filter(|(_, u)| u.starts_with("http://www.sbml.org/sbml/level3/") && *u != self.core)
            .collect()
    }

    /// Whether this is Level 3 Version 2 (whose math adds rateOf, max, min, ...).
    pub fn l3v2(&self) -> bool {
        self.level == 3 && self.version == 2
    }

    /// The names of the list holding a kinetic law's local parameters and of its items.
    pub fn local_parameter_list(&self) -> (&'static str, &'static str) {
        if self.level >= 3 {
            ("listOfLocalParameters", "localParameter")
        } else {
            ("listOfParameters", "parameter")
        }
    }
}

/// The items `item` of list `list` under `parent` (core namespace `ns`).
pub fn items<'a>(parent: &'a Element, ns: &str, list: &str, item: &str) -> Vec<&'a Element> {
    match parent.child(ns, list) {
        None => vec![],
        Some(l) => l.elements().filter(|e| e.is(ns, item)).collect(),
    }
}

/// The items of a list, mutable.
pub fn items_mut<'a>(parent: &'a mut Element, ns: &str, list: &str, item: &str) -> Vec<&'a mut Element> {
    match parent.child_mut(ns, list) {
        None => vec![],
        Some(l) => l.elements_mut().filter(|e| e.is(ns, item)).collect(),
    }
}

/// The rules of a model (Level 1 spellings included).
pub fn is_rule(e: &Element, ns: &str) -> bool {
    e.ns.as_deref() == Some(ns)
        && matches!(
            e.name.as_str(),
            "assignmentRule" | "rateRule" | "algebraicRule" | "speciesConcentrationRule" | "compartmentVolumeRule" | "parameterRule"
        )
}

/// Empties a list, or removes it where empty lists are not written (before Level 3 Version 2).
pub fn clear_list(parent: &mut Element, ns: &str, list: &str) {
    if ns == L3V2 {
        if let Some(l) = parent.child_mut(ns, list) {
            l.children.retain(|c| !matches!(c, Node::El(e) if e.ns.as_deref() == Some(ns) && e.name != "notes" && e.name != "annotation"));
        }
    } else {
        parent.remove_children(|e| e.is(ns, list));
    }
}

/// Removes a list that has become empty (libSBML writes no empty list unless it was explicitly listed; a list
/// with notes, annotation or attributes stays).
pub fn drop_empty_list(parent: &mut Element, ns: &str, list: &str) {
    // Level 3 Version 2 allows empty lists, and libSBML writes a list it read
    if ns == L3V2 {
        return;
    }
    parent.remove_children(|e| {
        e.is(ns, list) && e.attrs.is_empty() && e.children.iter().all(|c| matches!(c, Node::Text(t) if t.trim().is_empty()))
    });
}

/// Every id (`id` attribute of a core element) in the model, local parameters excluded.
pub fn all_ids(model: &Element, ns: &str, local: &str) -> Vec<String> {
    let mut out = vec![];
    collect_ids(model, ns, local, &mut out);
    out
}

fn collect_ids(e: &Element, ns: &str, local: &str, out: &mut Vec<String>) {
    if e.name == "notes" || e.name == "annotation" || e.ns.as_deref() == Some(MATHML) {
        return;
    }
    if e.ns.as_deref() == Some(ns) && e.name != local {
        if let Some(id) = e.attr("id") {
            out.push(id.to_string());
        }
    }
    for c in e.elements() {
        collect_ids(c, ns, local, out);
    }
}
