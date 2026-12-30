//! What the core model does not record and a caller may give the writer: units, names, SBO terms, notes, MIRIAM
//! annotations, the model's history (creators, dates) and parameter distributions (the distrib package). Nothing here
//! changes the mathematics; without it the written text is the same as before. Level 3 only.
//!
//! As JSON (every key optional; unknown keys are refused):
//!
//! ```json
//! {
//!   "unit_definitions": {"per_min": [{"kind": "second", "exponent": -1, "scale": 0, "multiplier": 60}]},
//!   "model": {"name": "..", "sbo": "SBO:0000062", "notes": "..", "annotations": [["bqbiol:hasTaxon", "taxonomy/9606"]],
//!             "creators": [{"family": "..", "given": "..", "email": "..", "organization": ".."}],
//!             "created": "2026-01-01T00:00:00Z", "modified": "2026-01-01T00:00:00Z",
//!             "time_units": "min", "substance_units": "dimensionless", "extent_units": "..", "volume_units": "..",
//!             "area_units": "..", "length_units": ".."},
//!   "elements": {"k": {"units": "per_min", "name": "..", "sbo": "..", "notes": "..", "annotations": [..],
//!                      "distribution": "lognormal(0.1, 0.2)", "distribution_name": "multistart"}}
//! }
//! ```
//!
//! `elements` are keyed by the id of a compartment, species, parameter, reaction or event of the written document.
//! `units` is the unit of a compartment or parameter and the substance unit of a species. A qualifier is
//! `bqbiol:..` (the default without a prefix) or `bqmodel:..`; a resource without `://` or `urn:` gets
//! `https://identifiers.org/` in front. Notes are plain text, a blank line between paragraphs.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde_json::Value;

use crate::mathml::MATHML;
use crate::Error;

pub(crate) const DISTRIB_NS: &str = "http://www.sbml.org/sbml/level3/version1/distrib/version1";

const BQBIOL: &[&str] = &[
    "is", "hasPart", "isPartOf", "isVersionOf", "hasVersion", "isHomologTo", "isDescribedBy", "isEncodedBy", "encodes",
    "occursIn", "hasProperty", "isPropertyOf", "hasTaxon",
];
const BQMODEL: &[&str] = &["is", "isDerivedFrom", "isDescribedBy", "isInstanceOf", "hasInstance"];
/// The distributions of a `distribution` string, each with two numbers.
const DISTRIBUTIONS: &[&str] = &["normal", "lognormal", "uniform"];
/// (JSON key, `<model>` attribute)
const MODEL_UNITS: [(&str, &str); 6] = [
    ("substance_units", "substanceUnits"),
    ("time_units", "timeUnits"),
    ("volume_units", "volumeUnits"),
    ("area_units", "areaUnits"),
    ("length_units", "lengthUnits"),
    ("extent_units", "extentUnits"),
];

/// A part of a unit definition.
#[derive(Clone, Debug, PartialEq)]
pub struct Unit {
    pub kind: String,
    pub exponent: f64,
    pub scale: i64,
    pub multiplier: f64,
}

/// The metadata of one element (or of the model).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Element {
    pub units: Option<String>,
    pub name: Option<String>,
    pub sbo: Option<String>,
    pub notes: Option<String>,
    /// (`bqbiol:is`, resource)
    pub annotations: Vec<(String, String)>,
    pub distribution: Option<(String, f64, f64)>,
    pub distribution_name: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Creator {
    pub family: String,
    pub given: String,
    pub email: Option<String>,
    pub organization: Option<String>,
}

/// See the module.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Metadata {
    pub unit_definitions: BTreeMap<String, Vec<Unit>>,
    pub model: Element,
    /// (`<model>` attribute, unit id)
    pub model_units: Vec<(&'static str, String)>,
    pub creators: Vec<Creator>,
    pub created: Option<String>,
    pub modified: Option<String>,
    pub elements: BTreeMap<String, Element>,
}

fn bad(m: impl std::fmt::Display) -> Error {
    Error::Invalid(format!("SBML metadata: {m}"))
}

fn object<'a>(v: &'a Value, what: &str) -> Result<&'a serde_json::Map<String, Value>, Error> {
    v.as_object().ok_or_else(|| bad(format!("{what} is no object")))
}

/// A string of characters XML 1.0 can hold.
fn string(v: &Value, what: &str) -> Result<String, Error> {
    let s = v.as_str().ok_or_else(|| bad(format!("{what} is no string")))?;
    let ok = |c: char| matches!(c, '\t' | '\n' | '\r') || (c >= ' ' && !matches!(c, '\u{fffe}' | '\u{ffff}'));
    if s.chars().all(ok) {
        Ok(s.to_string())
    } else {
        Err(bad(format!("{what} holds a character XML cannot")))
    }
}

fn sid(s: &str) -> Result<(), Error> {
    crate::write::sid(s).map(|_| ())
}

impl Metadata {
    /// The JSON form of the module's documentation.
    ///
    /// # Errors
    ///
    /// A text that is not that form.
    pub fn from_json(text: &str) -> Result<Metadata, Error> {
        let v: Value = serde_json::from_str(text).map_err(bad)?;
        let mut out = Metadata::default();
        for (k, v) in object(&v, "the document")? {
            match k.as_str() {
                "unit_definitions" => {
                    for (id, parts) in object(v, k)? {
                        sid(id)?;
                        out.unit_definitions.insert(id.clone(), units(id, parts)?);
                    }
                }
                "model" => out.read_model(object(v, k)?)?,
                "elements" => {
                    for (id, e) in object(v, k)? {
                        let mut element = Element::default();
                        for (k, v) in object(e, id)? {
                            if !element.read(k, v, id)? {
                                match k.as_str() {
                                    "units" => element.units = Some(unit_id(v, k)?),
                                    "distribution" => element.distribution = Some(distribution(&string(v, k)?)?),
                                    "distribution_name" => element.distribution_name = Some(string(v, k)?),
                                    _ => return Err(bad(format!("unknown key '{k}' of element '{id}'"))),
                                }
                            }
                        }
                        out.elements.insert(id.clone(), element);
                    }
                }
                _ => return Err(bad(format!("unknown key '{k}'"))),
            }
        }
        Ok(out)
    }

    fn read_model(&mut self, o: &serde_json::Map<String, Value>) -> Result<(), Error> {
        for (k, v) in o {
            if self.model.read(k, v, "model")? {
                continue;
            }
            if let Some((_, attribute)) = MODEL_UNITS.iter().find(|(key, _)| key == k) {
                self.model_units.push((attribute, unit_id(v, k)?));
                continue;
            }
            match k.as_str() {
                "created" => self.created = Some(string(v, k)?),
                "modified" => self.modified = Some(string(v, k)?),
                "creators" => {
                    for c in v.as_array().ok_or_else(|| bad("creators is no list"))? {
                        let mut creator = Creator::default();
                        for (k, v) in object(c, "a creator")? {
                            match k.as_str() {
                                "family" => creator.family = string(v, k)?,
                                "given" => creator.given = string(v, k)?,
                                "email" => creator.email = Some(string(v, k)?).filter(|s| !s.is_empty()),
                                "organization" => creator.organization = Some(string(v, k)?).filter(|s| !s.is_empty()),
                                _ => return Err(bad(format!("unknown key '{k}' of a creator"))),
                            }
                        }
                        if creator.family.is_empty() || creator.given.is_empty() {
                            return Err(bad("a creator needs a family and a given name"));
                        }
                        self.creators.push(creator);
                    }
                }
                _ => return Err(bad(format!("unknown key '{k}' of the model"))),
            }
        }
        // the order of the attributes does not depend on the order of the JSON keys
        self.model_units.sort_by_key(|(a, _)| MODEL_UNITS.iter().position(|(_, x)| x == a));
        Ok(())
    }

    pub(crate) fn has_distributions(&self) -> bool {
        self.elements.values().any(|e| e.distribution.is_some())
    }

    /// The `<listOfUnitDefinitions>` content.
    pub(crate) fn unit_definitions_xml(&self) -> String {
        let mut out = String::new();
        for (id, parts) in &self.unit_definitions {
            let _ = write!(out, "<unitDefinition id=\"{id}\"><listOfUnits>");
            for u in parts {
                let _ = write!(
                    out,
                    "<unit kind=\"{}\" exponent=\"{}\" scale=\"{}\" multiplier=\"{}\"/>",
                    u.kind,
                    u.exponent,
                    u.scale,
                    crate::write::double(u.multiplier)
                );
            }
            out.push_str("</listOfUnits></unitDefinition>\n");
        }
        out
    }
}

impl Element {
    /// The keys an element and the model share; `false` for another key.
    fn read(&mut self, k: &str, v: &Value, at: &str) -> Result<bool, Error> {
        match k {
            "name" => self.name = Some(string(v, k)?),
            "sbo" => {
                let s = string(v, k)?;
                if !(s.len() == 11 && s.starts_with("SBO:") && s[4..].bytes().all(|b| b.is_ascii_digit())) {
                    return Err(bad(format!("'{s}' is no SBO term")));
                }
                self.sbo = Some(s);
            }
            "notes" => self.notes = Some(string(v, k)?),
            "annotations" => {
                let list = v.as_array().ok_or_else(|| bad(format!("annotations of '{at}' is no list")))?;
                for a in list {
                    let [q, r] = a.as_array().map(Vec::as_slice).unwrap_or(&[]) else {
                        return Err(bad("an annotation is [qualifier, resource]"));
                    };
                    let q = string(q, "a qualifier")?;
                    let (prefix, name) = q.split_once(':').unwrap_or(("bqbiol", &q));
                    let known = match prefix {
                        "bqbiol" => BQBIOL,
                        "bqmodel" => BQMODEL,
                        _ => &[],
                    };
                    if !known.contains(&name) {
                        return Err(bad(format!("unknown qualifier '{q}'")));
                    }
                    let mut r = string(r, "a resource")?;
                    if !(r.contains("://") || r.starts_with("urn:")) {
                        r = format!("https://identifiers.org/{r}");
                    }
                    self.annotations.push((format!("{prefix}:{name}"), r));
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// The attributes of the element's start tag (beyond its units), for the metaid `metaid`.
    pub(crate) fn attributes(&self, metaid: &str, history: bool) -> String {
        let mut out = String::new();
        if !self.annotations.is_empty() || history {
            let _ = write!(out, " metaid=\"{metaid}\"");
        }
        if let Some(name) = &self.name {
            let _ = write!(out, " name=\"{}\"", escape(name));
        }
        if let Some(sbo) = &self.sbo {
            let _ = write!(out, " sboTerm=\"{sbo}\"");
        }
        out
    }

    pub(crate) fn notes_xml(&self) -> String {
        let Some(notes) = self.notes.as_deref().filter(|n| !n.trim().is_empty()) else { return String::new() };
        let mut out = String::from("<notes><body xmlns=\"http://www.w3.org/1999/xhtml\">");
        for p in notes.replace("\r\n", "\n").split("\n\n").filter(|p| !p.trim().is_empty()) {
            let _ = write!(out, "<p>{}</p>", escape(p.trim_matches('\n')));
        }
        out.push_str("</body></notes>\n");
        out
    }

    /// The RDF of the element's annotations (and the model's history), without the `<annotation>` around it.
    pub(crate) fn rdf(&self, metaid: &str, history: Option<&Metadata>) -> String {
        let history = history.filter(|m| !m.creators.is_empty() || m.created.is_some() || m.modified.is_some());
        if self.annotations.is_empty() && history.is_none() {
            return String::new();
        }
        let mut out = String::from(
            "<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\" xmlns:dcterms=\"http://purl.org/dc/terms/\" \
             xmlns:vCard4=\"http://www.w3.org/2006/vcard/ns#\" xmlns:bqbiol=\"http://biomodels.net/biology-qualifiers/\" \
             xmlns:bqmodel=\"http://biomodels.net/model-qualifiers/\">\n",
        );
        let _ = writeln!(out, "<rdf:Description rdf:about=\"#{metaid}\">");
        if let Some(m) = history {
            if !m.creators.is_empty() {
                out.push_str("<dcterms:creator><rdf:Bag>\n");
                for c in &m.creators {
                    let _ = write!(
                        out,
                        "<rdf:li rdf:parseType=\"Resource\"><vCard4:hasName rdf:parseType=\"Resource\">\
                         <vCard4:family-name>{}</vCard4:family-name><vCard4:given-name>{}</vCard4:given-name></vCard4:hasName>",
                        escape(&c.family),
                        escape(&c.given)
                    );
                    if let Some(e) = &c.email {
                        let _ = write!(out, "<vCard4:hasEmail>{}</vCard4:hasEmail>", escape(e));
                    }
                    if let Some(o) = &c.organization {
                        let _ = write!(out, "<vCard4:organization-name>{}</vCard4:organization-name>", escape(o));
                    }
                    out.push_str("</rdf:li>\n");
                }
                out.push_str("</rdf:Bag></dcterms:creator>\n");
            }
            for (tag, date) in [("created", &m.created), ("modified", &m.modified)] {
                if let Some(d) = date {
                    let _ = writeln!(
                        out,
                        "<dcterms:{tag} rdf:parseType=\"Resource\"><dcterms:W3CDTF>{}</dcterms:W3CDTF></dcterms:{tag}>",
                        escape(d)
                    );
                }
            }
        }
        // one bag per qualifier, in the order of first use
        let mut done = BTreeSet::new();
        for (q, _) in &self.annotations {
            if done.insert(q) {
                let _ = writeln!(out, "<{q}><rdf:Bag>");
                for (_, r) in self.annotations.iter().filter(|(x, _)| x == q) {
                    let _ = writeln!(out, "<rdf:li rdf:resource=\"{}\"/>", escape(r));
                }
                let _ = writeln!(out, "</rdf:Bag></{q}>");
            }
        }
        out.push_str("</rdf:Description>\n</rdf:RDF>\n");
        out
    }

    /// The distrib uncertainty of a parameter.
    pub(crate) fn uncertainty_xml(&self, version: u8) -> String {
        let Some((kind, a, b)) = &self.distribution else { return String::new() };
        // the name is core's (Level 3 Version 2), else the package's
        let prefix = if version == 2 { "" } else { "distrib:" };
        let name = self.distribution_name.as_ref().map_or(String::new(), |n| format!(" {prefix}name=\"{}\"", escape(n)));
        format!(
            "<distrib:listOfUncertainties><distrib:uncertainty{name}><distrib:uncertParameter distrib:type=\"distribution\">\
             <math xmlns=\"{MATHML}\"><apply><csymbol encoding=\"text\" definitionURL=\"http://www.sbml.org/sbml/symbols/distrib/{kind}\">{kind}</csymbol>\
             <cn>{a}</cn><cn>{b}</cn></apply></math></distrib:uncertParameter></distrib:uncertainty></distrib:listOfUncertainties>\n"
        )
    }
}

fn unit_id(v: &Value, what: &str) -> Result<String, Error> {
    let s = string(v, what)?;
    sid(&s)?;
    Ok(s)
}

fn units(id: &str, v: &Value) -> Result<Vec<Unit>, Error> {
    let list = v.as_array().filter(|l| !l.is_empty()).ok_or_else(|| bad(format!("unit definition '{id}' is no list of units")))?;
    list.iter()
        .map(|u| {
            let mut unit = Unit { kind: String::new(), exponent: 1.0, scale: 0, multiplier: 1.0 };
            for (k, v) in object(u, id)? {
                let number = || v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| bad(format!("'{k}' of '{id}' is no number")));
                match k.as_str() {
                    "kind" => unit.kind = unit_id(v, k)?,
                    "exponent" => unit.exponent = number()?,
                    "scale" => unit.scale = v.as_i64().ok_or_else(|| bad(format!("scale of '{id}' is no integer")))?,
                    "multiplier" => unit.multiplier = number()?,
                    _ => return Err(bad(format!("unknown key '{k}' of unit definition '{id}'"))),
                }
            }
            if unit.kind.is_empty() {
                return Err(bad(format!("a unit of '{id}' without kind")));
            }
            Ok(unit)
        })
        .collect()
}

fn distribution(text: &str) -> Result<(String, f64, f64), Error> {
    let parsed = || {
        let (name, rest) = text.trim().split_once('(')?;
        let (a, b) = rest.strip_suffix(')')?.split_once(',')?;
        let number = |s: &str| s.trim().parse::<f64>().ok().filter(|x| x.is_finite());
        Some((name.trim().to_string(), number(a)?, number(b)?))
    };
    parsed()
        .filter(|(n, ..)| DISTRIBUTIONS.contains(&n.as_str()))
        .ok_or_else(|| bad(format!("'{text}' is no distribution ({} with two numbers)", DISTRIBUTIONS.join(", "))))
}

pub(crate) fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            c => out.push(c),
        }
    }
    out
}
