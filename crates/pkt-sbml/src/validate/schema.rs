//! What libSBML's reader reports while it builds the document (`SBase::read` and each class's `readAttributes`,
//! `createObject` and `readOtherXML`): attributes an element does not have, required attributes that are missing or
//! values of the wrong type, identifiers of the wrong syntax, elements in the wrong place, repeated or empty lists,
//! repeated `<math>`, `<trigger>`, `<notes>` or `<annotation>`, and the `<sbml>` element's level, version and
//! namespace. The walk follows libSBML's: children are matched by their local name, each check is logged at the
//! position of the element libSBML logs it on, and the rules are libSBML's per level/version.

use std::collections::HashMap;

use roxmltree::Document;

use super::doc::{core_ns, pos, N};
use super::Log;

/// The read-time rules this module checks.
pub const RULES: &[u32] = &[
    1015, 1016, 10102, 10103, 10308, 10309, 10310, 10311, 20101, 20102, 20103, 20108, 20201, 20202, 20203, 20205,
    20206, 20207, 20208, 20209, 20210, 20211, 20212, 20213, 20214, 20215, 20222, 20223, 20224, 20225, 20226, 20227,
    20228, 20229, 20230, 20231, 20232, 20306, 20307, 20409, 20413, 20414, 20415, 20419, 20420, 20421, 20517, 20614,
    20623, 20706, 20804, 20805, 20907, 20908, 20909, 20910, 21002, 21007, 21008, 21009, 21102, 21103, 21104, 21105,
    21106, 21110, 21116, 21117, 21122, 21123, 21127, 21128, 21129, 21130, 21132, 21150, 21151, 21172, 21201, 21203,
    21205, 21209, 21210, 21213, 21214, 21221, 21222, 21223, 21224, 21225, 21226, 21227, 21230, 21231, 21232, 10404,
    10805, 99101, 99104, 99107, 99108,
];

const MATHML: &str = "http://www.w3.org/1998/Math/MathML";

/// SBML core namespaces (libSBML's `SBMLNamespaces::isSBMLNamespace`).
fn is_sbml_ns(uri: &str) -> bool {
    [(1, 1), (2, 1), (2, 2), (2, 3), (2, 4), (2, 5), (3, 1), (3, 2)].iter().any(|&(l, v)| core_ns(l, v) == Some(uri))
}

/// Packages libSBML 5.22 knows (a document with one is validated for core only, see `packages`).
const KNOWN_PACKAGES: &[&str] = &[
    "/fbc/", "/layout/", "/render/", "/groups/", "/comp/", "/qual/", "/multi/", "/distrib/", "/spatial/", "/arrays/",
    "/dyn/", "/req/", "/l3v2extendedmath/",
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Item {
    FunctionDefinition,
    UnitDefinition,
    Unit,
    CompartmentType,
    SpeciesType,
    Compartment,
    Species,
    Parameter,
    /// A kinetic law's `listOfParameters`.
    KlParameter,
    LocalParameter,
    InitialAssignment,
    Rule,
    Constraint,
    Reaction,
    Reactant,
    Product,
    Modifier,
    Event,
    EventAssignment,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RuleTy {
    Algebraic,
    Assignment,
    Rate,
}

/// The Level 1 rule types (the element names say what the variable is).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum L1 {
    No,
    Species,
    Compartment,
    Parameter,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum K {
    Sbml,
    Model,
    List(Item),
    FunctionDefinition,
    UnitDefinition,
    Unit,
    CompartmentType,
    SpeciesType,
    Compartment,
    Species,
    Parameter,
    LocalParameter,
    InitialAssignment,
    Rule(RuleTy, L1),
    Constraint,
    Reaction,
    SpeciesReference,
    Modifier,
    KineticLaw,
    StoichiometryMath,
    Event,
    Trigger,
    Delay,
    Priority,
    EventAssignment,
}

/// libSBML's `getElementPosition` (-1: no position).
fn position(k: K) -> i32 {
    match k {
        K::Model => 2,
        K::List(i) => match i {
            Item::FunctionDefinition | Item::Unit | Item::Reactant => 1,
            Item::UnitDefinition | Item::Product => 2,
            Item::CompartmentType | Item::Modifier | Item::EventAssignment => 3,
            Item::SpeciesType => 4,
            Item::Compartment => 5,
            Item::Species => 6,
            Item::Parameter | Item::KlParameter | Item::LocalParameter => 7,
            Item::InitialAssignment => 8,
            Item::Rule => 9,
            Item::Constraint => 10,
            Item::Reaction => 11,
            Item::Event => 12,
        },
        K::KineticLaw => 4,
        K::Trigger | K::StoichiometryMath => 0,
        K::Delay | K::Priority => 1,
        _ => -1,
    }
}

/// libSBML's `getElementName` of an object read from element `name`.
fn element_name(k: K, name: &str) -> &str {
    match k {
        K::SpeciesReference => "speciesReference",
        K::Modifier => "modifierSpeciesReference",
        K::Species => "species",
        _ => name,
    }
}

/// libSBML's `AllowedAttributesOn...` id of an element (Level 3), by element name.
fn allowed_attributes(name: &str) -> Option<u32> {
    Some(match name {
        "listOfFunctionDefinitions" => 20223,
        "sbml" => 20108,
        "listOfUnitDefinitions" => 20224,
        "listOfCompartments" => 20225,
        "listOfSpecies" => 20226,
        "listOfParameters" => 20227,
        "listOfInitialAssignments" => 20228,
        "listOfRules" => 20229,
        "listOfConstraints" => 20230,
        "listOfReactions" => 20231,
        "listOfEvents" => 20232,
        "model" => 20222,
        "listOfUnits" => 20420,
        "unitDefinition" => 20419,
        "unit" => 20421,
        "functionDefinition" => 20307,
        "compartment" => 20517,
        "species" => 20623,
        "parameter" => 20706,
        "initialAssignment" => 20805,
        "assignmentRule" => 20908,
        "rateRule" => 20909,
        "algebraicRule" => 20910,
        "constraint" => 21009,
        "reaction" => 21110,
        "listOfReactants" | "listOfProducts" => 21150,
        "listOfModifiers" => 21151,
        "speciesReference" => 21116,
        "modifierSpeciesReference" => 21117,
        "listOfLocalParameters" => 21129,
        "kineticLaw" => 21132,
        "localParameter" => 21172,
        "event" => 21225,
        "listOfEventAssignments" => 21224,
        "trigger" => 21226,
        "delay" => 21227,
        "eventAssignment" => 21214,
        "priority" => 21232,
        _ => return None,
    })
}

/// One attribute as libSBML's `XMLAttributes` holds it.
struct Attr<'a> {
    prefix: &'a str,
    name: &'a str,
    uri: &'a str,
    value: &'a str,
}

/// The start tag of an element: its attributes (in document order, values as the parser gives them) and the
/// namespaces it declares (prefix, uri; "" for the default namespace).
fn start_tag<'a>(n: N<'a>) -> (Vec<Attr<'a>>, Vec<(&'a str, &'a str)>) {
    let text = n.document().input_text();
    let b = text.as_bytes();
    let mut i = n.range().start + 1;
    while i < b.len() && !b[i].is_ascii_whitespace() && b[i] != b'>' && b[i] != b'/' {
        i += 1;
    }
    let mut attrs = vec![];
    let mut decl = vec![];
    loop {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() || b[i] == b'>' || b[i] == b'/' {
            break;
        }
        let s = i;
        while i < b.len() && b[i] != b'=' && !b[i].is_ascii_whitespace() {
            i += 1;
        }
        let qname = &text[s..i];
        while i < b.len() && b[i] != b'\'' && b[i] != b'"' {
            i += 1;
        }
        let Some(&q) = b.get(i) else { break };
        let vs = i + 1;
        i = vs;
        while i < b.len() && b[i] != q {
            i += 1;
        }
        let raw = &text[vs..i.min(b.len())];
        i += 1;
        let (prefix, name) = qname.split_once(':').unwrap_or(("", qname));
        if qname == "xmlns" {
            decl.push(("", n.namespaces().find(|ns| ns.name().is_none()).map_or(raw, |ns| ns.uri())));
            continue;
        }
        if prefix == "xmlns" {
            decl.push((name, n.namespaces().find(|ns| ns.name() == Some(name)).map_or(raw, |ns| ns.uri())));
            continue;
        }
        let uri = if prefix.is_empty() { "" } else { n.lookup_namespace_uri(Some(prefix)).unwrap_or("") };
        let value = n
            .attributes()
            .find(|a| a.name() == name && a.namespace().unwrap_or("") == uri)
            .map_or(raw, |a| a.value());
        attrs.push(Attr { prefix, name, uri, value });
    }
    (attrs, decl)
}

/// libSBML's `SyntaxChecker::isValidInternalSId` (the empty string is valid).
fn internal_sid(s: &str) -> bool {
    let b = s.as_bytes();
    b.is_empty() || ((b[0].is_ascii_alphabetic() || b[0] == b'_') && b[1..].iter().all(|c| c.is_ascii_alphanumeric() || *c == b'_'))
}

/// libSBML's `SyntaxChecker::isValidXMLID` (XML 1.0 `ID`: a letter, `_` or `:`, then name characters).
pub(super) fn xml_id(s: &str) -> bool {
    let mut cs = s.chars();
    let Some(c) = cs.next() else { return false };
    (c.is_alphabetic() || c == '_' || c == ':')
        && cs.all(|c| c.is_alphanumeric() || matches!(c, '.' | '-' | '_' | ':' | '\u{b7}') || (c > '\u{7f}' && !c.is_whitespace()))
}

/// libSBML's `SBO::checkTerm`: `SBO:` and seven digits.
fn sbo_term(s: &str) -> bool {
    s.len() == 11 && s.starts_with("SBO:") && s.as_bytes()[4..].iter().all(u8::is_ascii_digit)
}

/// `strtod` in the C locale on a trimmed value: the whole text is a number that neither overflows nor underflows.
fn c_double(t: &str) -> Option<f64> {
    if t == "-INF" || t == "INF" || t == "NaN" {
        return Some(0.0);
    }
    let body = t.strip_prefix(['+', '-']).unwrap_or(t);
    let lower = body.to_ascii_lowercase();
    if matches!(lower.as_str(), "inf" | "infinity" | "nan") || lower.starts_with("nan(") && lower.ends_with(')') {
        return Some(0.0);
    }
    if lower.starts_with("0x") {
        // hexadecimal floating point: digits, an optional point, an optional binary exponent
        let h = &lower[2..];
        let (m, e) = h.split_once('p').map_or((h, None), |(m, e)| (m, Some(e)));
        let ok_m = !m.is_empty() && m != "." && m.chars().filter(|c| *c == '.').count() <= 1 && m.chars().all(|c| c == '.' || c.is_ascii_hexdigit());
        let ok_e = e.is_none_or(|e| {
            let e = e.strip_prefix(['+', '-']).unwrap_or(e);
            !e.is_empty() && e.bytes().all(|c| c.is_ascii_digit())
        });
        return (ok_m && ok_e).then_some(1.0);
    }
    if !body.bytes().all(|c| c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E' | b'+' | b'-')) {
        return None;
    }
    let x: f64 = t.parse().ok()?;
    let nonzero = body.split(['e', 'E']).next().is_some_and(|m| m.bytes().any(|c| (b'1'..=b'9').contains(&c)));
    if x.is_infinite() || (x == 0.0 && nonzero) || (x != 0.0 && x.abs() < f64::MIN_POSITIVE) {
        return None; // ERANGE
    }
    Some(x)
}

/// `strtol` base 10 on a trimmed value: the whole text, within a 64-bit long.
fn c_long(t: &str) -> Option<i64> {
    let body = t.strip_prefix(['+', '-']).unwrap_or(t);
    if body.is_empty() || !body.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    t.strip_prefix('+').unwrap_or(t).parse().ok()
}

/// Item counts and the state libSBML's `createObject` keeps on a parent.
#[derive(Default)]
struct Seen {
    lists: HashMap<&'static str, usize>,
    model: bool,
    kinetic_law: bool,
    trigger: bool,
    delay: bool,
    priority: bool,
}

/// What a parent learns from a child it read.
#[derive(Default)]
struct Info {
    items: usize,
    /// A kinetic law with nothing set (libSBML's empty-kinetic-law test).
    empty: bool,
}

struct Reader<'a, 'l> {
    l: u32,
    v: u32,
    core: &'static str,
    /// Namespaces declared on `<sbml>`.
    top: Vec<(&'a str, &'a str)>,
    /// Package namespaces libSBML ignores (unknown packages declared with a `required` attribute).
    ignored: Vec<&'a str>,
    log: &'l mut Log,
}

impl<'a> Reader<'a, '_> {
    fn add(&mut self, id: u32, at: (u32, u32), msg: impl Into<String>) {
        self.log.add(id, at, msg);
    }

    /// libSBML's expected attributes of an element.
    fn expected(&self, k: K) -> Vec<&'static str> {
        let (l, v) = (self.l, self.v);
        let mut e = vec![];
        if l > 1 {
            e.push("metaid");
        }
        if l > 2 || (l == 2 && v > 2) {
            e.push("sboTerm");
        }
        if l == 3 && v > 1 {
            e.extend(["id", "name"]);
        }
        let sbo22 = l == 2 && v == 2;
        match k {
            K::Sbml => {
                e.extend(["level", "version", "schemaLocation"]);
                if l > 2 {
                    e.push("required");
                }
            }
            K::Model => match l {
                1 => e.push("name"),
                2 => {
                    e.extend(["name", "id"]);
                    if v == 2 {
                        e.push("sboTerm");
                    }
                }
                _ => e.extend([
                    "name", "id", "substanceUnits", "timeUnits", "volumeUnits", "areaUnits", "lengthUnits", "extentUnits",
                    "conversionFactor",
                ]),
            },
            K::List(_) | K::Delay | K::Priority => {}
            K::FunctionDefinition => {
                e.extend(["name", "id"]);
                if sbo22 {
                    e.push("sboTerm");
                }
            }
            K::UnitDefinition => {
                e.push("name");
                if l > 1 {
                    e.push("id");
                }
            }
            K::Unit => {
                e.extend(["kind", "exponent", "scale"]);
                if l > 1 {
                    e.push("multiplier");
                    if l == 2 && v == 1 {
                        e.push("offset");
                    }
                    if sbo22 {
                        e.push("sboTerm");
                    }
                }
            }
            K::CompartmentType | K::SpeciesType => e.extend(["name", "id"]),
            K::Compartment => match l {
                1 => e.extend(["name", "units", "outside", "volume"]),
                2 => {
                    e.extend(["name", "units", "outside", "id", "size", "spatialDimensions", "constant"]);
                    if v > 1 {
                        e.push("compartmentType");
                    }
                }
                _ => e.extend(["name", "units", "id", "size", "spatialDimensions", "constant"]),
            },
            K::Species => match l {
                1 => e.extend(["name", "compartment", "initialAmount", "boundaryCondition", "charge", "units"]),
                2 => {
                    e.extend([
                        "name", "compartment", "initialAmount", "boundaryCondition", "charge", "id", "initialConcentration",
                        "substanceUnits", "hasOnlySubstanceUnits", "constant",
                    ]);
                    if v > 1 {
                        e.push("speciesType");
                    }
                    if v < 3 {
                        e.push("spatialSizeUnits");
                    }
                }
                _ => e.extend([
                    "name", "compartment", "initialAmount", "boundaryCondition", "charge", "id", "initialConcentration",
                    "substanceUnits", "hasOnlySubstanceUnits", "constant", "conversionFactor",
                ]),
            },
            K::Parameter | K::LocalParameter => match l {
                1 => e.extend(["name", "units", "value"]),
                2 => {
                    e.extend(["name", "units", "value", "id", "constant"]);
                    if v == 2 {
                        e.push("sboTerm");
                    }
                }
                _ => {
                    e.extend(["name", "units", "value", "id"]);
                    if k == K::Parameter {
                        e.push("constant");
                    }
                }
            },
            K::InitialAssignment => {
                e.push("symbol");
                if sbo22 {
                    e.push("sboTerm");
                }
            }
            K::Rule(t, _) => {
                if l == 1 {
                    e.extend([if v == 1 { "specie" } else { "species" }, "formula", "compartment", "name", "units", "type"]);
                } else {
                    if t != RuleTy::Algebraic {
                        e.push("variable");
                    }
                    if sbo22 {
                        e.push("sboTerm");
                    }
                }
            }
            K::Constraint | K::StoichiometryMath => {
                if sbo22 {
                    e.push("sboTerm");
                }
            }
            K::Reaction => match l {
                1 => e.extend(["name", "reversible", "fast"]),
                2 => {
                    e.extend(["name", "reversible", "fast", "id"]);
                    if v == 2 {
                        e.push("sboTerm");
                    }
                }
                _ => {
                    e.extend(["reversible", "compartment"]);
                    if v == 1 {
                        e.extend(["name", "id", "fast"]);
                    }
                }
            },
            K::SpeciesReference | K::Modifier => {
                e.push(if l == 1 && v == 1 { "specie" } else { "species" });
                if l > 1 && !(l == 2 && v == 1) {
                    e.extend(["id", "name"]);
                }
                if sbo22 {
                    e.push("sboTerm");
                }
                if k == K::SpeciesReference {
                    e.push("stoichiometry");
                    if l == 1 {
                        e.push("denominator");
                    }
                    if l > 2 {
                        e.push("constant");
                    }
                }
            }
            K::KineticLaw => match l {
                1 => e.extend(["formula", "timeUnits", "substanceUnits"]),
                2 => {
                    if v == 1 {
                        e.extend(["timeUnits", "substanceUnits"]);
                    }
                    if v == 2 {
                        e.push("sboTerm");
                    }
                }
                _ => {}
            },
            K::Event => {
                e.extend(["name", "id"]);
                if l == 2 {
                    if v < 3 {
                        e.push("timeUnits");
                    }
                    if v == 2 {
                        e.push("sboTerm");
                    }
                    if v > 3 {
                        e.push("useValuesFromTriggerTime");
                    }
                } else {
                    e.push("useValuesFromTriggerTime");
                }
            }
            K::Trigger => {
                if l == 3 {
                    e.extend(["persistent", "initialValue"]);
                }
            }
            K::EventAssignment => {
                e.push("variable");
                if sbo22 {
                    e.push("sboTerm");
                }
            }
        }
        e
    }

    /// libSBML's `logUnknownAttribute`.
    fn unknown_attribute(&mut self, at: (u32, u32), elem: &str, attr: &str) {
        let msg = format!("Attribute '{attr}' is not part of the definition of an SBML Level {} Version {} <{elem}> element.", self.l, self.v);
        if self.l < 3 {
            self.add(10103, at, msg);
        } else if let Some(id) = allowed_attributes(elem) {
            self.add(id, at, msg);
        }
    }

    fn missing(&mut self, at: (u32, u32), elem: &str, attr: &str) {
        self.add(1015, at, format!("The {elem} attribute '{attr}' is required."));
    }

    fn type_error(&mut self, at: (u32, u32), elem: &str, attr: &str, ty: &str) {
        self.add(1016, at, format!("The {elem} {attr} attribute must be {ty}."));
    }

    fn read(&mut self, n: N<'a>, k: K, parent: Option<K>) -> Info {
        let at = pos(n);
        let name = n.tag_name().name();
        let ename = element_name(k, name);
        let (attrs, decl) = start_tag(n);
        let (l, v) = (self.l, self.v);
        let get = |a: &str| attrs.iter().find(|x| x.name == a).map(|x| x.value);
        let has_plain = |a: &str| attrs.iter().any(|x| x.name == a && x.uri.is_empty());

        if k == K::Sbml {
            self.sbml_attributes(n, &attrs, &decl, at);
        }
        // SBase::readAttributes
        let exp = self.expected(k);
        let own_prefix = n.lookup_prefix(n.tag_name().namespace().unwrap_or("")).unwrap_or("");
        let own_uri = self.core;
        for a in &attrs {
            if !a.prefix.is_empty() && k == K::Sbml {
                if !exp.contains(&a.name) {
                    if a.name == "required" {
                        self.add(10103, at, format!("The L3 package '{}' cannot be used in this document.", a.prefix));
                    } else {
                        self.unknown_attribute(at, ename, a.name);
                    }
                }
            } else if !a.prefix.is_empty() && a.prefix != own_prefix && a.uri != own_uri {
                // storeUnknownExtAttribute: an attribute of a package libSBML does not enable or ignore
                let known = KNOWN_PACKAGES.iter().any(|p| a.uri.starts_with("http://www.sbml.org/sbml/level3/") && a.uri.contains(p));
                if !known && !self.ignored.contains(&a.uri) {
                    self.unknown_attribute(at, ename, &format!("{}:{}", a.prefix, a.name));
                }
            } else if (!a.prefix.is_empty() && l == 3 && v > 1 && (a.name == "id" || a.name == "name")) || !exp.contains(&a.name) {
                self.unknown_attribute(at, ename, a.name);
            }
        }
        if l > 1 {
            if let Some(m) = get("metaid") {
                if m.is_empty() {
                    self.add(10103, at, format!("Attribute 'metaid' on an {ename} must not be an empty string."));
                } else if !xml_id(m) {
                    self.add(10309, at, format!("The metaid '{m}' does not conform to the syntax."));
                }
            }
        }
        let sbo_read = (l > 2 || (l == 2 && v > 2))
            || (l == 2
                && v == 2
                && matches!(
                    k,
                    K::Model
                        | K::FunctionDefinition
                        | K::Parameter
                        | K::InitialAssignment
                        | K::Rule(..)
                        | K::Constraint
                        | K::Reaction
                        | K::SpeciesReference
                        | K::Modifier
                        | K::KineticLaw
                        | K::StoichiometryMath
                        | K::Event
                        | K::EventAssignment
                ));
        let mut sbo_set = false;
        if sbo_read {
            if let Some(t) = get("sboTerm") {
                if sbo_term(t) {
                    sbo_set = true;
                } else {
                    self.add(10308, at, "");
                }
            }
        }
        if l == 3 && v > 1 {
            for attr in ["id", "name"] {
                let plain = attrs.iter().find(|x| x.name == attr && x.uri.is_empty()).map(|x| x.value);
                let ns = attrs.iter().find(|x| x.name == attr && x.uri == self.core).map(|x| x.value);
                if let (Some(p), Some(q)) = (plain, ns) {
                    if p != q {
                        self.add(10103, at, format!("The <{ename}> element defines the '{attr}' attribute twice with different values: '{p}' and '{q}'."));
                    }
                }
                if attr == "id" {
                    if let Some(p) = plain {
                        if p.is_empty() {
                            self.add(10103, at, format!("Attribute 'id' on an {ename} must not be an empty string."));
                        } else if !internal_sid(p) {
                            self.add(10310, at, format!("The id '{p}' does not conform to the syntax."));
                        }
                    }
                }
            }
        }

        // the class's readAttributes
        let mut kl = (false, false); // (formula set, units set)
        self.class_attributes(n, k, at, ename, &attrs, &has_plain, &mut kl);

        // checkDefaultNamespace
        if k != K::Sbml {
            if let Some((_, d)) = decl.iter().find(|(p, _)| p.is_empty()) {
                if !d.is_empty() && *d != self.core {
                    self.add(10103, at, format!("xmlns=\"{d}\" in <{name}> element is an invalid namespace."));
                }
            }
            if !own_prefix.is_empty() && n.tag_name().namespace() != Some(self.core) {
                self.add(10103, at, format!("xmlns=\"{}\" in <{name}> element is an invalid namespace.", n.tag_name().namespace().unwrap_or("")));
            }
        }

        // the children
        let mut seen = Seen::default();
        let mut info = Info::default();
        let mut position_so_far = 0;
        let (mut math, mut message, mut annotation, mut notes) = (false, false, false, false);
        let mut params = 0usize;
        for c in n.children().filter(|c| c.is_element()) {
            let cname = c.tag_name().name();
            let curi = c.tag_name().namespace().unwrap_or("");
            if let Some(ck) = self.create(k, c, at, &mut seen) {
                if let K::List(_) = k {
                    info.items += 1;
                }
                let actual = position(ck);
                if actual != -1 && actual < position_so_far {
                    let id = match ck {
                        K::List(Item::Reactant | Item::Product | Item::Modifier) => 21102,
                        K::Trigger => 21205,
                        _ => 20202,
                    };
                    self.add(id, at, "");
                }
                position_so_far = actual;
                let ci = self.read(c, ck, Some(k));
                if let K::List(it) = ck {
                    let key = list_key(it);
                    *seen.lists.entry(key).or_default() += ci.items;
                    if matches!(it, Item::KlParameter | Item::LocalParameter) {
                        if (it == Item::KlParameter && l < 3) || (it == Item::LocalParameter && l > 2) {
                            params += ci.items;
                        }
                    }
                }
                self.populated(k, ck, &ci, at);
                continue;
            }
            if !is_sbml_ns(curi) && self.ignored.contains(&curi) {
                continue;
            }
            // readOtherXML
            if cname == "math" && has_math(k) {
                if l == 1 {
                    self.add(10103, at, "SBML Level 1 does not support MathML.");
                    continue;
                }
                if math && k != K::StoichiometryMath {
                    match one_math(k) {
                        Some(id) if l > 2 => self.add(id, at, format!("The <{ename}> contains more than one <math> element.")),
                        _ => self.add(10103, at, "Only one <math> element is permitted inside a particular containing element."),
                    }
                }
                if k == K::KineticLaw && params > 0 && l < 3 {
                    self.add(21122, at, "");
                }
                if k == K::Constraint && message && l == 2 {
                    self.add(21002, at, "");
                }
                let (_, cdecl) = start_tag(c);
                if !cdecl.iter().any(|(_, u)| *u == MATHML) && !self.top.iter().any(|(_, u)| *u == MATHML) {
                    self.add(10201, at, "The MathML namespace 'http://www.w3.org/1998/Math/MathML' was not found.");
                }
                math = true;
                continue;
            }
            if cname == "message" && k == K::Constraint {
                if message {
                    if l < 3 {
                        self.add(10103, at, "Only one <message> element is permitted inside a particular containing element.");
                    } else {
                        self.add(21008, at, "");
                    }
                }
                message = true;
                self.default_namespace(c, at, "message");
                continue;
            }
            // readAnnotation
            if cname == "annotation" || (l == 1 && v == 1 && cname == "annotations") {
                if l == 1 && k == K::Sbml {
                    self.add(99104, at, "");
                }
                if annotation {
                    if l < 3 {
                        self.add(10103, at, "Only one <annotation> element is permitted inside a particular containing element.");
                    } else {
                        self.add(10404, at, format!("An SBML <{ename}> element has multiple <annotation> children."));
                    }
                }
                annotation = true;
                self.default_namespace(c, at, "annotation");
                continue;
            }
            // readNotes
            if cname == "notes" {
                if l == 1 && k == K::Sbml {
                    self.add(99104, at, "");
                }
                if notes {
                    if l < 3 {
                        self.add(10103, at, "Only one <notes> element is permitted inside a particular containing element.");
                    } else {
                        self.add(10805, at, "");
                    }
                } else if annotation {
                    self.add(10103, at, "Incorrect ordering of <annotation> and <notes> elements -- <notes> must come before <annotation>.");
                }
                notes = true;
                self.default_namespace(c, at, "notes");
                continue;
            }
            // logUnknownElement
            if curi != self.core {
                continue;
            }
            let id = match k {
                K::List(it) if l > 2 => match it {
                    Item::Unit => 20415,
                    Item::FunctionDefinition => 20206,
                    Item::UnitDefinition => 20207,
                    Item::Compartment => 20208,
                    Item::Species => 20209,
                    Item::Parameter | Item::KlParameter => 20210,
                    Item::InitialAssignment => 20211,
                    Item::Constraint => 20213,
                    Item::Rule => 20212,
                    Item::Reaction => 20214,
                    Item::Event => 20215,
                    Item::LocalParameter => 21128,
                    Item::EventAssignment => 21223,
                    _ => 10102,
                },
                _ => 10102,
            };
            self.add(id, at, format!("Element '{cname}' is not part of the definition of <{ename}>."));
        }
        if k == K::KineticLaw {
            info.empty = !math && !kl.0 && !kl.1 && !sbo_set && params == 0;
        }
        let _ = parent;
        info
    }

    /// `checkDefaultNamespace` on a `<notes>`, `<annotation>` or `<message>`.
    fn default_namespace(&mut self, c: N<'a>, at: (u32, u32), what: &str) {
        let (_, decl) = start_tag(c);
        if let Some((_, d)) = decl.iter().find(|(p, _)| p.is_empty()) {
            if !d.is_empty() && *d != self.core && !(is_sbml_ns(d) && !is_sbml_ns(self.core)) {
                self.add(10103, at, format!("xmlns=\"{d}\" in <{what}> element is an invalid namespace."));
            }
        }
    }

    /// libSBML's `checkListOfPopulated` (logged on the parent).
    fn populated(&mut self, parent: K, k: K, ci: &Info, at: (u32, u32)) {
        let l = self.l;
        match k {
            K::List(it) if ci.items == 0 => {
                let id = match it {
                    Item::Unit => {
                        if l < 3 {
                            20409
                        } else {
                            20413
                        }
                    }
                    Item::Reactant | Item::Product | Item::Modifier => 21103,
                    Item::KlParameter | Item::LocalParameter => 21123,
                    Item::EventAssignment if l > 2 => 21203,
                    _ => 20203,
                };
                self.add(id, at, "");
            }
            K::List(Item::KlParameter) if l == 3 && parent == K::KineticLaw => {
                self.add(10102, at, "SBML Level 3 replaced the <parameter> within a <kineticLaw> with <localParameter>.");
            }
            K::KineticLaw if ci.empty => self.add(21103, at, ""),
            _ => {}
        }
    }

    /// libSBML's `createObject` of the parent: the child's kind, or `None` (then it is other XML, annotation,
    /// notes or an unknown element).
    fn create(&mut self, k: K, c: N<'a>, at: (u32, u32), seen: &mut Seen) -> Option<K> {
        let (l, v) = (self.l, self.v);
        let name = c.tag_name().name();
        let dup = |s: &mut Self, seen: &Seen, key: &'static str, l3: u32| {
            if seen.lists.get(key).copied().unwrap_or(0) != 0 {
                s.add(if s.l < 3 { 10103 } else { l3 }, at, format!("Only one <{key}> is permitted."));
            }
        };
        match k {
            K::Sbml if name == "model" => {
                if seen.model {
                    if l < 3 || (l == 3 && v < 2) {
                        self.add(10103, at, "Only one <model> element is permitted inside a document.");
                    } else {
                        self.add(20201, at, "");
                    }
                }
                seen.model = true;
                Some(K::Model)
            }
            K::Model => {
                let it = match name {
                    "listOfFunctionDefinitions" if l > 1 => Item::FunctionDefinition,
                    "listOfUnitDefinitions" => Item::UnitDefinition,
                    "listOfCompartmentTypes" if l == 2 && v > 1 => Item::CompartmentType,
                    "listOfSpeciesTypes" if l == 2 && v > 1 => Item::SpeciesType,
                    "listOfCompartments" => Item::Compartment,
                    "listOfSpecies" => Item::Species,
                    "listOfSpecie" if l == 1 && v == 1 => Item::Species,
                    "listOfParameters" => Item::Parameter,
                    "listOfInitialAssignments" if !(l == 1 || (l == 2 && v == 1)) => Item::InitialAssignment,
                    "listOfRules" => Item::Rule,
                    "listOfConstraints" if !(l == 1 || (l == 2 && v == 1)) => Item::Constraint,
                    "listOfReactions" => Item::Reaction,
                    "listOfEvents" if l > 1 => Item::Event,
                    _ => return None,
                };
                let key = list_key(it);
                if matches!(it, Item::CompartmentType | Item::SpeciesType) || name == "listOfSpecie" {
                    if seen.lists.get(key).copied().unwrap_or(0) != 0 {
                        self.add(10103, at, format!("Only one <{key}> is permitted."));
                    }
                } else {
                    dup(self, seen, key, 20205);
                }
                Some(K::List(it))
            }
            K::List(it) => {
                let ok = |n: &str| name == n;
                Some(match it {
                    Item::FunctionDefinition if ok("functionDefinition") => K::FunctionDefinition,
                    Item::UnitDefinition if ok("unitDefinition") => K::UnitDefinition,
                    Item::Unit if ok("unit") => K::Unit,
                    Item::CompartmentType if ok("compartmentType") => K::CompartmentType,
                    Item::SpeciesType if ok("speciesType") => K::SpeciesType,
                    Item::Compartment if ok("compartment") => K::Compartment,
                    Item::Species if ok("species") || ok("specie") => K::Species,
                    Item::Parameter | Item::KlParameter if ok("parameter") => K::Parameter,
                    Item::LocalParameter if ok("localParameter") => K::LocalParameter,
                    Item::InitialAssignment if ok("initialAssignment") => K::InitialAssignment,
                    Item::Constraint if ok("constraint") => K::Constraint,
                    Item::Reaction if ok("reaction") => K::Reaction,
                    Item::Event if ok("event") => K::Event,
                    Item::EventAssignment if ok("eventAssignment") => K::EventAssignment,
                    Item::Rule => {
                        if name == "algebraicRule" {
                            K::Rule(RuleTy::Algebraic, L1::No)
                        } else if l == 1 {
                            let t = match c.attribute("type").unwrap_or("scalar") {
                                "scalar" => RuleTy::Assignment,
                                "rate" => RuleTy::Rate,
                                _ => return None,
                            };
                            let l1 = match name {
                                "speciesConcentrationRule" | "specieConcentrationRule" => L1::Species,
                                "compartmentVolumeRule" => L1::Compartment,
                                "parameterRule" => L1::Parameter,
                                _ => return None,
                            };
                            K::Rule(t, l1)
                        } else if name == "assignmentRule" {
                            K::Rule(RuleTy::Assignment, L1::No)
                        } else if name == "rateRule" {
                            K::Rule(RuleTy::Rate, L1::No)
                        } else {
                            return None;
                        }
                    }
                    Item::Reactant | Item::Product => {
                        if ok("speciesReference") || ok("specieReference") {
                            K::SpeciesReference
                        } else if ok("annotation") || ok("notes") {
                            return None;
                        } else {
                            self.add(21104, at, "");
                            K::SpeciesReference
                        }
                    }
                    Item::Modifier => {
                        if ok("modifierSpeciesReference") {
                            K::Modifier
                        } else if ok("annotation") || ok("notes") {
                            return None;
                        } else {
                            self.add(21105, at, "");
                            K::Modifier
                        }
                    }
                    _ => return None,
                })
            }
            K::UnitDefinition if name == "listOfUnits" => {
                dup(self, seen, "listOfUnits", 20414);
                Some(K::List(Item::Unit))
            }
            K::Reaction => {
                let it = match name {
                    "listOfReactants" => Item::Reactant,
                    "listOfProducts" => Item::Product,
                    "listOfModifiers" if l > 1 => Item::Modifier,
                    "kineticLaw" => {
                        if seen.kinetic_law {
                            self.add(if l < 3 { 10103 } else { 21106 }, at, "");
                        }
                        seen.kinetic_law = true;
                        return Some(K::KineticLaw);
                    }
                    _ => return None,
                };
                dup(self, seen, list_key(it), 21106);
                Some(K::List(it))
            }
            K::SpeciesReference if name == "stoichiometryMath" && l == 2 => Some(K::StoichiometryMath),
            K::KineticLaw => match name {
                "listOfParameters" => {
                    if seen.lists.get("listOfParameters").copied().unwrap_or(0) != 0 {
                        self.add(10103, at, "Only one <listOfParameters> elements is permitted in a given <kineticLaw> element.");
                    }
                    Some(K::List(Item::KlParameter))
                }
                "listOfLocalParameters" if l > 2 => {
                    if seen.lists.get("listOfLocalParameters").copied().unwrap_or(0) != 0 {
                        self.add(21127, at, "");
                    }
                    Some(K::List(Item::LocalParameter))
                }
                _ => None,
            },
            K::Event => {
                let (flag, id) = match name {
                    "listOfEventAssignments" => {
                        dup(self, seen, "listOfEventAssignments", 21222);
                        return Some(K::List(Item::EventAssignment));
                    }
                    "trigger" => (&mut seen.trigger, 21201),
                    "delay" => (&mut seen.delay, 21221),
                    "priority" => (&mut seen.priority, 21230),
                    _ => return None,
                };
                let again = *flag;
                *flag = true;
                if again {
                    self.add(if l < 3 { 10103 } else { id }, at, format!("Only one <{name}> element is permitted in a single <event> element."));
                }
                Some(match name {
                    "trigger" => K::Trigger,
                    "delay" => K::Delay,
                    _ => K::Priority,
                })
            }
            _ => None,
        }
    }

    /// The `<sbml>` element: level, version, namespaces, packages (`SBMLDocument::readAttributes`).
    fn sbml_attributes(&mut self, n: N<'a>, attrs: &[Attr<'a>], decl: &[(&'a str, &'a str)], at: (u32, u32)) {
        let num = |a: &str| attrs.iter().find(|x| x.name == a).map(|x| x.value.trim());
        let read = |s: &mut Self, a: &str| -> bool {
            match num(a) {
                Some(t) if !t.is_empty() => match c_long(t) {
                    Some(x) => x >= 0,
                    None => {
                        s.type_error(at, "sbml", a, "an integer");
                        false
                    }
                },
                _ => false,
            }
        };
        let level_read = read(self, "level");
        let version_read = read(self, "version");
        let (l, v) = (self.l, self.v);
        for &(p, uri) in decl {
            let known = KNOWN_PACKAGES.iter().any(|k| uri.contains(k));
            if uri.starts_with("http://www.sbml.org/sbml/level3/version") && !known && !uri.ends_with("/core") {
                let req = attrs.iter().find(|a| a.name == "required" && a.uri == uri).map(|a| a.value);
                if let Some(r) = req.filter(|r| !r.is_empty()) {
                    self.ignored.push(uri);
                    if r == "true" {
                        self.add(99107, at, format!("Package '{p}' is a required package and the model cannot be properly interpreted."));
                    } else {
                        self.add(99108, at, format!("Package '{p}' is not a required package."));
                    }
                }
            }
        }
        let lv_ok = match l {
            1 => v <= 2,
            2 => v <= 5,
            3 => v <= 2,
            _ => false,
        };
        if !lv_ok {
            self.add(99101, at, "");
        }
        if !(1..=3).contains(&l) {
            return;
        }
        if decl.is_empty() {
            self.add(20101, at, "");
        } else {
            let found = decl.iter().find_map(|&(_, u)| match u {
                "http://www.sbml.org/sbml/level1" => Some((1, None)),
                "http://www.sbml.org/sbml/level2" => Some((2, Some(1))),
                "http://www.sbml.org/sbml/level2/version2" => Some((2, Some(2))),
                "http://www.sbml.org/sbml/level2/version3" => Some((2, Some(3))),
                "http://www.sbml.org/sbml/level2/version4" => Some((2, Some(4))),
                "http://www.sbml.org/sbml/level2/version5" => Some((2, Some(5))),
                "http://www.sbml.org/sbml/level3/version1/core" => Some((3, Some(1))),
                "http://www.sbml.org/sbml/level3/version2/core" => Some((3, Some(2))),
                _ => None,
            });
            match found {
                None => self.add(20101, at, ""),
                Some((nl, nv)) => {
                    if l != nl || !level_read {
                        self.add(20102, at, "");
                    }
                    let v_ok = match nv {
                        None => v == 1 || v == 2,
                        Some(x) => v == x,
                    };
                    if !v_ok || !version_read {
                        self.add(20103, at, "");
                    }
                }
            }
        }
        // SBase::read: the <sbml> element's prefix must name the SBML namespace
        let prefix = n.lookup_prefix(n.tag_name().namespace().unwrap_or("")).unwrap_or("");
        let declared = decl.iter().find(|(p, _)| *p == prefix);
        let wrong = declared.is_none_or(|(_, u)| *u != self.core);
        let logged = self.log.issues.iter().any(|i| matches!(i.id, 20101 | 20102 | 20103 | 99101));
        if wrong && !logged {
            self.add(20101, at, "The prefix for the <sbml> element does not match the prefix for the SBML namespace.");
        }
    }

    /// The class's `readAttributes` (`readL1Attributes`, `readL2Attributes`, `readL3Attributes`).
    #[allow(clippy::too_many_arguments)]
    fn class_attributes(
        &mut self,
        n: N<'a>,
        k: K,
        at: (u32, u32),
        ename: &str,
        attrs: &[Attr<'a>],
        has_plain: &dyn Fn(&str) -> bool,
        kl: &mut (bool, bool),
    ) {
        let (l, v) = (self.l, self.v);
        let get = |a: &str| attrs.iter().find(|x| x.name == a).map(|x| x.value);
        let el = format!("<{ename}>");
        // XMLAttributes::readInto per type; each returns whether the value was assigned
        let string = |s: &mut Self, a: &str, req: bool| -> Option<&'a str> {
            let x = get(a);
            if x.is_none() && req {
                s.missing(at, &el, a);
            }
            x
        };
        let boolean = |s: &mut Self, a: &str, req: bool| -> bool {
            match get(a).map(str::trim) {
                Some(t) if !t.is_empty() => {
                    let ok = matches!(t, "0" | "1" | "true" | "false");
                    if !ok {
                        s.type_error(at, &el, a, "either \"true\" or \"false\"");
                    }
                    ok
                }
                _ => {
                    if req {
                        s.missing(at, &el, a);
                    }
                    false
                }
            }
        };
        let double = |s: &mut Self, a: &str, req: bool| -> bool {
            match get(a).map(str::trim) {
                Some(t) if !t.is_empty() => {
                    let ok = c_double(t).is_some();
                    if !ok {
                        s.type_error(at, &el, a, "a double");
                    }
                    ok
                }
                _ => {
                    if req {
                        s.missing(at, &el, a);
                    }
                    false
                }
            }
        };
        let long = |s: &mut Self, a: &str, req: bool| -> Option<i64> {
            match get(a).map(str::trim) {
                Some(t) if !t.is_empty() => {
                    let x = c_long(t);
                    if x.is_none() {
                        s.type_error(at, &el, a, "an integer");
                    }
                    x
                }
                _ => {
                    if req {
                        s.missing(at, &el, a);
                    }
                    None
                }
            }
        };
        // an SId-valued attribute: empty is not schema-conformant, a value must be an SId (10310)
        let sid = |s: &mut Self, a: &str, req: bool| -> Option<&'a str> {
            let x = string(s, a, req);
            if let Some(x) = x {
                if x.is_empty() {
                    s.add(10103, at, format!("Attribute '{a}' on an {el} must not be an empty string."));
                }
                if !internal_sid(x) {
                    s.add(10310, at, format!("The {a} '{x}' does not conform to the syntax."));
                }
            }
            x
        };
        let unit = |s: &mut Self, a: &str| {
            if let Some(x) = get(a) {
                if x.is_empty() {
                    s.add(10103, at, format!("Attribute '{a}' on an {el} must not be an empty string."));
                }
                if !internal_sid(x) {
                    s.add(10311, at, format!("The {a} attribute '{x}' does not conform to the syntax."));
                }
            }
        };
        // Level 3: the identifier; Version 1 reads and checks it, Version 2 only requires it (SBase checked it)
        let l3_id = |s: &mut Self, id: u32| {
            if v == 1 {
                if get("id").is_none() {
                    s.add(id, at, "The required attribute 'id' is missing.");
                }
                sid(s, "id", false);
            } else if !has_plain("id") {
                s.add(id, at, "The required attribute 'id' is missing.");
            }
        };
        let not_valid = |s: &mut Self, what: &str| s.add(10103, at, format!("{what} is not a valid component for this level/version."));
        let id_name = if l == 1 { "name" } else { "id" };
        match k {
            K::Sbml | K::List(_) | K::Delay => {}
            K::Model => match l {
                1 | 2 => {
                    sid(self, id_name, false);
                }
                _ => {
                    if v == 1 {
                        sid(self, "id", false);
                    }
                    for a in ["substanceUnits", "timeUnits", "volumeUnits", "areaUnits", "lengthUnits", "extentUnits"] {
                        unit(self, a);
                    }
                }
            },
            K::FunctionDefinition => match l {
                1 => not_valid(self, "FunctionDefinition"),
                2 => {
                    sid(self, "id", true);
                }
                _ => l3_id(self, 20307),
            },
            K::UnitDefinition => match l {
                1 | 2 => {
                    sid(self, id_name, true);
                }
                _ => l3_id(self, 20419),
            },
            K::Unit => {
                let kind = if l < 3 { string(self, "kind", true) } else { get("kind") };
                match kind {
                    Some(kd) => {
                        if kd.eq_ignore_ascii_case("celsius") && !(l == 1) && !(l == 2 && v == 1) {
                            self.add(10103, at, "The unit 'Celsius' is no longer valid.");
                        }
                    }
                    None if l > 2 => self.add(20421, at, "The required attribute 'kind' is missing."),
                    None => {}
                }
                if l < 3 {
                    long(self, "exponent", false);
                    long(self, "scale", false);
                    if l == 2 {
                        double(self, "multiplier", false);
                        if v == 1 {
                            double(self, "offset", false);
                        }
                    }
                } else {
                    if !double(self, "exponent", false) {
                        self.add(20421, at, "The required attribute 'exponent' is missing.");
                    }
                    if long(self, "scale", false).is_none() {
                        self.add(20421, at, "The required attribute 'scale' is missing.");
                    }
                    if !double(self, "multiplier", false) {
                        self.add(20421, at, "The required attribute 'multiplier' is missing.");
                    }
                }
            }
            K::CompartmentType | K::SpeciesType => {
                let what = if k == K::CompartmentType { "CompartmentType" } else { "SpeciesType" };
                if l == 2 && v > 1 {
                    sid(self, "id", true);
                } else {
                    not_valid(self, what);
                }
            }
            K::Compartment => match l {
                1 => {
                    sid(self, "name", true);
                    double(self, "volume", false);
                    unit(self, "units");
                }
                2 => {
                    sid(self, "id", true);
                    double(self, "size", false);
                    unit(self, "units");
                    if let Some(x) = long(self, "spatialDimensions", false) {
                        if x > 3 {
                            self.add(10103, at, "The spatialDimensions attribute on a <compartment> may only have values 0, 1, 2 or 3.");
                        }
                    }
                    boolean(self, "constant", false);
                }
                _ => {
                    l3_id(self, 20517);
                    double(self, "size", false);
                    unit(self, "units");
                    double(self, "spatialDimensions", false);
                    if !boolean(self, "constant", false) {
                        self.add(20517, at, "The required attribute 'constant' is missing.");
                    }
                }
            },
            K::Species => match l {
                1 | 2 => {
                    sid(self, id_name, true);
                    string(self, "compartment", true);
                    double(self, "initialAmount", l == 1);
                    unit(self, if l == 1 { "units" } else { "substanceUnits" });
                    boolean(self, "boundaryCondition", false);
                    long(self, "charge", false);
                    if l == 2 {
                        double(self, "initialConcentration", false);
                        if v < 3 {
                            unit(self, "spatialSizeUnits");
                        }
                        boolean(self, "hasOnlySubstanceUnits", false);
                        boolean(self, "constant", false);
                    }
                }
                _ => {
                    l3_id(self, 20623);
                    if get("compartment").is_none() {
                        self.add(20614, at, "The <species> is missing the 'compartment' attribute.");
                    }
                    double(self, "initialAmount", false);
                    unit(self, "substanceUnits");
                    if !boolean(self, "boundaryCondition", false) {
                        self.add(20623, at, "The required attribute 'boundaryCondition' is missing.");
                    }
                    double(self, "initialConcentration", false);
                    if !boolean(self, "hasOnlySubstanceUnits", false) {
                        self.add(20623, at, "The required attribute 'hasOnlySubstanceUnits' is missing.");
                    }
                    if !boolean(self, "constant", false) {
                        self.add(20623, at, "The required attribute 'constant' is missing.");
                    }
                    sid(self, "conversionFactor", false);
                }
            },
            K::Parameter | K::LocalParameter => match l {
                1 | 2 => {
                    sid(self, id_name, true);
                    double(self, "value", l == 1 && v == 1);
                    unit(self, "units");
                    if l == 2 {
                        boolean(self, "constant", false);
                    }
                }
                _ => {
                    l3_id(self, if k == K::Parameter { 20706 } else { 21172 });
                    double(self, "value", false);
                    unit(self, "units");
                    if k == K::Parameter && !boolean(self, "constant", false) {
                        self.add(20706, at, "The required attribute 'constant' is missing.");
                    }
                }
            },
            K::InitialAssignment => match l {
                1 => not_valid(self, "InitialAssignment"),
                2 if v == 1 => not_valid(self, "InitialAssignment"),
                2 => {
                    sid(self, "symbol", true);
                }
                _ => {
                    if get("symbol").is_none() {
                        self.add(20805, at, "The required attribute 'symbol' is missing.");
                    }
                    sid(self, "symbol", false);
                }
            },
            K::Rule(t, l1) => {
                if l == 1 {
                    string(self, "formula", true);
                    match l1 {
                        L1::Species => {
                            sid(self, if v == 1 { "specie" } else { "species" }, true);
                        }
                        L1::Compartment => {
                            sid(self, "compartment", true);
                        }
                        L1::Parameter => {
                            sid(self, "name", true);
                        }
                        L1::No => {}
                    }
                } else if t != RuleTy::Algebraic {
                    if l == 2 {
                        sid(self, "variable", true);
                    } else {
                        if get("variable").is_none() {
                            self.add(if t == RuleTy::Assignment { 20908 } else { 20909 }, at, "The required attribute 'variable' is missing.");
                        }
                        sid(self, "variable", false);
                    }
                }
            }
            K::Constraint => {
                if l == 1 || (l == 2 && v == 1) {
                    not_valid(self, "Constraint");
                }
            }
            K::Reaction => match l {
                1 | 2 => {
                    sid(self, id_name, true);
                    boolean(self, "reversible", false);
                    boolean(self, "fast", false);
                }
                _ => {
                    l3_id(self, 21110);
                    if !boolean(self, "reversible", false) {
                        self.add(21110, at, "The required attribute 'reversible' is missing.");
                    }
                    if v == 1 && !boolean(self, "fast", false) {
                        self.add(21110, at, "The required attribute 'fast' is missing.");
                    }
                    sid(self, "compartment", false);
                }
            },
            K::SpeciesReference | K::Modifier => {
                match l {
                    1 => {
                        string(self, if v == 1 { "specie" } else { "species" }, true);
                    }
                    2 => {
                        string(self, "species", true);
                        if v > 1 {
                            sid(self, "id", false);
                        }
                    }
                    _ => {
                        if v == 1 {
                            sid(self, "id", false);
                        }
                        if get("species").is_none() {
                            self.add(if k == K::Modifier { 21117 } else { 21116 }, at, "The required attribute 'species' is missing.");
                        }
                    }
                }
                if k == K::SpeciesReference {
                    double(self, "stoichiometry", false);
                    if l == 1 {
                        long(self, "denominator", false);
                    }
                    if l > 2 && !boolean(self, "constant", false) {
                        self.add(21116, at, "The required attribute 'constant' is missing.");
                    }
                }
            }
            K::KineticLaw => {
                if l == 1 {
                    kl.0 = string(self, "formula", true).is_some_and(|f| !f.is_empty());
                }
                if l == 1 || (l == 2 && v == 1) {
                    kl.1 = ["timeUnits", "substanceUnits"].iter().any(|a| get(a).is_some_and(|x| !x.is_empty()));
                }
            }
            K::StoichiometryMath => {
                if l != 2 {
                    not_valid(self, "StoichiometryMath");
                }
            }
            K::Event => match l {
                1 => not_valid(self, "Event"),
                2 => {
                    sid(self, "id", false);
                    if v < 3 {
                        unit(self, "timeUnits");
                    }
                    if v > 3 {
                        boolean(self, "useValuesFromTriggerTime", false);
                    }
                }
                _ => {
                    if v == 1 {
                        sid(self, "id", false);
                    }
                    if !boolean(self, "useValuesFromTriggerTime", false) {
                        self.add(21225, at, "The required attribute 'useValuesfromTriggerTime' is missing.");
                    }
                }
            },
            K::Trigger => match l {
                1 => not_valid(self, "Trigger"),
                2 => {}
                _ => {
                    if !boolean(self, "initialValue", false) {
                        self.add(21226, at, "The required attribute 'initialValue' is missing.");
                    }
                    if !boolean(self, "persistent", false) {
                        self.add(21226, at, "The required attribute 'persistent' is missing.");
                    }
                }
            },
            K::Priority => {
                if l < 3 {
                    not_valid(self, "Priority");
                }
            }
            K::EventAssignment => match l {
                1 => not_valid(self, "EventAssignment"),
                2 => {
                    sid(self, "variable", true);
                }
                _ => {
                    if get("variable").is_none() {
                        self.add(21214, at, "The required attribute 'variable' is missing.");
                    }
                    sid(self, "variable", false);
                }
            },
        }
        let _ = n;
    }
}

fn list_key(it: Item) -> &'static str {
    match it {
        Item::FunctionDefinition => "listOfFunctionDefinitions",
        Item::UnitDefinition => "listOfUnitDefinitions",
        Item::Unit => "listOfUnits",
        Item::CompartmentType => "listOfCompartmentTypes",
        Item::SpeciesType => "listOfSpeciesTypes",
        Item::Compartment => "listOfCompartments",
        Item::Species => "listOfSpecies",
        Item::Parameter | Item::KlParameter => "listOfParameters",
        Item::LocalParameter => "listOfLocalParameters",
        Item::InitialAssignment => "listOfInitialAssignments",
        Item::Rule => "listOfRules",
        Item::Constraint => "listOfConstraints",
        Item::Reaction => "listOfReactions",
        Item::Reactant => "listOfReactants",
        Item::Product => "listOfProducts",
        Item::Modifier => "listOfModifiers",
        Item::Event => "listOfEvents",
        Item::EventAssignment => "listOfEventAssignments",
    }
}

fn has_math(k: K) -> bool {
    matches!(
        k,
        K::FunctionDefinition
            | K::InitialAssignment
            | K::Rule(..)
            | K::Constraint
            | K::KineticLaw
            | K::StoichiometryMath
            | K::Trigger
            | K::Delay
            | K::Priority
            | K::EventAssignment
    )
}

/// Level 3's rule for a second `<math>` in an element.
fn one_math(k: K) -> Option<u32> {
    Some(match k {
        K::FunctionDefinition => 20306,
        K::InitialAssignment => 20804,
        K::Rule(..) => 20907,
        K::Constraint => 21007,
        K::KineticLaw => 21130,
        K::Trigger => 21209,
        K::Delay => 21210,
        K::EventAssignment => 21213,
        K::Priority => 21231,
        _ => return None,
    })
}

/// The reader's checks on a parsed document (libSBML's `SBMLReader::readInternal` and `SBase::read`).
pub fn check(xml: &Document, log: &mut Log) {
    let root = xml.root_element();
    if root.tag_name().name() != "sbml" {
        log.add(10103, (0, 0), "The root element is not <sbml>.");
        return;
    }
    let (l, v) = (log.level, log.version);
    let core = core_ns(l, v).unwrap_or("");
    let (_, top) = start_tag(root);
    let mut r = Reader { l, v, core, top, ignored: vec![], log };
    let mut info_model = false;
    // the document's own children are read by the same walk (only <model> is an object)
    r.read(root, K::Sbml, None);
    if root.children().any(|c| c.is_element() && c.tag_name().name() == "model") {
        info_model = true;
    }
    if !(1..=3).contains(&l) {
        return;
    }
    // SBMLReader::readInternal: the XML declaration, a missing model, Level 1's required components
    let text = xml.input_text();
    let decl = text.trim_start_matches('\u{feff}').starts_with("<?xml").then(|| &text[..text.find("?>").unwrap_or(0)]);
    let pseudo = |k: &str| {
        decl.and_then(|d| {
            let i = d.find(&format!("{k}="))? + k.len() + 1;
            let q = d[i..].chars().next()?;
            let rest = &d[i + 1..];
            Some(rest[..rest.find(q)?].to_string())
        })
    };
    // (a document without an XML declaration is read as UTF-8 XML 1.0)
    if decl.is_some() {
        match pseudo("encoding") {
            None => r.add(1002, (0, 0), "Missing encoding attribute in XML declaration."),
            Some(e) if !e.eq_ignore_ascii_case("UTF-8") => r.add(10101, (0, 0), ""),
            _ => {}
        }
        if pseudo("version").is_none_or(|x| x != "1.0") {
            r.add(1003, (0, 0), "");
        }
    }
    let model = root.children().find(|c| c.is_element() && c.tag_name().name() == "model");
    match model {
        None if !info_model => {
            if l < 3 || v == 1 {
                r.add(20201, (0, 0), "");
            }
        }
        Some(m) if l == 1 => {
            let count = |list: &[&str], item: &[&str]| {
                m.children()
                    .filter(|c| c.is_element() && list.contains(&c.tag_name().name()))
                    .flat_map(|c| c.children().filter(|x| x.is_element() && item.contains(&x.tag_name().name())))
                    .count()
            };
            if count(&["listOfCompartments"], &["compartment"]) == 0 {
                r.add(10103, (0, 0), "An SBML Level 1 model must contain at least one <compartment>.");
            }
            if v == 1 {
                if count(&["listOfSpecies", "listOfSpecie"], &["species", "specie"]) == 0 {
                    r.add(10103, (0, 0), "An SBML Level 1 Version 1 model must contain at least one <species>.");
                }
                if count(&["listOfReactions"], &["reaction"]) == 0 {
                    r.add(10103, (0, 0), "An SBML Level 1 Version 1 model must contain at least one <reaction>.");
                }
            }
        }
        _ => {}
    }
}
