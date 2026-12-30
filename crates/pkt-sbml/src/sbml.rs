//! SBML Level 2 / 3 core -> the `phoskintime-core-model/1` JSON; for Level 3 the Python exporter's
//! `sbml_import.from_sbml` line for line (same fields, same order, same numbers). The document is read structurally
//! (roxmltree): required attributes and the constructs the format cannot express are checked, libsbml's full
//! validation is not repeated. A Level 2 document gives the model its Level 3 form would give; where the two levels
//! differ, see [`crate::l2`].

use std::collections::{HashMap, HashSet};

use roxmltree::{Document, Node};

use crate::expr::{validate, walk, Ast, Functions, NO_VALUE};
use crate::json::J;
use crate::l1;
use crate::l2;
use crate::mathml::{math_of, real};
use crate::{sha256_hex, unsupported, Error, FORMAT};

/// What [`from_sbml`] gives: the model and the ids of the document's compartments.
pub struct Read {
    pub model: J,
    pub compartments: Vec<String>,
    /// Species whose initial value is derived from a compartment size that an initial assignment sets.
    pub from_size: Vec<String>,
    /// With a steady-state annotation: the rest state the document stores, in the order of the model's states.
    pub rest: Option<Vec<f64>>,
}

fn core_ns(ns: &str) -> bool {
    ns == "http://www.sbml.org/sbml/level3/version1/core" || ns == "http://www.sbml.org/sbml/level3/version2/core"
}

/// Whether an element of namespace `ns` under `parent` is SBML's: of `parent`'s Level 2 version, else of Level 3.
fn same_core(parent: Node, ns: &str) -> bool {
    match parent.tag_name().namespace() {
        Some(p) if l2::version_of(p).is_some() => ns == p,
        _ => core_ns(ns),
    }
}

fn child<'a, 'i>(n: Node<'a, 'i>, name: &str) -> Option<Node<'a, 'i>> {
    n.children().find(|c| c.is_element() && c.tag_name().name() == name && c.tag_name().namespace().is_some_and(|ns| same_core(n, ns)))
}

/// The items `item` of the list `list` under `n`, in document order.
fn items<'a, 'i>(n: Node<'a, 'i>, list: &str, item: &[&str]) -> Vec<Node<'a, 'i>> {
    match child(n, list) {
        None => vec![],
        Some(l) => l
            .children()
            .filter(|c| c.is_element() && c.tag_name().namespace().is_some_and(|ns| same_core(l, ns)) && item.contains(&c.tag_name().name()))
            .collect(),
    }
}

fn attr<'a>(n: Node<'a, '_>, k: &str) -> Option<&'a str> {
    n.attribute(k)
}

fn req<'a>(n: Node<'a, '_>, k: &str, at: &str) -> Result<&'a str, Error> {
    n.attribute(k).ok_or_else(|| Error::Invalid(format!("{at}: missing attribute '{k}' on <{}>", n.tag_name().name())))
}

fn boolean(v: &str, at: &str) -> Result<bool, Error> {
    match v.trim() {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        o => Err(Error::Invalid(format!("{at}: not a boolean: {o:?}"))),
    }
}

/// An SBML double attribute (XML Schema: `INF`, `-INF`, `NaN` too).
fn double(v: &str, at: &str) -> Result<f64, Error> {
    match v.trim() {
        "INF" | "+INF" => Ok(f64::INFINITY),
        "-INF" => Ok(f64::NEG_INFINITY),
        "NaN" => Ok(f64::NAN),
        t => real(t, at),
    }
}

fn opt_double(n: Node, k: &str, at: &str) -> Result<Option<f64>, Error> {
    attr(n, k).map(|v| double(v, at)).transpose()
}

fn req_bool(n: Node, k: &str, at: &str) -> Result<bool, Error> {
    boolean(req(n, k, at)?, at)
}

/// A boolean attribute that is required (`default` `None`: Level 3) or has a default (Level 2).
fn level_bool(n: Node, k: &str, at: &str, default: Option<bool>) -> Result<bool, Error> {
    match (attr(n, k), default) {
        (None, Some(d)) => Ok(d),
        _ => req_bool(n, k, at),
    }
}

/// A symbol of the math that the model format has no value for, refused by the SBML feature: the id of a reaction
/// (its rate) or of a species reference (its stoichiometry). Another message stays.
fn unreadable_symbol(message: String, m: Node) -> Error {
    let reactions = items(m, "listOfReactions", &["reaction"]);
    let is_reaction = |id: &str| reactions.iter().any(|r| attr(*r, "id") == Some(id));
    let is_reference = |id: &str| {
        reactions.iter().any(|r| {
            ["listOfReactants", "listOfProducts"]
                .iter()
                .any(|list| items(*r, list, &["speciesReference"]).iter().any(|sr| attr(*sr, "id") == Some(id)))
        })
    };
    let quoted = |s: &'_ str| s.split('\'').next().unwrap_or("").to_string();
    if let Some(id) = message.strip_prefix("initial assignment to '").map(quoted) {
        if is_reference(&id) {
            return unsupported("initial assignment to a species reference", &id);
        }
    }
    if let Some((at, rest)) = message.split_once(": unknown symbol '") {
        let id = quoted(rest);
        if is_reaction(&id) {
            return unsupported("reaction id in math", at);
        }
        if is_reference(&id) {
            return unsupported("species reference id in math", at);
        }
    }
    Error::Invalid(message)
}

/// Python's division of floats: a zero divisor raises (`ZeroDivisionError`), never gives inf.
fn div(a: f64, b: f64, at: &str) -> Result<f64, Error> {
    if b == 0.0 {
        return Err(Error::Invalid(format!("{at}: division by zero (a compartment of size 0)")));
    }
    Ok(a / b)
}

/// An ordered dict of floats (`constants`, `discrete`): insertion order, an existing key keeps its place.
#[derive(Default)]
struct Dict {
    keys: Vec<String>,
    vals: HashMap<String, f64>,
}

impl Dict {
    fn set(&mut self, k: &str, v: f64) {
        if self.vals.insert(k.to_string(), v).is_none() {
            self.keys.push(k.to_string());
        }
    }

    fn json(&self) -> J {
        J::Arr(self.keys.iter().map(|k| J::obj(vec![("id", J::s(k)), ("value", clean(self.vals[k]))])).collect())
    }
}

/// NaN -> null (allowed only where an initial assignment sets it).
fn clean(v: f64) -> J {
    if v.is_nan() {
        J::Null
    } else {
        J::Float(v)
    }
}

/// `text` with Python's universal newlines (`Path.read_text`): `\r\n` and `\r` become `\n`.
pub fn universal_newlines(text: &str) -> String {
    if text.contains('\r') {
        text.replace("\r\n", "\n").replace('\r', "\n")
    } else {
        text.to_string()
    }
}

/// The model's `source`: the document it was read from.
fn source(text: &str, level: i128, version: i128) -> J {
    J::obj(vec![("sbml_sha256", J::s(&sha256_hex(text.as_bytes()))), ("sbml_level", J::Int(level)), ("sbml_version", J::Int(version))])
}

/// The deepest element nesting read: the XML parser, the readers and the translations recurse over it (a document
/// nested 10^5 deep overflows the stack of libSBML and of simulators built on it).
const MAX_XML_DEPTH: usize = 1024;

/// Whether elements nest deeper than `limit`, by a scan of the tags (before the recursive XML parser sees them).
fn deeper_than(text: &str, limit: usize) -> bool {
    let b = text.as_bytes();
    let find = |from: usize, end: &str| text.get(from..).and_then(|t| t.find(end)).map_or(b.len(), |i| from + i + end.len());
    let (mut i, mut depth) = (0, 0_usize);
    while let Some(k) = b[i..].iter().position(|&c| c == b'<') {
        i += k;
        let rest = &b[i..];
        if rest.starts_with(b"<!--") {
            i = find(i + 4, "-->");
        } else if rest.starts_with(b"<![CDATA[") {
            i = find(i + 9, "]]>");
        } else if rest.starts_with(b"<?") {
            i = find(i + 2, "?>");
        } else if rest.starts_with(b"<!") {
            i = find(i + 2, ">");
        } else {
            let closing = rest.starts_with(b"</");
            // the tag's end, outside quoted attribute values
            let mut quote = 0;
            let mut j = i + 1;
            while j < b.len() && (quote != 0 || b[j] != b'>') {
                if quote == 0 && (b[j] == b'"' || b[j] == b'\'') {
                    quote = b[j];
                } else if b[j] == quote {
                    quote = 0;
                }
                j += 1;
            }
            if closing {
                depth = depth.saturating_sub(1);
            } else if j < b.len() && b[j - 1] != b'/' {
                depth += 1;
                if depth > limit {
                    return true;
                }
            }
            i = (j + 1).min(b.len());
        }
    }
    false
}

/// A comp document read as its flat form (the source recorded is the document given).
fn flattened(text: &str, base: Option<&std::path::Path>, level: i128, version: i128) -> Result<Read, Error> {
    if base.is_none() && text.contains("externalModelDefinition ") {
        return Err(unsupported("comp external model definition in a document given without its folder", ""));
    }
    let base = base.and_then(std::path::Path::to_str).filter(|b| !b.is_empty()).unwrap_or(".");
    let flat = crate::convert::flatten_comp(text, base).map_err(|e| unsupported(&format!("comp: {}", e.message), ""))?;
    let Some(flat) = flat else { return Err(unsupported("required SBML package 'comp' without its namespace", "")) };
    let mut read = from_sbml(&flat)?;
    read.model.set("source", source(text, level, version));
    Ok(read)
}

/// The core model of an SBML document's text (as Python reads the file: universal newlines).
pub fn from_sbml(text: &str) -> Result<Read, Error> {
    from_sbml_at(text, None)
}

/// [`from_sbml`] of a document that stands in the folder `base`, which a comp document's external model
/// definitions are read from.
pub fn from_sbml_at(text: &str, base: Option<&std::path::Path>) -> Result<Read, Error> {
    if deeper_than(text, MAX_XML_DEPTH) {
        return Err(unsupported(&format!("elements nested more than {MAX_XML_DEPTH} deep"), ""));
    }
    let opts = roxmltree::ParsingOptions { allow_dtd: false, ..Default::default() };
    let doc = Document::parse_with_options(text, opts).map_err(|e| Error::Invalid(format!("cannot read the SBML document: {e}")))?;
    let root = doc.root_element();
    if root.tag_name().name() == "sbml" && root.tag_name().namespace() == Some(l1::NAMESPACE) {
        // a Level 1 document is read as the Level 3 document it stands for
        let (level3, version) = l1::to_level3(root)?;
        let mut read = from_sbml(&level3)?;
        if let Some(m) = root.children().find(|c| c.is_element() && c.tag_name().name() == "model") {
            if let Some(rest) = crate::steady::restore(&mut read.model, m)? {
                validate(&read.model)?;
                read.rest = Some(rest);
            }
        }
        read.model.set("source", source(text, 1, version));
        return Ok(read);
    }
    let l2_version = root.tag_name().namespace().and_then(l2::version_of);
    let l2 = l2_version.is_some();
    if root.tag_name().name() != "sbml" || !(l2 || root.tag_name().namespace().is_some_and(core_ns)) {
        return Err(unsupported("a document that is not SBML core (the native import reads Levels 1, 2 and 3)", ""));
    }
    let level: i128 = req(root, "level", "sbml")?.trim().parse().map_err(|_| Error::Invalid("sbml level".into()))?;
    let version: i128 = req(root, "version", "sbml")?.trim().parse().map_err(|_| Error::Invalid("sbml version".into()))?;
    if let Some(v) = l2_version {
        if level != 2 || version != v {
            return Err(Error::Invalid(format!("sbml: level {level} version {version} in the namespace of Level 2 Version {v}")));
        }
        l2::check(root, v)?;
    } else if level != 3 || !(1..=2).contains(&version) {
        return Err(unsupported(&format!("SBML level {level} version {version} (the native import reads Level 3)"), ""));
    }
    for a in root.attributes() {
        // distrib's uncertainties do not change the mathematics; its distributions inside the math are refused
        // where they stand, as every other csymbol
        if a.namespace().is_some_and(|ns| !core_ns(ns) && ns != crate::metadata::DISTRIB_NS)
            && a.name() == "required"
            && boolean(a.value(), "sbml")?
        {
            let prefix = root
                .namespaces()
                .find(|n| Some(n.uri()) == a.namespace())
                .and_then(|n| n.name())
                .unwrap_or("?");
            if a.namespace().is_some_and(|ns| ns.contains("/comp/version")) {
                return flattened(text, base, level, version);
            }
            return Err(unsupported(&format!("required SBML package '{prefix}'"), ""));
        }
    }
    let v2 = !l2 && version == 2; // the MathML of Level 3 Version 2
    let m = child(root, "model").ok_or_else(|| Error::Invalid("cannot read the SBML document: no model".into()))?;
    let mid = attr(m, "id").filter(|s| !s.is_empty()).unwrap_or("model");
    if attr(m, "conversionFactor").is_some() {
        return Err(unsupported("model conversionFactor", ""));
    }
    if child(m, "listOfConstraints").is_some() {
        // constraints do not change the mathematics; they are not checked by the core (recorded)
    }

    // function definitions (inlined)
    let mut functions: Functions = HashMap::new();
    let none: HashMap<String, String> = HashMap::new();
    for fd in items(m, "listOfFunctionDefinitions", &["functionDefinition"]) {
        let id = req(fd, "id", "function definition")?;
        let at = format!("function {id}");
        match math_of(fd, &at, v2)? {
            Some(Ast::Lambda(args, body)) => {
                let b = walk(&body, &at, &none, &functions)?;
                functions.insert(id.to_string(), (args, b));
            }
            _ => return Err(unsupported(&format!("function definition '{id}' without lambda"), "")),
        }
    }
    let expr = |n: Node, at: &str, rename: &HashMap<String, String>, functions: &Functions| -> Result<J, Error> {
        match math_of(n, at, v2)? {
            None => Err(unsupported("missing math", at)),
            Some(a) => walk(&a, at, rename, functions),
        }
    };

    let mut assign_keys: Vec<String> = vec![];
    let mut rules_assign: HashMap<String, J> = HashMap::new();
    let mut rate_keys: Vec<String> = vec![];
    let mut rules_rate: HashMap<String, J> = HashMap::new();
    let mut algebraic: Vec<(usize, J)> = vec![]; // (rule number, residual: 0 = math)
    for (i, r) in items(m, "listOfRules", &["assignmentRule", "rateRule", "algebraicRule"]).into_iter().enumerate() {
        let kind = r.tag_name().name();
        if kind == "algebraicRule" {
            // Level 3 Version 2 allows a rule without math: it constrains nothing
            let at = format!("algebraic rule {i}");
            if math_of(r, &at, v2)?.is_some() {
                algebraic.push((i, expr(r, &at, &none, &functions)?));
            }
            continue;
        }
        let tgt = req(r, "variable", "rule")?;
        let e = expr(r, &format!("rule {tgt}"), &none, &functions)?;
        let (keys, map) = if kind == "assignmentRule" { (&mut assign_keys, &mut rules_assign) } else { (&mut rate_keys, &mut rules_rate) };
        if map.insert(tgt.to_string(), e).is_none() {
            keys.push(tgt.to_string());
        }
    }

    let mut event_targets: HashSet<String> = HashSet::new();
    let mut events: Vec<J> = vec![];
    for (i, ev) in items(m, "listOfEvents", &["event"]).into_iter().enumerate() {
        let eid = attr(ev, "id").filter(|s| !s.is_empty()).map(String::from).unwrap_or_else(|| format!("event_{i}"));
        let tr = child(ev, "trigger").ok_or_else(|| unsupported("event without trigger", &eid))?;
        if math_of(tr, &eid, v2)?.is_none() {
            return Err(unsupported("event without trigger", &eid));
        }
        let mut assigns = vec![];
        for ea in items(ev, "listOfEventAssignments", &["eventAssignment"]) {
            let var = req(ea, "variable", &eid)?;
            event_targets.insert(var.to_string());
            assigns.push(J::obj(vec![("target", J::s(var)), ("math", expr(ea, &format!("event {eid}"), &none, &functions)?)]));
        }
        let flag = |n: Node, k: &str| -> Result<bool, Error> { Ok(attr(n, k).map(|v| boolean(v, &eid)).transpose()?.unwrap_or(true)) };
        let mut fields = vec![
            ("id", J::s(&eid)),
            ("trigger", expr(tr, &format!("event {eid} trigger"), &none, &functions)?),
            ("persistent", J::Bool(flag(tr, "persistent")?)),
            ("initial_value", J::Bool(flag(tr, "initialValue")?)),
            ("use_values_from_trigger_time", J::Bool(flag(ev, "useValuesFromTriggerTime")?)),
            ("assignments", J::Arr(assigns)),
        ];
        // a delay or priority without math is as if absent (Level 3 Version 2)
        for name in ["delay", "priority"] {
            if let Some(n) = child(ev, name) {
                if math_of(n, &eid, v2)?.is_some() {
                    fields.push((name, expr(n, &format!("event {eid} {name}"), &none, &functions)?));
                }
            }
        }
        events.push(J::obj(fields));
    }

    // the variable each algebraic rule determines
    let determined = crate::dae::matching(m, l2, &algebraic, &rules_assign, &rules_rate, &event_targets)?;
    let matched: HashSet<&str> = determined.iter().map(String::as_str).collect();

    let mut constants = Dict::default();
    let mut discrete = Dict::default();
    let mut states: Vec<(String, f64)> = vec![];
    let mut sizes: HashMap<String, f64> = HashMap::new();
    let mut compartments = vec![];
    let mut zero_dim: HashSet<&str> = HashSet::new(); // Level 2: the species of these are amounts

    for c in items(m, "listOfCompartments", &["compartment"]) {
        let cid = req(c, "id", "compartment")?;
        compartments.push(cid.to_string());
        // Level 2: `constant` is true where absent, and a compartment that a rule or event changes must not stay one
        let constant = !l2 && req_bool(c, "constant", cid)?;
        if !constant && (rules_rate.contains_key(cid) || event_targets.contains(cid)) {
            return Err(unsupported("compartment of changing size", cid));
        }
        let size = opt_double(c, "size", cid)?.unwrap_or(f64::NAN);
        sizes.insert(cid.to_string(), size);
        if l2 && attr(c, "spatialDimensions").is_some_and(|d| d.trim() == "0") {
            zero_dim.insert(cid);
        }
        if rules_assign.contains_key(cid) {
            return Err(unsupported("compartment size set by an assignment rule", cid));
        }
        if matched.contains(cid) {
            states.push((cid.to_string(), size));
        } else {
            constants.set(cid, size);
        }
    }

    for p in items(m, "listOfParameters", &["parameter"]) {
        let pid = req(p, "id", "parameter")?;
        let val = opt_double(p, "value", pid)?.unwrap_or(f64::NAN);
        let constant = level_bool(p, "constant", pid, l2.then_some(true))?;
        if rules_assign.contains_key(pid) {
            continue;
        }
        if rules_rate.contains_key(pid) || matched.contains(pid) {
            states.push((pid.to_string(), val));
        } else if event_targets.contains(pid) || !constant {
            discrete.set(pid, val);
        } else {
            constants.set(pid, val);
        }
    }

    // A compartment whose size an initial assignment sets (an assignment or rate rule and events are refused): the
    // size attribute is not its size, which is the compartment's symbol from the start on. Conversions between
    // amounts and concentrations of its species are written with that symbol.
    let ia_symbols: HashSet<&str> =
        items(m, "listOfInitialAssignments", &["initialAssignment"]).iter().filter_map(|ia| attr(*ia, "symbol")).collect();
    let mut from_size: Vec<J> = vec![]; // initial assignments for species initial values that need the compartment
    let mut per_size: HashMap<String, String> = HashMap::new(); // concentration species of such a compartment -> it

    // 1 / compartment size of a concentration species' rates, else 1
    let mut species_scale: HashMap<String, f64> = HashMap::new();
    let mut species_kind: HashMap<String, bool> = HashMap::new(); // boundary or constant
    for s in items(m, "listOfSpecies", &["species"]) {
        let sid = req(s, "id", "species")?;
        if attr(s, "conversionFactor").is_some() {
            return Err(unsupported("species conversionFactor", sid));
        }
        let comp = req(s, "compartment", sid)?;
        let size = sizes.get(comp).copied().unwrap_or(f64::NAN);
        let amount_only = level_bool(s, "hasOnlySubstanceUnits", sid, l2.then_some(false))? || zero_dim.contains(comp);
        let live = sizes.contains_key(comp) && ia_symbols.contains(comp);
        let by_size = |op: &str, v: f64| (!v.is_nan()).then(|| J::Arr(vec![J::s(op), J::Float(v), J::s(comp)]));
        let mut converted = None; // the initial value as an expression of the compartment's symbol
        let init = if let Some(amount) = opt_double(s, "initialAmount", sid)? {
            if amount_only {
                amount
            } else if live {
                converted = by_size("/", amount);
                f64::NAN
            } else {
                div(amount, size, sid)?
            }
        } else if let Some(conc) = opt_double(s, "initialConcentration", sid)? {
            if !amount_only {
                conc
            } else if live {
                converted = by_size("*", conc);
                f64::NAN
            } else {
                conc * size
            }
        } else {
            f64::NAN
        };
        if let Some(math) = converted {
            if !ia_symbols.contains(sid) && !rules_assign.contains_key(sid) {
                from_size.push(J::obj(vec![("target", J::s(sid)), ("math", math)]));
            }
        }
        let scale = if amount_only {
            1.0
        } else if live {
            per_size.insert(sid.to_string(), comp.to_string());
            1.0
        } else {
            let scale = div(1.0, size, sid)?;
            if size.is_nan() {
                return Err(unsupported("concentration species in a compartment without size", sid));
            }
            scale
        };
        species_scale.insert(sid.to_string(), scale);
        let boundary = level_bool(s, "boundaryCondition", sid, l2.then_some(false))?;
        let constant = level_bool(s, "constant", sid, l2.then_some(false))?;
        species_kind.insert(sid.to_string(), boundary || constant);
        if rules_assign.contains_key(sid) {
            continue;
        }
        if rules_rate.contains_key(sid) || matched.contains(sid) {
            states.push((sid.to_string(), init));
        } else if boundary || constant {
            if event_targets.contains(sid) {
                discrete.set(sid, init);
            } else {
                constants.set(sid, init);
            }
        } else {
            states.push((sid.to_string(), init));
        }
    }

    let mut reaction_ids: HashSet<String> =
        items(m, "listOfReactions", &["reaction"]).iter().filter_map(|r| attr(*r, "id")).map(String::from).collect();
    let mut reactions = vec![];
    for r in items(m, "listOfReactions", &["reaction"]) {
        let rid = req(r, "id", "reaction")?;
        if let Some(f) = attr(r, "fast") {
            if boolean(f, rid)? {
                return Err(unsupported("fast reaction", rid));
            }
        }
        let kl = child(r, "kineticLaw").ok_or_else(|| unsupported("reaction without kinetic law", rid))?;
        if !l2 && child(kl, "listOfParameters").is_some() {
            return Err(unsupported("kinetic-law <listOfParameters> (SBML Level 2) in a Level 3 document", rid));
        }
        let mut rename = HashMap::new();
        let (list, item) = if l2 { ("listOfParameters", "parameter") } else { ("listOfLocalParameters", "localParameter") };
        for lp in items(kl, list, &[item]) {
            let lid = req(lp, "id", rid)?;
            let new = format!("{rid}__{lid}");
            constants.set(&new, opt_double(lp, "value", rid)?.unwrap_or(f64::NAN));
            rename.insert(lid.to_string(), new);
        }
        let at = format!("reaction {rid}");
        let rate = match math_of(kl, &at, v2)? {
            None => return Err(unsupported("reaction without kinetic law", rid)),
            Some(a) => walk(&a, &at, &rename, &functions)?,
        };
        let mut stoich_keys: Vec<String> = vec![];
        let mut stoich: HashMap<String, f64> = HashMap::new();
        for (list, sign) in [("listOfReactants", -1.0f64), ("listOfProducts", 1.0f64)] {
            for sr in items(r, list, &["speciesReference"]) {
                let formula = child(sr, "stoichiometryMath");
                if !l2 && formula.is_some() {
                    return Err(unsupported("stoichiometryMath", rid));
                }
                if let Some(id) = attr(sr, "id") {
                    if rules_assign.contains_key(id) || rules_rate.contains_key(id) || event_targets.contains(id) {
                        return Err(unsupported("variable stoichiometry", rid));
                    }
                }
                let st = match formula {
                    None => opt_double(sr, "stoichiometry", rid)?.unwrap_or(1.0),
                    Some(f) => {
                        if attr(sr, "stoichiometry").is_some() {
                            return Err(Error::Invalid(format!("reaction {rid}: both a stoichiometry and a stoichiometryMath")));
                        }
                        // one that reads a symbol would make the stoichiometry a variable of the model
                        l2::number(&expr(f, &format!("stoichiometry of reaction {rid}"), &none, &functions)?)
                            .filter(|x| x.is_finite())
                            .ok_or_else(|| unsupported("stoichiometryMath that is not a number", rid))?
                    }
                };
                let sp = req(sr, "species", rid)?;
                let old = stoich.get(sp).copied();
                if old.is_none() {
                    stoich_keys.push(sp.to_string());
                }
                stoich.insert(sp.to_string(), old.unwrap_or(0.0) + sign * st);
            }
        }
        let mut terms = vec![];
        let mut divided: Vec<(&str, Vec<J>)> = vec![]; // compartment, the terms whose rate is divided by it
        for sp in &stoich_keys {
            let st = stoich[sp];
            if st == 0.0 {
                continue;
            }
            let Some(&fixed) = species_kind.get(sp) else {
                return Err(unsupported(&format!("reaction on unknown species '{sp}'"), rid));
            };
            if fixed {
                continue;
            }
            if rules_rate.contains_key(sp) || rules_assign.contains_key(sp) {
                return Err(unsupported("species changed by a reaction and a rule", sp));
            }
            let term = J::Arr(vec![J::s(sp), J::Float(st * species_scale[sp])]);
            match per_size.get(sp) {
                None => terms.push(term),
                Some(comp) => match divided.iter_mut().find(|d| d.0 == comp) {
                    Some(d) => d.1.push(term),
                    None => divided.push((comp, vec![term])),
                },
            }
        }
        reactions.push(J::obj(vec![("id", J::s(rid)), ("rate", rate.clone()), ("stoichiometry", J::Arr(terms))]));
        for (comp, moved) in divided {
            let mut new = format!("{rid}__per_{comp}");
            while reaction_ids.contains(&new)
                || constants.vals.contains_key(&new)
                || discrete.vals.contains_key(&new)
                || states.iter().any(|s| s.0 == new)
                || rules_assign.contains_key(&new)
            {
                new.push('_');
            }
            reaction_ids.insert(new.clone());
            let per = J::Arr(vec![J::s("/"), rate.clone(), J::s(comp)]);
            reactions.push(J::obj(vec![("id", J::s(&new)), ("rate", per), ("stoichiometry", J::Arr(moved))]));
        }
    }

    let assignments: Vec<J> =
        assign_keys.iter().map(|k| J::obj(vec![("target", J::s(k)), ("math", rules_assign[k].clone())])).collect();

    let mut initial_assignments = vec![];
    for ia in items(m, "listOfInitialAssignments", &["initialAssignment"]) {
        let tgt = req(ia, "symbol", "initial assignment")?;
        let e = expr(ia, &format!("initial assignment {tgt}"), &none, &functions)?;
        initial_assignments.push(J::obj(vec![("target", J::s(tgt)), ("math", e)]));
    }
    let derived = from_size.iter().filter_map(|a| a.get("target").and_then(|t| t.as_str()).map(String::from)).collect();
    initial_assignments.extend(from_size);

    for ev in &events {
        for a in ev.get("assignments").and_then(|a| a.as_arr()).into_iter().flatten() {
            let t = a.get("target").and_then(|t| t.as_str()).unwrap_or("");
            if rules_assign.contains_key(t) {
                return Err(unsupported("event assignment to a variable set by an assignment rule", t));
            }
        }
    }

    let rate_rules: Vec<J> =
        rate_keys.iter().map(|k| J::obj(vec![("target", J::s(k)), ("math", rules_rate[k].clone())])).collect();
    let mut found: Vec<f64> = vec![];
    for a in assignments.iter().chain(&rate_rules) {
        crate::expr::time_breakpoints(a.get("math").expect("math"), &mut found)?;
    }
    for r in &reactions {
        crate::expr::time_breakpoints(r.get("rate").expect("rate"), &mut found)?;
    }
    for (_, math) in &algebraic {
        crate::expr::time_breakpoints(math, &mut found)?;
    }
    found.sort_by(|a, b| a.partial_cmp(b).expect("no NaN"));
    let mut model = J::obj(vec![
        ("format", J::s(FORMAT)),
        ("id", J::s(mid)),
        ("source", source(text, level, version)),
        ("constants", constants.json()),
        ("discrete", discrete.json()),
        ("states", J::Arr(states.iter().map(|(id, v)| J::obj(vec![("id", J::s(id)), ("initial", clean(*v))])).collect())),
        ("assignments", J::Arr(assignments)),
        ("initial_assignments", J::Arr(initial_assignments)),
        ("reactions", J::Arr(reactions)),
        ("rate_rules", J::Arr(rate_rules)),
        ("events", J::Arr(events)),
        ("observables", J::Arr(vec![])),
        ("breakpoints", J::Arr(found.into_iter().map(J::Float).collect())),
    ]);
    if !algebraic.is_empty() {
        let rules = determined.iter().zip(&algebraic).map(|(t, (_, e))| J::obj(vec![("target", J::s(t)), ("math", e.clone())]));
        model.set("algebraic_rules", J::Arr(rules.collect()));
    }
    let rest = crate::steady::restore(&mut model, m)?;
    validate(&model).map_err(|e| match e {
        // a 0-dimensional compartment (Level 2) has no size; name that, not the missing value it leaves. Level 3's
        // messages stay as they are (the reader's Level 3 output is fixed).
        Error::Unsupported { feature, at } if feature == NO_VALUE && zero_dim.contains(at.as_str()) => {
            unsupported("compartment with spatialDimensions 0 (no size)", &at)
        }
        Error::Invalid(message) => unreadable_symbol(message, m),
        e => e,
    })?;
    Ok(Read { model, compartments, from_size: derived, rest })
}
