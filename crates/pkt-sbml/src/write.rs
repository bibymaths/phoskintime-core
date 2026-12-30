//! `phoskintime-core-model/1` -> SBML core, the inverse of the reader. The default target is Level 3 Version 2
//! ([`to_sbml_document`]); [`to_sbml_level`] takes any level and version and refuses, by name, what that target
//! cannot say ([`crate::Error::Unsupported`]): Level 1 has no events, initial assignments, model time, comparisons
//! or function definitions; Level 2 has no `min` / `max` and, in version 1, no initial assignments; its events are
//! persistent and do not fire at the start. Lower targets may reorder what does not change the mathematics
//! (assignment rules into evaluation order, reactants before products). What follows describes Level 3 Version 2,
//! the inverse of the reader: [`crate::from_sbml`] of
//! the written text gives the same document in everything SBML holds. A document the writer cannot express that way
//! is an error, never an approximation (every result is read back before it is returned, then validated: see
//! [`Written::warnings`]).
//!
//! SBML has no place for `source`, `observables`, `state_order` and breakpoints that the math does
//! not imply. They are not written (no annotation): [`Written::left_out`] names the ones the model had otherwise
//! than the reader derives them from the written text (`source`: that text's hash, level and version; no
//! observables; the breakpoints of the math; no `state_order`).
//!
//! A `steady_state` start is written as the rest state the core computes, in the initial values, and recorded in an
//! annotation the reader restores it from (docs/SBML_STEADY_STATE.md); without an accepted rest state the model is
//! refused.
//!
//! What the document does not record is chosen here:
//!
//! - states are species in amounts (`hasOnlySubstanceUnits="true"`), so a symbol means the state's value and a
//!   stoichiometry coefficient is written as it is; the compartment is the first constant (the reader lists
//!   compartments first). If every state has a rate rule and no reaction changes one, they are parameters and
//!   there is no compartment;
//! - the other constants, the discrete variables and the targets of assignment rules are parameters;
//! - `+` or `*` whose first argument is the same operator (the reader would merge them) is written as a call of
//!   a function definition, which the reader inlines without merging.
//!
//! Without [`Metadata`] no units are written. A document at Level 1 or 2 gives a species the built-in unit substance, so a variable that
//! only a rate rule changes, written as a species beside the others, can make a kinetic law or a rule fail the unit
//! rules (Levels 1 to 2 Version 3 count that as an error; no unit definition can repair it, as substance stays mole or item
//! and time stays second). Only then, the states that lead the state list and that no reaction changes are written
//! as parameters, whose units are undeclared (the order of the states reads back unchanged). Numbers are the shortest digits that read back to the same value.

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;

use pkt_model::Model;

use crate::json::{dumps, J};
use crate::mathml::MATHML;
use crate::metadata::DISTRIB_NS;
pub use crate::metadata::{Creator, Element, Metadata, Unit};
use crate::validate::{validate, Issue, Options, Severity};
use crate::{infix, unsupported, Error};

/// The fields SBML has no place for, in the order [`Written::left_out`] lists them.
const NOT_HELD: [&str; 4] = ["source", "observables", "breakpoints", "state_order"];

/// A written model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Written {
    /// The SBML document.
    pub text: String,
    /// The fields of the model that the document does not hold.
    pub left_out: Vec<String>,
    /// What [`validate`](crate::validate::validate) says about the document below an error (all categories).
    pub warnings: Vec<Issue>,
}

/// A model as an SBML Level 3 Version 2 document.
///
/// # Errors
///
/// A model that SBML read by this crate cannot reproduce: see [`to_sbml_document`]; also a number that is not
/// finite (no JSON form of `Model` can hold one).
pub fn to_sbml(model: &Model) -> Result<Written, Error> {
    let finite = |v: &Option<f64>| v.is_none_or(f64::is_finite);
    if !(model.constants.iter().chain(&model.discrete).all(|v| finite(&v.value))
        && model.states.iter().all(|s| finite(&s.initial))
        && model.breakpoints.iter().all(|b| b.is_finite())
        && model.reactions.iter().all(|r| r.stoichiometry.iter().all(|t| t.1.is_finite())))
    {
        return Err(Error::Invalid("a number that is not finite in the model".into()));
    }
    // a non-finite literal in an expression serialises as null, which the writer refuses
    let text = serde_json::to_string(model).map_err(|e| Error::Invalid(e.to_string()))?;
    to_sbml_document(&crate::json::parse(&text).map_err(Error::Invalid)?)
}

/// [`to_sbml`] for the document as the reader gives it ([`crate::from_sbml`]), which can also hold `Infinity`.
///
/// # Errors
///
/// An id that is no SBML `SId`, states that need a compartment in a model without a usable constant, an event
/// assignment to a constant, a written form that does not validate ([`Error::NotValid`]), or any document whose written form reads back differently in a field SBML holds (for example `+` of one
/// argument, a zero or repeated stoichiometry entry, an unknown symbol).
pub fn to_sbml_document(doc: &J) -> Result<Written, Error> {
    write_at(doc, DEFAULT, None, None)
}

/// The document at `target`. If it breaks only unit rules, it is written again with the leading rule-only states as
/// parameters (see the module); the first refusal stands if that does not validate either.
fn write_at(doc: &J, target: (u8, u8), rest: Option<&[f64]>, meta: Option<&Metadata>) -> Result<Written, Error> {
    let steady = crate::steady::split(doc, rest)?;
    let (body, annotation) = steady.as_ref().map_or((doc, ""), |(body, a)| (body, a.as_str()));
    let attempt = |rule_parameters: bool| -> Result<Written, Error> {
        let mut writer = Writer::new(body, target)?;
        writer.rule_parameters = rule_parameters;
        writer.annotation = annotation;
        writer.meta = meta;
        let text = if target.0 == 1 { writer.write_level1()? } else { writer.write()? };
        read_back(doc, text, target != DEFAULT)
    };
    match attempt(false) {
        Err(Error::NotValid { issues }) if only_units(&issues) => attempt(true).map_err(|_| Error::NotValid { issues }),
        other => other,
    }
}

/// Whether every error is one of the unit consistency rules (105xx).
fn only_units(issues: &[Issue]) -> bool {
    issues.iter().filter(|i| i.severity >= Severity::Error).all(|i| (10500..10600).contains(&i.id))
}

/// The default target of the writer.
const DEFAULT: (u8, u8) = (3, 2);

/// Every level and version the writer (and the reader) knows.
pub const TARGETS: [(u8, u8); 9] = [(1, 1), (1, 2), (2, 1), (2, 2), (2, 3), (2, 4), (2, 5), (3, 1), (3, 2)];

/// [`to_sbml_document`] for a chosen level and version; Level 3 Version 2 gives the same text.
///
/// # Errors
///
/// As [`to_sbml_document`]; [`Error::Unsupported`] naming what the target cannot express; a level and version
/// that does not exist.
pub fn to_sbml_level(doc: &J, level: u8, version: u8) -> Result<Written, Error> {
    level_at(doc, level, version, None)
}

/// [`to_sbml_level`] for a model with a `steady_state` start: `rest` is its rest state, one value per state in the
/// order of the model's states (`pktcore::rest_state` of the `phoskintime-core` crate computes it). This crate computes none, so
/// [`to_sbml_document`] and [`to_sbml_level`] refuse such a model. `rest` is not used for any other model.
///
/// # Errors
///
/// As [`to_sbml_level`]; a `rest` that is not one finite value per state.
pub fn to_sbml_at_rest(doc: &J, level: u8, version: u8, rest: &[f64]) -> Result<Written, Error> {
    level_at(doc, level, version, Some(rest))
}

pub(crate) fn level_at(doc: &J, level: u8, version: u8, rest: Option<&[f64]>) -> Result<Written, Error> {
    let target = (level, version);
    if !TARGETS.contains(&target) {
        return Err(unsupported(&format!("SBML level {level} version {version}"), ""));
    }
    write_at(doc, target, rest, None)
}

/// [`to_sbml_level`] (with [`to_sbml_at_rest`]'s `rest`) with `meta` written into the document: units, names, SBO
/// terms, notes, annotations, history and distributions (see [`Metadata`]). The result is read back and validated as
/// the others are.
///
/// # Errors
///
/// As [`to_sbml_at_rest`]; [`Error::Unsupported`] for a level below 3; an element of `meta` that the document does not
/// have, or a distribution of something other than a parameter.
pub fn to_sbml_with(doc: &J, level: u8, version: u8, rest: Option<&[f64]>, meta: &Metadata) -> Result<Written, Error> {
    if !TARGETS.contains(&(level, version)) {
        return Err(unsupported(&format!("SBML level {level} version {version}"), ""));
    }
    if level != 3 {
        return Err(unsupported(&format!("metadata in SBML Level {level} Version {version}"), ""));
    }
    write_at(doc, (level, version), rest, Some(meta))
}

/// The written text, if it reads back as `doc` in every field SBML holds. `any_order`: assignment rules and a
/// reaction's stoichiometry entries are compared by their ids.
fn read_back(doc: &J, text: String, any_order: bool) -> Result<Written, Error> {
    let back = crate::from_sbml(&text)?;
    let (mut a, mut b) = (canonical(doc), canonical(&back));
    if any_order {
        sort_unordered(&mut a);
        sort_unordered(&mut b);
    }
    let (J::Obj(x), J::Obj(y)) = (&a, &b) else { return Err(invalid("not an object")) };
    for (k, _) in x.iter().chain(y) {
        if !NOT_HELD.contains(&k.as_str()) && a.get(k).map(dumps) != b.get(k).map(dumps) {
            return Err(invalid(&format!("'{k}' cannot be written in SBML so that it reads back the same")));
        }
    }
    let left_out = NOT_HELD.iter().filter(|k| a.get(k).map(dumps) != b.get(k).map(dumps)).map(|k| k.to_string()).collect();
    // ACCEPTANCE X3: the writer validates its output and refuses it on any error. Not an option.
    let warnings = validate(&text, &Options::default());
    if warnings.iter().any(|i| i.severity >= Severity::Error) {
        return Err(Error::NotValid { issues: warnings });
    }
    Ok(Written { text, left_out, warnings })
}

/// Orders what has no meaning: assignment rules by target, each reaction's stoichiometry by species.
fn sort_unordered(model: &mut J) {
    if let Some(a) = model.get_mut("assignments").and_then(J::as_arr_mut) {
        a.sort_by_key(|x| x.get("target").map(dumps));
    }
    for r in model.get_mut("reactions").and_then(J::as_arr_mut).into_iter().flatten() {
        if let Some(t) = r.get_mut("stoichiometry").and_then(J::as_arr_mut) {
            t.sort_by_key(dumps);
        }
    }
}

/// The assignment rules in an order that evaluates each after those it reads (Level 1 and Level 2 Version 1 take
/// them in document order); rules already in order stay.
fn evaluation_order(rules: &[J]) -> Result<Vec<&J>, Error> {
    let targets: Vec<&str> = rules.iter().map(|r| text_of(r, "target")).collect::<Result<_, _>>()?;
    let (mut out, mut done) = (vec![], vec![false; rules.len()]);
    while out.len() < rules.len() {
        let before = out.len();
        for (i, r) in rules.iter().enumerate() {
            let mut read = vec![];
            symbols(field(r, "math")?, &mut read);
            if !done[i] && read.iter().all(|s| targets.iter().position(|t| t == s).is_none_or(|k| done[k])) {
                done[i] = true;
                out.push(r);
            }
        }
        if out.len() == before {
            return Err(invalid("a cycle of assignment rules"));
        }
    }
    Ok(out)
}

/// Whether an expression is Boolean (`Some(true)`) or numeric; `None` if it mixes them.
fn is_boolean(e: &J) -> Option<bool> {
    let Some(v) = e.as_arr() else { return Some(matches!(e.as_str(), Some("true" | "false"))) };
    let x = &v[1..];
    let all = |args: &[J], boolean: bool| args.iter().all(|a| is_boolean(a) == Some(boolean));
    match v.first().and_then(J::as_str)? {
        "and" | "or" | "xor" | "not" => all(x, true).then_some(true),
        "lt" | "leq" | "gt" | "geq" => all(x, false).then_some(true),
        "eq" | "neq" => {
            let first = is_boolean(x.first()?)?;
            all(x, first).then_some(true)
        }
        // [value, condition, value, condition, ..., otherwise?]
        "piecewise" => {
            let kind = is_boolean(x.first()?)?;
            x.iter()
                .enumerate()
                .all(|(i, a)| is_boolean(a) == Some(if i % 2 == 1 { true } else { kind }))
                .then_some(kind)
        }
        _ => all(x, false).then_some(false),
    }
}

fn invalid(m: &str) -> Error {
    Error::Invalid(format!("SBML writer: {m}"))
}

/// Keys sorted, optional fields that are null dropped.
fn canonical(j: &J) -> J {
    match j {
        J::Obj(kv) => {
            let optional = ["state_order", "steady_state", "transformation", "noise", "distribution"];
            let sorted: BTreeMap<&str, &J> = kv
                .iter()
                .filter(|(k, v)| !(*v == J::Null && optional.contains(&k.as_str())))
                .map(|(k, v)| (k.as_str(), v))
                .collect();
            J::Obj(sorted.into_iter().map(|(k, v)| (k.to_string(), canonical(v))).collect())
        }
        J::Arr(v) => J::Arr(v.iter().map(canonical).collect()),
        other => other.clone(),
    }
}

fn list<'a>(o: &'a J, k: &str) -> Result<&'a [J], Error> {
    o.get(k).and_then(J::as_arr).map(Vec::as_slice).ok_or_else(|| invalid(&format!("no list '{k}'")))
}

/// [`list`], empty where the document has none (an optional list of the format).
fn algebraic_or<'a>(o: &'a J, k: &str) -> Result<&'a [J], Error> {
    if k == "algebraic_rules" && o.get(k).is_none() {
        return Ok(&[]);
    }
    list(o, k)
}

fn text_of<'a>(o: &'a J, k: &str) -> Result<&'a str, Error> {
    o.get(k).and_then(J::as_str).ok_or_else(|| invalid(&format!("no string '{k}'")))
}

fn field<'a>(o: &'a J, k: &str) -> Result<&'a J, Error> {
    o.get(k).ok_or_else(|| invalid(&format!("no field '{k}'")))
}

fn flag(o: &J, k: &str) -> Result<bool, Error> {
    match o.get(k) {
        Some(J::Bool(b)) => Ok(*b),
        _ => Err(invalid(&format!("no boolean '{k}'"))),
    }
}

/// An SBML `SId`.
pub(crate) fn sid(s: &str) -> Result<&str, Error> {
    let mut c = s.chars();
    let ok = c.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_') && c.all(|c| c.is_ascii_alphanumeric() || c == '_');
    if ok {
        Ok(s)
    } else {
        Err(invalid(&format!("{s:?} is no SBML id")))
    }
}

/// An XML Schema double: the shortest round-trip digits.
pub(crate) fn double(x: f64) -> String {
    if x.is_nan() {
        "NaN".into()
    } else if x.is_infinite() {
        if x > 0.0 { "INF" } else { "-INF" }.into()
    } else {
        format!("{x:?}")
    }
}

/// ` name="value"` for a value that is set (null: the attribute is left out).
fn optional(out: &mut String, name: &str, v: &J) -> Result<(), Error> {
    match v {
        J::Null => Ok(()),
        v => {
            let x = v.as_f64().ok_or_else(|| invalid(&format!("'{name}' is no number")))?;
            let _ = write!(out, " {name}=\"{}\"", double(x));
            Ok(())
        }
    }
}

fn list_of(out: &mut String, name: &str, items: &str) {
    if !items.is_empty() {
        let _ = write!(out, "<{name}>\n{items}</{name}>\n");
    }
}

/// Ends an element whose start tag is open: `/>`, or with the notes, annotation and `body` as its content.
fn close(out: &mut String, tag: &str, extra: Extra, body: &str) {
    out.push_str(&extra.attributes);
    if extra.head.is_empty() && body.is_empty() {
        out.push_str("/>\n");
    } else {
        let _ = write!(out, ">\n{}{body}</{tag}>\n", extra.head);
    }
}

/// An expression as a MathML `<math>` element (one the reader made: no nested left operand of its own operator).
pub(crate) fn mathml(e: &J) -> Result<String, Error> {
    let mut w = Writer { doc: &J::Null, target: DEFAULT, ids: HashSet::new(), functions: BTreeMap::new(), rule_parameters: false, annotation: "", meta: None };
    let mut out = String::new();
    w.math(e, &mut out)?;
    Ok(out)
}

struct Writer<'a> {
    doc: &'a J,
    /// level and version
    target: (u8, u8),
    ids: HashSet<String>,
    /// (operator, arguments) -> the function definition that keeps a nested left operand apart
    functions: BTreeMap<(String, usize), String>,
    /// write the leading states that only rate rules change as parameters
    rule_parameters: bool,
    /// the model's `<annotation>` element, or nothing
    annotation: &'a str,
    /// what the model does not record; `None` writes the document as ever
    meta: Option<&'a Metadata>,
}

/// What [`Metadata`] adds to one element.
#[derive(Default)]
struct Extra {
    /// attributes of the start tag
    attributes: String,
    /// the element's first children: notes and annotation
    head: String,
}

impl<'a> Writer<'a> {
    fn new(doc: &'a J, target: (u8, u8)) -> Result<Writer<'a>, Error> {
        if doc.get("format") != Some(&J::s(crate::FORMAT)) {
            return Err(invalid(&format!("not a {} document", crate::FORMAT)));
        }
        let mut ids = HashSet::new();
        for (l, k) in [("constants", "id"), ("discrete", "id"), ("states", "id"), ("assignments", "target"), ("reactions", "id"), ("events", "id")] {
            for x in list(doc, l)? {
                ids.insert(text_of(x, k)?.to_string());
            }
        }
        Ok(Writer { doc, target, ids, functions: BTreeMap::new(), rule_parameters: false, annotation: "", meta: None })
    }

    /// What the metadata adds to the element `id`.
    fn extra(&self, id: &str) -> Extra {
        let Some(e) = self.meta.and_then(|m| m.elements.get(id)) else { return Extra::default() };
        let metaid = format!("pkt_meta_{id}");
        let mut head = e.notes_xml();
        let rdf = e.rdf(&metaid, None);
        if !rdf.is_empty() {
            let _ = write!(head, "<annotation>\n{rdf}</annotation>\n");
        }
        Extra { attributes: e.attributes(&metaid, false), head }
    }

    fn element(&self, id: &str) -> Option<&Element> {
        self.meta.and_then(|m| m.elements.get(id))
    }

    /// The unit attribute `name` of the element `id`, if the metadata gives one.
    fn units(&self, name: &str, id: &str) -> String {
        self.element(id).and_then(|e| e.units.as_ref()).map_or(String::new(), |u| format!(" {name}=\"{u}\""))
    }

    /// An error if the metadata names what the document does not have.
    fn known(&self, written: &HashSet<&str>, parameters: &HashSet<&str>) -> Result<(), Error> {
        for (id, e) in self.meta.iter().flat_map(|m| &m.elements) {
            if !written.contains(id.as_str()) {
                return Err(invalid(&format!("metadata of '{id}', which the document does not have")));
            }
            if e.distribution.is_some() && !parameters.contains(id.as_str()) {
                return Err(invalid(&format!("a distribution of '{id}', which is no parameter")));
            }
        }
        Ok(())
    }

    /// How many states at the head of the list are written as parameters: the leading ones that a rate rule sets and
    /// no reaction changes, if asked for. Only leading ones keep the order: the reader lists such parameters before
    /// the species.
    fn leading_rule_states(&self) -> Result<usize, Error> {
        if !self.rule_parameters {
            return Ok(0);
        }
        let mut ruled = HashSet::new();
        for r in list(self.doc, "rate_rules")? {
            ruled.insert(text_of(r, "target")?);
        }
        let mut changed = HashSet::new();
        for r in list(self.doc, "reactions")? {
            for t in list(r, "stoichiometry")? {
                changed.insert(t.as_arr().and_then(|t| t.first()).and_then(J::as_str).ok_or_else(|| invalid("bad stoichiometry"))?);
            }
        }
        let mut n = 0;
        for s in list(self.doc, "states")? {
            let id = text_of(s, "id")?;
            if !ruled.contains(id) || changed.contains(id) {
                break;
            }
            n += 1;
        }
        Ok(n)
    }

    /// The function definition of `op` over `n` arguments, under an id the model does not use.
    fn function(&mut self, op: &str, n: usize) -> String {
        let ids = &self.ids;
        self.functions
            .entry((op.to_string(), n))
            .or_insert_with(|| {
                let mut name = format!("pkt_{}_{n}", if op == "+" { "sum" } else { "product" });
                while ids.contains(&name) {
                    name.push('_');
                }
                name
            })
            .clone()
    }

    fn expr(&mut self, e: &J, out: &mut String) -> Result<(), Error> {
        match e {
            J::Float(_) | J::Int(_) => {
                let x = e.as_f64().expect("a number");
                if x.is_nan() {
                    out.push_str("<notanumber/>");
                } else if x == f64::INFINITY {
                    out.push_str("<infinity/>");
                } else if x.is_infinite() {
                    out.push_str("<cn>-INF</cn>");
                } else {
                    // positional: `<cn>` of type real has no exponent, and e-notation is not exact
                    let _ = write!(out, "<cn>{x}</cn>");
                }
            }
            J::Str(s) if s == "time" => {
                out.push_str("<csymbol encoding=\"text\" definitionURL=\"http://www.sbml.org/sbml/symbols/time\">time</csymbol>");
            }
            J::Str(s) => {
                let _ = write!(out, "<ci>{}</ci>", sid(s)?);
            }
            J::Arr(v) => {
                let op = v.first().and_then(J::as_str).ok_or_else(|| invalid("operator must be a string"))?;
                let args = &v[1..];
                if matches!(op, "min" | "max") && self.target != DEFAULT {
                    return Err(unsupported(&format!("MathML <{op}> (Level 3 Version 2)"), ""));
                }
                if op == "piecewise" {
                    out.push_str("<piecewise>");
                    for piece in args.chunks(2) {
                        let tag = if piece.len() == 2 { "piece" } else { "otherwise" };
                        let _ = write!(out, "<{tag}>");
                        for a in piece {
                            self.expr(a, out)?;
                        }
                        let _ = write!(out, "</{tag}>");
                    }
                    out.push_str("</piecewise>");
                    return Ok(());
                }
                let nested = matches!(op, "+" | "*")
                    && args.first().and_then(J::as_arr).and_then(|a| a.first()).and_then(J::as_str) == Some(op);
                out.push_str("<apply>");
                if op == "delay" {
                    out.push_str("<csymbol encoding=\"text\" definitionURL=\"http://www.sbml.org/sbml/symbols/delay\">delay</csymbol>");
                } else if nested {
                    let name = self.function(op, args.len());
                    let _ = write!(out, "<ci>{name}</ci>");
                } else {
                    let head = match op {
                        "+" => "plus",
                        "*" => "times",
                        "-" | "neg" => "minus",
                        "/" => "divide",
                        "pow" => "power",
                        "sqrt" => "root",
                        "log10" => "log",
                        "ceil" => "ceiling",
                        "asin" => "arcsin",
                        "acos" => "arccos",
                        "atan" => "arctan",
                        "factorial" => "factorial",
                        "exp" | "ln" | "abs" | "floor" | "sin" | "cos" | "tan" | "sinh" | "cosh" | "tanh" | "min" | "max"
                        | "lt" | "leq" | "gt" | "geq" | "eq" | "neq" | "and" | "or" | "xor" | "not" => op,
                        other => return Err(invalid(&format!("unknown operator {other:?}"))),
                    };
                    let _ = write!(out, "<{head}/>");
                }
                for a in args {
                    self.expr(a, out)?;
                }
                out.push_str("</apply>");
            }
            _ => return Err(invalid("an expression that is no number, symbol or operator")),
        }
        Ok(())
    }

    /// An error naming what the target (not the default) cannot say and [`Writer::expr`] does not see.
    fn expressible(&self) -> Result<(), Error> {
        let (level, version) = self.target;
        let no = |what: &str, at: &str| Err(unsupported(&format!("{what} in SBML Level {level} Version {version}"), at));
        if self.target == (2, 1) && !list(self.doc, "initial_assignments")?.is_empty() {
            return no("initial assignments", "");
        }
        // before Level 3 Version 2 a reaction has a reactant or a product
        for r in list(self.doc, "reactions")? {
            if list(r, "stoichiometry")?.is_empty() {
                return no("a reaction that changes no species", text_of(r, "id")?);
            }
        }
        // Level 2 Versions 2-5 and Level 3 Version 1 keep Booleans and numbers apart
        if level > 1 && self.target != (2, 1) {
            self.typed()?;
        }
        for ev in list(self.doc, "events")? {
            let id = text_of(ev, "id")?;
            if level == 1 {
                return no("events", id);
            }
            if level == 2 && ev.get("priority").is_some() {
                return no("an event's priority", id);
            }
            if level == 2 {
                if !flag(ev, "persistent")? {
                    return no("a non-persistent event trigger", id);
                }
                if !flag(ev, "initial_value")? {
                    return no("an event trigger that may fire at the start", id);
                }
                if version < 4 && !flag(ev, "use_values_from_trigger_time")? {
                    return no("event values from the time of execution", id);
                }
                if list(ev, "assignments")?.is_empty() {
                    return no("an event without assignments", id);
                }
            }
        }
        Ok(())
    }

    /// An error if a Boolean stands where a number is needed or the reverse.
    fn typed(&self) -> Result<(), Error> {
        let (level, version) = self.target;
        let check = |e: &J, boolean: bool, at: &str| {
            if is_boolean(e) == Some(boolean) {
                Ok(())
            } else {
                Err(unsupported(&format!("Boolean and numeric values mixed in SBML Level {level} Version {version}"), at))
            }
        };
        let doc = self.doc;
        for (l, math, at) in [("assignments", "math", "target"), ("rate_rules", "math", "target"), ("algebraic_rules", "math", "target"), ("initial_assignments", "math", "target"), ("reactions", "rate", "id")] {
            for x in algebraic_or(doc, l)? {
                check(field(x, math)?, false, text_of(x, at)?)?;
            }
        }
        for ev in list(doc, "events")? {
            let id = text_of(ev, "id")?;
            check(field(ev, "trigger")?, true, id)?;
            for k in ["delay", "priority"] {
                if let Some(x) = ev.get(k) {
                    check(x, false, id)?;
                }
            }
            for a in list(ev, "assignments")? {
                check(field(a, "math")?, false, id)?;
            }
        }
        Ok(())
    }

    /// The Level 1 document: states are species in concentrations (a species symbol means its concentration) in the
    /// compartment that is the first constant, with stoichiometry coefficients as ratios of integers.
    fn write_level1(self) -> Result<String, Error> {
        let (doc, version) = (self.doc, self.target.1);
        let no = |what: &str, at: &str| unsupported(&format!("{what} in SBML Level 1 Version {version}"), at);
        self.expressible()?;
        for (l, what) in [("initial_assignments", "initial assignments"), ("discrete", "variables changed only by events")] {
            if !list(doc, l)?.is_empty() {
                return Err(no(what, ""));
            }
        }
        let reserved: HashSet<&str> = infix::RESERVED.split_whitespace().collect();
        let name = |s: &'a str| -> Result<&'a str, Error> {
            if reserved.contains(s) {
                Err(no(&format!("the reserved name '{s}'"), s))
            } else {
                sid(s)
            }
        };
        let (constants, states) = (list(doc, "constants")?, list(doc, "states")?);
        let (rate_rules, reactions) = (list(doc, "rate_rules")?, list(doc, "reactions")?);
        if !algebraic_or(doc, "algebraic_rules")?.is_empty() {
            return Err(no("algebraic rules", ""));
        }
        let mut ruled = HashSet::new();
        for r in rate_rules {
            ruled.insert(text_of(r, "target")?);
        }
        let mut as_species = !reactions.is_empty();
        for s in states {
            as_species |= !ruled.contains(text_of(s, "id")?);
        }
        if version == 1 && (states.is_empty() || reactions.is_empty()) {
            return Err(no("a model without compartment, species and reaction", ""));
        }
        let spelling = if version == 1 { "specie" } else { "species" };
        let head = self.leading_rule_states()?;
        // Level 1 requires a compartment: the first constant, which is one in a model with species
        let (compartment, constants) = constants
            .split_first()
            .filter(|(c, _)| c.get("value").and_then(J::as_f64).is_some_and(|v| v.is_finite() && v > 0.0))
            .ok_or_else(|| no("a model without a compartment", ""))?;
        // states that only rules set are species if their initial amounts are exact, else parameters
        if !as_species {
            let volume = compartment.get("value").and_then(J::as_f64).unwrap_or(1.0);
            as_species = states.iter().all(|s| s.get("initial").and_then(J::as_f64).is_some_and(|x| ((x * volume) / volume).to_bits() == x.to_bits()));
        }
        let mut compartments = String::new();
        let mut species = String::new();
        let mut species_ids = HashSet::new();
        let (as_parameters, as_species_states) = states.split_at(head);
        let id = name(text_of(compartment, "id")?)?;
        let volume = field(compartment, "value")?.as_f64().ok_or_else(|| invalid("a compartment without value"))?;
        let _ = writeln!(compartments, "<compartment name=\"{id}\" volume=\"{}\"/>", double(volume));
        if as_species {
            for s in as_species_states {
                let sp = name(text_of(s, "id")?)?;
                species_ids.insert(sp);
                let x = field(s, "initial")?.as_f64().ok_or_else(|| no("a species without initial amount", sp))?;
                let amount = x * volume;
                if (amount / volume).to_bits() != x.to_bits() {
                    return Err(no("an initial concentration that no initialAmount gives exactly", sp));
                }
                let _ = writeln!(species, "<{spelling} name=\"{sp}\" compartment=\"{id}\" initialAmount=\"{}\"/>", double(amount));
            }
        }
        let assignments = evaluation_order(list(doc, "assignments")?)?;
        let mut parameters = String::new();
        let mut parameter = |id: &'a str, value: Option<&J>| -> Result<(), Error> {
            let _ = write!(parameters, "<parameter name=\"{}\"", name(id)?);
            match value.map(J::as_f64) {
                Some(Some(x)) => {
                    let _ = write!(parameters, " value=\"{}\"", double(x));
                }
                // version 1 requires a value; that of a variable a scalar rule sets (`None`) is not read
                None if version == 1 => parameters.push_str(" value=\"0\""),
                Some(None) if version == 1 => return Err(no("a parameter without value", id)),
                _ => {}
            }
            parameters.push_str("/>\n");
            Ok(())
        };
        for c in constants {
            parameter(text_of(c, "id")?, Some(field(c, "value")?))?;
        }
        for s in if as_species { as_parameters } else { states } {
            parameter(text_of(s, "id")?, Some(field(s, "initial")?))?;
        }
        for a in &assignments {
            parameter(text_of(a, "target")?, None)?;
        }

        let mut rules = String::new();
        for (l, rate) in [(assignments, ""), (rate_rules.iter().collect(), " type=\"rate\"")] {
            for a in l {
                let target = name(text_of(a, "target")?)?;
                let f = infix::print(field(a, "math")?)?;
                if species_ids.contains(target) {
                    let _ = writeln!(rules, "<{spelling}ConcentrationRule {spelling}=\"{target}\" formula=\"{f}\"{rate}/>");
                } else {
                    let _ = writeln!(rules, "<parameterRule name=\"{target}\" formula=\"{f}\"{rate}/>");
                }
            }
        }

        // the reader's coefficient is (stoichiometry / denominator) * (1 / volume)
        let scale = 1.0 / volume;
        let ratio = |c: f64| -> Option<(u32, u32)> {
            (1..=1000u32).chain([10_000, 100_000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000]).find_map(|d| {
                let s = (c * volume * f64::from(d)).round();
                let ok = s >= 1.0 && s <= f64::from(u32::MAX) && (s / f64::from(d) * scale).to_bits() == c.to_bits();
                ok.then_some((s as u32, d))
            })
        };
        let mut written = String::new();
        for r in reactions {
            let rid = name(text_of(r, "id")?)?;
            let _ = writeln!(written, "<reaction name=\"{rid}\" reversible=\"false\">");
            let (mut reactants, mut products) = (String::new(), String::new());
            for t in list(r, "stoichiometry")? {
                let (sp, c) = match t.as_arr().map(Vec::as_slice) {
                    Some([sp, c]) => sp.as_str().zip(c.as_f64()),
                    _ => None,
                }
                .ok_or_else(|| invalid("bad stoichiometry"))?;
                let (s, d) = ratio(c.abs()).ok_or_else(|| no("a stoichiometry that is no ratio of integers", rid))?;
                let into = if c < 0.0 { &mut reactants } else { &mut products };
                let _ = write!(into, "<{spelling}Reference {spelling}=\"{}\"", name(sp)?);
                if s != 1 {
                    let _ = write!(into, " stoichiometry=\"{s}\"");
                }
                if d != 1 {
                    let _ = write!(into, " denominator=\"{d}\"");
                }
                into.push_str("/>\n");
            }
            list_of(&mut written, "listOfReactants", &reactants);
            list_of(&mut written, "listOfProducts", &products);
            let _ = writeln!(written, "<kineticLaw formula=\"{}\"/>\n</reaction>", infix::print(field(r, "rate")?)?);
        }

        let mut out = format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<sbml xmlns=\"{}\" level=\"1\" version=\"{version}\">\n<model",
            crate::l1::NAMESPACE
        );
        let id = text_of(doc, "id")?;
        if id != "model" {
            let _ = write!(out, " name=\"{}\"", sid(id)?);
        }
        out.push_str(">\n");
        out.push_str(self.annotation);
        list_of(&mut out, "listOfCompartments", &compartments);
        list_of(&mut out, "listOfSpecies", &species);
        list_of(&mut out, "listOfParameters", &parameters);
        list_of(&mut out, "listOfRules", &rules);
        list_of(&mut out, "listOfReactions", &written);
        out.push_str("</model>\n</sbml>\n");
        Ok(out)
    }

    fn math(&mut self, e: &J, out: &mut String) -> Result<(), Error> {
        let _ = write!(out, "<math xmlns=\"{MATHML}\">");
        self.expr(e, out)?;
        out.push_str("</math>");
        Ok(())
    }

    fn write(mut self) -> Result<String, Error> {
        let doc = self.doc;
        let (level, version) = self.target;
        let l3 = level == 3;
        if self.target != DEFAULT {
            self.expressible()?;
        }
        let constants = list(doc, "constants")?;
        let states = list(doc, "states")?;
        let rate_rules = list(doc, "rate_rules")?;
        let reactions = list(doc, "reactions")?;

        let mut ruled = HashSet::new();
        for r in rate_rules {
            ruled.insert(text_of(r, "target")?);
        }
        let mut changed = HashSet::new();
        for r in reactions {
            for t in list(r, "stoichiometry")? {
                changed.insert(t.as_arr().and_then(|t| t.first()).and_then(J::as_str).ok_or_else(|| invalid("bad stoichiometry"))?);
            }
        }
        let mut event_targets = HashSet::new();
        for ev in list(doc, "events")? {
            for a in list(ev, "assignments")? {
                event_targets.insert(text_of(a, "target")?);
            }
        }
        for c in constants {
            if event_targets.contains(text_of(c, "id")?) {
                return Err(invalid(&format!("an event assigns the constant '{}'", text_of(c, "id")?)));
            }
        }

        // a state an algebraic rule determines is not one a species must hold
        let algebraic = algebraic_or(doc, "algebraic_rules")?;
        let mut by_rule = HashSet::new();
        for r in algebraic {
            by_rule.insert(text_of(r, "target")?);
        }
        let mut as_species = false;
        for s in states {
            let id = text_of(s, "id")?;
            as_species |= !(ruled.contains(id) || by_rule.contains(id)) || changed.contains(id);
        }
        let head = self.leading_rule_states()?;
        as_species &= head < states.len();
        let (as_parameters, as_species_states) = states.split_at(head);
        let (compartment, constants) = if as_species {
            match constants.split_first() {
                Some((first, rest)) => (Some(first), rest),
                None => (None, constants),
            }
        } else {
            (None, constants)
        };
        // species need a compartment: with no constant to be it, one without a size, which nothing reads and the
        // reader leaves out
        let spare = (as_species && compartment.is_none()).then(|| {
            let mut id = "pkt_compartment".to_string();
            while self.ids.contains(id.as_str()) {
                id.push('_');
            }
            id
        });

        let mut compartments = String::new();
        let mut species = String::new();
        let mut parameters = String::new();
        let mut species_ids = HashSet::new();
        // the ids the metadata may name
        let mut written_ids = HashSet::new();
        let mut parameter_ids = HashSet::new();
        let cid = if let Some(c) = compartment {
            let id = sid(text_of(c, "id")?)?;
            written_ids.insert(id);
            let _ = write!(compartments, "<compartment id=\"{id}\"");
            optional(&mut compartments, "size", field(c, "value")?)?;
            compartments.push_str(&self.units("units", id));
            compartments.push_str(" constant=\"true\"");
            close(&mut compartments, "compartment", self.extra(id), "");
            Some(id)
        } else if let Some(id) = &spare {
            let _ = write!(compartments, "<compartment id=\"{id}\" constant=\"true\"/>");
            Some(id.as_str())
        } else {
            None
        };
        if let Some(cid) = cid {
            for s in as_species_states {
                let id = sid(text_of(s, "id")?)?;
                species_ids.insert(id);
                written_ids.insert(id);
                let _ = write!(species, "<species id=\"{id}\" compartment=\"{cid}\"");
                optional(&mut species, "initialAmount", field(s, "initial")?)?;
                species.push_str(&self.units("substanceUnits", id));
                species.push_str(" hasOnlySubstanceUnits=\"true\" boundaryCondition=\"false\" constant=\"false\"");
                close(&mut species, "species", self.extra(id), "");
            }
        }
        let mut parameter = |id: &'a str, value: &J, constant: bool| -> Result<(), Error> {
            parameter_ids.insert(sid(id)?);
            let _ = write!(parameters, "<parameter id=\"{id}\"");
            optional(&mut parameters, "value", value)?;
            parameters.push_str(&self.units("units", id));
            let _ = write!(parameters, " constant=\"{constant}\"");
            let uncertainty = self.element(id).map_or(String::new(), |e| e.uncertainty_xml(version));
            close(&mut parameters, "parameter", self.extra(id), &uncertainty);
            Ok(())
        };
        for c in constants {
            parameter(text_of(c, "id")?, field(c, "value")?, true)?;
        }
        for d in list(doc, "discrete")? {
            parameter(text_of(d, "id")?, field(d, "value")?, false)?;
        }
        for s in if as_species { as_parameters } else { states } {
            parameter(text_of(s, "id")?, field(s, "initial")?, false)?;
        }
        for a in list(doc, "assignments")? {
            parameter(text_of(a, "target")?, &J::Null, false)?;
        }

        let mut initial = String::new();
        for a in list(doc, "initial_assignments")? {
            let _ = write!(initial, "<initialAssignment symbol=\"{}\">", sid(text_of(a, "target")?)?);
            self.math(field(a, "math")?, &mut initial)?;
            initial.push_str("</initialAssignment>\n");
        }
        let mut rules = String::new();
        let assignments =
            if self.target == (2, 1) { evaluation_order(list(doc, "assignments")?)? } else { list(doc, "assignments")?.iter().collect() };
        for (l, tag) in [(assignments, "assignmentRule"), (rate_rules.iter().collect(), "rateRule")] {
            for a in l {
                let _ = write!(rules, "<{tag} variable=\"{}\">", sid(text_of(a, "target")?)?);
                self.math(field(a, "math")?, &mut rules)?;
                let _ = writeln!(rules, "</{tag}>");
            }
        }
        // (the species of this document hold amounts, constant="false" and no reaction on them, so a reader can
        // determine them by the rule again)
        for a in algebraic {
            rules.push_str("<algebraicRule>");
            self.math(field(a, "math")?, &mut rules)?;
            rules.push_str("</algebraicRule>");
        }

        let mut written = String::new();
        for r in reactions {
            // Level 3 Version 1 requires `fast`
            let fast = if self.target == (3, 1) { " fast=\"false\"" } else { "" };
            let rid = sid(text_of(r, "id")?)?;
            written_ids.insert(rid);
            let extra = self.extra(rid);
            let _ = writeln!(written, "<reaction id=\"{rid}\" reversible=\"false\"{fast}{}>", extra.attributes);
            written.push_str(&extra.head);
            // the reader lists reactants first, then products: the leading negative entries are reactants, the
            // rest products (a negative one among them keeps its sign), so the order is kept
            let (mut reactants, mut products) = (String::new(), String::new());
            let mut listed = HashSet::new();
            for t in list(r, "stoichiometry")? {
                let (sp, c) = match t.as_arr().map(Vec::as_slice) {
                    Some([sp, c]) => sp.as_str().zip(c.as_f64()),
                    _ => None,
                }
                .ok_or_else(|| invalid("bad stoichiometry"))?;
                listed.insert(sp);
                let (into, c) = if c < 0.0 && products.is_empty() { (&mut reactants, -c) } else { (&mut products, c) };
                let constant = if l3 { " constant=\"true\"" } else { "" };
                let _ = writeln!(into, "<speciesReference species=\"{}\" stoichiometry=\"{}\"{constant}/>", sid(sp)?, double(c));
            }
            list_of(&mut written, "listOfReactants", &reactants);
            list_of(&mut written, "listOfProducts", &products);
            // the other species the rate reads
            let mut read = vec![];
            symbols(field(r, "rate")?, &mut read);
            let mut modifiers = String::new();
            for s in read {
                if species_ids.contains(s) && listed.insert(s) {
                    let _ = writeln!(modifiers, "<modifierSpeciesReference species=\"{s}\"/>");
                }
            }
            list_of(&mut written, "listOfModifiers", &modifiers);
            written.push_str("<kineticLaw>");
            self.math(field(r, "rate")?, &mut written)?;
            written.push_str("</kineticLaw>\n</reaction>\n");
        }

        let mut events = String::new();
        for (i, ev) in list(doc, "events")?.iter().enumerate() {
            let id = text_of(ev, "id")?;
            events.push_str("<event");
            // the reader's name for an event without id
            written_ids.insert(id);
            let extra = self.extra(id);
            if id != format!("event_{i}") {
                let _ = write!(events, " id=\"{}\"", sid(id)?);
            }
            // an attribute from Level 2 Version 4 on; before, the values are those of the trigger time
            if l3 || version >= 4 {
                let _ = write!(events, " useValuesFromTriggerTime=\"{}\"", flag(ev, "use_values_from_trigger_time")?);
            }
            events.push_str(&extra.attributes);
            events.push_str(">\n");
            events.push_str(&extra.head);
            events.push_str("<trigger");
            if l3 {
                let _ = write!(events, " initialValue=\"{}\" persistent=\"{}\"", flag(ev, "initial_value")?, flag(ev, "persistent")?);
            }
            events.push('>');
            self.math(field(ev, "trigger")?, &mut events)?;
            events.push_str("</trigger>\n");
            for k in ["priority", "delay"] {
                if let Some(x) = ev.get(k) {
                    let _ = write!(events, "<{k}>");
                    self.math(x, &mut events)?;
                    let _ = writeln!(events, "</{k}>");
                }
            }
            let mut assigns = String::new();
            for a in list(ev, "assignments")? {
                let _ = write!(assigns, "<eventAssignment variable=\"{}\">", sid(text_of(a, "target")?)?);
                self.math(field(a, "math")?, &mut assigns)?;
                assigns.push_str("</eventAssignment>\n");
            }
            list_of(&mut events, "listOfEventAssignments", &assigns);
            events.push_str("</event>\n");
        }

        written_ids.extend(&parameter_ids);
        self.known(&written_ids, &parameter_ids)?;

        let mut functions = String::new();
        for ((op, n), name) in &self.functions {
            let _ = write!(functions, "<functionDefinition id=\"{name}\"><math xmlns=\"{MATHML}\"><lambda>");
            for i in 1..=*n {
                let _ = write!(functions, "<bvar><ci>x{i}</ci></bvar>");
            }
            let _ = write!(functions, "<apply><{}/>", if op == "+" { "plus" } else { "times" });
            for i in 1..=*n {
                let _ = write!(functions, "<ci>x{i}</ci>");
            }
            functions.push_str("</apply></lambda></math></functionDefinition>\n");
        }

        let namespace = match self.target {
            (3, v) => format!("level3/version{v}/core"),
            (_, 1) => "level2".to_string(),
            (_, v) => format!("level2/version{v}"),
        };
        let distrib = if self.meta.is_some_and(Metadata::has_distributions) {
            (format!(" xmlns:distrib=\"{DISTRIB_NS}\""), " distrib:required=\"true\"")
        } else {
            (String::new(), "")
        };
        let mut out = format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<sbml xmlns=\"http://www.sbml.org/sbml/{namespace}\"{} level=\"{level}\" version=\"{version}\"{}>\n<model",
            distrib.0, distrib.1,
        );
        let id = text_of(doc, "id")?;
        // the reader's name for a model without id
        if id != "model" {
            let _ = write!(out, " id=\"{}\"", sid(id)?);
        }
        let mut annotation = self.annotation.to_string();
        if let Some(m) = self.meta {
            let metaid = "pkt_meta_model";
            let rdf = m.model.rdf(metaid, Some(m));
            out.push_str(&m.model.attributes(metaid, !rdf.is_empty()));
            for (name, unit) in &m.model_units {
                let _ = write!(out, " {name}=\"{unit}\"");
            }
            // one annotation element: the steady state's and the RDF
            if !rdf.is_empty() {
                annotation = match annotation.strip_suffix("</annotation>\n") {
                    Some(open) => format!("{open}{rdf}</annotation>\n"),
                    None => format!("<annotation>\n{rdf}</annotation>\n"),
                };
            }
        }
        out.push_str(">\n");
        if let Some(m) = self.meta {
            out.push_str(&m.model.notes_xml());
        }
        out.push_str(&annotation);
        list_of(&mut out, "listOfFunctionDefinitions", &functions);
        if let Some(m) = self.meta {
            list_of(&mut out, "listOfUnitDefinitions", &m.unit_definitions_xml());
        }
        list_of(&mut out, "listOfCompartments", &compartments);
        list_of(&mut out, "listOfSpecies", &species);
        list_of(&mut out, "listOfParameters", &parameters);
        list_of(&mut out, "listOfInitialAssignments", &initial);
        list_of(&mut out, "listOfRules", &rules);
        list_of(&mut out, "listOfReactions", &written);
        list_of(&mut out, "listOfEvents", &events);
        out.push_str("</model>\n</sbml>\n");
        Ok(out)
    }
}

/// The symbols an expression reads, in order of appearance.
fn symbols<'a>(e: &'a J, out: &mut Vec<&'a str>) {
    match e {
        J::Str(s) => out.push(s),
        J::Arr(v) => v.iter().skip(1).for_each(|x| symbols(x, out)),
        _ => {}
    }
}
