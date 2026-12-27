//! `phoskintime-core-model/1` -> SBML Level 3 Version 2 core, the inverse of the reader: [`crate::from_sbml`] of
//! the written text gives the same document. A document the writer cannot express that way is an error, never
//! an approximation (every result is read back before it is returned).
//!
//! What the document does not record is chosen here:
//!
//! - states are species in amounts (`hasOnlySubstanceUnits="true"`), so a symbol means the state's value and a
//!   stoichiometry coefficient is written as it is; the compartment is the first constant (the reader lists
//!   compartments first). If every state has a rate rule and no reaction changes one, they are parameters and
//!   there is no compartment;
//! - the other constants, the discrete variables and the targets of assignment rules are parameters;
//! - `source`, `observables`, `state_order`, `steady_state` and breakpoints that the math does not imply have
//!   no place in SBML: they are kept in a model annotation (namespace `urn:phoskintime-core:model:1`);
//! - `+` or `*` whose first argument is the same operator (the reader would merge them) is written as a call of
//!   a function definition, which the reader inlines without merging.
//!
//! No units are written. Numbers are the shortest digits that read back to the same value.

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;

use pkt_model::Model;

use crate::expr::time_breakpoints;
use crate::json::{dumps, J};
use crate::mathml::MATHML;
use crate::sbml::ANNOTATION;
use crate::Error;

/// A model as an SBML Level 3 Version 2 document.
///
/// # Errors
///
/// A model that SBML read by this crate cannot reproduce: see [`to_sbml_document`]; also a number that is not
/// finite (no JSON form of `Model` can hold one).
pub fn to_sbml(model: &Model) -> Result<String, Error> {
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
/// assignment to a constant, or any document whose written form reads back differently (for example `+` of one
/// argument, a zero or repeated stoichiometry entry, an unknown symbol).
pub fn to_sbml_document(doc: &J) -> Result<String, Error> {
    let text = Writer::new(doc)?.write()?;
    let back = crate::from_sbml(&text)?;
    let (a, b) = (canonical(doc), canonical(&back));
    if let J::Obj(a) = &a {
        for (k, v) in a {
            if b.get(k).map(dumps) != Some(dumps(v)) {
                return Err(invalid(&format!("'{k}' cannot be written in SBML so that it reads back the same")));
            }
        }
        if let J::Obj(b) = &b {
            if a.len() != b.len() {
                return Err(invalid("the document has fields that SBML cannot hold"));
            }
        }
    }
    Ok(text)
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
fn sid(s: &str) -> Result<&str, Error> {
    let mut c = s.chars();
    let ok = c.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_') && c.all(|c| c.is_ascii_alphanumeric() || c == '_');
    if ok {
        Ok(s)
    } else {
        Err(invalid(&format!("{s:?} is no SBML id")))
    }
}

/// An XML Schema double: the shortest round-trip digits.
fn double(x: f64) -> String {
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

struct Writer<'a> {
    doc: &'a J,
    ids: HashSet<String>,
    /// (operator, arguments) -> the function definition that keeps a nested left operand apart
    functions: BTreeMap<(String, usize), String>,
}

impl<'a> Writer<'a> {
    fn new(doc: &'a J) -> Result<Writer<'a>, Error> {
        if doc.get("format") != Some(&J::s(crate::FORMAT)) {
            return Err(invalid(&format!("not a {} document", crate::FORMAT)));
        }
        let mut ids = HashSet::new();
        for (l, k) in [("constants", "id"), ("discrete", "id"), ("states", "id"), ("assignments", "target"), ("reactions", "id"), ("events", "id")] {
            for x in list(doc, l)? {
                ids.insert(text_of(x, k)?.to_string());
            }
        }
        Ok(Writer { doc, ids, functions: BTreeMap::new() })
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
                if nested {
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

    fn math(&mut self, e: &J, out: &mut String) -> Result<(), Error> {
        let _ = write!(out, "<math xmlns=\"{MATHML}\">");
        self.expr(e, out)?;
        out.push_str("</math>");
        Ok(())
    }

    /// The model annotation: what SBML has no place for.
    fn annotation(&self) -> Result<String, Error> {
        let doc = self.doc;
        let mut kept = vec![("source", field(doc, "source")?.clone())];
        if !list(doc, "observables")?.is_empty() {
            kept.push(("observables", field(doc, "observables")?.clone()));
        }
        // the breakpoints the reader derives from the math
        let mut derived = vec![];
        for (l, k) in [("assignments", "math"), ("rate_rules", "math"), ("reactions", "rate")] {
            for x in list(doc, l)? {
                time_breakpoints(field(x, k)?, &mut derived)?;
            }
        }
        derived.sort_by(f64::total_cmp);
        let derived = J::Arr(derived.into_iter().map(J::Float).collect());
        if dumps(field(doc, "breakpoints")?) != dumps(&derived) {
            kept.push(("breakpoints", field(doc, "breakpoints")?.clone()));
        }
        for k in ["state_order", "steady_state"] {
            if let Some(v) = doc.get(k).filter(|v| **v != J::Null) {
                kept.push((k, v.clone()));
            }
        }
        // JSON escapes control characters and everything outside ASCII, so only XML's markup is left
        let json = dumps(&J::obj(kept)).replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
        Ok(format!("<annotation>\n<core xmlns=\"{ANNOTATION}\">{json}</core>\n</annotation>\n"))
    }

    fn write(mut self) -> Result<String, Error> {
        let doc = self.doc;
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

        let mut as_species = false;
        for s in states {
            let id = text_of(s, "id")?;
            as_species |= !ruled.contains(id) || changed.contains(id);
        }
        let (compartment, constants) = if as_species {
            let (first, rest) = constants.split_first().ok_or_else(|| invalid("states need a compartment, and there is no constant to be it"))?;
            (Some(first), rest)
        } else {
            (None, constants)
        };

        let mut compartments = String::new();
        let mut species = String::new();
        let mut parameters = String::new();
        let mut species_ids = HashSet::new();
        if let Some(c) = compartment {
            let id = sid(text_of(c, "id")?)?;
            let _ = write!(compartments, "<compartment id=\"{id}\"");
            optional(&mut compartments, "size", field(c, "value")?)?;
            compartments.push_str(" constant=\"true\"/>\n");
            for s in states {
                let id = sid(text_of(s, "id")?)?;
                species_ids.insert(id);
                let cid = text_of(c, "id")?;
                let _ = write!(species, "<species id=\"{id}\" compartment=\"{cid}\"");
                optional(&mut species, "initialAmount", field(s, "initial")?)?;
                species.push_str(" hasOnlySubstanceUnits=\"true\" boundaryCondition=\"false\" constant=\"false\"/>\n");
            }
        }
        let mut parameter = |id: &str, value: &J, constant: bool| -> Result<(), Error> {
            let _ = write!(parameters, "<parameter id=\"{}\"", sid(id)?);
            optional(&mut parameters, "value", value)?;
            let _ = writeln!(parameters, " constant=\"{constant}\"/>");
            Ok(())
        };
        for c in constants {
            parameter(text_of(c, "id")?, field(c, "value")?, true)?;
        }
        for d in list(doc, "discrete")? {
            parameter(text_of(d, "id")?, field(d, "value")?, false)?;
        }
        if !as_species {
            for s in states {
                parameter(text_of(s, "id")?, field(s, "initial")?, false)?;
            }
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
        for (l, tag) in [("assignments", "assignmentRule"), ("rate_rules", "rateRule")] {
            for a in list(doc, l)? {
                let _ = write!(rules, "<{tag} variable=\"{}\">", sid(text_of(a, "target")?)?);
                self.math(field(a, "math")?, &mut rules)?;
                let _ = writeln!(rules, "</{tag}>");
            }
        }

        let mut written = String::new();
        for r in reactions {
            let _ = writeln!(written, "<reaction id=\"{}\" reversible=\"false\">", sid(text_of(r, "id")?)?);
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
                let _ = writeln!(into, "<speciesReference species=\"{}\" stoichiometry=\"{}\" constant=\"true\"/>", sid(sp)?, double(c));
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
            if id != format!("event_{i}") {
                let _ = write!(events, " id=\"{}\"", sid(id)?);
            }
            let _ = writeln!(events, " useValuesFromTriggerTime=\"{}\">", flag(ev, "use_values_from_trigger_time")?);
            let _ = write!(events, "<trigger initialValue=\"{}\" persistent=\"{}\">", flag(ev, "initial_value")?, flag(ev, "persistent")?);
            self.math(field(ev, "trigger")?, &mut events)?;
            events.push_str("</trigger>\n");
            let mut assigns = String::new();
            for a in list(ev, "assignments")? {
                let _ = write!(assigns, "<eventAssignment variable=\"{}\">", sid(text_of(a, "target")?)?);
                self.math(field(a, "math")?, &mut assigns)?;
                assigns.push_str("</eventAssignment>\n");
            }
            list_of(&mut events, "listOfEventAssignments", &assigns);
            events.push_str("</event>\n");
        }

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

        let mut out = String::from(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<sbml xmlns=\"http://www.sbml.org/sbml/level3/version2/core\" level=\"3\" version=\"2\">\n<model",
        );
        let id = text_of(doc, "id")?;
        // the reader's name for a model without id
        if id != "model" {
            let _ = write!(out, " id=\"{}\"", sid(id)?);
        }
        out.push_str(">\n");
        out.push_str(&self.annotation()?);
        list_of(&mut out, "listOfFunctionDefinitions", &functions);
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
