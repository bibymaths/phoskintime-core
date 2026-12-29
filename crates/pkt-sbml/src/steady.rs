//! The steady-state start (`steady_state`) in SBML (docs/SBML_STEADY_STATE.md). SBML has no construct for it, so the
//! writer puts the rest state its caller gives into the initial values (another tool then reads a model starting at
//! rest) and records the start in a `<steadyState>` element of the model's annotation; the reader restores the model
//! from it. This crate computes no rest state: it does not depend on the integrators.

use std::collections::HashMap;
use std::fmt::Write as _;

use roxmltree::Node;

use crate::json::{dumps, parse, J};
use crate::{unsupported, Error};

/// The XML namespace of the annotation.
pub const STEADY_NAMESPACE: &str = "urn:phoskintime-core:steady-state:1";

fn invalid(m: &str) -> Error {
    Error::Invalid(format!("steady-state annotation: {m}"))
}

fn number(x: f64) -> String {
    crate::write::double(x)
}

fn escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

fn symbol<'a>(x: &'a J, k: &str) -> Result<&'a str, Error> {
    x.get(k).and_then(J::as_str).ok_or_else(|| invalid(&format!("no string '{k}' in the model")))
}

fn list<'a>(doc: &'a J, k: &str) -> Result<&'a [J], Error> {
    doc.get(k).and_then(J::as_arr).map(Vec::as_slice).ok_or_else(|| invalid(&format!("no list '{k}'")))
}

/// For a model with a `steady_state` start: the model whose document is written (states at `rest`, one value per state
/// in the order of the model's states, without the initial assignments that set states) and the annotation that
/// records the rest of it. `None` without one.
pub(crate) fn split(doc: &J, rest: Option<&[f64]>) -> Result<Option<(J, String)>, Error> {
    let Some(spec) = doc.get("steady_state").filter(|s| **s != J::Null) else { return Ok(None) };
    let setting = |k: &str| spec.get(k).and_then(J::as_f64).ok_or_else(|| invalid(&format!("no number '{k}'")));
    let (t_hold, tol) = (setting("t_hold")?, setting("tol")?);
    let states = list(doc, "states")?;
    let Some(rest) = rest else {
        return Err(unsupported("a steady_state start without an accepted rest state", "none given: see to_sbml_at_rest"));
    };
    if rest.len() != states.len() || !rest.iter().all(|x| x.is_finite()) {
        return Err(Error::Invalid(format!("a rest state is one finite value per state ({} states)", states.len())));
    }

    let mut xml = format!(
        "<annotation>\n<steadyState xmlns=\"{STEADY_NAMESPACE}\" tHold=\"{}\" tol=\"{}\">\n",
        number(t_hold),
        number(tol)
    );
    for s in states {
        let _ = write!(xml, "<guess symbol=\"{}\"", escape(symbol(s, "id")?));
        if let Some(x) = s.get("initial").and_then(J::as_f64) {
            let _ = write!(xml, " value=\"{}\"", number(x));
        }
        xml.push_str("/>\n");
    }
    let mut kept = vec![];
    for (i, a) in list(doc, "initial_assignments")?.iter().enumerate() {
        let target = symbol(a, "target")?;
        if states.iter().any(|s| s.get("id").and_then(J::as_str) == Some(target)) {
            let math = a.get("math").ok_or_else(|| invalid("an initial assignment without math"))?;
            let _ = writeln!(
                xml,
                "<initialAssignment symbol=\"{}\" index=\"{i}\" math=\"{}\"/>",
                escape(target),
                escape(&dumps(math))
            );
        } else {
            kept.push(a.clone());
        }
    }
    xml.push_str("</steadyState>\n</annotation>\n");

    let mut body = doc.clone();
    body.set("steady_state", J::Null);
    body.set("initial_assignments", J::Arr(kept));
    for (s, y) in body.get_mut("states").and_then(J::as_arr_mut).into_iter().flatten().zip(rest) {
        s.set("initial", J::Float(*y));
    }
    Ok(Some((body, xml)))
}

/// Restores what [`split`] recorded in `sbml_model`'s annotation into the model read from it; `None` without one, else
/// the rest state the document stores (the states' values it replaces, in the order of the states).
pub(crate) fn restore(model: &mut J, sbml_model: Node) -> Result<Option<Vec<f64>>, Error> {
    let element = |n: Node, name: &str| n.is_element() && n.tag_name().name() == name;
    let Some(start) = sbml_model
        .children()
        .filter(|c| element(*c, "annotation") || element(*c, "annotations"))
        .flat_map(|a| a.children())
        .find(|c| element(*c, "steadyState") && c.tag_name().namespace() == Some(STEADY_NAMESPACE))
    else {
        return Ok(None);
    };
    let attribute = |n: Node, k: &str| n.attribute(k).map(String::from).ok_or_else(|| invalid(&format!("no attribute '{k}'")));
    let double = |s: String| s.trim().parse::<f64>().map_err(|_| invalid(&format!("'{s}' is no number")));
    let spec = J::obj(vec![
        ("t_hold", J::Float(double(attribute(start, "tHold")?)?)),
        ("tol", J::Float(double(attribute(start, "tol")?)?)),
    ]);

    let mut guesses = HashMap::new();
    let mut assignments = vec![];
    for c in start.children().filter(Node::is_element) {
        match c.tag_name().name() {
            "guess" => {
                let value = match c.attribute("value") {
                    Some(v) => J::Float(double(v.to_string())?),
                    None => J::Null,
                };
                guesses.insert(attribute(c, "symbol")?, value);
            }
            "initialAssignment" => {
                let index: usize = attribute(c, "index")?.parse().map_err(|_| invalid("an index that is no number"))?;
                let math = parse(&attribute(c, "math")?).map_err(|e| invalid(&e))?;
                assignments.push((index, attribute(c, "symbol")?, math));
            }
            other => return Err(invalid(&format!("unknown element <{other}>"))),
        }
    }
    let mut stored = vec![];
    for s in model.get_mut("states").and_then(J::as_arr_mut).into_iter().flatten() {
        stored.push(s.get("initial").and_then(J::as_f64).unwrap_or(f64::NAN));
        if let Some(value) = s.get("id").and_then(J::as_str).and_then(|id| guesses.remove(id)) {
            s.set("initial", value);
        }
    }
    if let Some(id) = guesses.keys().next() {
        return Err(invalid(&format!("'{id}' is no state")));
    }
    let list = model.get_mut("initial_assignments").and_then(J::as_arr_mut).ok_or_else(|| invalid("no initial assignments"))?;
    assignments.sort_by_key(|a| a.0);
    for (index, target, math) in assignments {
        list.insert(index.min(list.len()), J::obj(vec![("target", J::s(&target)), ("math", math)]));
    }
    model.set("steady_state", spec);
    Ok(Some(stored))
}
