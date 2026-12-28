//! COBRA (flux bounds and objective as kinetic-law parameters, SBML Level 2) <-> fbc, libSBML's
//! `CobraToFbcConverter` and `FbcToCobraConverter` on the XML tree.
//!
//! `convert cobra` refuses by name where libSBML loses or changes content (a kinetic law other than COBRA's
//! placeholder); `fbc to cobra` drops what libSBML drops and returns the list ([`fbc_to_cobra`]). `FLUX_VALUE` has no
//! units, so that the output is valid (libSBML declares it dimensionless, which rule 10541 refuses in Level 2).

use std::collections::BTreeMap;

use super::doc::{Sbml, MATHML, MODEL_ORDER, XHTML};
use super::level;
use super::math::shortest;
use super::packages::{fbc_of, flux_objectives_name, number, order_fbc, pattr, Assoc, FBC1};
use super::xml::{Element, Node};
use super::{refuse, Properties, Refusal, Refused};

const PARAMETERS: [&str; 5] = ["LOWER_BOUND", "UPPER_BOUND", "OBJECTIVE_COEFFICIENT", "FLUX_VALUE", "REDUCED_COST"];

fn unsupported(converter: &str, why: impl std::fmt::Display) -> Refused {
    refuse(Refusal::Unsupported, format!("{converter}: {why}"))
}

/// Whether a kinetic law is COBRA's placeholder: the math `FLUX_VALUE` or 0, only COBRA's parameters, nothing else.
fn placeholder(kl: &Element, ns: &str) -> bool {
    let math = kl.child(MATHML, "math").and_then(|m| m.elements().next());
    let trivial = math.is_none_or(|e| match e.name.as_str() {
        "ci" => e.text().trim() == "FLUX_VALUE",
        "cn" => e.elements().next().is_none() && e.text().trim().parse::<f64>() == Ok(0.0),
        _ => false,
    });
    let parameters = kl.elements().filter(|e| e.name == "listOfParameters" || e.name == "listOfLocalParameters").all(|l| {
        l.elements().all(|p| p.attr("id").or(p.attr("name")).is_some_and(|i| PARAMETERS.contains(&i)) && p.elements().next().is_none())
    });
    trivial
        && parameters
        && kl.attr("sboTerm").is_none()
        && kl.attr("metaid").is_none()
        && kl.child(ns, "notes").is_none()
        && kl.child(ns, "annotation").is_none()
}

/// All text of an element and its descendants, one piece per text node.
fn texts(e: &Element, out: &mut Vec<String>) {
    for c in &e.children {
        match c {
            Node::Text(t) => out.push(t.clone()),
            Node::El(e) => texts(e, out),
            _ => {}
        }
    }
}

/// The text after `key` (compared without case) in the first text of the element's notes that has it.
fn noted(e: &Element, ns: &str, key: &str) -> Option<String> {
    let mut t = vec![];
    texts(e.child(ns, "notes")?, &mut t);
    t.iter().find_map(|t| {
        let at = t.to_ascii_uppercase().find(key)?;
        let v = t[at + key.len()..].trim();
        (!v.is_empty()).then(|| v.to_string())
    })
}

/// Adds `<p>text</p>` to the element's notes (created if missing).
fn add_note(e: &mut Element, ns: &str, text: &str) {
    let mut p = Element::new(XHTML, "p");
    p.set_text(text);
    if e.child(ns, "notes").is_none() {
        e.children.insert(0, Node::El(Element::new(ns, "notes")));
    }
    let notes = e.child_mut(ns, "notes").expect("added");
    if notes.elements().next().is_none() {
        let mut body = Element::new(XHTML, "body");
        body.decls.push((None, XHTML.to_string()));
        notes.children = vec![Node::El(body)];
    }
    // into the innermost of html/body, else beside the notes' elements
    let mut at = notes;
    for name in ["html", "body"] {
        if at.elements().any(|c| c.name == name) {
            at = at.elements_mut().find(|c| c.name == name).expect("found");
        }
    }
    if at.name == "notes" {
        p.decls.push((None, XHTML.to_string()));
    }
    at.children.push(Node::El(p));
}

/// A gene association from an infix text (`and`, `or` in any case, `&`, `&&`, `|`, `||`, parentheses). `None`:
/// it does not parse, or mixes `and` and `or` without parentheses.
fn infix(text: &str) -> Option<Assoc> {
    let spaced = text.replace("&&", " and ").replace('&', " and ").replace("||", " or ").replace('|', " or ").replace('(', " ( ").replace(')', " ) ");
    let tokens: Vec<&str> = spaced.split_whitespace().collect();
    fn term(t: &[&str], i: &mut usize) -> Option<Assoc> {
        let tok = *t.get(*i)?;
        *i += 1;
        if tok == "(" {
            let a = expression(t, i)?;
            (t.get(*i) == Some(&")")).then(|| *i += 1)?;
            return Some(a);
        }
        let operator = tok == ")" || tok.eq_ignore_ascii_case("and") || tok.eq_ignore_ascii_case("or");
        (!operator).then(|| Assoc::Gene(tok.to_string()))
    }
    fn expression(t: &[&str], i: &mut usize) -> Option<Assoc> {
        let mut xs = vec![term(t, i)?];
        let mut and = None;
        while let Some(op) = t.get(*i).filter(|o| **o != ")") {
            let is_and = if op.eq_ignore_ascii_case("and") {
                true
            } else if op.eq_ignore_ascii_case("or") {
                false
            } else {
                return None;
            };
            if *and.get_or_insert(is_and) != is_and {
                return None;
            }
            *i += 1;
            xs.push(term(t, i)?);
        }
        Some(match and {
            None => xs.pop()?,
            Some(true) => Assoc::And(xs),
            Some(false) => Assoc::Or(xs),
        })
    }
    let mut i = 0;
    let a = expression(&tokens, &mut i)?;
    (i == tokens.len()).then_some(a)?.reparsed()
}

/// libSBML's `toInfix`: every group in parentheses.
fn to_infix(a: &Assoc) -> String {
    match a {
        Assoc::Gene(g) => g.clone(),
        Assoc::And(xs) => format!("({})", xs.iter().map(to_infix).collect::<Vec<_>>().join(" and ")),
        Assoc::Or(xs) => format!("({})", xs.iter().map(to_infix).collect::<Vec<_>>().join(" or ")),
    }
}

/// An fbc version 1 element of a gene association.
fn v1_association(a: &Assoc) -> Element {
    match a {
        Assoc::Gene(g) => {
            let mut e = Element::new(FBC1, "gene");
            e.set_attr("reference", g);
            e
        }
        Assoc::And(xs) | Assoc::Or(xs) => {
            let mut e = Element::new(FBC1, if matches!(a, Assoc::And(_)) { "and" } else { "or" });
            e.children.extend(xs.iter().map(|x| Node::El(v1_association(x))));
            e
        }
    }
}

fn fbc_element(name: &str, attrs: &[(&str, &str)]) -> Element {
    let mut e = Element::new(FBC1, name);
    for (k, v) in attrs {
        e.set_attr_ns(FBC1, "fbc", k, v);
    }
    e
}

fn wrap(name: &str, items: Vec<Element>) -> Element {
    let mut l = Element::new(FBC1, name);
    l.children.extend(items.into_iter().map(Node::El));
    l
}

/// What a COBRA reaction says.
struct Flux {
    reaction: String,
    lower: f64,
    upper: f64,
    objective: f64,
    genes: Option<Assoc>,
}

/// convert cobra: a Level 2 (or 1) model without fbc becomes Level 3 Version 1 with fbc version 1: the
/// `LOWER_BOUND` / `UPPER_BOUND` parameters as flux bounds, `OBJECTIVE_COEFFICIENT` as the active objective `obj`,
/// the reactions' `ASSOCIATION:` notes as gene associations, species charges and the notes' `FORMULA:` / `CHARGE:`
/// as fbc's. A Level 3 document or one with fbc is left as it is.
pub fn cobra_to_fbc(s: &mut Sbml, p: &Properties) -> Result<bool, Refused> {
    const NAME: &str = "convert cobra";
    let ns = s.core.clone();
    let Some(m) = s.model() else { return Err(refuse(Refusal::InvalidObject, "the document has no model")) };
    if fbc_of(s).is_some() || s.level == 3 {
        return Ok(false);
    }
    if s.level == 1 {
        return Err(unsupported(NAME, "a Level 1 model is not handled"));
    }

    let mut species: BTreeMap<String, (Option<i64>, Option<String>)> = BTreeMap::new();
    for sp in m.child(&ns, "listOfSpecies").into_iter().flat_map(Element::elements).filter(|e| e.is(&ns, "species")) {
        let id = sp.attr("id").unwrap_or("").to_string();
        let integer = |v: &str| v.trim().parse::<i64>().map_err(|_| unsupported(NAME, format!("the charge '{v}' of species '{id}' is not an integer")));
        let mut charge = sp.attr("charge").map(integer).transpose()?;
        if let Some(n) = noted(sp, &ns, "CHARGE:") {
            let n = integer(&n)?;
            if charge.is_some_and(|c| c != n) {
                return Err(unsupported(NAME, format!("species '{id}' has two different charges (attribute and notes)")));
            }
            charge = Some(n);
        }
        species.insert(id.clone(), (charge, noted(sp, &ns, "FORMULA:")));
    }

    let mut fluxes = vec![];
    for r in m.child(&ns, "listOfReactions").into_iter().flat_map(Element::elements).filter(|e| e.is(&ns, "reaction")) {
        let id = r.attr("id").unwrap_or("").to_string();
        let Some(kl) = r.child(&ns, "kineticLaw") else { continue };
        if !placeholder(kl, &ns) {
            return Err(unsupported(NAME, format!("the kinetic law of reaction '{id}' says more than COBRA's flux bounds, which fbc would lose")));
        }
        let value = |name: &str, missing: f64| -> Result<f64, Refused> {
            let p = kl.child(&ns, "listOfParameters").and_then(|l| l.elements().find(|p| p.attr("id") == Some(name)));
            let v = p.map_or(missing, |p| number(p.attr("value")));
            if v.is_nan() {
                return Err(unsupported(NAME, format!("{name} of reaction '{id}' has no value")));
            }
            Ok(v)
        };
        fluxes.push(Flux {
            lower: value("LOWER_BOUND", f64::NEG_INFINITY)?,
            upper: value("UPPER_BOUND", f64::INFINITY)?,
            objective: value("OBJECTIVE_COEFFICIENT", 0.0)?,
            genes: noted(r, &ns, "ASSOCIATION:").and_then(|t| infix(&t)),
            reaction: id,
        });
    }

    // species charge and the reactions' laws go before the level changes
    let m = s.model_mut().expect("model");
    if let Some(l) = m.child_mut(&ns, "listOfSpecies") {
        for sp in l.elements_mut() {
            sp.remove_attr("charge");
        }
    }
    if let Some(l) = m.child_mut(&ns, "listOfReactions") {
        for r in l.elements_mut() {
            r.remove_children(|e| e.is(&ns, "kineticLaw"));
        }
    }
    level::to_l3v1(s)?;
    let ns = s.core.clone();
    s.xml.root.decls.push((Some("fbc".into()), FBC1.to_string()));
    s.xml.root.set_attr_ns(FBC1, "fbc", "required", "false");
    let m = s.model_mut().expect("model");

    if let Some(l) = m.child_mut(&ns, "listOfSpecies") {
        for sp in l.elements_mut().filter(|e| e.is(&ns, "species")) {
            if let Some((charge, formula)) = species.get(sp.attr("id").unwrap_or("")) {
                if let Some(c) = charge {
                    sp.set_attr_ns(FBC1, "fbc", "charge", &c.to_string());
                }
                if let Some(f) = formula {
                    sp.set_attr_ns(FBC1, "fbc", "chemicalFormula", f);
                }
            }
        }
    }

    let mut bounds = vec![];
    let mut objectives = vec![];
    let mut associations = vec![];
    for f in &fluxes {
        let mut bound = |op: &str, v: f64| {
            bounds.push(fbc_element("fluxBound", &[("reaction", &f.reaction), ("operation", op), ("value", &shortest(v))]));
        };
        if f.lower == f.upper {
            bound("equal", f.lower);
        } else {
            if f.lower > f64::NEG_INFINITY {
                bound("greaterEqual", f.lower);
            }
            if f.upper < f64::INFINITY {
                bound("lessEqual", f.upper);
            }
        }
        if f.objective != 0.0 {
            objectives.push(fbc_element("fluxObjective", &[("reaction", &f.reaction), ("coefficient", &shortest(f.objective))]));
        }
        if let Some(a) = &f.genes {
            let mut ga = Element::new(FBC1, "geneAssociation");
            ga.set_attr("id", &format!("ga_{}", associations.len() + 1));
            ga.set_attr("reaction", &f.reaction);
            ga.children.push(Node::El(v1_association(a)));
            associations.push(ga);
        }
    }
    if !objectives.is_empty() {
        let mut o = fbc_element("objective", &[("id", "obj"), ("type", "maximize")]);
        o.children.push(Node::El(wrap("listOfFluxObjectives", objectives)));
        let mut list = wrap("listOfObjectives", vec![o]);
        list.set_attr_ns(FBC1, "fbc", "activeObjective", "obj");
        m.children.push(Node::El(list));
    }
    if !bounds.is_empty() {
        m.children.push(Node::El(wrap("listOfFluxBounds", bounds)));
    }
    if !associations.is_empty() {
        let mut list = wrap("listOfGeneAssociations", associations);
        list.decls.push((None, FBC1.to_string()));
        m.child_or_insert(&ns, "annotation", MODEL_ORDER).children.push(Node::El(list));
    }
    order_fbc(m, FBC1);

    if p.flag("removeUnits", false) {
        m.set_attr("timeUnits", "dimensionless");
        m.remove_children(|e| e.is(&ns, "listOfUnitDefinitions"));
        for list in ["listOfCompartments", "listOfSpecies"] {
            if let Some(l) = m.child_mut(&ns, list) {
                for e in l.elements_mut() {
                    e.remove_attr("units");
                    e.remove_attr("substanceUnits");
                }
            }
        }
    }
    Ok(true)
}

/// convert fbc to cobra: a Level 3 fbc model becomes Level 2 Version 1 with a COBRA kinetic law per reaction
/// (`FLUX_VALUE`, its bounds and objective coefficient), gene associations and formulas in the notes and charges as
/// Level 2's.
///
/// As libSBML's converter (an exception to this crate's "refuse, never lose", for this converter only): what COBRA
/// or Level 2 Version 1 cannot hold is dropped, and named in `dropped`. Departures from libSBML, which keep what
/// COBRA can hold: fbc version 2 bounds are written (libSBML writes `LOWER_BOUND` INF and an `UPPER_BOUND` without
/// value), a formula is added to a species' notes rather than written over them, an integer charge of fbc version 3
/// is kept, and `FLUX_VALUE` has no units (libSBML's `dimensionless` breaks rule 10541).
pub fn fbc_to_cobra(s: &mut Sbml, text: &str, p: &Properties, dropped: &mut Vec<String>) -> Result<bool, Refused> {
    let ns = s.core.clone();
    if s.model().is_none() {
        return Err(refuse(Refusal::InvalidObject, "the document has no model"));
    }
    let Some((uri, _)) = fbc_of(s).filter(|_| s.level == 3) else {
        return Err(refuse(Refusal::Failed, "the document is not Level 3 with fbc"));
    };
    let l3v2 = s.l3v2();
    // Level 2 Version 1 has no initial assignments: as libSBML's level converter, they are given to their symbols
    // first. What cannot be evaluated stays, and is dropped (and named) below; an invalid document is left as it is
    let _ = super::model::expand_initial_assignments(s, text);
    let m = s.model_mut().expect("model");
    flux_objectives_name(m, &uri);
    let v1_genes = m.child(&ns, "annotation").and_then(|a| a.child(FBC1, "listOfGeneAssociations")).cloned();

    // what COBRA cannot say of fbc's own elements
    m.walk(&mut |e| {
        if e.ns.as_deref() != Some(uri.as_str()) {
            return;
        }
        let id = pattr(e, &uri, "id").or_else(|| pattr(e, &uri, "reaction")).unwrap_or("").to_string();
        for a in ["sboTerm", "metaid", "name", "associatedSpecies"] {
            if pattr(e, &uri, a).is_some() {
                dropped.push(format!("the {a} of the fbc {} '{id}'", e.name));
            }
        }
        for c in e.elements().filter(|c| matches!(c.name.as_str(), "notes" | "annotation")) {
            dropped.push(format!("the {} of the fbc {} '{id}'", c.name, e.name));
        }
        if matches!(e.name.as_str(), "userDefinedConstraint" | "listOfKeyValuePairs") {
            dropped.push(format!("the {} '{id}'", e.name));
        }
        if e.name == "fluxObjective" && (pattr(e, &uri, "variableType").is_some_and(|t| t.trim() != "linear") || pattr(e, &uri, "reaction2").is_some()) {
            dropped.push(format!("that the flux objective of '{id}' is quadratic"));
        }
    });

    let values: BTreeMap<String, f64> = super::doc::items(m, &ns, "listOfParameters", "parameter")
        .iter()
        .filter_map(|p| Some((p.attr("id")?.to_string(), number(p.attr("value")))))
        .collect();
    let mut labels = BTreeMap::new();
    for g in m.child(&uri, "listOfGeneProducts").into_iter().flat_map(Element::elements) {
        let id = pattr(g, &uri, "id").unwrap_or("").to_string();
        if let Some(label) = pattr(g, &uri, "label").filter(|l| !l.is_empty()) {
            labels.insert(id, label.to_string());
        }
    }

    // the active objective; COBRA's is maximised
    let mut coefficients: BTreeMap<String, f64> = BTreeMap::new();
    if let Some(l) = m.child(&uri, "listOfObjectives") {
        let active = pattr(l, &uri, "activeObjective").map(str::trim);
        for o in l.elements().filter(|o| o.name == "objective") {
            let id = pattr(o, &uri, "id").map(str::trim).unwrap_or("");
            let fluxes: Vec<&Element> = o.elements().flat_map(Element::elements).filter(|f| f.name == "fluxObjective").collect();
            if Some(id) != active {
                if !fluxes.is_empty() {
                    dropped.push(format!("the objective '{id}', which is not the active one"));
                }
                continue;
            }
            if pattr(o, &uri, "type").map(str::trim) != Some("maximize") {
                dropped.push(format!("that the objective '{id}' is minimised (its coefficients are written as COBRA's maximised ones)"));
            }
            for f in fluxes {
                let r = pattr(f, &uri, "reaction").unwrap_or("").trim().to_string();
                if coefficients.insert(r.clone(), number(pattr(f, &uri, "coefficient"))).is_some() {
                    dropped.push(format!("a second flux objective of reaction '{r}'"));
                }
            }
        }
    }

    // fbc version 1's flux bounds: (lower, upper) per reaction, the last of a side holds
    let mut bounds: BTreeMap<String, (Option<f64>, Option<f64>)> = BTreeMap::new();
    for b in m.child(&uri, "listOfFluxBounds").into_iter().flat_map(Element::elements) {
        let r = pattr(b, &uri, "reaction").unwrap_or("").trim().to_string();
        let v = number(pattr(b, &uri, "value"));
        let e = bounds.entry(r.clone()).or_default();
        let (lower, upper) = match pattr(b, &uri, "operation").map(str::trim) {
            Some("greaterEqual" | "greater") => (true, false),
            Some("lessEqual" | "less") => (false, true),
            Some("equal") => (true, true),
            o => {
                dropped.push(format!("a flux bound of reaction '{r}' with operation '{}'", o.unwrap_or("")));
                continue;
            }
        };
        // both sides are set before judging: `||` would leave the upper bound of an `equal` unset
        let earlier_lower = lower && e.0.replace(v).is_some();
        let earlier_upper = upper && e.1.replace(v).is_some();
        if earlier_lower || earlier_upper {
            dropped.push(format!("an earlier flux bound of one side of reaction '{r}'"));
        }
    }

    let overwrite = p.flag("overwriteReactionNotes", false);
    let reactions: Vec<String> = super::doc::items(m, &ns, "listOfReactions", "reaction").iter().filter_map(|r| r.attr("id").map(str::to_string)).collect();
    for r in bounds.keys().chain(coefficients.keys()).filter(|r| !reactions.contains(r)) {
        dropped.push(format!("a flux bound or objective of '{r}', which is no reaction"));
    }
    if let Some(list) = m.child_mut(&ns, "listOfReactions") {
        for r in list.elements_mut().filter(|r| r.is(&ns, "reaction")) {
            let id = r.attr("id").unwrap_or("").to_string();
            if r.child(&ns, "kineticLaw").is_some_and(|kl| !placeholder(kl, &ns) || has_parameters(kl)) {
                dropped.push(format!("the kinetic law of reaction '{id}', replaced by COBRA's"));
            }
            let (mut lower, mut upper) = bounds.get(&id).copied().unwrap_or_default();
            for (k, side) in [("lowerFluxBound", &mut lower), ("upperFluxBound", &mut upper)] {
                if let Some(b) = pattr(r, &uri, k) {
                    match values.get(b.trim()).filter(|v| !v.is_nan()) {
                        Some(v) => *side = Some(*v),
                        None => dropped.push(format!("the {k} '{b}' of reaction '{id}', which has no value")),
                    }
                }
            }
            let gene = |g: &Element| {
                let id = pattr(g, &uri, "geneProduct").or_else(|| g.attr("reference")).unwrap_or("");
                Some(labels.get(id).cloned().unwrap_or_else(|| id.to_string()))
            };
            let genes = v1_genes
                .as_ref()
                .and_then(|l| l.elements().find(|g| g.attr("reaction") == Some(id.as_str())))
                .or_else(|| r.child(&uri, "geneProductAssociation"))
                // of several (invalid), the last read holds
                .and_then(|g| g.elements().filter(|e| !matches!(e.name.as_str(), "notes" | "annotation")).last())
                .and_then(|a| Assoc::read(a, &gene))
                .and_then(without_empty_groups);
            r.attrs.retain(|a| a.ns.as_deref() != Some(uri.as_str()));
            r.remove_children(|e| e.is(&uri, "geneProductAssociation") || e.is(&ns, "kineticLaw"));
            if let Some(a) = genes {
                if overwrite && r.remove_children(|e| e.is(&ns, "notes")) > 0 {
                    dropped.push(format!("the notes of reaction '{id}' (overwriteReactionNotes)"));
                }
                let text = to_infix(&a);
                if r.child(&ns, "notes").is_none() {
                    // libSBML builds the note as XML text: a label that is not XML text leaves no note
                    if text.contains(['<', '&']) {
                        dropped.push(format!("the gene association of reaction '{id}', whose labels are not XML text"));
                    } else {
                        add_note(r, &ns, &format!("GENE_ASSOCIATION : {text}"));
                    }
                } else if noted(r, &ns, "ASSOCIATION :").or_else(|| noted(r, &ns, "ASSOCIATION:")).is_none_or(|t| infix(&t) != a.clone().reparsed()) {
                    dropped.push(format!("the gene association of reaction '{id}', which has notes"));
                }
            }
            r.children.push(Node::El(law(
                &ns,
                lower.unwrap_or(f64::NEG_INFINITY),
                upper.unwrap_or(f64::INFINITY),
                coefficients.get(&id).copied().unwrap_or(0.0),
            )));
        }
    }

    // species: charge and formula leave fbc
    let mut charges = BTreeMap::new();
    if let Some(l) = m.child_mut(&ns, "listOfSpecies") {
        for sp in l.elements_mut().filter(|e| e.is(&ns, "species")) {
            let id = sp.attr("id").unwrap_or("").to_string();
            if let Some(c) = pattr_owned(sp, &uri, "charge") {
                match c.trim().parse::<f64>() {
                    Ok(v) if v.fract() == 0.0 && v.abs() <= f64::from(i32::MAX) => {
                        charges.insert(id.clone(), v as i64);
                    }
                    _ => dropped.push(format!("the charge '{c}' of species '{id}', which is not an integer")),
                }
            }
            if let Some(f) = pattr_owned(sp, &uri, "chemicalFormula").filter(|f| !f.is_empty()) {
                match noted(sp, &ns, "FORMULA:") {
                    Some(n) if n == f => {}
                    other => {
                        if other.is_some() {
                            // as libSBML, the notes are written over
                            sp.remove_children(|e| e.is(&ns, "notes"));
                            dropped.push(format!("the notes of species '{id}', which give another formula"));
                        }
                        if sp.child(&ns, "notes").is_none() {
                            sp.children.insert(0, Node::El(formula_notes(&ns, &f)));
                        } else {
                            add_note(sp, &ns, &format!("FORMULA: {f}"));
                        }
                    }
                }
            }
            sp.attrs.retain(|a| a.ns.as_deref() != Some(uri.as_str()));
        }
    }
    m.remove_children(|e| e.ns.as_deref() == Some(uri.as_str()));
    if let Some(a) = m.child_mut(&ns, "annotation") {
        a.remove_children(|e| e.is(FBC1, "listOfGeneAssociations"));
        if a.elements().next().is_none() {
            m.remove_children(|e| e.is(&ns, "annotation"));
        }
    }
    m.attrs.retain(|a| a.ns.as_deref() != Some(uri.as_str()));
    level::drop_for_l2(s, 1, dropped);
    level::to_l2(s, 1)?;
    let ns = s.core.clone();
    let m = s.model_mut().expect("model");
    if let Some(l) = m.child_mut(&ns, "listOfSpecies") {
        for sp in l.elements_mut() {
            if let Some(c) = charges.get(sp.attr("id").unwrap_or("")).filter(|c| **c != 0) {
                sp.set_attr("charge", &c.to_string());
            }
        }
    }
    // as libSBML's level converter from Level 3 Version 2, every reaction says whether it is fast
    if let Some(l) = m.child_mut(&ns, "listOfReactions").filter(|_| l3v2) {
        for r in l.elements_mut().filter(|r| r.is(&ns, "reaction") && r.attr("fast").is_none()) {
            r.set_attr("fast", "false");
        }
    }
    Ok(true)
}

/// The association without its empty `and` / `or` groups, as libSBML writes it; `None`: no gene at all.
fn without_empty_groups(a: Assoc) -> Option<Assoc> {
    let keep = |xs: Vec<Assoc>| Some(xs.into_iter().filter_map(without_empty_groups).collect::<Vec<_>>()).filter(|v| !v.is_empty());
    match a {
        Assoc::Gene(g) => (!g.is_empty()).then_some(Assoc::Gene(g)),
        Assoc::And(xs) => keep(xs).map(Assoc::And),
        Assoc::Or(xs) => keep(xs).map(Assoc::Or),
    }
}

fn has_parameters(kl: &Element) -> bool {
    kl.elements().filter(|e| e.name == "listOfParameters" || e.name == "listOfLocalParameters").any(|l| l.elements().next().is_some())
}

/// libSBML's notes of a formula: `<html><p>FORMULA: f</p></html>`.
fn formula_notes(ns: &str, f: &str) -> Element {
    let mut p = Element::new(XHTML, "p");
    p.set_text(&format!("FORMULA: {f}"));
    let mut html = Element::new(XHTML, "html");
    html.decls.push((None, XHTML.to_string()));
    html.children.push(Node::El(p));
    let mut notes = Element::new(ns, "notes");
    notes.children.push(Node::El(html));
    notes
}

fn pattr_owned(e: &Element, ns: &str, k: &str) -> Option<String> {
    e.attr_ns(ns, k).map(str::to_string)
}

/// COBRA's kinetic law (as a Level 3 element; the level conversion turns it into Level 2's).
fn law(ns: &str, lower: f64, upper: f64, objective: f64) -> Element {
    let mut ci = Element::new(MATHML, "ci");
    ci.set_text(" FLUX_VALUE ");
    let mut math = Element::new(MATHML, "math");
    math.decls.push((None, MATHML.to_string()));
    math.children.push(Node::El(ci));
    let mut list = Element::new(ns, "listOfLocalParameters");
    for (id, v) in [("FLUX_VALUE", 0.0), ("LOWER_BOUND", lower), ("UPPER_BOUND", upper), ("OBJECTIVE_COEFFICIENT", objective)] {
        let mut p = Element::new(ns, "localParameter");
        p.set_attr("id", id);
        p.set_attr("value", &shortest(v));
        // a dimensionless FLUX_VALUE makes every Level 2 kinetic law break rule 10541 (libSBML writes it so): it
        // is left without units
        if id != "FLUX_VALUE" {
            p.set_attr("units", "dimensionless");
        }
        list.children.push(Node::El(p));
    }
    let mut kl = Element::new(ns, "kineticLaw");
    kl.children = vec![Node::El(math), Node::El(list)];
    kl
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gene_associations_parse() {
        let a = infix("(b1 AND b-2) | b3.1").expect("parses");
        assert_eq!(to_infix(&a), "((b1 and b-2) or b3.1)");
        assert!(infix("b1 and b2 or b3").is_none());
        assert!(infix("b1 and").is_none());
    }

    #[test]
    fn cobra_to_fbc_and_back() {
        let law = "<math xmlns=\"http://www.w3.org/1998/Math/MathML\"><ci>FLUX_VALUE</ci></math><listOfParameters>\
                   <parameter id=\"LOWER_BOUND\" value=\"-10\"/><parameter id=\"UPPER_BOUND\" value=\"5\"/>\
                   <parameter id=\"OBJECTIVE_COEFFICIENT\" value=\"1\"/><parameter id=\"FLUX_VALUE\" value=\"0\"/></listOfParameters>";
        let text = format!(
            "<sbml xmlns=\"http://www.sbml.org/sbml/level2/version4\" level=\"2\" version=\"4\"><model id=\"m\">\
             <listOfCompartments><compartment id=\"c\" size=\"1\"/></listOfCompartments>\
             <listOfSpecies><species id=\"S\" compartment=\"c\" initialAmount=\"1\" charge=\"-2\"/></listOfSpecies>\
             <listOfReactions><reaction id=\"r\"><listOfReactants><speciesReference species=\"S\"/></listOfReactants>\
             <kineticLaw>{law}</kineticLaw></reaction></listOfReactions></model></sbml>"
        );
        let fbc = crate::convert::convert(&text, "convert cobra", r#"{"convert cobra": "true"}"#).expect("to fbc").text;
        assert!(fbc.contains("fbc:charge=\"-2\"") && fbc.contains("fbc:operation=\"greaterEqual\"") && !fbc.contains("kineticLaw"));
        let back = crate::convert::convert(&fbc, "convert fbc to cobra", r#"{"convert fbc to cobra": "true"}"#).expect("to cobra").text;
        assert!(back.contains("charge=\"-2\"") && back.contains("id=\"LOWER_BOUND\" value=\"-10\"") && back.contains("id=\"UPPER_BOUND\" value=\"5\""));
    }
}
