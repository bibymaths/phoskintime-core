//! SBML Level 1 for the converters that edit math: [`raise`] gives a Level 1 model the Level 2 shape the converters
//! act on (ids for `name`, `<math>` for `formula`, `assignmentRule`/`rateRule` with `variable`, `species` for
//! Level 1 Version 1's `specie`), and [`lower`] writes it back as Level 1. An element the converter left unchanged
//! is written back exactly as it was read; a changed or new one gets Level 1's spelling, with its math as an infix
//! formula ([`super::math::formula`], libSBML's `SBML_formulaToString` layout), or the conversion is refused by name
//! where Level 1 cannot say it.
//!
//! Formulas are read with the crate's Level 1 reader ([`crate::infix::parse`]): its predefined rate laws are written
//! out as their formulas, so a changed formula that called one carries the law's formula (the same mathematics).

use super::doc::{Sbml, MATHML};
use super::math;
use super::xml::{Element, Node};
use super::{refuse, Refusal, Refused};
use crate::expr::{Ast, Kind};

/// The namespace of the mark [`raise`] leaves on each raised element (the index of its original).
const MARK: &str = "urn:x-pkt-sbml:level1-raised";

/// The originals of the raised elements: (the element as raised, the element as read).
pub struct Raised {
    pairs: Vec<(Element, Element)>,
    version: u32,
}

/// Components whose Level 1 identifier is their `name`.
const NAMED: &[&str] = &["model", "compartment", "species", "specie", "parameter", "reaction", "unitDefinition"];

fn refused(m: String) -> Refused {
    refuse(Refusal::Unsupported, m)
}

/// A Level 1 formula as MathML (the body of a `<math>`).
fn formula_math(f: &str, version: u32, at: &str) -> Result<Element, Refused> {
    let a = crate::infix::parse(f, version as i128, at).map_err(|e| refused(format!("{at}: {e}")))?;
    ast_math(&a).map_err(|w| refused(format!("{at}: {w} in a Level 1 formula")))
}

fn ast_math(a: &Ast) -> Result<Element, String> {
    Ok(match a {
        Ast::Num(v) => math::cn(*v),
        Ast::Name(n) => math::ci(n),
        Ast::Op(k, args) => {
            let kids = args.iter().map(ast_math).collect::<Result<Vec<_>, _>>()?;
            let op = match k {
                Kind::Plus => "plus",
                Kind::Minus => "minus",
                Kind::Times => "times",
                Kind::Divide => "divide",
                Kind::Power => "power",
                Kind::Abs => "abs",
                Kind::Floor => "floor",
                Kind::Ceiling => "ceiling",
                Kind::Exp => "exp",
                Kind::Ln => "ln",
                Kind::Sin => "sin",
                Kind::Cos => "cos",
                Kind::Tan => "tan",
                Kind::Log | Kind::Root => {
                    // [base or degree, x]
                    let mut it = kids.into_iter();
                    let (q, x) = (it.next().ok_or("an empty log or root")?, it.next().ok_or("a log or root without argument")?);
                    let (op, qual) = if *k == Kind::Log { ("log", "logbase") } else { ("root", "degree") };
                    let mut qe = math::el(qual);
                    qe.children.push(Node::El(q));
                    let mut e = math::apply(op, vec![x]);
                    e.children.insert(1, Node::El(qe));
                    return Ok(e);
                }
                other => return Err(format!("{other:?}")),
            };
            math::apply(op, kids)
        }
        other => return Err(format!("{other:?}")),
    })
}

fn mark(e: &mut Element, k: usize) {
    e.set_attr_ns(MARK, "pktl1", "k", &k.to_string());
}

fn marked(e: &Element) -> Option<usize> {
    e.attr_ns(MARK, "k").and_then(|v| v.parse().ok())
}

fn unmark(e: &mut Element) {
    e.attrs.retain(|a| a.ns.as_deref() != Some(MARK));
}

fn rename_attr(e: &mut Element, from: &str, to: &str) {
    if let Some(a) = e.attrs.iter_mut().find(|a| a.ns.is_none() && a.name == from) {
        a.name = to.to_string();
    }
}

/// The Level 2 shape of a Level 1 document's model (see the module docs).
pub fn raise(s: &mut Sbml) -> Result<Raised, Refused> {
    let ns = s.core.clone();
    let version = s.version;
    let mut pairs = vec![];
    let mut failed = None;
    if let Some(model) = s.model_mut() {
        model.walk_mut(&mut |e| {
            if failed.is_some() || e.ns.as_deref() != Some(ns.as_str()) {
                return;
            }
            let original = e.clone();
            let mut changed = false;
            if NAMED.contains(&e.name.as_str()) && e.attr("id").is_none() && e.attr("name").is_some() {
                rename_attr(e, "name", "id");
                changed = true;
            }
            match e.name.as_str() {
                "specie" => {
                    e.name = "species".into();
                    changed = true;
                }
                "specieReference" | "speciesReference" => {
                    e.name = "speciesReference".into();
                    rename_attr(e, "specie", "species");
                    changed = true;
                }
                "speciesConcentrationRule" | "specieConcentrationRule" | "compartmentVolumeRule" | "parameterRule" => {
                    let var = match e.name.as_str() {
                        "compartmentVolumeRule" => "compartment",
                        "parameterRule" => "name",
                        _ if e.attr("specie").is_some() => "specie",
                        _ => "species",
                    };
                    let rate = e.attr("type").map(str::trim) == Some("rate");
                    e.name = if rate { "rateRule" } else { "assignmentRule" }.into();
                    e.remove_attr("type");
                    rename_attr(e, var, "variable");
                    changed = true;
                }
                _ => {}
            }
            if let Some(f) = e.attr("formula").map(String::from) {
                let at = format!("{} '{}'", e.name, e.attr("id").or_else(|| e.attr("variable")).unwrap_or(""));
                match formula_math(&f, version, &at) {
                    Ok(m) => {
                        e.remove_attr("formula");
                        e.children.push(Node::El(math::math(m)));
                        changed = true;
                    }
                    Err(x) => failed = Some(x),
                }
            }
            if changed {
                mark(e, pairs.len());
                pairs.push((e.clone(), original));
            }
        });
    }
    if let Some(f) = failed {
        return Err(f);
    }
    Ok(Raised { pairs, version })
}

/// The kinds of the model's raised components: id -> element name.
fn kinds(model: &Element, ns: &str) -> Vec<(String, String)> {
    let mut out = vec![];
    for (list, item) in [("listOfCompartments", "compartment"), ("listOfSpecies", "species"), ("listOfParameters", "parameter")] {
        if let Some(l) = model.child(ns, list) {
            for e in l.elements().filter(|e| e.is(ns, item)) {
                if let Some(id) = e.attr("id") {
                    out.push((id.to_string(), item.to_string()));
                }
            }
        }
    }
    out
}

/// The Level 1 spelling of a raised or new element (its children already lowered).
fn level1_element(e: &mut Element, ns: &str, version: u32, kinds: &[(String, String)]) -> Result<(), Refused> {
    if e.ns.as_deref() != Some(ns) {
        return Ok(());
    }
    let v1 = version == 1;
    if NAMED.contains(&e.name.as_str()) {
        rename_attr(e, "id", "name");
    }
    match e.name.as_str() {
        "species" if v1 => e.name = "specie".into(),
        "speciesReference" if v1 => {
            e.name = "specieReference".into();
            rename_attr(e, "species", "specie");
        }
        "assignmentRule" | "rateRule" => {
            let var = e.attr("variable").unwrap_or("").to_string();
            let kind = kinds.iter().find(|(id, _)| *id == var).map(|(_, k)| k.as_str());
            let (name, attr) = match kind {
                Some("compartment") => ("compartmentVolumeRule", "compartment"),
                Some("species") if v1 => ("specieConcentrationRule", "specie"),
                Some("species") => ("speciesConcentrationRule", "species"),
                Some(_) => ("parameterRule", "name"),
                None => return Err(refused(format!("a rule for '{var}', which is no compartment, species or parameter, in Level 1"))),
            };
            let rate = e.name == "rateRule";
            e.name = name.into();
            rename_attr(e, "variable", attr);
            if rate {
                e.set_attr("type", "rate");
            }
        }
        _ => {}
    }
    if let Some(m) = math::math_of(e) {
        let at = format!("{} '{}'", e.name, e.attr("name").or_else(|| e.attr("species")).or_else(|| e.attr("specie")).unwrap_or(""));
        let f = math::body(m).ok_or_else(|| refused(format!("{at}: an empty <math>")))?;
        let text = math::formula(f).map_err(|w| refused(format!("{at}: {w} has no Level 1 formula")))?;
        e.remove_children(|c| c.is(MATHML, "math"));
        e.attrs.insert(0, super::xml::Attr { ns: None, prefix: None, name: "formula".into(), value: text });
    }
    Ok(())
}

fn lower_el(e: &mut Element, ns: &str, r: &Raised, kinds: &[(String, String)]) -> Result<(), Refused> {
    for c in e.elements_mut() {
        lower_el(c, ns, r, kinds)?;
    }
    if let Some(k) = marked(e) {
        let (raised, original) = &r.pairs[k];
        // raising renamed the element and its attributes and added a <math>: if those are as raised, the original's
        // name and attributes come back and the added <math> goes (the children are lowered already)
        let own = |x: &Element| (x.name.clone(), x.attrs.clone(), x.elements().filter(|c| c.ns.as_deref() == Some(MATHML)).cloned().collect::<Vec<_>>());
        if own(e) == own(raised) {
            e.name = original.name.clone();
            e.attrs = original.attrs.clone();
            if original.attr("formula").is_some() {
                e.remove_children(|c| c.is(MATHML, "math"));
            }
            return Ok(());
        }
        unmark(e);
    }
    level1_element(e, ns, r.version, kinds)
}

/// The raised model written back as Level 1 (see the module docs).
pub fn lower(s: &mut Sbml, r: &Raised) -> Result<(), Refused> {
    let ns = s.core.clone();
    let Some(model) = s.model_mut() else { return Ok(()) };
    let kinds = kinds(model, &ns);
    lower_el(model, &ns, r, &kinds)
}
