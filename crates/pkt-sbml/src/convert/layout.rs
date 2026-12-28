//! convert layout: a model's layouts (and their render information) between Level 2's annotations and Level 3's
//! layout and render packages, libSBML's `RenderLayoutConverter` on the XML tree. The level changes by
//! [`super::level`].

use super::doc::Sbml;
use super::level;
use super::xml::{Element, Node};
use super::{refuse, Properties, Refusal, Refused};

const LAYOUT2: &str = "http://projects.eml.org/bcb/sbml/level2";
const RENDER2: &str = "http://projects.eml.org/bcb/sbml/render/level2";
const LAYOUT3: &str = "http://www.sbml.org/sbml/level3/version1/layout/version1";
const RENDER3: &str = "http://www.sbml.org/sbml/level3/version1/render/version1";

/// Moves the element's layout and render content from one pair of namespaces to the other, attributes written with
/// their package's prefix.
fn rename(e: &mut Element, from: [&str; 2], to: [&str; 2]) {
    let pick = |ns: &str| from.iter().position(|f| *f == ns);
    if let Some(i) = e.ns.as_deref().and_then(pick) {
        e.ns = Some(to[i].to_string());
        e.prefix = Some(["layout", "render"][i].to_string());
    }
    let own = e.ns.as_deref().and_then(|n| to.iter().position(|t| *t == n));
    for a in &mut e.attrs {
        match a.ns.as_deref().and_then(pick) {
            Some(i) => {
                a.ns = Some(to[i].to_string());
                a.prefix = Some(["layout", "render"][i].to_string());
            }
            None => {
                if let (None, Some(i)) = (&a.ns, own) {
                    if !matches!(a.name.as_str(), "metaid" | "sboTerm") {
                        a.ns = Some(to[i].to_string());
                        a.prefix = Some(["layout", "render"][i].to_string());
                    }
                }
            }
        }
    }
    e.decls.retain(|(_, u)| pick(u).is_none());
    for c in e.elements_mut() {
        rename(c, from, to);
    }
}

fn declare(e: &mut Element, prefix: &str, uri: &str) {
    if !e.decls.iter().any(|d| d.0.as_deref() == Some(prefix)) {
        e.decls.push((Some(prefix.to_string()), uri.to_string()));
    }
}

/// Whether an element is an annotation (a layout annotation's own ones are in the layout's namespace).
fn is_annotation(e: &Element, core: &str) -> bool {
    e.name == "annotation" && matches!(e.ns.as_deref(), Some(n) if n == core || n == LAYOUT2 || n == LAYOUT3)
}

/// Takes the children `name` in namespace `ns` of the element's annotation; an annotation left empty goes.
fn take_annotated(e: &mut Element, core: &str, ns: &str, name: &str) -> Vec<Element> {
    let mut out = vec![];
    for a in e.elements_mut().filter(|a| is_annotation(a, core)) {
        out.extend(a.elements().filter(|c| c.is(ns, name)).cloned());
        a.remove_children(|c| c.is(ns, name));
    }
    e.remove_children(|c| is_annotation(c, core) && c.elements().next().is_none());
    out
}

/// The element's annotation, added after its notes if missing.
fn annotation<'a>(e: &'a mut Element, core: &str) -> &'a mut Element {
    if !e.elements().any(|c| is_annotation(c, core)) {
        let at = e.children.iter().position(|c| matches!(c, Node::El(c) if c.name != "notes")).unwrap_or(e.children.len());
        e.children.insert(at, Node::El(Element::new(core, "annotation")));
    }
    e.elements_mut().find(|c| is_annotation(c, core)).expect("added")
}

fn species_references(m: &mut Element, core: &str, mut f: impl FnMut(&mut Element)) {
    let Some(reactions) = m.child_mut(core, "listOfReactions") else { return };
    for r in reactions.elements_mut() {
        for name in ["listOfReactants", "listOfProducts", "listOfModifiers"] {
            if let Some(l) = r.child_mut(core, name) {
                l.elements_mut().filter(|e| matches!(e.name.as_str(), "speciesReference" | "modifierSpeciesReference")).for_each(&mut f);
            }
        }
    }
}

fn into_layout(e: &mut Element) {
    if e.ns.as_deref() == Some(RENDER2) {
        e.ns = Some(LAYOUT2.into());
        e.attrs.retain(|a| !(a.name == "xmlns" && a.value == RENDER2));
    }
    for c in e.elements_mut() {
        into_layout(c);
    }
}

/// Removes empty lists (Level 3's packages refuse them; libSBML leaves them out) and refuses a render curve written
/// with `curveSegment`s, which render does not have (libSBML rewrites it as curve elements).
fn level3_shape(e: &mut Element) -> Result<(), Refused> {
    if matches!(e.name.as_str(), "curve" | "polygon") && e.ns.as_deref() == Some(RENDER2) && e.elements().any(|c| c.name == "listOfCurveSegments") {
        return Err(refuse(Refusal::Unsupported, "convert layout: a render curve written with curveSegments, which render does not have"));
    }
    // A line ending's bounding box is layout's in Level 3; Level 2 files may leave it in render's namespace.
    if e.name == "lineEnding" {
        for c in e.elements_mut().filter(|c| c.name == "boundingBox") {
            into_layout(c);
        }
    }
    e.remove_children(|c| c.name.starts_with("listOf") && c.elements().next().is_none() && c.attrs.is_empty());
    for c in e.elements_mut() {
        level3_shape(c)?;
    }
    Ok(())
}

/// Level 2's annotations to the Level 3 packages.
fn to_packages(s: &mut Sbml) -> Result<bool, Refused> {
    let core = s.core.clone();
    let version = s.version;
    let m = s.model_mut().expect("model");
    let mut lists = take_annotated(m, &core, LAYOUT2, "listOfLayouts");
    if lists.len() > 1 {
        return Err(refuse(Refusal::Unsupported, "convert layout: the model's annotation has two listOfLayouts"));
    }
    if version == 1 {
        species_references(m, &core, |sr| {
            if let Some(id) = take_annotated(sr, &core, LAYOUT2, "layoutId").first().and_then(|l| l.attr("id")) {
                sr.set_attr("id", id);
            }
        });
    }
    level::to_l3v1(s)?;
    let core = s.core.clone();
    let Some(mut list) = lists.pop() else { return Ok(true) };

    let mut render = false;
    let lift = |e: &mut Element, name: &str, render: &mut bool| {
        let found = take_annotated(e, &core, RENDER2, name);
        *render |= !found.is_empty();
        e.children.extend(found.into_iter().map(Node::El));
    };
    lift(&mut list, "listOfGlobalRenderInformation", &mut render);
    for l in list.elements_mut().filter(|e| e.is(LAYOUT2, "layout")) {
        lift(l, "listOfRenderInformation", &mut render);
    }
    // render's attributes on layout elements (objectRole) count as well
    list.walk(&mut |e| render |= e.attrs.iter().any(|a| a.ns.as_deref() == Some(RENDER2)));
    level3_shape(&mut list)?;
    rename(&mut list, [LAYOUT2, RENDER2], [LAYOUT3, RENDER3]);
    declare(&mut list, "layout", LAYOUT3);
    s.model_mut().expect("model").children.push(Node::El(list));

    let root = &mut s.xml.root;
    declare(root, "layout", LAYOUT3);
    root.set_attr_ns(LAYOUT3, "layout", "required", "false");
    if render {
        declare(root, "render", RENDER3);
        root.set_attr_ns(RENDER3, "render", "required", "false");
    }
    Ok(true)
}

/// The Level 3 packages to Level 2's annotations.
fn to_annotations(s: &mut Sbml, version: u32) -> Result<bool, Refused> {
    let core = s.core.clone();
    let m = s.model_mut().expect("model");
    let list = m.child(LAYOUT3, "listOfLayouts").cloned();
    m.remove_children(|e| e.is(LAYOUT3, "listOfLayouts"));
    if version == 1 {
        species_references(m, &core, |sr| {
            if let Some(id) = sr.attr("id").map(str::to_string) {
                sr.remove_attr("id");
                let mut l = Element::new(LAYOUT2, "layoutId");
                l.decls.push((None, LAYOUT2.to_string()));
                l.set_attr("id", &id);
                annotation(sr, &core).children.push(Node::El(l));
            }
        });
    }
    // only the layout and render packages may be left to remove
    let root = &mut s.xml.root;
    root.decls.retain(|(_, u)| u != LAYOUT3 && u != RENDER3);
    root.attrs.retain(|a| !matches!(a.ns.as_deref(), Some(LAYOUT3 | RENDER3)));
    level::to_l2(s, version)?;
    let core = s.core.clone();
    let Some(mut list) = list else { return Ok(true) };

    // render information goes into an annotation, after notes
    let sink = |e: &mut Element, name: &str| {
        let found: Vec<Element> = e.elements().filter(|c| c.is(RENDER3, name)).cloned().collect();
        if found.is_empty() {
            return;
        }
        e.remove_children(|c| c.is(RENDER3, name));
        annotation(e, &core).children.extend(found.into_iter().map(Node::El));
    };
    sink(&mut list, "listOfGlobalRenderInformation");
    for l in list.elements_mut().filter(|e| e.is(LAYOUT3, "layout")) {
        sink(l, "listOfRenderInformation");
    }
    rename(&mut list, [LAYOUT3, RENDER3], [LAYOUT2, RENDER2]);
    declare(&mut list, "layout", LAYOUT2);
    list.walk_mut(&mut |e| {
        if e.ns.as_deref() == Some(RENDER2) && e.name.starts_with("listOf") && e.name.ends_with("RenderInformation") {
            declare(e, "render", RENDER2);
        }
    });
    if list.elements().next().is_some() {
        let m = s.model_mut().expect("model");
        annotation(m, &core).children.push(Node::El(list));
    }
    Ok(true)
}

/// convert layout: to Level 3 Version 1, or to Level 2 Version 1 or 4 (libSBML's default: the other level).
pub fn layout(s: &mut Sbml, p: &Properties) -> Result<bool, Refused> {
    if s.model().is_none() {
        return Err(refuse(Refusal::Failed, "the document has no model"));
    }
    let (level, version) = p.target.unwrap_or(if s.level < 3 { (3, 1) } else { (2, 4) });
    if s.level == 1 {
        return Err(refuse(Refusal::Unsupported, "convert layout: a Level 1 model is not handled"));
    }
    match (level, version) {
        (3, 1) if s.level == 2 => to_packages(s),
        (2, 1 | 4) if s.level == 3 => to_annotations(s, version),
        (l, _) if l == s.level => Ok(false),
        _ => Err(refuse(Refusal::Unsupported, format!("convert layout: Level {level} Version {version} is not a target handled"))),
    }
}
