//! flatten comp: the hierarchical model of the comp package as one model, with libSBML 5.22's algorithm
//! (`CompFlatteningConverter`, `CompModelPlugin::flattenModel`): submodels instantiated (model definitions and
//! external ones, read from files relative to `basePath`), every port, deletion, replaced element and replacement
//! resolved, each instance's ids and metaids prefixed `<submodel>__` (made unique), replacements and their
//! conversion factors performed, time and extent conversion factors applied, what is deleted or replaced removed, and
//! the instances' lists appended to the top model's.
//!
//! What cannot be flattened without loss is refused by name: a required package libSBML does not know, content of a
//! package whose references this crate cannot rename inside a submodel (render, spatial, multi, unknown ones; libSBML
//! strips them), a submodel model's `conversionFactor`, references that do not resolve or are used twice, and
//! `leavePorts`. Packages named in `stripPackages` are removed, as asked.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::doc::{Sbml, MATHML, MODEL_ORDER};
use super::math;
use super::model::{id_list, SIDREFS};
use super::packages::{package_name, strip_uri};
use super::xml::{Attr, Element, Node};
use super::{check_source, refuse, Properties, Refusal, Refused};

const UID: &str = "urn:pkt-sbml:uid";
/// The packages whose references are renamed with a submodel.
const RENAMED: &[&str] = &["comp", "fbc", "layout", "groups", "qual", "distrib"];
/// The packages libSBML 5.22 knows.
const KNOWN: &[&str] = &["comp", "distrib", "fbc", "groups", "layout", "render", "l3v2extendedmath", "multi", "qual", "spatial", "req"];
const UNIT_ATTRS: &[&str] = &["units", "substanceUnits", "timeUnits", "extentUnits", "volumeUnits", "areaUnits", "lengthUnits", "spatialSizeUnits"];
/// SId references of packages beyond [`SIDREFS`].
const MORE_SIDREFS: &[(&str, &str)] = &[
    ("speciesReferenceGlyph", "speciesGlyph"),
    ("textGlyph", "graphicalObject"),
    ("referenceGlyph", "glyph"),
    ("listOfObjectives", "activeObjective"),
];
const MAX_DEPTH: usize = 64;

fn failed(why: impl std::fmt::Display) -> Refused {
    refuse(Refusal::Failed, format!("flatten comp: {why}"))
}

fn unsupported(why: impl std::fmt::Display) -> Refused {
    refuse(Refusal::Unsupported, format!("flatten comp: {why}"))
}

/// The document a model definition comes from.
struct Source {
    doc: Sbml,
    comp: String,
    dir: PathBuf,
    /// The file (empty: the document given).
    file: String,
}

/// An instantiated model: the model element and, per submodel, its id and instance.
struct Instance {
    model: Element,
    subs: Vec<(String, u32, Instance)>,
}

struct Flattener {
    comp: String,
    core: String,
    next: u32,
    strip: Vec<String>,
    /// Namespace declarations and `required` values of the documents models come from.
    packages: BTreeMap<String, (String, Option<String>)>,
}

fn uid(e: &Element) -> u32 {
    e.attr_ns(UID, "n").and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// An `id` in any namespace (core and package ids).
fn id_of(e: &Element) -> Option<&str> {
    e.attrs.iter().find(|a| a.name == "id").map(|a| a.value.as_str())
}

fn any_attr<'a>(e: &'a Element, name: &str) -> Option<&'a str> {
    e.attrs.iter().find(|a| a.name == name && a.ns.as_deref() != Some(UID)).map(|a| a.value.as_str())
}

fn opaque(e: &Element) -> bool {
    matches!(e.name.as_str(), "notes" | "annotation") || e.ns.as_deref() == Some(MATHML)
}

/// Every element of a model but notes, annotations and math, the model first.
fn walk_sbml<'a>(e: &'a Element, f: &mut dyn FnMut(&'a Element)) {
    f(e);
    for c in e.elements().filter(|c| !opaque(c)) {
        walk_sbml(c, f);
    }
}

fn find<'a>(e: &'a Element, pred: &dyn Fn(&Element) -> bool) -> Option<&'a Element> {
    if pred(e) {
        return Some(e);
    }
    e.elements().filter(|c| !opaque(c)).find_map(|c| find(c, pred))
}

fn find_mut<'a>(e: &'a mut Element, pred: &dyn Fn(&Element) -> bool) -> Option<&'a mut Element> {
    if pred(e) {
        return Some(e);
    }
    e.elements_mut().filter(|c| !opaque(c)).find_map(|c| find_mut(c, pred))
}

impl Instance {
    /// The instance (this one or below) that holds the element `n`.
    fn holding_mut(&mut self, n: u32) -> Option<&mut Instance> {
        if find(&self.model, &|e| uid(e) == n).is_some() {
            return Some(self);
        }
        self.subs.iter_mut().find_map(|s| s.2.holding_mut(n))
    }

    fn element(&self, n: u32) -> Option<&Element> {
        find(&self.model, &|e| uid(e) == n).or_else(|| self.subs.iter().find_map(|s| s.2.element(n)))
    }
}

impl Flattener {
    fn number(&mut self, e: &mut Element) {
        if opaque(e) {
            return;
        }
        self.next += 1;
        e.attrs.retain(|a| a.ns.as_deref() != Some(UID));
        e.attrs.push(Attr { ns: Some(UID.into()), prefix: Some("pktuid".into()), name: "n".into(), value: self.next.to_string() });
        for c in e.elements_mut() {
            self.number(c);
        }
    }

    fn read_source(&mut self, text: &str, dir: &Path, file: String) -> Result<Source, Refused> {
        let mut doc = Sbml::read(text).map_err(failed)?;
        for prefix in &self.strip {
            if let Some(u) = doc.package_uri(prefix).map(str::to_string) {
                strip_uri(&mut doc.xml.root, &u);
            }
        }
        for (prefix, u) in doc.packages() {
            let required = doc.xml.root.attr_ns(&u, "required").map(str::to_string);
            if required.as_deref().is_some_and(|r| matches!(r.trim(), "true" | "1")) && !package_name(&u).is_some_and(|n| KNOWN.contains(&n)) {
                return Err(failed(format!("the required package '{prefix}' is not known")));
            }
            self.packages.entry(u).or_insert((prefix, required));
        }
        let comp = doc.packages().into_iter().find(|p| package_name(&p.1) == Some("comp")).map(|p| p.1).unwrap_or_else(|| self.comp.clone());
        Ok(Source { doc, comp, dir: dir.to_path_buf(), file })
    }

    /// The model `model_ref` of a document, instantiated. `None`: the document's main model.
    fn model(&mut self, src: &Source, model_ref: Option<&str>, seen: &mut Vec<(String, String)>) -> Result<Instance, Refused> {
        let key = (src.file.clone(), model_ref.unwrap_or("").to_string());
        if seen.contains(&key) || seen.len() > MAX_DEPTH {
            return Err(failed(format!("the model '{}' contains itself", key.1)));
        }
        seen.push(key);
        let out = self.model_inner(src, model_ref, seen);
        seen.pop();
        out
    }

    fn model_inner(&mut self, src: &Source, model_ref: Option<&str>, seen: &mut Vec<(String, String)>) -> Result<Instance, Refused> {
        let root = &src.doc.xml.root;
        let comp = src.comp.as_str();
        let named = |e: &Element| model_ref.is_none() || any_attr(e, "id") == model_ref;
        let main = src.doc.model().filter(|m| named(m));
        let definition = root.child(comp, "listOfModelDefinitions").and_then(|l| l.elements().find(|e| e.name == "modelDefinition" && named(e)));
        let model = match (main, definition) {
            (Some(m), _) => m.clone(),
            (None, Some(d)) => {
                let mut m = d.clone();
                m.ns = Some(self.core.clone());
                m.prefix = None;
                m.name = "model".into();
                m
            }
            (None, None) => {
                let external = root
                    .child(comp, "listOfExternalModelDefinitions")
                    .and_then(|l| l.elements().find(|e| e.name == "externalModelDefinition" && named(e)))
                    .ok_or_else(|| failed(format!("there is no model '{}'", model_ref.unwrap_or(""))))?;
                let source = any_attr(external, "source").ok_or_else(|| failed("an external model definition without source"))?;
                let path = source.strip_prefix("file:").unwrap_or(source);
                let path = src.dir.join(path);
                let text = std::fs::read_to_string(&path).map_err(|_| failed(format!("the external model source '{source}' cannot be read")))?;
                let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
                let next = self.read_source(&text, &dir, path.to_string_lossy().into_owned())?;
                if next.doc.core != src.doc.core {
                    return Err(failed(format!("the external model '{source}' is of another SBML level or version")));
                }
                let r = any_attr(external, "modelRef").map(str::to_string);
                return self.model(&next, r.as_deref(), seen);
            }
        };
        let mut model = model;
        self.number(&mut model);
        let mut subs = vec![];
        let submodels: Vec<(u32, Option<String>, Option<String>)> = model
            .child(&self.comp, "listOfSubmodels")
            .or_else(|| model.child(comp, "listOfSubmodels"))
            .into_iter()
            .flat_map(Element::elements)
            .filter(|e| e.name == "submodel")
            .map(|e| (uid(e), any_attr(e, "id").map(str::to_string), any_attr(e, "modelRef").map(str::to_string)))
            .collect();
        for (n, id, r) in submodels {
            let (Some(id), Some(r)) = (id, r) else { return Err(failed("a submodel without id or modelRef")) };
            let inst = self.model(src, Some(&r), seen)?;
            subs.push((id, n, inst));
        }
        Ok(Instance { model, subs })
    }
}

/// An element an SBaseRef (port, deletion, replaced element, replacement) names, in the instance `inst`: (the element,
/// the direct reference: the port where one was named).
fn referenced(inst: &Instance, r: &Element, depth: usize) -> Result<(u32, u32), Refused> {
    if depth > MAX_DEPTH {
        return Err(failed("references that do not end"));
    }
    let what = |k: &str, v: &str| failed(format!("the {k} '{v}' of a {} names nothing", r.name));
    let (mut target, mut direct) = if let Some(v) = any_attr(r, "portRef") {
        let port = find(&inst.model, &|e| e.name == "port" && any_attr(e, "id") == Some(v)).ok_or_else(|| what("portRef", v))?;
        let (t, _) = referenced(inst, port, depth + 1)?;
        (t, uid(port))
    } else if let Some(v) = any_attr(r, "idRef") {
        let e = find(&inst.model, &|e| {
            !matches!(e.name.as_str(), "unitDefinition" | "localParameter" | "port" | "model") && id_of(e) == Some(v)
        })
        .ok_or_else(|| what("idRef", v))?;
        (uid(e), uid(e))
    } else if let Some(v) = any_attr(r, "unitRef") {
        let e = find(&inst.model, &|e| e.name == "unitDefinition" && id_of(e) == Some(v)).ok_or_else(|| what("unitRef", v))?;
        (uid(e), uid(e))
    } else if let Some(v) = any_attr(r, "metaIdRef") {
        let e = find(&inst.model, &|e| any_attr(e, "metaid") == Some(v)).ok_or_else(|| what("metaIdRef", v))?;
        (uid(e), uid(e))
    } else {
        return Err(failed(format!("a {} that names nothing", r.name)));
    };
    // libSBML reads the spelling `sbaseRef` too
    if let Some(nested) = r.elements().find(|e| e.name == "sBaseRef" || e.name == "sbaseRef") {
        let sub = inst.subs.iter().find(|s| s.1 == target).ok_or_else(|| failed("an sBaseRef under a reference that is not to a submodel"))?;
        (target, direct) = referenced(&sub.2, nested, depth + 1)?;
    }
    Ok((target, direct))
}

#[derive(Default)]
struct References {
    /// replacedElement / replacedBy / deletion element -> what it names.
    target: HashMap<u32, u32>,
    used: HashSet<u32>,
    /// What a replacedBy names (several may name one).
    replaced_bys: HashSet<u32>,
    /// The deletions a replacedElement names (several may name one).
    deletions_replaced: HashSet<u32>,
}

/// Resolves every reference before anything is renamed, refusing an object referenced twice.
fn resolve(inst: &Instance, out: &mut References) -> Result<(), Refused> {
    let twice = || failed("an element is referenced by more than one port, deletion, replacedElement or replacedBy");
    let mut found: Vec<(&Element, Option<&Element>)> = vec![];
    let mut parents: Vec<&Element> = vec![];
    walk_sbml(&inst.model, &mut |e| parents.push(e));
    for p in &parents {
        for c in p.elements() {
            if matches!(c.name.as_str(), "port" | "deletion" | "replacedElement" | "replacedBy") {
                found.push((c, Some(*p)));
            }
        }
    }
    for (r, parent) in found {
        let parent = parent.expect("parent");
        let sub_of = |id: &str| inst.subs.iter().find(|s| s.0 == id).ok_or_else(|| failed(format!("there is no submodel '{id}'")));
        let (target, direct) = match r.name.as_str() {
            "port" => referenced(inst, r, 0)?,
            "deletion" => {
                // the submodel holding the deletion
                let owner = find(&inst.model, &|e| e.name == "submodel" && e.elements().any(|l| l.elements().any(|d| uid(d) == uid(r))))
                    .ok_or_else(|| failed("a deletion outside a submodel"))?;
                let sub = inst.subs.iter().find(|s| s.1 == uid(owner)).ok_or_else(|| failed("a deletion outside a submodel"))?;
                referenced(&sub.2, r, 0)?
            }
            _ => {
                let id = any_attr(r, "submodelRef").ok_or_else(|| failed(format!("a {} without submodelRef", r.name)))?;
                let sub = sub_of(id)?;
                if let Some(d) = any_attr(r, "deletion") {
                    // replaces a deletion: nothing further to perform, but the deletion is used once
                    let key = find(&inst.model, &|e| e.name == "deletion" && any_attr(e, "id") == Some(d)).map(uid);
                    let key = key.ok_or_else(|| failed(format!("there is no deletion '{d}'")))?;
                    if !out.deletions_replaced.insert(key) {
                        continue;
                    }
                    if !out.used.insert(key) {
                        return Err(twice());
                    }
                    continue;
                }
                referenced(&sub.2, r, 0)?
            }
        };
        out.target.insert(uid(r), target);
        if r.name == "replacedBy" {
            // the holder of a replacedBy is used by it alone
            if !out.used.insert(uid(parent)) {
                return Err(failed("an element with a replacedBy is also referenced otherwise"));
            }
            if !out.replaced_bys.insert(direct) {
                continue;
            }
        }
        if !out.used.insert(direct) {
            return Err(twice());
        }
    }
    for s in &inst.subs {
        resolve(&s.2, out)?;
    }
    Ok(())
}

/// The prefixes `<submodel><n>__` of an instance's submodels, the number raised while an id or metaid of the model
/// starts with it.
fn prefixes(inst: &Instance) -> Vec<String> {
    let mut names: Vec<&str> = vec![];
    walk_sbml(&inst.model, &mut |e| {
        names.extend(id_of(e));
        names.extend(any_attr(e, "metaid"));
    });
    inst.subs
        .iter()
        .map(|(id, _, _)| {
            (0..)
                .map(|n| if n == 0 { format!("{id}__") } else { format!("{id}{n}__") })
                .find(|p| !names.iter().any(|x| x.starts_with(p.as_str())))
                .expect("a free prefix")
        })
        .collect()
}

#[derive(Default)]
struct Renames {
    sids: HashMap<String, String>,
    units: HashMap<String, String>,
    metaids: HashMap<String, String>,
}

/// Renames the references of a model's elements and math. `locals` shadow ids in a kinetic law's math.
fn rename_refs(e: &mut Element, r: &Renames, locals: &[String]) {
    if matches!(e.name.as_str(), "notes" | "annotation") {
        return;
    }
    if e.is(MATHML, "math") {
        for (old, new) in &r.sids {
            if !locals.contains(old) {
                // a placeholder first: a new id may be another's old one
                math::rename(e, old, &format!("\u{1}{new}"));
            }
        }
        unmark(e);
        rename_cn_units(e, &r.units);
        return;
    }
    let name = e.name.clone();
    for a in e.attrs.iter_mut().filter(|a| a.ns.as_deref() != Some(UID)) {
        let at = a.name.as_str();
        let map = if UNIT_ATTRS.contains(&at) {
            &r.units
        } else if matches!(at, "metaIdRef" | "metaidRef") {
            &r.metaids
        } else if at == "unitRef" {
            &r.units
        } else if SIDREFS.iter().chain(MORE_SIDREFS).any(|(el, x)| *el == name && *x == at) {
            &r.sids
        } else {
            continue;
        };
        if let Some(new) = map.get(&a.value) {
            a.value = new.clone();
        }
    }
    let shadow: Vec<String> = if e.name == "kineticLaw" {
        e.elements()
            .filter(|l| l.name == "listOfLocalParameters")
            .flat_map(|l| l.elements().filter_map(|p| p.attr("id").map(String::from)))
            .collect()
    } else {
        locals.to_vec()
    };
    for c in e.elements_mut() {
        rename_refs(c, r, &shadow);
    }
}

fn unmark(e: &mut Element) {
    if e.name == "ci" || e.name == "csymbol" {
        let t = e.text();
        if t.contains('\u{1}') {
            e.set_text(&t.replace('\u{1}', ""));
        }
        return;
    }
    for c in e.elements_mut() {
        unmark(c);
    }
}

fn rename_cn_units(e: &mut Element, units: &HashMap<String, String>) {
    for a in e.attrs.iter_mut().filter(|a| a.name == "units") {
        if let Some(new) = units.get(&a.value) {
            a.value = new.clone();
        }
    }
    for c in e.elements_mut() {
        rename_cn_units(c, units);
    }
}

/// `rdf:about="#<metaid>"` of an element's annotation follows its metaid (libSBML writes it anew).
fn rename_about(e: &mut Element, old: &str, new: &str) {
    for a in e.attrs.iter_mut().filter(|a| a.name == "about" && a.value.strip_prefix('#') == Some(old)) {
        a.value = format!("#{new}");
    }
    for c in e.elements_mut() {
        rename_about(c, old, new);
    }
}

fn prefix_ids(e: &mut Element, prefix: &str, r: &mut Renames) {
    if opaque(e) {
        return;
    }
    let element = e.name.clone();
    let mut meta = None;
    for a in e.attrs.iter_mut().filter(|a| a.ns.as_deref() != Some(UID)) {
        let new = format!("{prefix}{}", a.value);
        if a.name == "metaid" {
            r.metaids.insert(a.value.clone(), new.clone());
            meta = Some((a.value.clone(), new.clone()));
        } else if a.name == "id" && element != "localParameter" && element != "model" {
            match element.as_str() {
                "unitDefinition" => r.units.insert(a.value.clone(), new.clone()),
                "port" => None,
                _ => r.sids.insert(a.value.clone(), new.clone()),
            };
        } else {
            continue;
        }
        a.value = new;
    }
    if let Some((old, new)) = meta {
        for c in e.elements_mut().filter(|c| c.name == "annotation") {
            rename_about(c, &old, &new);
        }
    }
    for c in e.elements_mut() {
        prefix_ids(c, prefix, r);
    }
}

fn rename_instance(inst: &mut Instance, prefix: &str) {
    let own = prefixes(inst);
    for ((_, _, sub), p) in inst.subs.iter_mut().zip(own) {
        rename_instance(sub, &format!("{prefix}{p}"));
    }
    if prefix.is_empty() {
        return;
    }
    let mut r = Renames::default();
    prefix_ids(&mut inst.model, prefix, &mut r);
    rename_refs(&mut inst.model, &r, &[]);
}

/// Every math element of a model with the local parameters that shadow ids in it.
fn each_math(e: &mut Element, locals: &[String], f: &mut dyn FnMut(&mut Element, &str, Option<&str>, &[String])) {
    let shadow: Vec<String> = if e.name == "kineticLaw" {
        e.elements()
            .filter(|l| l.name == "listOfLocalParameters")
            .flat_map(|l| l.elements().filter_map(|p| p.attr("id").map(String::from)))
            .collect()
    } else {
        locals.to_vec()
    };
    let owner = e.name.clone();
    let variable = e.attr("variable").or(e.attr("symbol")).map(str::to_string);
    for c in e.elements_mut() {
        if c.is(MATHML, "math") {
            f(c, &owner, variable.as_deref(), &shadow);
        } else if !matches!(c.name.as_str(), "notes" | "annotation") {
            each_math(c, &shadow, f);
        }
    }
}

fn replace_in_math(math: &mut Element, id: &str, with: &Element) {
    let map = HashMap::from([(id.to_string(), with.clone())]);
    if let Some(b) = math::body(math).map(|b| math::substitute(b, &map)) {
        if let Some(c) = math.elements_mut().next() {
            *c = b;
        }
    }
}

/// `body` of a math element replaced by `f(body)`.
fn wrap_math(math: &mut Element, f: impl FnOnce(Element) -> Element) {
    if let Some(c) = math.elements_mut().next() {
        let old = std::mem::take(c);
        *c = f(old);
    }
}

struct Replaced {
    target: u32,
    holder: u32,
}

impl Replaced {
    /// `target` takes the id and metaid of `holder` in every reference of the model holding it
    /// (`Replacing::updateIDs`).
    fn update_ids(&self, inst: &mut Instance, metaid_required: bool) -> Result<(), Refused> {
        let holder = inst.element(self.holder).ok_or_else(|| failed("a replacement's element is gone"))?;
        let (id, metaid) = (id_of(holder).map(str::to_string), any_attr(holder, "metaid").map(str::to_string));
        let model = inst.holding_mut(self.target).ok_or_else(|| failed("a replaced element is gone"))?;
        let target = find(&model.model, &|e| uid(e) == self.target).expect("held");
        let (old_id, old_meta, kind) = (id_of(target).map(str::to_string), any_attr(target, "metaid").map(str::to_string), target.name.clone());
        let mut r = Renames::default();
        if let Some(old) = old_id {
            let new = id.clone().ok_or_else(|| failed(format!("the replaced '{old}' has an id and its replacement none")))?;
            match kind.as_str() {
                "unitDefinition" => {
                    r.units.insert(old, new);
                }
                "localParameter" => {
                    let map = HashMap::from([(old.clone(), math::ci(&new))]);
                    let law = find_mut(&mut model.model, &|e| {
                        e.name == "kineticLaw" && e.elements().any(|l| l.elements().any(|p| uid(p) == self.target))
                    });
                    if let Some(math) = law.and_then(|l| l.elements_mut().find(|c| c.is(MATHML, "math"))) {
                        if let Some(b) = math::body(math).map(|b| math::substitute(b, &map)) {
                            *math = math::math(b);
                        }
                    }
                }
                "port" => {}
                _ => {
                    r.sids.insert(old, new);
                }
            }
        }
        if let Some(old) = old_meta {
            match metaid {
                Some(new) => {
                    r.metaids.insert(old, new);
                }
                None if metaid_required => return Err(failed(format!("the replaced metaid '{old}' has no replacement metaid"))),
                None => {}
            }
        }
        rename_refs(&mut model.model, &r, &[]);
        Ok(())
    }

    /// The replacement's id in the replaced element's model divided by the factor, assignments to it multiplied
    /// (`Replacing::performConversions`).
    fn convert(&self, inst: &mut Instance, factors: &[String]) -> Result<(), Refused> {
        let Some(id) = inst.element(self.holder).and_then(id_of).map(str::to_string) else { return Ok(()) };
        if factors.is_empty() {
            return Ok(());
        }
        let factor = match factors {
            [one] => math::ci(one),
            many => math::apply("times", many.iter().map(|f| math::ci(f)).collect()),
        };
        let model = inst.holding_mut(self.target).ok_or_else(|| failed("a replaced element is gone"))?;
        let divided = math::apply("divide", vec![math::ci(&id), factor.clone()]);
        each_math(&mut model.model, &[], &mut |math, owner, variable, locals| {
            if locals.contains(&id) {
                return;
            }
            replace_in_math(math, &id, &divided);
            if variable == Some(id.as_str()) && matches!(owner, "assignmentRule" | "rateRule" | "initialAssignment" | "eventAssignment") {
                wrap_math(math, |b| math::apply("times", vec![b, factor.clone()]));
            }
        });
        Ok(())
    }
}

/// The replacements an element's replacedElement and replacedBy children name, performed onto `holder`; what they
/// name is collected for removal (`replaceWithAndMaybeDelete`).
fn replace(inst: &mut Instance, r: u32, holder: u32, factors: &[String], refs: &References, remove: &mut HashSet<u32>, depth: usize) -> Result<(), Refused> {
    if depth > MAX_DEPTH {
        return Err(failed("replacements that do not end"));
    }
    let Some(&target) = refs.target.get(&r) else { return Ok(()) };
    let own = inst.element(r).and_then(|e| any_attr(e, "conversionFactor")).map(str::to_string);
    let mut factors = factors.to_vec();
    factors.extend(own);
    let replaced = Replaced { target, holder };
    replaced.update_ids(inst, true)?;
    replaced.convert(inst, &factors)?;
    let nested: Vec<u32> = inst
        .element(target)
        .into_iter()
        .flat_map(Element::elements)
        .flat_map(|c| if c.name == "listOfReplacedElements" { c.elements().collect() } else { vec![c] })
        .filter(|c| matches!(c.name.as_str(), "replacedElement" | "replacedBy"))
        .map(uid)
        .collect();
    for n in nested {
        replace(inst, n, holder, &factors, refs, remove, depth + 1)?;
    }
    remove.insert(target);
    Ok(())
}

/// (holder element, reference) of every `name` element of a model.
fn holders(model: &Element, name: &str) -> Vec<(u32, u32)> {
    let mut out = vec![];
    walk_sbml(model, &mut |e| {
        for c in e.elements() {
            if name == "replacedBy" && c.name == name {
                out.push((uid(e), uid(c)));
            }
            if name == "replacedElement" && c.name == "listOfReplacedElements" {
                out.extend(c.elements().filter(|x| x.name == name).map(|x| (uid(e), uid(x))));
            }
        }
    });
    out
}

/// Time and extent conversion factors of a submodel applied to its instance
/// (`Submodel::convertTimeAndExtentWith`).
fn convert_time_extent(flat: &mut Flattener, inst: &mut Instance, tcf: Option<&str>, xcf: Option<&str>) -> Result<(), Refused> {
    if tcf.is_none() && xcf.is_none() {
        return Ok(());
    }
    // the factor of a kinetic law: xcf / tcf
    let factor = match (xcf, tcf) {
        (Some(x), Some(t)) => math::apply("divide", vec![math::ci(x), math::ci(t)]),
        (Some(x), None) => math::ci(x),
        (None, Some(t)) => math::apply("divide", vec![math::cn_int(1), math::ci(t)]),
        (None, None) => unreachable!(),
    };
    // every reaction id in math is its rate in the submodel's units: id / factor
    let reactions: Vec<String> = inst
        .model
        .elements()
        .filter(|l| l.name == "listOfReactions")
        .flat_map(|l| l.elements().filter_map(|r| r.attr("id").map(String::from)))
        .collect();
    for id in reactions {
        let divided = math::apply("divide", vec![math::ci(&id), factor.clone()]);
        each_math(&mut inst.model, &[], &mut |math, _, _, locals| {
            if !locals.contains(&id) {
                replace_in_math(math, &id, &divided);
            }
        });
    }
    each_math(&mut inst.model, &[], &mut |math, owner, _, _| {
        if let Some(t) = tcf {
            if owner == "rateRule" {
                wrap_math(math, |b| math::apply("divide", vec![b, math::ci(t)]));
            }
            if let Some(b) = math.elements_mut().next() {
                time_of(b, t);
            }
            if owner == "delay" {
                wrap_math(math, |b| math::apply("times", vec![math::ci(t), b]));
            }
        }
        if owner == "kineticLaw" {
            wrap_math(math, |b| math::apply("times", vec![factor.clone(), b]));
        }
    });
    // nested submodels' factors are multiplied by these
    let nested: Vec<u32> = inst.subs.iter().map(|s| s.1).collect();
    let mut added = vec![];
    let mut taken: BTreeSet<String> = BTreeSet::new();
    walk_sbml(&inst.model, &mut |e| taken.extend(id_of(e).map(str::to_string)));
    for n in nested {
        for (attr, outer) in [("timeConversionFactor", tcf), ("extentConversionFactor", xcf)] {
            let Some(outer) = outer else { continue };
            let sm = find_mut(&mut inst.model, &|e| uid(e) == n).expect("submodel");
            let ns = sm.ns.clone().unwrap_or_default();
            let own = any_attr(sm, attr).map(str::to_string);
            let new = match &own {
                None => outer.to_string(),
                Some(own) => {
                    let base = format!("{own}_times_{outer}");
                    let name = (0..)
                        .map(|i| if i == 0 { base.clone() } else { format!("{base}_{i}") })
                        .find(|x| !taken.contains(x))
                        .expect("a free id");
                    taken.insert(name.clone());
                    added.push((name.clone(), own.clone(), outer.to_string()));
                    name
                }
            };
            match sm.attrs.iter_mut().find(|a| a.name == attr) {
                Some(a) => a.value = new,
                None => {
                    let prefix = sm.prefix.clone().unwrap_or_else(|| "comp".into());
                    sm.set_attr_ns(&ns, &prefix, attr, &new);
                }
            }
        }
    }
    let core = flat.core.clone();
    for (name, a, b) in added {
        let mut p = Element::new(&core, "parameter");
        p.set_attr("id", &name);
        p.set_attr("constant", "true");
        flat.number(&mut p);
        inst.model.child_or_insert(&core, "listOfParameters", MODEL_ORDER).children.push(Node::El(p));
        let mut ia = Element::new(&core, "initialAssignment");
        ia.set_attr("symbol", &name);
        ia.children.push(Node::El(math::math(math::apply("times", vec![math::ci(&a), math::ci(&b)]))));
        flat.number(&mut ia);
        inst.model.child_or_insert(&core, "listOfInitialAssignments", MODEL_ORDER).children.push(Node::El(ia));
    }
    Ok(())
}

/// The time symbol divided by the time factor, a delay's time multiplied by it.
fn time_of(e: &mut Element, tcf: &str) {
    if math::csymbol(e, math::TIME) {
        let time = std::mem::take(e);
        *e = math::apply("divide", vec![time, math::ci(tcf)]);
        return;
    }
    for c in e.elements_mut() {
        time_of(c, tcf);
    }
    let delay = e.name == "apply" && e.elements().next().is_some_and(|h| math::csymbol(h, math::DELAY));
    if delay && e.elements().count() == 3 {
        if let Some(t) = e.elements_mut().nth(2) {
            let old = std::mem::take(t);
            *t = math::apply("times", vec![math::ci(tcf), old]);
        }
    }
}

/// The replacements of an instance and those below it, in libSBML's order.
fn replacements(flat: &mut Flattener, inst: &mut Instance, refs: &References, remove: &mut HashSet<u32>) -> Result<(), Refused> {
    for (holder, r) in holders(&inst.model, "replacedElement") {
        replace(inst, r, holder, &[], refs, remove, 0)?;
    }
    for i in 0..inst.subs.len() {
        let n = inst.subs[i].1;
        let sm = find(&inst.model, &|e| uid(e) == n).expect("submodel");
        let tcf = any_attr(sm, "timeConversionFactor").map(str::to_string);
        let xcf = any_attr(sm, "extentConversionFactor").map(str::to_string);
        let sub = &mut inst.subs[i].2;
        convert_time_extent(flat, sub, tcf.as_deref(), xcf.as_deref())?;
        replacements(flat, sub, refs, remove)?;
    }
    for (holder, r) in holders(&inst.model, "replacedBy") {
        let Some(&target) = refs.target.get(&r) else { continue };
        Replaced { target, holder }.update_ids(inst, false)?;
        let h = inst.element(holder).expect("holder");
        let (id, metaid) = (id_of(h).map(str::to_string), any_attr(h, "metaid").map(str::to_string));
        let model = inst.holding_mut(target).ok_or_else(|| failed("a replacement is gone"))?;
        let t = find_mut(&mut model.model, &|e| uid(e) == target).expect("held");
        for (name, value) in [("id", id), ("metaid", metaid)] {
            if let Some(v) = value {
                let old = match t.attrs.iter_mut().find(|a| a.name == name) {
                    Some(a) => Some(std::mem::replace(&mut a.value, v.clone())),
                    None => {
                        t.set_attr(name, &v);
                        None
                    }
                };
                if let Some(old) = old.filter(|_| name == "metaid") {
                    for c in t.elements_mut().filter(|c| c.name == "annotation") {
                        rename_about(c, &old, &v);
                    }
                }
            }
        }
        remove.insert(holder);
    }
    Ok(())
}

/// What the submodels' deletions name.
fn deletions(inst: &Instance, refs: &References, remove: &mut HashSet<u32>) {
    walk_sbml(&inst.model, &mut |e| {
        // a deletion that an outer one deletes is not performed
        if e.name == "deletion" && !remove.contains(&uid(e)) {
            remove.extend(refs.target.get(&uid(e)));
        }
    });
    for s in &inst.subs {
        deletions(&s.2, refs, remove);
    }
}

fn prune(e: &mut Element, remove: &HashSet<u32>) {
    e.remove_children(|c| !opaque(c) && remove.contains(&uid(c)));
    let mut emptied = vec![];
    for c in e.elements_mut().filter(|c| !opaque(c)) {
        let had = is_list(c) && c.elements().any(|x| !opaque(x));
        prune(c, remove);
        if had && c.elements().all(opaque) {
            emptied.push(uid(c));
        }
    }
    // a list this emptied goes
    e.remove_children(|c| !opaque(c) && emptied.contains(&uid(c)));
}

fn prune_instance(inst: &mut Instance, remove: &HashSet<u32>) {
    prune(&mut inst.model, remove);
    // a deleted or replaced submodel goes with its instance
    inst.subs.retain(|s| !remove.contains(&s.1));
    for s in &mut inst.subs {
        prune_instance(&mut s.2, remove);
    }
}

fn is_list(e: &Element) -> bool {
    e.name.starts_with("listOf")
}

/// The instances' lists appended to `top`, depth first.
fn append(top: &mut Element, inst: &Instance, comp: &str, flat_core: &str) -> Result<(), Refused> {
    for (id, _, sub) in &inst.subs {
        if sub.model.attrs.iter().any(|a| a.name == "conversionFactor") {
            return Err(unsupported(format!("the model of submodel '{id}' has a conversionFactor, which its species would lose")));
        }
        for list in sub.model.elements().filter(|l| is_list(l) && l.ns.as_deref() != Some(comp)) {
            if list.elements().all(|c| matches!(c.name.as_str(), "notes" | "annotation")) {
                continue;
            }
            let ns = list.ns.clone().unwrap_or_default();
            if top.child(&ns, &list.name).is_none() {
                let mut new = list.clone();
                new.children.clear();
                if ns == flat_core {
                    let into = top.child_or_insert(&ns, &list.name, MODEL_ORDER);
                    into.attrs = new.attrs;
                } else {
                    top.children.push(Node::El(new));
                }
            }
            let into = top.child_mut(&ns, &list.name).expect("added");
            into.children.extend(list.elements().filter(|c| !matches!(c.name.as_str(), "notes" | "annotation")).cloned().map(Node::El));
        }
        append(top, sub, comp, flat_core)?;
    }
    Ok(())
}

/// The content of a submodel's instance that cannot be renamed with it.
fn foreign(inst: &Instance) -> Option<String> {
    for (_, _, sub) in &inst.subs {
        let mut found = None;
        walk_sbml(&sub.model, &mut |e| {
            for u in e.ns.iter().chain(e.attrs.iter().filter_map(|a| a.ns.as_ref())) {
                if u.starts_with("http://www.sbml.org/sbml/level3/") && !u.ends_with("/core") {
                    let name = package_name(u).unwrap_or(u);
                    if !RENAMED.contains(&name) {
                        found = Some(name.to_string());
                    }
                }
            }
        });
        if annotation_has(&sub.model, "listOfGeneAssociations") {
            found = Some("fbc version 1 gene association".into());
        }
        if let Some(f) = found.or_else(|| foreign(sub)) {
            return Some(f);
        }
    }
    None
}

fn annotation_has(e: &Element, name: &str) -> bool {
    e.elements().any(|a| a.name == "annotation" && a.elements().any(|c| c.name == name))
}

/// Removes comp's elements and attributes and the numbering.
fn clean(e: &mut Element, comp: &str, keep_comp: bool) {
    e.attrs.retain(|a| a.ns.as_deref() != Some(UID) && (keep_comp || a.ns.as_deref() != Some(comp)));
    if !keep_comp {
        e.decls.retain(|d| d.1 != comp);
        e.remove_children(|c| c.ns.as_deref() == Some(comp));
    }
    for c in e.elements_mut() {
        if !matches!(c.name.as_str(), "notes" | "annotation") {
            clean(c, comp, keep_comp);
        }
    }
}

pub fn flatten(s: &mut Sbml, text: &str, p: &Properties) -> Result<bool, Refused> {
    let Some(comp) = s.packages().into_iter().find(|u| package_name(&u.1) == Some("comp")).map(|u| u.1) else {
        return Ok(false);
    };
    if s.model().is_none() {
        return Err(refuse(Refusal::InvalidObject, "the document has no model"));
    }
    if p.flag("leavePorts", false) {
        return Err(unsupported("leavePorts is not implemented"));
    }
    if p.flag("performValidation", true) {
        check_source(text)?;
    }
    let definitions = p.flag("listModelDefinitions", false);
    let mut flat = Flattener { comp: comp.clone(), core: s.core.clone(), next: 0, strip: id_list(p.get("stripPackages")), packages: BTreeMap::new() };
    let base = match p.get("basePath") {
        "" => PathBuf::from("."),
        b => PathBuf::from(b),
    };
    let src = flat.read_source(text, &base, String::new())?;
    let mut inst = flat.model(&src, None, &mut vec![])?;
    if let Some(name) = foreign(&inst) {
        return Err(unsupported(format!("the {name} content of a submodel cannot be renamed with it")));
    }
    let mut refs = References::default();
    resolve(&inst, &mut refs)?;
    let mut remove = HashSet::new();
    deletions(&inst, &refs, &mut remove);
    let now: HashSet<u32> = remove
        .iter()
        .copied()
        .filter(|n| inst.element(*n).is_some_and(|e| matches!(e.name.as_str(), "localParameter" | "replacedElement" | "replacedBy" | "deletion")))
        .collect();
    prune_instance(&mut inst, &now);
    rename_instance(&mut inst, "");
    replacements(&mut flat, &mut inst, &refs, &mut remove)?;
    prune_instance(&mut inst, &remove);
    let mut model = inst.model.clone();
    append(&mut model, &inst, &comp, &flat.core)?;

    // the stripped packages' declarations and the other documents' packages
    let mut root = src.doc.xml.root.clone();
    for (uri, (prefix, required)) in &flat.packages {
        if *uri == comp || root.decls.iter().any(|d| d.1 == *uri) {
            continue;
        }
        let used = find(&model, &|e| e.ns.as_deref() == Some(uri) || e.attrs.iter().any(|a| a.ns.as_deref() == Some(uri))).is_some();
        if used {
            root.decls.push((Some(prefix.clone()), uri.clone()));
            if let Some(r) = required {
                root.set_attr_ns(uri, prefix, "required", r);
            }
        }
    }
    let core = flat.core.clone();
    // as libSBML, fbc version 2's strict is required
    if let Some(fbc) = flat.packages.keys().find(|u| package_name(u) == Some("fbc") && u.ends_with("/version2")) {
        if model.attr_ns(fbc, "strict").is_none() && root.decls.iter().any(|d| d.1 == *fbc) {
            model.set_attr_ns(fbc, &flat.packages[fbc].0, "strict", "false");
        }
    }
    // Level 3 Version 2 has no `fast`
    if s.l3v2() {
        if let Some(l) = model.child_mut(&core, "listOfReactions") {
            for r in l.elements_mut() {
                r.remove_attr("fast");
            }
        }
    }
    let at = root.children.iter().position(|c| matches!(c, Node::El(e) if e.is(&core, "model"))).ok_or_else(|| failed("no model"))?;
    root.children[at] = Node::El(model);
    clean(&mut root, &comp, definitions);
    if definitions {
        // the definitions stay, the submodel structure of the model goes
        if let Some(m) = root.child_mut(&core, "model") {
            drop_comp(m, &comp);
        }
    }
    s.xml.root = root;
    Ok(true)
}

fn drop_comp(e: &mut Element, comp: &str) {
    e.attrs.retain(|a| a.ns.as_deref() != Some(comp));
    e.remove_children(|c| c.ns.as_deref() == Some(comp));
    for c in e.elements_mut() {
        drop_comp(c, comp);
    }
}
