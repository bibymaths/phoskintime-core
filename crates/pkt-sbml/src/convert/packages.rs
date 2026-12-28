//! Converters of packages: stripPackage, distrib to annotations, fbc v1 <-> v2, COBRA <-> fbc, layout L2 <-> L3.
//!
//! Each follows libSBML 5.22's converter of the same name (`SBMLStripPackageConverter`,
//! `DistribToAnnotationConverter`, `FbcV1ToV2Converter`, `FbcV2ToV1Converter`, ...) on the XML tree: package
//! elements and attributes are those in the package's namespace outside notes and annotations.

use std::collections::{BTreeMap, BTreeSet};

use super::doc::{Sbml, MATHML, MODEL_ORDER};
use super::math;
use super::model::id_list;
use super::xml::{parse, Element, Node};
use super::{refuse, Properties, Refusal, Refused};


/// The packages libSBML 5.22 knows (its registry); others are "unrecognized".
const KNOWN: &[&str] = &["comp", "distrib", "fbc", "groups", "layout", "render", "l3v2extendedmath", "multi", "qual", "spatial"];

/// The package name of a Level 3 package namespace (`.../level3/version1/fbc/version2` -> `fbc`).
pub(super) fn package_name(uri: &str) -> Option<&str> {
    let rest = uri.strip_prefix("http://www.sbml.org/sbml/level3/version")?;
    let mut parts = rest.split('/');
    parts.next()?;
    let name = parts.next()?;
    parts.next()?.strip_prefix("version")?;
    Some(name)
}

pub(super) fn is_notes_or_annotation(e: &Element) -> bool {
    matches!(e.name.as_str(), "notes" | "annotation") && e.ns.as_deref().is_some_and(|n| n.starts_with("http://www.sbml.org/sbml/"))
}

/// Removes every element and attribute in namespace `uri` (outside notes and annotations) and its declarations;
/// whether anything was there.
pub(super) fn strip_uri(e: &mut Element, uri: &str) -> bool {
    let mut any = false;
    let n = e.attrs.len();
    e.attrs.retain(|a| a.ns.as_deref() != Some(uri));
    any |= e.attrs.len() != n;
    let n = e.decls.len();
    e.decls.retain(|(_, u)| u != uri);
    any |= e.decls.len() != n;
    any |= e.remove_children(|c| c.ns.as_deref() == Some(uri)) > 0;
    for c in e.elements_mut() {
        if !is_notes_or_annotation(c) {
            any |= strip_uri(c, uri);
        }
    }
    any
}

/// Moves every element and attribute (outside notes and annotations) and declaration of namespace `from` to `to`.
fn rename_uri(e: &mut Element, from: &str, to: &str) {
    if e.ns.as_deref() == Some(from) {
        e.ns = Some(to.to_string());
    }
    for a in &mut e.attrs {
        if a.ns.as_deref() == Some(from) {
            a.ns = Some(to.to_string());
        }
    }
    for d in &mut e.decls {
        if d.1 == from {
            d.1 = to.to_string();
        }
    }
    for c in e.elements_mut() {
        if !is_notes_or_annotation(c) {
            rename_uri(c, from, to);
        }
    }
}

/// stripPackage: the packages named in `package` (prefixes, comma separated) disabled, their elements and
/// attributes removed; with `stripAllUnrecognized`, every package libSBML does not know as well. A package the
/// document does not use is no change.
pub fn strip_package(s: &mut Sbml, p: &Properties) -> Result<bool, Refused> {
    let mut uris = vec![];
    let packages = s.packages();
    if p.flag("stripAllUnrecognized", false) {
        for (_, u) in packages.iter().rev() {
            if !package_name(u).is_some_and(|n| KNOWN.contains(&n)) {
                uris.push(u.clone());
            }
        }
    }
    for prefix in id_list(p.get("package")) {
        if let Some(u) = s.package_uri(&prefix) {
            uris.push(u.to_string());
        }
    }
    let mut changed = false;
    for u in uris {
        changed |= strip_uri(&mut s.xml.root, &u);
        // fbc version 1 keeps its gene associations in the model's annotation (libSBML reads them as fbc content)
        if u == FBC1 {
            let core = s.core.clone();
            if let Some(m) = s.model_mut() {
                if let Some(a) = m.child_mut(&core, "annotation") {
                    changed |= a.remove_children(|e| e.is(FBC1, "listOfGeneAssociations")) > 0;
                    if a.elements().next().is_none() {
                        m.remove_children(|e| e.is(&core, "annotation"));
                    }
                }
            }
        }
    }
    Ok(changed)
}

/// libSBML reads an objective's fluxes from `listOfFluxes` or `listOfFluxObjectives` and writes
/// `listOfFluxObjectives` (every fbc version): the converters write that name.
pub(super) fn flux_objectives_name(m: &mut Element, uri: &str) {
    merge_fbc_lists(m, uri);
    if let Some(objs) = m.child_mut(uri, "listOfObjectives") {
        for o in objs.elements_mut().filter(|o| o.is(uri, "objective")) {
            for l in o.elements_mut().filter(|l| l.is(uri, "listOfFluxes")) {
                l.name = "listOfFluxObjectives".into();
            }
        }
    }
}

/// Gives a model one list of each kind: a document with several (fbc rule 2020201) has them read into one, as
/// libSBML does; reading only the first would lose the others' content without saying so.
pub(super) fn merge_fbc_lists(m: &mut Element, uri: &str) {
    for name in FBC_ORDER {
        let mut extra = vec![];
        let mut seen = false;
        m.children.retain_mut(|c| match c {
            Node::El(e) if e.is(uri, name) && std::mem::replace(&mut seen, true) => {
                extra.append(&mut e.children);
                false
            }
            _ => true,
        });
        if let Some(first) = m.child_mut(uri, name) {
            first.children.append(&mut extra);
        }
    }
}

/// An element from XML text (a fragment with its namespaces declared).
fn fragment(text: &str) -> Element {
    parse(text).expect("a valid fragment").root
}

/// The distributions of distrib's MathML: (name, arguments of the annotation form, its arguments and mean as
/// libSBML writes them, the UncertML and Wikipedia pages).
const DISTRIBUTIONS: &[(&str, usize, &str, &str, &str)] = &[
    ("normal", 2, "<bvar><ci> mean </ci></bvar><bvar><ci> stdev </ci></bvar><ci> mean </ci>", "normal", "Normal_distribution"),
    ("uniform", 2, "<bvar><ci> min </ci></bvar><bvar><ci> max </ci></bvar><apply><divide/><apply><plus/><ci> min </ci><ci> max </ci></apply><cn type=\"integer\"> 2 </cn></apply>", "uniform", "Uniform_distribution_(continuous)"),
    ("bernoulli", 1, "<bvar><ci> prob </ci></bvar><ci> prob </ci>", "bernoulli", "Bernoulli_distribution"),
    ("binomial", 2, "<bvar><ci> nTrials </ci></bvar><bvar><ci> probabilityOfSuccess </ci></bvar><apply><times/><ci> nTrials </ci><ci> probabilityOfSuccess </ci></apply>", "binomial", "Binomial_distribution"),
    ("cauchy", 2, "<bvar><ci> location </ci></bvar><bvar><ci> scale </ci></bvar><notanumber/>", "cauchy", "Cauchy_distribution"),
    ("chisquare", 1, "<bvar><ci> degreesOfFreedom </ci></bvar><ci> degreesOfFreedom </ci>", "chisquare", "Chi-squared_distribution"),
    ("exponential", 1, "<bvar><ci> rate </ci></bvar><apply><power/><ci> rate </ci><apply><minus/><cn type=\"integer\"> 1 </cn></apply></apply>", "exponential", "Exponential_distribution"),
    ("gamma", 2, "<bvar><ci> shape </ci></bvar><bvar><ci> scale </ci></bvar><apply><times/><ci> shape </ci><ci> scale </ci></apply>", "gamma", "Gamma_distribution"),
    ("laplace", 2, "<bvar><ci> location </ci></bvar><bvar><ci> scale </ci></bvar><ci> location </ci>", "laplace", "Laplace_distribution"),
    ("lognormal", 2, "<bvar><ci> mean </ci></bvar><bvar><ci> stdev </ci></bvar><apply><exp/><apply><plus/><ci> mean </ci><apply><divide/><apply><power/><ci> stdev </ci><cn type=\"integer\"> 2 </cn></apply><cn type=\"integer\"> 2 </cn></apply></apply></apply>", "log-normal", "Log-normal_distribution"),
    ("poisson", 1, "<bvar><ci> rate </ci></bvar><ci> rate </ci>", "poisson", "Poisson_distribution"),
    ("rayleigh", 1, "<bvar><ci> scale </ci></bvar><apply><times/><ci> scale </ci><apply><root/><degree><cn type=\"integer\"> 2 </cn></degree><apply><divide/><pi/><cn type=\"integer\"> 2 </cn></apply></apply></apply>", "weibull", "Rayleigh_distribution"),
];

const DISTRIB_SYMBOLS: &str = "http://www.sbml.org/sbml/symbols/distrib/";

/// Every id of a model (any namespace's `id`), as libSBML's `Model::getElementBySId` finds them.
fn ids_of(e: &Element, out: &mut BTreeSet<String>) {
    if is_notes_or_annotation(e) || e.ns.as_deref() == Some(MATHML) {
        return;
    }
    for a in &e.attrs {
        if a.name == "id" {
            out.insert(a.value.clone());
        }
    }
    for c in e.elements() {
        ids_of(c, out);
    }
}

struct Distrib {
    ids: BTreeSet<String>,
    /// distribution -> the id of its function definition, in the order created
    created: Vec<(usize, String)>,
    failed: bool,
}

impl Distrib {
    /// libSBML's `getUnusedIDFor`: the name, else the name with 1, 2, ... appended to the previous try (its
    /// stringstream is not cleared: normal1, normal1normal2, ...).
    fn id_for(&mut self, k: usize) -> String {
        if let Some((_, id)) = self.created.iter().find(|(c, _)| *c == k) {
            return id.clone();
        }
        let base = DISTRIBUTIONS[k].0;
        if !self.ids.contains(base) {
            return base.to_string();
        }
        let mut id = String::new();
        let mut count = 0;
        loop {
            count += 1;
            id.push_str(&format!("{base}{count}"));
            if !self.ids.contains(&id) {
                return id;
            }
        }
    }

    fn math(&mut self, e: &mut Element) {
        if self.failed {
            return;
        }
        if math::is(e, "apply") {
            let head = e.elements().next().filter(|h| math::is(h, "csymbol")).and_then(|h| h.attr("definitionURL")).map(|u| u.trim().to_string());
            if let Some(k) = head.and_then(|u| u.strip_prefix(DISTRIB_SYMBOLS).and_then(|n| DISTRIBUTIONS.iter().position(|d| d.0 == n))) {
                let id = self.id_for(k);
                let args = e.elements().count() - 1;
                if args != DISTRIBUTIONS[k].1 {
                    self.failed = true;
                    return;
                }
                if !self.created.iter().any(|(c, _)| *c == k) {
                    self.ids.insert(id.clone());
                    self.created.push((k, id.clone()));
                }
                let h = e.elements_mut().next().expect("head");
                *h = math::ci(&id);
            }
        }
        for c in e.elements_mut() {
            self.math(c);
        }
    }

    fn holders(&mut self, e: &mut Element) {
        if is_notes_or_annotation(e) {
            return;
        }
        for c in e.elements_mut() {
            if c.is(MATHML, "math") {
                self.math(c);
            } else {
                self.holders(c);
            }
        }
    }
}

/// The models of a document: the model and comp's model definitions.
fn models_mut(s: &mut Sbml) -> Vec<&mut Element> {
    let core = s.core.clone();
    let mut out = vec![];
    for c in s.xml.root.elements_mut() {
        if c.is(&core, "model") {
            out.push(c);
        } else if c.name == "listOfModelDefinitions" && c.ns.as_deref().and_then(package_name) == Some("comp") {
            for m in c.elements_mut() {
                if m.name == "modelDefinition" {
                    out.push(m);
                }
            }
        }
    }
    out
}

/// convert distrib to annotations: each distribution call becomes a call of a function definition (created once
/// per distribution and model, annotated with its definition; `writeMeans`: returning the mean, else NaN;
/// `useUncertMLNamespaces`: UncertML's pages, else Wikipedia's), then distrib is disabled. A call with another
/// number of arguments than the annotation form's fails the conversion (libSBML: operation failed, model kept).
pub fn distrib_to_annotations(s: &mut Sbml, p: &Properties) -> Result<bool, Refused> {
    let means = p.flag("writeMeans", false);
    let uncertml = p.flag("useUncertMLNamespaces", false);
    let core = s.core.clone();
    let Some(uri) = s.packages().into_iter().find(|(_, u)| package_name(u) == Some("distrib")).map(|(_, u)| u) else {
        return Ok(false);
    };
    for m in models_mut(s) {
        let mut ids = BTreeSet::new();
        ids_of(m, &mut ids);
        let mut d = Distrib { ids, created: vec![], failed: false };
        d.holders(m);
        if d.failed {
            return Err(refuse(Refusal::Failed, "a distribution is called with a number of arguments that has no annotation form"));
        }
        for (k, id) in &d.created {
            let (_, _, body, uncert, wiki) = DISTRIBUTIONS[*k];
            let body = if means {
                body.to_string()
            } else {
                // the arguments, then NaN
                let cut = body.rfind("</bvar>").map(|i| i + "</bvar>".len()).unwrap_or(0);
                format!("{}<notanumber/>", &body[..cut])
            };
            let definition = if uncertml { format!("http://www.uncertml.org/distributions/{uncert}") } else { format!("http://en.wikipedia.org/wiki/{wiki}") };
            let mut fd = Element::new(&core, "functionDefinition");
            fd.set_attr("id", id);
            let mut ann = Element::new(&core, "annotation");
            let mut dist = Element::new("http://sbml.org/annotations/distribution", "distribution");
            dist.set_attr("definition", &definition);
            ann.children.push(Node::El(dist));
            fd.children.push(Node::El(ann));
            fd.children.push(Node::El(fragment(&format!("<math xmlns=\"{MATHML}\"><lambda>{body}</lambda></math>"))));
            m.child_or_insert(&core, "listOfFunctionDefinitions", MODEL_ORDER).children.push(Node::El(fd));
        }
    }
    strip_uri(&mut s.xml.root, &uri);
    Ok(true)
}

// ---------------------------------------------------------------------------------------------------------- fbc

pub(super) const FBC1: &str = "http://www.sbml.org/sbml/level3/version1/fbc/version1";
const FBC2: &str = "http://www.sbml.org/sbml/level3/version1/fbc/version2";
const FBC_ORDER: &[&str] = &["listOfObjectives", "listOfFluxBounds", "listOfGeneProducts", "listOfUserDefinedConstraints"];

/// A double as libSBML writes it: C's `%.15g` (INF, -INF, NaN spelled out). Not used for values the converters
/// write (they keep every digit, [`super::math::shortest`]); kept for the comparison of libSBML's layout.
#[cfg(test)]
pub(crate) fn double(v: f64) -> String {
    if v.is_nan() {
        return "NaN".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "INF" } else { "-INF" }.into();
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0" } else { "0" }.into();
    }
    let e = format!("{v:.14e}");
    let (mant, exp) = e.split_once('e').expect("exponent");
    let exp: i32 = exp.parse().expect("exponent");
    let trim = |s: String| if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s };
    if !(-4..15).contains(&exp) {
        format!("{}e{}{:02}", trim(mant.to_string()), if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        trim(format!("{v:.*}", (14 - exp) as usize))
    }
}

pub(super) fn number(s: Option<&str>) -> f64 {
    match s.map(str::trim) {
        Some("INF" | "inf" | "Infinity") => f64::INFINITY,
        Some("-INF" | "-inf" | "-Infinity") => f64::NEG_INFINITY,
        Some(v) => v.parse().unwrap_or(f64::NAN),
        None => f64::NAN,
    }
}

/// An attribute of a package element: namespace-qualified, or unqualified (default-namespace documents).
pub(super) fn pattr<'a>(e: &'a Element, ns: &str, k: &str) -> Option<&'a str> {
    e.attr_ns(ns, k).or_else(|| e.attr(k))
}

/// A gene association (fbc v1's Association, v2's FbcAssociation).
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Assoc {
    Gene(String),
    And(Vec<Assoc>),
    Or(Vec<Assoc>),
}

impl Assoc {
    /// As libSBML's round trip through infix text and its parser gives it: nested and/or of the same kind
    /// flattened, one-member groups their member, empty groups dropped. `None`: the text does not parse
    /// (a gene name that is not a name once libSBML's substitutions are made).
    pub(super) fn reparsed(self) -> Option<Assoc> {
        match self {
            Assoc::Gene(g) => {
                let m = mangle(&g);
                let ok = m.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_') && m.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
                ok.then_some(Assoc::Gene(g))
            }
            Assoc::And(xs) | Assoc::Or(xs) if xs.is_empty() => None,
            Assoc::And(xs) => Self::group(xs, true),
            Assoc::Or(xs) => Self::group(xs, false),
        }
    }

    fn group(xs: Vec<Assoc>, and: bool) -> Option<Assoc> {
        let mut out = vec![];
        for x in xs {
            match x.reparsed()? {
                Assoc::And(ys) if and => out.extend(ys),
                Assoc::Or(ys) if !and => out.extend(ys),
                y => out.push(y),
            }
        }
        if out.len() == 1 {
            return out.pop();
        }
        Some(if and { Assoc::And(out) } else { Assoc::Or(out) })
    }

    /// From fbc XML (`and`/`or` and `gene reference=` in v1; `fbc:and`/`fbc:or`/`fbc:geneProductRef` in v2,
    /// genes given by `gene` of each reference).
    pub(super) fn read(e: &Element, gene: &dyn Fn(&Element) -> Option<String>) -> Option<Assoc> {
        match e.name.as_str() {
            "and" | "or" => {
                let xs = e.elements().filter_map(|c| Assoc::read(c, gene)).collect();
                Some(if e.name == "and" { Assoc::And(xs) } else { Assoc::Or(xs) })
            }
            _ => gene(e).map(Assoc::Gene),
        }
    }
}

/// libSBML's substitutions that make a gene name a formula name.
fn mangle(name: &str) -> String {
    let mut s = name.to_string();
    for (from, to) in [
        ("-", "__MINUS__"),
        (":", "__COLON__"),
        (".", "__DOT__"),
        ("1", "__ONE__"),
        ("2", "__TWO__"),
        ("3", "__THREE__"),
        ("4", "__FOUR__"),
        ("5", "__FIVE__"),
        ("6", "__SIX__"),
        ("7", "__SEVEN__"),
        ("8", "__EIGHT__"),
        ("9", "__NINE__"),
        ("0", "__ZERO__"),
    ] {
        s = s.replace(from, to);
    }
    s
}

/// The fbc namespace of the document and its version.
pub(super) fn fbc_of(s: &Sbml) -> Option<(String, u32)> {
    s.packages().into_iter().find(|(_, u)| package_name(u) == Some("fbc")).map(|(_, u)| {
        let v = u.rsplit("/version").next().and_then(|v| v.parse().ok()).unwrap_or(0);
        (u, v)
    })
}

/// The fbc children of a model in libSBML's order (objectives, flux bounds, gene products, user constraints), at
/// the place of the first.
pub(super) fn order_fbc(m: &mut Element, ns: &str) {
    let Some(at) = m.children.iter().position(|c| matches!(c, Node::El(e) if e.ns.as_deref() == Some(ns))) else { return };
    let mut taken: Vec<Element> = vec![];
    let mut rest = vec![];
    for (i, c) in std::mem::take(&mut m.children).into_iter().enumerate() {
        match c {
            Node::El(e) if e.ns.as_deref() == Some(ns) => taken.push(e),
            c => rest.push((i, c)),
        }
    }
    let rank = |e: &Element| FBC_ORDER.iter().position(|o| *o == e.name).unwrap_or(FBC_ORDER.len());
    taken.sort_by_key(rank);
    let split = rest.iter().position(|(i, _)| *i > at).unwrap_or(rest.len());
    let mut out: Vec<Node> = rest.iter().take(split).map(|(_, c)| c.clone()).collect();
    out.extend(taken.into_iter().map(Node::El));
    out.extend(rest.into_iter().skip(split).map(|(_, c)| c));
    m.children = out;
}

fn parameter(core: &str, sbo: Option<&str>, id: &str, value: f64) -> Element {
    let mut p = Element::new(core, "parameter");
    if let Some(sbo) = sbo {
        p.set_attr("sboTerm", sbo);
    }
    p.set_attr("id", id);
    p.set_attr("value", &super::math::shortest(value));
    p.set_attr("constant", "true");
    p
}

/// convert fbc v1 to fbc v2: flux bounds become bound parameters (`fb_<reaction>_<operation>`, SBO:0000625) named
/// by the reactions' lower and upper flux bounds; with `strict` (default), reactions without a bound get default
/// parameters (SBO:0000626: `fb_default_lower` -INF for reversible, `fb_default_zero` 0 otherwise, `default_upper`
/// INF), also where the model has no flux bounds (libSBML returns before filling them then, leaving a strict model
/// whose reactions have no bounds, fbc-20707); gene associations of the model's annotation become gene product associations with gene products
/// `gp_<name>` (libSBML's substitutions in the name) labelled by the gene name. Level 3 with fbc only.
pub fn fbc_v1_to_v2(s: &mut Sbml, p: &Properties) -> Result<bool, Refused> {
    if s.model().is_none() {
        return Err(refuse(Refusal::InvalidObject, "the document has no model"));
    }
    let Some((uri, version)) = fbc_of(s).filter(|_| s.level == 3) else {
        return Err(refuse(Refusal::Failed, "the document is not Level 3 with fbc"));
    };
    if version == 2 {
        return Ok(false);
    }
    let strict = p.flag("strict", true);
    let core = s.core.clone();
    let m = s.model_mut().expect("model");
    merge_fbc_lists(m, &uri);
    let reactions: Vec<(String, bool)> = super::doc::items(m, &core, "listOfReactions", "reaction")
        .iter()
        .map(|r| (r.attr("id").unwrap_or("").to_string(), r.attr("reversible").map(str::trim) != Some("false")))
        .collect();
    let mut params: BTreeSet<String> = super::doc::items(m, &core, "listOfParameters", "parameter").iter().filter_map(|p| p.attr("id").map(String::from)).collect();
    let mut new_params: Vec<Element> = vec![];
    // reaction -> (lower, upper)
    let mut bounds: BTreeMap<String, (Option<String>, Option<String>)> = BTreeMap::new();
    if let Some(list) = m.child(&uri, "listOfFluxBounds") {
        for fb in list.elements().filter(|e| e.is(&uri, "fluxBound")) {
            let op = pattr(fb, &uri, "operation").unwrap_or("").trim().to_string();
            let (lower, upper) = match op.as_str() {
                "equal" => (true, true),
                "greater" | "greaterEqual" => (true, false),
                "less" | "lessEqual" => (false, true),
                _ => continue,
            };
            let Some(rid) = pattr(fb, &uri, "reaction").map(str::trim) else { continue };
            if !reactions.iter().any(|(r, _)| r == rid) {
                continue;
            }
            let id = format!("fb_{rid}_{op}");
            if !params.contains(&id) {
                params.insert(id.clone());
                new_params.push(parameter(&core, Some("SBO:0000625"), &id, number(pattr(fb, &uri, "value"))));
            }
            let b = bounds.entry(rid.to_string()).or_default();
            if lower {
                b.0 = Some(id.clone());
            }
            if upper {
                b.1 = Some(id);
            }
        }
    }
    m.remove_children(|e| e.is(&uri, "listOfFluxBounds"));
    // per reaction: the bounds set, in the order libSBML sets them
    let mut set: BTreeMap<String, Vec<(&'static str, String)>> = BTreeMap::new();
    for (rid, (lo, up)) in &bounds {
        let v = set.entry(rid.clone()).or_default();
        if let Some(lo) = lo {
            v.push(("lowerFluxBound", lo.clone()));
        }
        if let Some(up) = up {
            v.push(("upperFluxBound", up.clone()));
        }
    }
    if strict {
        let mut defaults: BTreeMap<&str, String> = BTreeMap::new();
        let mut default = |name: &'static str, value: f64, params: &mut BTreeSet<String>, new_params: &mut Vec<Element>| -> String {
            if let Some(id) = defaults.get(name) {
                return id.clone();
            }
            let mut id = name.to_string();
            let mut count = 0;
            while params.contains(&id) {
                count += 1;
                id = format!("{id}_{count}");
            }
            params.insert(id.clone());
            new_params.push(parameter(&core, Some("SBO:0000626"), &id, value));
            defaults.insert(name, id.clone());
            id
        };
        for (rid, reversible) in &reactions {
            let (lo, up) = bounds.get(rid).cloned().unwrap_or_default();
            let v = set.entry(rid.clone()).or_default();
            if lo.is_none() {
                let id = if *reversible {
                    default("fb_default_lower", f64::NEG_INFINITY, &mut params, &mut new_params)
                } else {
                    default("fb_default_zero", 0.0, &mut params, &mut new_params)
                };
                v.push(("lowerFluxBound", id));
            }
            if up.is_none() {
                v.push(("upperFluxBound", default("default_upper", f64::INFINITY, &mut params, &mut new_params)));
            }
        }
    }
    // gene associations from the annotation
    let mut gas: Vec<(String, Option<Assoc>)> = vec![];
    if let Some(ann) = m.child_mut(&core, "annotation") {
        for list in ann.elements().filter(|e| e.name == "listOfGeneAssociations") {
            for ga in list.elements().filter(|e| e.name == "geneAssociation") {
                let Some(rid) = ga.attr("reaction").or_else(|| ga.attr_ns(FBC1, "reaction")).map(|r| r.trim().to_string()) else { continue };
                let Some(a) = ga.elements().next() else { continue };
                let gene = |g: &Element| (g.name == "gene").then(|| g.attr("reference").or_else(|| g.attr_ns(FBC1, "reference")).unwrap_or("").to_string());
                gas.push((rid, Assoc::read(a, &gene)));
            }
        }
        ann.remove_children(|e| e.name == "listOfGeneAssociations");
        if ann.elements().next().is_none() {
            m.remove_children(|e| e.is(&core, "annotation"));
        }
    }
    // gene products, created as the associations name them: (id, label)
    let mut products: Vec<(String, String)> = vec![];
    let mut product = |name: &str| -> String {
        let mangled = mangle(name);
        if let Some((id, _)) = products.iter().find(|(_, l)| *l == mangled || l == name) {
            return id.clone();
        }
        let base = format!("gp_{mangled}");
        let mut id = base.clone();
        let mut count = 0;
        while products.iter().any(|(i, _)| *i == id) {
            count += 1;
            id = format!("{base}_{count}");
        }
        products.push((id.clone(), name.to_string()));
        id
    };
    fn write(a: &Assoc, product: &mut dyn FnMut(&str) -> String) -> Element {
        match a {
            Assoc::Gene(g) => {
                let mut r = Element::new(FBC2, "geneProductRef");
                r.set_attr_ns(FBC2, "fbc", "geneProduct", &product(g));
                r
            }
            Assoc::And(xs) | Assoc::Or(xs) => {
                let mut e = Element::new(FBC2, if matches!(a, Assoc::And(_)) { "and" } else { "or" });
                for x in xs {
                    e.children.push(Node::El(write(x, product)));
                }
                e
            }
        }
    }
    let mut gpas: Vec<(String, Element)> = vec![];
    for (rid, a) in gas {
        if !reactions.iter().any(|(r, _)| *r == rid) {
            continue;
        }
        let mut gpa = Element::new(FBC2, "geneProductAssociation");
        if let Some(a) = a.and_then(Assoc::reparsed) {
            gpa.children.push(Node::El(write(&a, &mut product)));
        }
        gpas.push((rid, gpa));
    }
    // write
    rename_uri(&mut s.xml.root, &uri, FBC2);
    let m = s.model_mut().expect("model");
    m.set_attr_ns(FBC2, "fbc", "strict", if strict { "true" } else { "false" });
    flux_objectives_name(m, FBC2);
    if !new_params.is_empty() {
        m.child_or_insert(&core, "listOfParameters", MODEL_ORDER).children.extend(new_params.into_iter().map(Node::El));
    }
    if let Some(list) = m.child_mut(&core, "listOfReactions") {
        for r in list.elements_mut().filter(|r| r.is(&core, "reaction")) {
            let rid = r.attr("id").unwrap_or("").to_string();
            for (k, v) in set.get(&rid).into_iter().flatten() {
                r.set_attr_ns(FBC2, "fbc", k, v);
            }
            for (_, gpa) in gpas.iter().filter(|(g, _)| *g == rid) {
                r.children.push(Node::El(gpa.clone()));
            }
        }
    }
    if !products.is_empty() {
        let mut list = Element::new(FBC2, "listOfGeneProducts");
        for (id, label) in products {
            let mut gp = Element::new(FBC2, "geneProduct");
            gp.set_attr_ns(FBC2, "fbc", "id", &id);
            gp.set_attr_ns(FBC2, "fbc", "label", &label);
            list.children.push(Node::El(gp));
        }
        m.children.push(Node::El(list));
    }
    order_fbc(m, FBC2);
    Ok(true)
}

/// convert fbc v2 to fbc v1: each reaction's lower and upper flux bound parameters become flux bounds
/// (greaterEqual, lessEqual, with the parameters' values) and its gene product association a gene association of
/// the model's annotation (genes named by the gene products' labels); gene products and `strict` go. Level 3 with
/// fbc only.
pub fn fbc_v2_to_v1(s: &mut Sbml, _p: &Properties) -> Result<bool, Refused> {
    if s.model().is_none() {
        return Err(refuse(Refusal::InvalidObject, "the document has no model"));
    }
    let Some((uri, version)) = fbc_of(s).filter(|_| s.level == 3) else {
        return Err(refuse(Refusal::Failed, "the document is not Level 3 with fbc"));
    };
    if version == 1 {
        return Ok(false);
    }
    let core = s.core.clone();
    if version >= 3 {
        fbc3_to_v1(s, &uri)?;
    }
    let m = s.model_mut().expect("model");
    flux_objectives_name(m, &uri);
    let values: BTreeMap<String, f64> =
        super::doc::items(m, &core, "listOfParameters", "parameter").iter().filter_map(|p| Some((p.attr("id")?.to_string(), number(p.attr("value"))))).collect();
    let labels: BTreeMap<String, String> = m
        .child(&uri, "listOfGeneProducts")
        .map(|l| {
            l.elements()
                .filter(|e| e.is(&uri, "geneProduct"))
                .filter_map(|g| Some((pattr(g, &uri, "id")?.to_string(), pattr(g, &uri, "label").unwrap_or("").to_string())))
                .collect()
        })
        .unwrap_or_default();
    let mut gas: Vec<Element> = vec![];
    let mut fbs: Vec<Element> = vec![];
    if let Some(list) = m.child_mut(&core, "listOfReactions") {
        for r in list.elements_mut().filter(|r| r.is(&core, "reaction")) {
            let rid = r.attr("id").unwrap_or("").to_string();
            let gene = |g: &Element| {
                (g.name == "geneProductRef").then(|| {
                    let id = pattr(g, &uri, "geneProduct").unwrap_or("");
                    labels.get(id).cloned().unwrap_or_else(|| id.to_string())
                })
            };
            if let Some(a) = r.child(&uri, "geneProductAssociation").and_then(|g| g.elements().next()).and_then(|a| Assoc::read(a, &gene)) {
                let mut ga = Element::new(FBC1, "geneAssociation");
                ga.set_attr("reaction", &rid);
                fn write(a: &Assoc) -> Element {
                    match a {
                        Assoc::Gene(g) => {
                            let mut e = Element::new(FBC1, "gene");
                            e.set_attr("reference", g);
                            e
                        }
                        Assoc::And(xs) | Assoc::Or(xs) => {
                            let mut e = Element::new(FBC1, if matches!(a, Assoc::And(_)) { "and" } else { "or" });
                            e.children.extend(xs.iter().map(|x| Node::El(write(x))));
                            e
                        }
                    }
                }
                if let Some(a) = a.reparsed() {
                    ga.children.push(Node::El(write(&a)));
                }
                gas.push(ga);
            }
            for (k, op) in [("lowerFluxBound", "greaterEqual"), ("upperFluxBound", "lessEqual")] {
                if let Some(v) = pattr(r, &uri, k).and_then(|b| values.get(b.trim())) {
                    let mut fb = Element::new(&uri, "fluxBound");
                    fb.set_attr_ns(&uri, "fbc", "reaction", &rid);
                    fb.set_attr_ns(&uri, "fbc", "operation", op);
                    fb.set_attr_ns(&uri, "fbc", "value", &super::math::shortest(*v));
                    fbs.push(fb);
                }
            }
            r.attrs.retain(|a| !(a.ns.as_deref() == Some(uri.as_str()) && matches!(a.name.as_str(), "lowerFluxBound" | "upperFluxBound")));
            r.remove_children(|e| e.is(&uri, "geneProductAssociation"));
        }
    }
    m.remove_children(|e| e.is(&uri, "listOfGeneProducts") || e.is(&uri, "listOfFluxBounds") || e.is(&uri, "listOfGeneAssociations"));
    m.attrs.retain(|a| !(a.ns.as_deref() == Some(uri.as_str()) && a.name == "strict"));
    if !fbs.is_empty() {
        let mut list = Element::new(&uri, "listOfFluxBounds");
        list.children.extend(fbs.into_iter().map(Node::El));
        m.children.push(Node::El(list));
    }
    if !gas.is_empty() {
        let mut list = Element::new(FBC1, "listOfGeneAssociations");
        list.decls.push((None, FBC1.to_string()));
        list.children.extend(gas.into_iter().map(Node::El));
        m.child_or_insert(&core, "annotation", MODEL_ORDER).children.push(Node::El(list));
    }
    rename_uri(&mut s.xml.root, &uri, FBC1);
    let m = s.model_mut().expect("model");
    order_fbc(m, FBC1);
    Ok(true)
}

/// An fbc version 3 model written for version 1: species charges are integers there (a whole charge is written as
/// an integer, any other refused by name, as libSBML writes 0 for every charge); a flux objective's `variableType`
/// "linear" is version 1's meaning and goes; what version 1 cannot say is refused by name (quadratic objectives,
/// user-defined constraints, key-value pairs).
fn fbc3_to_v1(s: &mut Sbml, uri: &str) -> Result<(), Refused> {
    let core = s.core.clone();
    let m = s.model_mut().expect("model");
    let mut why = None;
    m.walk(&mut |e| {
        if why.is_some() {
            return;
        }
        if e.is(uri, "listOfUserDefinedConstraints") && e.elements().next().is_some() {
            why = Some("user-defined constraints".to_string());
        } else if e.is(uri, "listOfKeyValuePairs") {
            why = Some("key-value pairs".to_string());
        } else if e.is(uri, "fluxObjective") {
            let t = pattr(e, uri, "variableType").map(str::trim);
            if t.is_some_and(|t| t != "linear") || pattr(e, uri, "reaction2").is_some() {
                why = Some(format!("{} flux objectives (reaction '{}')", t.unwrap_or("quadratic"), pattr(e, uri, "reaction").unwrap_or("")));
            }
        }
    });
    if let Some(w) = why {
        return Err(refuse(Refusal::Unsupported, format!("convert fbc v2 to fbc v1: fbc version 1 has no {w}")));
    }
    if let Some(l) = m.child_mut(&core, "listOfSpecies") {
        for sp in l.elements_mut().filter(|e| e.is(&core, "species")) {
            let Some(a) = sp.attrs.iter_mut().find(|a| a.ns.as_deref() == Some(uri) && a.name == "charge") else { continue };
            let v: f64 = a.value.trim().parse().map_err(|_| refuse(Refusal::Unsupported, format!("convert fbc v2 to fbc v1: the charge '{}' is no number (fbc version 1's charges are integers)", a.value)))?;
            if v.fract() != 0.0 || v.abs() > f64::from(i32::MAX) {
                return Err(refuse(Refusal::Unsupported, format!("convert fbc v2 to fbc v1: the charge {} is not an integer (fbc version 1's charges are)", a.value.trim())));
            }
            a.value = format!("{}", v as i64);
        }
    }
    m.walk_mut(&mut |e| {
        if e.is(uri, "fluxObjective") {
            e.attrs.retain(|a| !(a.name == "variableType" && (a.ns.as_deref() == Some(uri) || a.ns.is_none())));
        }
    });
    m.remove_children(|e| e.is(uri, "listOfUserDefinedConstraints"));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn doubles_as_libsbml_writes_them() {
        for (v, s) in [(-1000.0, "-1000"), (1000.5, "1000.5"), (0.1 + 0.2, "0.3"), (1e-5, "1e-05"), (1e20, "1e+20"), (123456789012345.0, "123456789012345"), (1e15, "1e+15"), (0.0001, "0.0001"), (f64::NEG_INFINITY, "-INF")] {
            assert_eq!(double(v), s, "{v}");
        }
    }

    #[test]
    fn associations_reparse_as_libsbml() {
        let g = |s: &str| Assoc::Gene(s.into());
        let a = Assoc::Or(vec![Assoc::Or(vec![g("a"), g("b")]), Assoc::And(vec![g("c")]), Assoc::And(vec![])]);
        assert_eq!(a.reparsed(), None);
        let a = Assoc::Or(vec![Assoc::Or(vec![g("a"), g("b")]), Assoc::And(vec![g("c")])]);
        assert_eq!(a.reparsed(), Some(Assoc::Or(vec![g("a"), g("b"), g("c")])));
        assert_eq!(Assoc::Or(vec![g("a b")]).reparsed(), None);
    }
}
