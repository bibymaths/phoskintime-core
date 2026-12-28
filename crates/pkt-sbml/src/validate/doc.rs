//! The SBML document as the validator sees it: the core components of every level/version, each with its XML node
//! (for attributes and position) and its math read into [`Math`]. Built from the XML tree without judging it (the
//! rules do that); elements of other namespaces (packages, annotations) are not part of it.

use std::collections::HashMap;

use roxmltree::{Document, Node};

use super::math::{self, Math};
use super::Log;

pub type N<'a> = Node<'a, 'a>;

/// The SBML core namespace of a level/version.
pub fn core_ns(level: u32, version: u32) -> Option<&'static str> {
    Some(match (level, version) {
        (1, _) => "http://www.sbml.org/sbml/level1",
        (2, 1) => "http://www.sbml.org/sbml/level2",
        (2, 2) => "http://www.sbml.org/sbml/level2/version2",
        (2, 3) => "http://www.sbml.org/sbml/level2/version3",
        (2, 4) => "http://www.sbml.org/sbml/level2/version4",
        (2, 5) => "http://www.sbml.org/sbml/level2/version5",
        (3, 1) => "http://www.sbml.org/sbml/level3/version1/core",
        (3, 2) => "http://www.sbml.org/sbml/level3/version2/core",
        _ => return None,
    })
}

/// Line starts and UTF-8 continuation-byte counts of a text, to turn byte offsets into line and column in
/// logarithmic time (roxmltree's `text_pos_at` scans from the start, which makes positions quadratic).
struct TextIndex {
    ptr: usize,
    len: usize,
    lines: Vec<usize>,
    /// Continuation bytes before each 64-byte block.
    cont: Vec<u32>,
}

impl TextIndex {
    fn new(t: &str) -> TextIndex {
        let b = t.as_bytes();
        let mut lines = vec![0];
        lines.extend(b.iter().enumerate().filter(|(_, c)| **c == b'\n').map(|(i, _)| i + 1));
        let mut cont = Vec::with_capacity(b.len() / 64 + 1);
        let mut n = 0u32;
        for block in b.chunks(64) {
            cont.push(n);
            n += block.iter().filter(|c| (**c & 0xC0) == 0x80).count() as u32;
        }
        cont.push(n);
        TextIndex { ptr: t.as_ptr() as usize, len: t.len(), lines, cont }
    }

    /// Characters before byte `at`.
    fn chars(&self, t: &[u8], at: usize) -> usize {
        let blk = at / 64;
        at - self.cont[blk] as usize - t[blk * 64..at].iter().filter(|c| (**c & 0xC0) == 0x80).count()
    }
}

thread_local! {
    static INDEX: std::cell::RefCell<Option<TextIndex>> = const { std::cell::RefCell::new(None) };
}

/// Forgets the position index (called before each document: another text can reuse the address and length).
pub fn reset_positions() {
    INDEX.with(|ix| *ix.borrow_mut() = None);
}

/// 1-based line and column of a node's start (libSBML's column: the number of characters before the '<').
pub fn pos(n: N) -> (u32, u32) {
    let t = n.document().input_text();
    pos_at(t, n.range().start)
}

/// The document a tree was built from when that is an expansion of it ([`super::entities::Dtd::expand`]):
/// positions are the document's.
pub struct Source {
    ptr: usize,
    len: usize,
    orig: String,
    map: Vec<(usize, usize, bool)>,
}

thread_local! {
    static SOURCE: std::cell::RefCell<Option<Source>> = const { std::cell::RefCell::new(None) };
}

/// Positions of `expanded` (the text the tree is built from) are those of `orig` by `map`; `None` forgets it.
pub fn set_source(s: Option<(&str, &str, Vec<(usize, usize, bool)>)>) {
    let s = s.map(|(e, o, map)| Source { ptr: e.as_ptr() as usize, len: e.len(), orig: o.to_string(), map });
    SOURCE.with(|x| *x.borrow_mut() = s);
}

/// The registered source, moved (to the thread that checks the document).
pub fn take_source() -> Option<Source> {
    SOURCE.with(|x| x.borrow_mut().take())
}

pub fn put_source(s: Option<Source>) {
    SOURCE.with(|x| *x.borrow_mut() = s);
}

/// The position of the end of the document (the XML declaration checks are reported there).
pub fn end_pos(t: &str) -> (u32, u32) {
    SOURCE.with(|x| match x.borrow().as_ref().filter(|s| s.ptr == t.as_ptr() as usize && s.len == t.len()) {
        Some(s) => super::xmlwf::position(&s.orig, s.orig.len()),
        None => super::xmlwf::position(t, t.len()),
    })
}

/// 1-based line and column (characters before it on its line) of a byte offset of the document's text.
pub fn pos_at(t: &str, at: usize) -> (u32, u32) {
    let at = at.min(t.len());
    let mapped = SOURCE.with(|x| {
        let x = x.borrow();
        let s = x.as_ref().filter(|s| s.ptr == t.as_ptr() as usize && s.len == t.len())?;
        let k = s.map.partition_point(|m| m.0 <= at).max(1) - 1;
        let (e, o, linear) = s.map[k];
        let o = if linear { o + (at - e) } else { o };
        Some(pos_in(&s.orig, o.min(s.orig.len())))
    });
    mapped.unwrap_or_else(|| pos_in(t, at))
}

fn pos_in(t: &str, at: usize) -> (u32, u32) {
    INDEX.with(|ix| {
        let mut ix = ix.borrow_mut();
        if ix.as_ref().is_none_or(|i| i.ptr != t.as_ptr() as usize || i.len != t.len()) {
            *ix = Some(TextIndex::new(t));
        }
        let i = ix.as_ref().expect("index");
        let line = i.lines.partition_point(|&s| s <= at);
        let start = i.lines[line - 1];
        let b = t.as_bytes();
        (line as u32, (i.chars(b, at) - i.chars(b, start)) as u32)
    })
}

/// A component: its node, and its `id` (or for Level 1 and a few others, its `name`, which is the identifier).
#[derive(Clone, Copy)]
pub struct El<'a> {
    pub node: N<'a>,
    pub id: Option<&'a str>,
}

impl<'a> El<'a> {
    pub fn attr(&self, k: &str) -> Option<&'a str> {
        self.node.attribute(k)
    }
    pub fn has(&self, k: &str) -> bool {
        self.node.attribute(k).is_some()
    }
    pub fn pos(&self) -> (u32, u32) {
        pos(self.node)
    }
    pub fn id(&self) -> &'a str {
        self.id.unwrap_or("")
    }
}

pub struct UnitDef<'a> {
    pub el: El<'a>,
    pub units: Vec<El<'a>>,
}

pub struct FunctionDef<'a> {
    pub el: El<'a>,
    pub math: Option<Math>,
}

pub struct Compartment<'a> {
    pub el: El<'a>,
}

pub struct Species<'a> {
    pub el: El<'a>,
}

pub struct Parameter<'a> {
    pub el: El<'a>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RuleKind {
    Algebraic,
    Assignment,
    Rate,
}

pub struct Rule<'a> {
    pub el: El<'a>,
    pub kind: RuleKind,
    /// The variable (Level 1: `compartment`, `species`/`specie` or `name` by the rule's element).
    pub variable: Option<&'a str>,
    pub math: Option<Math>,
}

/// An element with a math child (initial assignment, constraint, trigger, delay, priority, event assignment).
pub struct WithMath<'a> {
    pub el: El<'a>,
    pub math: Option<Math>,
}

pub struct SpeciesRef<'a> {
    pub el: El<'a>,
    pub species: Option<&'a str>,
    pub modifier: bool,
    pub stoichiometry_math: Option<WithMath<'a>>,
}

pub struct KineticLaw<'a> {
    pub el: El<'a>,
    pub math: Option<Math>,
    /// Level 1/2 `<parameter>`s, Level 3 `<localParameter>`s.
    pub parameters: Vec<El<'a>>,
}

pub struct Reaction<'a> {
    pub el: El<'a>,
    pub reactants: Vec<SpeciesRef<'a>>,
    pub products: Vec<SpeciesRef<'a>>,
    pub modifiers: Vec<SpeciesRef<'a>>,
    pub kinetic_law: Option<KineticLaw<'a>>,
}

pub struct Event<'a> {
    pub el: El<'a>,
    pub trigger: Option<WithMath<'a>>,
    pub delay: Option<WithMath<'a>>,
    pub priority: Option<WithMath<'a>>,
    pub assignments: Vec<WithMath<'a>>,
}

pub struct Model<'a> {
    pub el: El<'a>,
    pub function_defs: Vec<FunctionDef<'a>>,
    pub unit_defs: Vec<UnitDef<'a>>,
    pub compartment_types: Vec<El<'a>>,
    pub species_types: Vec<El<'a>>,
    pub compartments: Vec<Compartment<'a>>,
    pub species: Vec<Species<'a>>,
    pub parameters: Vec<Parameter<'a>>,
    pub initial_assignments: Vec<WithMath<'a>>,
    pub rules: Vec<Rule<'a>>,
    pub constraints: Vec<WithMath<'a>>,
    pub reactions: Vec<Reaction<'a>>,
    pub events: Vec<Event<'a>>,
    /// The `listOf...` elements present (name -> node), for rules on the lists themselves.
    pub lists: Vec<N<'a>>,
}

/// What a model id names.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    FunctionDef,
    Compartment,
    Species,
    Parameter,
    Reaction,
    SpeciesRef,
    Event,
    CompartmentType,
    SpeciesType,
    UnitDef,
    Other,
}

pub struct Doc<'a> {
    pub level: u32,
    pub version: u32,
    pub sbml: N<'a>,
    pub model: Option<Model<'a>>,
    /// The model's SId namespace: id -> (kind, index in its list).
    pub ids: HashMap<&'a str, (Kind, usize)>,
}

impl<'a> Doc<'a> {
    pub fn level_version(&self) -> (u32, u32) {
        (self.level, self.version)
    }

    pub fn core(&self, n: N) -> bool {
        n.is_element() && n.tag_name().namespace() == core_ns(self.level, self.version)
    }

    pub fn kind(&self, id: &str) -> Option<Kind> {
        self.ids.get(id).map(|k| k.0)
    }

    pub fn compartment(&self, id: &str) -> Option<&Compartment<'a>> {
        match self.ids.get(id) {
            Some((Kind::Compartment, i)) => self.model.as_ref().map(|m| &m.compartments[*i]),
            _ => None,
        }
    }
    pub fn species(&self, id: &str) -> Option<&Species<'a>> {
        match self.ids.get(id) {
            Some((Kind::Species, i)) => self.model.as_ref().map(|m| &m.species[*i]),
            _ => None,
        }
    }
    pub fn parameter(&self, id: &str) -> Option<&Parameter<'a>> {
        match self.ids.get(id) {
            Some((Kind::Parameter, i)) => self.model.as_ref().map(|m| &m.parameters[*i]),
            _ => None,
        }
    }
    pub fn function(&self, id: &str) -> Option<&FunctionDef<'a>> {
        match self.ids.get(id) {
            Some((Kind::FunctionDef, i)) => self.model.as_ref().map(|m| &m.function_defs[*i]),
            _ => None,
        }
    }
    pub fn unit_def(&self, id: &str) -> Option<&UnitDef<'a>> {
        self.model.as_ref()?.unit_defs.iter().find(|u| u.el.id == Some(id))
    }

    /// Builds the model of a parsed document whose root is `<sbml>` of a known level/version; `None` if not.
    pub fn build(xml: &'a Document<'a>, log: &mut Log) -> Option<Doc<'a>> {
        let sbml = xml.root_element();
        let (level, version) = (log.level, log.version);
        core_ns(level, version)?;
        let mut d = Doc { level, version, sbml, model: None, ids: HashMap::new() };
        let model = sbml.children().find(|c| d.core(*c) && c.tag_name().name() == "model");
        if let Some(m) = model {
            let mm = d.read_model(m, log);
            d.model = Some(mm);
        }
        d.index();
        Some(d)
    }

    fn el(&self, n: N<'a>) -> El<'a> {
        let id = if self.level == 1 { n.attribute("name") } else { n.attribute("id") };
        El { node: n, id }
    }

    fn children(&self, n: N<'a>, name: &str) -> Vec<N<'a>> {
        n.children().filter(|c| self.core(*c) && c.tag_name().name() == name).collect()
    }

    fn child(&self, n: N<'a>, name: &str) -> Option<N<'a>> {
        n.children().find(|c| self.core(*c) && c.tag_name().name() == name)
    }

    /// The items of every `<list>` under `n` (a repeated list contributes all its items) named one of `item`.
    fn items(&self, n: N<'a>, list: &str, item: &[&str]) -> Vec<N<'a>> {
        self.children(n, list)
            .into_iter()
            .flat_map(|l| l.children().filter(|c| self.core(*c) && item.contains(&c.tag_name().name())).collect::<Vec<_>>())
            .collect()
    }

    fn math(&self, n: N<'a>, log: &mut Log) -> Option<Math> {
        let m = n.children().find(|c| c.is_element() && c.tag_name().name() == "math")?;
        Some(math::read(m, self, log))
    }

    fn with_math(&self, n: N<'a>, log: &mut Log) -> WithMath<'a> {
        let math = if self.level == 1 { None } else { self.math(n, log) };
        WithMath { el: self.el(n), math }
    }

    fn read_model(&self, m: N<'a>, log: &mut Log) -> Model<'a> {
        let l1 = self.level == 1;
        let el = |n| self.el(n);
        let function_defs = self
            .items(m, "listOfFunctionDefinitions", &["functionDefinition"])
            .into_iter()
            .map(|n| FunctionDef { el: el(n), math: self.math(n, log) })
            .collect();
        let unit_defs = self
            .items(m, "listOfUnitDefinitions", &["unitDefinition"])
            .into_iter()
            .map(|n| UnitDef { el: el(n), units: self.items(n, "listOfUnits", &["unit"]).into_iter().map(el).collect() })
            .collect();
        let compartment_types = self.items(m, "listOfCompartmentTypes", &["compartmentType"]).into_iter().map(el).collect();
        let species_types = self.items(m, "listOfSpeciesTypes", &["speciesType"]).into_iter().map(el).collect();
        let compartments = self.items(m, "listOfCompartments", &["compartment"]).into_iter().map(|n| Compartment { el: el(n) }).collect();
        let species = self
            .items(m, "listOfSpecies", &["species", "specie"])
            .into_iter()
            .filter(|n| !(self.level == 1 && self.version == 1) || n.tag_name().name() == "specie" || n.tag_name().name() == "species")
            .map(|n| Species { el: el(n) })
            .collect();
        let parameters = self.items(m, "listOfParameters", &["parameter"]).into_iter().map(|n| Parameter { el: el(n) }).collect();
        let initial_assignments =
            self.items(m, "listOfInitialAssignments", &["initialAssignment"]).into_iter().map(|n| self.with_math(n, log)).collect();
        let rule_names: &[&str] = if l1 {
            &["algebraicRule", "compartmentVolumeRule", "specieConcentrationRule", "speciesConcentrationRule", "parameterRule"]
        } else {
            &["algebraicRule", "assignmentRule", "rateRule"]
        };
        let rules = self
            .items(m, "listOfRules", rule_names)
            .into_iter()
            .map(|n| {
                let name = n.tag_name().name();
                let kind = match name {
                    "algebraicRule" => RuleKind::Algebraic,
                    "rateRule" => RuleKind::Rate,
                    "assignmentRule" => RuleKind::Assignment,
                    _ if n.attribute("type") == Some("rate") => RuleKind::Rate,
                    _ => RuleKind::Assignment,
                };
                let variable = match name {
                    "compartmentVolumeRule" => n.attribute("compartment"),
                    "specieConcentrationRule" => n.attribute("specie"),
                    "speciesConcentrationRule" => n.attribute("species"),
                    "parameterRule" => n.attribute("name"),
                    _ => n.attribute("variable"),
                };
                let math = if l1 { super::formula::math(n.attribute("formula"), pos(n)) } else { self.math(n, log) };
                Rule { el: El { node: n, id: n.attribute("id") }, kind, variable, math }
            })
            .collect();
        let constraints = self.items(m, "listOfConstraints", &["constraint"]).into_iter().map(|n| self.with_math(n, log)).collect();
        let sref = |n: N<'a>, modifier: bool, log: &mut Log| SpeciesRef {
            el: El { node: n, id: n.attribute("id") },
            species: if l1 { n.attribute("specie").or(n.attribute("species")) } else { n.attribute("species") },
            modifier,
            stoichiometry_math: if self.level == 2 { self.child(n, "stoichiometryMath").map(|s| self.with_math(s, log)) } else { None },
        };
        let mut reactions = vec![];
        for r in self.items(m, "listOfReactions", &["reaction"]) {
            let names: &[&str] = &["speciesReference", "specieReference"];
            let reactants = self.items(r, "listOfReactants", names).into_iter().map(|n| sref(n, false, log)).collect();
            let products = self.items(r, "listOfProducts", names).into_iter().map(|n| sref(n, false, log)).collect();
            let modifiers =
                self.items(r, "listOfModifiers", &["modifierSpeciesReference"]).into_iter().map(|n| sref(n, true, log)).collect();
            let kinetic_law = self.child(r, "kineticLaw").map(|k| {
                let parameters = if self.level == 3 {
                    self.items(k, "listOfLocalParameters", &["localParameter"])
                } else {
                    self.items(k, "listOfParameters", &["parameter"])
                };
                KineticLaw {
                    el: El { node: k, id: None },
                    math: if l1 { super::formula::math(k.attribute("formula"), pos(k)) } else { self.math(k, log) },
                    parameters: parameters.into_iter().map(el).collect(),
                }
            });
            reactions.push(Reaction { el: el(r), reactants, products, modifiers, kinetic_law });
        }
        let mut events = vec![];
        for e in self.items(m, "listOfEvents", &["event"]) {
            events.push(Event {
                el: El { node: e, id: e.attribute("id") },
                trigger: self.child(e, "trigger").map(|t| self.with_math(t, log)),
                delay: self.child(e, "delay").map(|t| self.with_math(t, log)),
                priority: self.child(e, "priority").map(|t| self.with_math(t, log)),
                assignments: self.items(e, "listOfEventAssignments", &["eventAssignment"]).into_iter().map(|n| self.with_math(n, log)).collect(),
            });
        }
        let lists = m.children().filter(|c| self.core(*c) && c.tag_name().name().starts_with("listOf")).collect();
        Model {
            el: El { node: m, id: m.attribute(if l1 { "name" } else { "id" }) },
            function_defs,
            unit_defs,
            compartment_types,
            species_types,
            compartments,
            species,
            parameters,
            initial_assignments,
            rules,
            constraints,
            reactions,
            events,
            lists,
        }
    }

    /// The first component of each id in the model's SId namespace (unit definitions are a namespace of their own
    /// and not in it).
    fn index(&mut self) {
        let Some(m) = &self.model else { return };
        let mut ids: HashMap<&'a str, (Kind, usize)> = HashMap::new();
        let mut put = |id: Option<&'a str>, k: Kind, i: usize| {
            if let Some(id) = id {
                ids.entry(id).or_insert((k, i));
            }
        };
        for (i, x) in m.function_defs.iter().enumerate() {
            put(x.el.id, Kind::FunctionDef, i);
        }
        for (i, x) in m.compartment_types.iter().enumerate() {
            put(x.id, Kind::CompartmentType, i);
        }
        for (i, x) in m.species_types.iter().enumerate() {
            put(x.id, Kind::SpeciesType, i);
        }
        for (i, x) in m.compartments.iter().enumerate() {
            put(x.el.id, Kind::Compartment, i);
        }
        for (i, x) in m.species.iter().enumerate() {
            put(x.el.id, Kind::Species, i);
        }
        for (i, x) in m.parameters.iter().enumerate() {
            put(x.el.id, Kind::Parameter, i);
        }
        for (i, r) in m.reactions.iter().enumerate() {
            put(r.el.id, Kind::Reaction, i);
            for s in r.reactants.iter().chain(&r.products).chain(&r.modifiers) {
                put(s.el.id, Kind::SpeciesRef, i);
            }
        }
        for (i, e) in m.events.iter().enumerate() {
            put(e.el.id, Kind::Event, i);
        }
        self.ids = ids;
    }

    /// libSBML's `getSpatialDimensions()` (an unsigned integer): Level 3 the attribute if it is an integer, else 0;
    /// Levels 1-2 the attribute or 3.
    pub fn dims_uint(&self, c: &Compartment) -> u32 {
        match c.el.attr("spatialDimensions").and_then(double) {
            Some(v) if v >= 0.0 && v.fract() == 0.0 && v < 4.3e9 => v as u32,
            Some(_) => 0,
            None if self.level == 3 => 0,
            None => 3,
        }
    }

    /// libSBML's `getSpatialDimensionsAsDouble()`: the attribute (NaN if unset in Level 3; 3 in Levels 1-2).
    pub fn dims(&self, c: &Compartment) -> f64 {
        match c.el.attr("spatialDimensions").and_then(double) {
            Some(v) => v,
            None if self.level == 3 => f64::NAN,
            None => 3.0,
        }
    }

    /// Every species reference (reactants, products, modifiers) with its reaction's index.
    pub fn species_refs(&self) -> impl Iterator<Item = (usize, &SpeciesRef<'a>)> {
        self.model.iter().flat_map(|m| {
            m.reactions
                .iter()
                .enumerate()
                .flat_map(|(i, r)| r.reactants.iter().chain(&r.products).chain(&r.modifiers).map(move |s| (i, s)))
        })
    }

    /// The species reference with this id (Level 3; Level 2 Version 2+ allows ids too).
    pub fn species_ref(&self, id: &str) -> Option<&SpeciesRef<'a>> {
        self.species_refs().map(|s| s.1).find(|s| s.el.id == Some(id))
    }

    /// The assignment rule setting `id`, if any.
    pub fn assignment_rule(&self, id: &str) -> Option<&Rule<'a>> {
        self.model.as_ref()?.rules.iter().find(|r| r.kind == RuleKind::Assignment && r.variable == Some(id))
    }
    pub fn rate_rule(&self, id: &str) -> Option<&Rule<'a>> {
        self.model.as_ref()?.rules.iter().find(|r| r.kind == RuleKind::Rate && r.variable == Some(id))
    }
    pub fn initial_assignment(&self, id: &str) -> Option<&WithMath<'a>> {
        self.model.as_ref()?.initial_assignments.iter().find(|r| r.el.attr("symbol") == Some(id))
    }
}

/// An SBML boolean attribute value (`true`, `false`, `1`, `0`, surrounded by blanks).
pub fn boolean(v: &str) -> Option<bool> {
    match v.trim() {
        "true" | "1" => Some(true),
        "false" | "0" => Some(false),
        _ => None,
    }
}

/// An SBML double (XML Schema double: decimal, exponent, `INF`, `-INF`, `NaN`).
pub fn double(v: &str) -> Option<f64> {
    let t = v.trim();
    match t {
        "INF" | "+INF" => return Some(f64::INFINITY),
        "-INF" => return Some(f64::NEG_INFINITY),
        "NaN" => return Some(f64::NAN),
        _ => {}
    }
    let b = t.as_bytes();
    if b.is_empty() || !b.iter().all(|c| c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E' | b'+' | b'-')) {
        return None;
    }
    t.parse().ok()
}
