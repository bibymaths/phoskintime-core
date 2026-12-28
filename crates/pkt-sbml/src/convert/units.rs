//! Unit converters: units (to SI) and inferUnits.
//!
//! `units` follows libSBML 5.22's `SBMLUnitsConverter` (`convertUnits`, `applyNewUnitDefinition`,
//! `convertGlobalUnits`, `convertCnUnits`, `removeUnusedUnitDefinitions`) on the unit algebra of the validator
//! ([`crate::validate::units`], libSBML's `UnitDefinition` arithmetic): every parameter, compartment, species and
//! local parameter (then, in Level 3, the model's units and the numbers with units in the math) gets its value in SI
//! base units and units that name them; the unit definitions no longer used are removed (`removeUnusedUnits`).
//! The derived units are those of the source document (libSBML's formula units are computed once, before).
//!
//! Where libSBML's converter is wrong the conversion follows the units' meaning instead (each is listed by the gate
//! as a libSBML difference):
//! - a species with an initial amount whose units are a concentration (`hasOnlySubstanceUnits` false, in a
//!   compartment with a size): the amount is scaled by the substance's factor alone; libSBML multiplies the
//!   concentration's factor by the converted compartment size, which scales the amount by the compartment's old
//!   size too;
//! - unit definitions still named by any attribute or number of the model are kept (libSBML's `isUsed` does not
//!   look at function definitions' numbers or Level 1 rules' units, so it can remove a definition still referred
//!   to).

use std::collections::HashMap;

use super::doc::{items, Sbml, MATHML, MODEL_ORDER};
use super::level1;
use super::math;
use super::xml::{Element, Node};
use super::{refuse, Properties, Refusal, Refused};
use crate::validate::units::{identical, is_variant, simplify, to_si, valid_kind, Lv, Ud, Unit, Units, Variant, KINDS, T};
use crate::validate::{self, Severity};

fn number(e: &Element, k: &str) -> Option<f64> {
    e.attr(k).and_then(|v| match v.trim() {
        "INF" | "+INF" => Some(f64::INFINITY),
        "-INF" => Some(f64::NEG_INFINITY),
        "NaN" => Some(f64::NAN),
        t => t.parse().ok(),
    })
}

fn truth(e: &Element, k: &str) -> bool {
    e.attr(k).is_some_and(|v| matches!(v.trim(), "true" | "1"))
}

/// The derived units of the source's components, as libSBML's formula units give them.
#[derive(Default)]
struct Derived {
    parameters: HashMap<String, Option<Ud>>,
    compartments: HashMap<String, Option<Ud>>,
    species: HashMap<String, Option<Ud>>,
    /// (parameter, reaction)
    locals: HashMap<(String, String), Option<Ud>>,
    model: HashMap<&'static str, Option<Ud>>,
}

const MODEL_UNITS: &[(&str, &str)] = &[
    ("substance", "substanceUnits"),
    ("volume", "volumeUnits"),
    ("area", "areaUnits"),
    ("length", "lengthUnits"),
    ("time", "timeUnits"),
    ("extent", "extentUnits"),
];

fn derived(text: &str) -> Option<Derived> {
    validate::with_doc(text, |d| {
        let u = Units::new(d);
        let mut out = Derived::default();
        let Some(m) = &d.model else { return out };
        let own = |x: Option<&[Unit]>| x.map(<[Unit]>::to_vec);
        for p in &m.parameters {
            out.parameters.entry(p.el.id().to_string()).or_insert_with(|| own(u.derived(p.el.id(), T::Parameter)));
        }
        for c in &m.compartments {
            out.compartments.entry(c.el.id().to_string()).or_insert_with(|| own(u.derived(c.el.id(), T::Compartment)));
        }
        for s in &m.species {
            out.species.entry(s.el.id().to_string()).or_insert_with(|| own(u.derived(s.el.id(), T::Species)));
        }
        for r in &m.reactions {
            if let Some(kl) = &r.kinetic_law {
                for p in &kl.parameters {
                    out.locals.entry((p.id().to_string(), r.el.id().to_string())).or_insert_with(|| own(u.local_parameter(p.id(), r.el.id())));
                }
            }
        }
        for (key, _) in MODEL_UNITS {
            out.model.insert(key, own(u.derived(key, T::Model)));
        }
        out
    })
}

/// A unit definition element's units (libSBML's reading: integer exponents below Level 3).
fn ud_of(def: &Element, ns: &str, level: u32, version: u32) -> Ud {
    let lv = Lv(level);
    let mut out = vec![];
    for u in items(def, ns, "listOfUnits", "unit") {
        let Some(kind) = u.attr("kind").and_then(|k| valid_kind(k.trim(), level, version).or_else(|| crate::validate::units::kind(k.trim()))) else { continue };
        let mut x = Unit::new(kind);
        let e = number(u, "exponent").unwrap_or(1.0);
        if level < 3 {
            x.exp = e.trunc();
            x.exp_int = e as i32;
        } else {
            x.set_exp(e, lv);
        }
        x.scale = u.attr("scale").and_then(|s| s.trim().parse().ok()).unwrap_or(0);
        x.mult = number(u, "multiplier").unwrap_or(1.0);
        x.offset = number(u, "offset").unwrap_or(0.0);
        out.push(x);
    }
    out
}

/// A value in `ud` converted to SI base units: times each unit's (multiplier x 10^scale x its kind's SI
/// factor)^exponent. The powers of ten are summed and applied as a shift of the value's decimal exponent (exact),
/// then each multiplier is multiplied in (positive exponents) or divided out (negative ones) as an integer power,
/// so that a value converts with as few roundings as the units allow (`6.5 ml/min` is `6.5e-6 / 60` m^3/s, one
/// rounding).
fn convert_value(v: f64, ud: &[Unit], lv: Lv) -> f64 {
    let mut ten = 0.0;
    let mut steps: Vec<(f64, f64)> = vec![];
    for u in ud {
        let e = u.exp_f(lv);
        ten += f64::from(u.scale) * e;
        match kind_name(u) {
            "gram" | "litre" | "liter" => ten -= 3.0 * e,
            "avogadro" => steps.push((6.02214179e23, e)),
            _ => {}
        }
        // a multiplier that is a power of ten (1000 for kg as gram) joins the shift
        let k = u.mult.log10().round();
        if u.mult != 1.0 && k.abs() < 300.0 && format!("1e{}", k as i64).parse::<f64>() == Ok(u.mult) {
            ten += k * e;
        } else if u.mult != 1.0 {
            steps.push((u.mult, e));
        }
    }
    let mut r = if ten.fract() == 0.0 && ten.abs() < 400.0 && v.is_finite() && v != 0.0 {
        let s = format!("{v:e}");
        let (m, x) = s.split_once('e').expect("exponent");
        format!("{m}e{}", x.parse::<i64>().expect("exponent") + ten as i64).parse().unwrap_or(f64::NAN)
    } else {
        v * 10f64.powf(ten)
    };
    for (m, e) in steps {
        if e.fract() == 0.0 && e.abs() <= 64.0 {
            let p = m.powi(e.abs() as i32);
            r = if e > 0.0 { r * p } else { r / p };
        } else {
            r *= m.powf(e);
        }
    }
    r
}

/// libSBML's `Unit::isBuiltIn`: the predefined unit names of Levels 1 and 2.
fn builtin(name: &str, level: u32) -> bool {
    match level {
        1 => matches!(name, "substance" | "volume" | "time"),
        2 => matches!(name, "substance" | "volume" | "area" | "length" | "time"),
        _ => false,
    }
}

fn kind_name(u: &Unit) -> &'static str {
    KINDS.get(u.kind.0 as usize).copied().unwrap_or("dimensionless")
}

/// A unit definition element for `ud` (every attribute written, as libSBML writes a converted definition).
fn ud_element(id: &str, ud: &[Unit], ns: &str, level: u32) -> Element {
    let lv = Lv(level);
    let mut def = Element::new(ns, "unitDefinition");
    def.set_attr("id", id);
    let mut list = Element::new(ns, "listOfUnits");
    for u in ud {
        let mut e = Element::new(ns, "unit");
        e.set_attr("kind", kind_name(u));
        if level < 3 {
            e.set_attr("exponent", &u.exponent(lv).to_string());
        } else {
            e.set_attr("exponent", &math::shortest(u.exp_f(lv)));
        }
        e.set_attr("scale", &u.scale.to_string());
        if level > 1 {
            e.set_attr("multiplier", &math::shortest(u.mult));
        }
        list.children.push(Node::El(e));
    }
    def.children.push(Node::El(list));
    def
}

/// What is converted (libSBML's type codes of `convertUnits`).
#[derive(Clone, Debug)]
enum What {
    Parameter(usize),
    /// (reaction, parameter) indices
    Local(usize, usize),
    Compartment(usize),
    Species(usize),
    Model(&'static str, &'static str),
    /// a number with units: its address under the model (child element indices)
    Cn(Vec<usize>),
}

fn at<'a>(e: &'a Element, path: &[usize]) -> &'a Element {
    path.iter().fold(e, |e, &k| e.elements().nth(k).expect("address"))
}

fn at_mut<'a>(e: &'a mut Element, path: &[usize]) -> &'a mut Element {
    path.iter().fold(e, |e, &k| e.elements_mut().nth(k).expect("address"))
}

struct Conv<'a> {
    ns: String,
    level: u32,
    version: u32,
    lv: Lv,
    d: &'a Derived,
    /// libSBML's `newIdCount`
    count: u32,
    /// a unit with an offset was met (Celsius): refused, as scaling cannot convert it
    offset: bool,
}

impl Conv<'_> {
    fn defs(&self, model: &Element) -> Vec<(String, Ud)> {
        items(model, &self.ns, "listOfUnitDefinitions", "unitDefinition")
            .into_iter()
            .map(|d| (d.attr("id").unwrap_or("").to_string(), ud_of(d, &self.ns, self.level, self.version)))
            .collect()
    }

    fn def(&self, model: &Element, id: &str) -> Option<Ud> {
        self.defs(model).into_iter().find(|(k, _)| k == id).map(|(_, u)| u)
    }

    fn list_el<'m>(&self, model: &'m Element, list: &str, item: &str, i: usize) -> &'m Element {
        items(model, &self.ns, list, item)[i]
    }

    fn path_of(&self, model: &Element, list: &str, item: &str, i: usize) -> Vec<usize> {
        let l = model.elements().position(|e| e.is(&self.ns, list)).expect("list");
        let k = model.elements().nth(l).expect("list").elements().enumerate().filter(|(_, e)| e.is(&self.ns, item)).nth(i).expect("item").0;
        vec![l, k]
    }

    fn local_path(&self, model: &Element, r: usize, p: usize) -> Vec<usize> {
        let (list, item) = if self.level >= 3 { ("listOfLocalParameters", "localParameter") } else { ("listOfParameters", "parameter") };
        let mut path = self.path_of(model, "listOfReactions", "reaction", r);
        let re = at(model, &path);
        let kl = re.elements().position(|e| e.is(&self.ns, "kineticLaw")).expect("law");
        path.push(kl);
        let law = at(model, &path);
        let l = law.elements().position(|e| e.is(&self.ns, list)).expect("list");
        path.push(l);
        let k = at(model, &path).elements().enumerate().filter(|(_, e)| e.is(&self.ns, item)).nth(p).expect("item").0;
        path.push(k);
        path
    }

    fn compartment<'m>(&self, model: &'m Element, id: &str) -> Option<&'m Element> {
        items(model, &self.ns, "listOfCompartments", "compartment").into_iter().find(|c| c.attr("id") == Some(id))
    }

    fn dims(&self, c: &Element) -> u32 {
        match (self.level, number(c, "spatialDimensions")) {
            (l, None) if l < 3 => 3,
            (_, None) => 0,
            (_, Some(v)) if v.ceil() == v.floor() && v >= 0.0 => v as u32,
            _ => 0,
        }
    }

    fn size(c: &Element) -> Option<f64> {
        number(c, "size").or_else(|| number(c, "volume"))
    }

    /// libSBML's `convertUnits` for one element; whether it succeeded.
    fn convert(&mut self, model: &mut Element, what: &What) -> bool {
        let ns = self.ns.clone();
        let ud: Option<Ud>;
        let mut ud_vol: Option<Ud> = None;
        let mut has_value = false;
        let mut old = 0.0;
        let mut species_has_size = true;
        let (mut amount, mut conc, mut hosu) = (false, false, false);
        let mut species_comp: Option<String> = None;
        match what {
            What::Parameter(i) => {
                let e = self.list_el(model, "listOfParameters", "parameter", *i);
                if let Some(v) = number(e, "value") {
                    has_value = true;
                    old = v;
                }
                ud = self.d.parameters.get(e.attr("id").unwrap_or("")).cloned().flatten();
            }
            What::Local(r, p) => {
                let path = self.local_path(model, *r, *p);
                let e = at(model, &path);
                if let Some(v) = number(e, "value") {
                    has_value = true;
                    old = v;
                }
                let rid = self.list_el(model, "listOfReactions", "reaction", *r).attr("id").unwrap_or("").to_string();
                ud = self.d.locals.get(&(e.attr("id").unwrap_or("").to_string(), rid)).cloned().flatten();
            }
            What::Compartment(i) => {
                let e = self.list_el(model, "listOfCompartments", "compartment", *i);
                if let Some(v) = Self::size(e) {
                    has_value = true;
                    old = v;
                }
                ud = self.d.compartments.get(e.attr("id").unwrap_or("")).cloned().flatten();
            }
            What::Species(i) => {
                let e = self.list_el(model, "listOfSpecies", "species", *i);
                if let Some(v) = number(e, "initialAmount") {
                    has_value = true;
                    amount = true;
                    old = v;
                } else if let Some(v) = number(e, "initialConcentration") {
                    has_value = true;
                    conc = true;
                    old = v;
                }
                hosu = truth(e, "hasOnlySubstanceUnits");
                ud = self.d.species.get(e.attr("id").unwrap_or("")).cloned().flatten();
                let cid = e.attr("compartment").unwrap_or("").to_string();
                let Some(c) = self.compartment(model, &cid) else { return false };
                if !hosu {
                    ud_vol = self.d.compartments.get(&cid).cloned().flatten();
                }
                species_has_size = Self::size(c).is_some();
                species_comp = Some(cid);
            }
            What::Model(key, _) => ud = self.d.model.get(key).cloned().flatten(),
            What::Cn(path) => {
                let e = at(model, path);
                if let Some(v) = math::cn_value(e) {
                    has_value = true;
                    old = v;
                }
                let units = e.attr_ns(&ns, "units").unwrap_or("").trim().to_string();
                ud = match valid_kind(&units, self.level, self.version) {
                    Some(k) => Some(vec![Unit::new(k)]),
                    None => self.def(model, &units),
                };
            }
        }
        let Some(mut ud) = ud else { return false };
        let combine = |a: &[Unit], b: &[Unit], lv: Lv| -> Ud {
            let mut x = a.to_vec();
            x.extend(b.iter().cloned());
            simplify(&mut x, lv);
            x
        };
        // the value's factor: from the units of the species' symbol (a concentration where hasOnlySubstanceUnits is
        // false), or, for an initial amount, from its substance units (libSBML: the concentration's, see the module
        // docs)
        let mut siud = to_si(&ud, self.lv);
        let ud_written = ud.clone();
        if !species_has_size && amount {
            if let Some(v) = &ud_vol {
                ud = combine(&ud, v, self.lv);
                siud = to_si(&ud, self.lv);
            }
        }
        let dims = species_comp.as_deref().and_then(|c| self.compartment(model, c)).map_or(3, |c| self.dims(c));
        let substance_factor = amount && species_has_size && !hosu && dims != 0 && ud_vol.as_ref().is_some_and(|v| !v.is_empty());
        let mut new = old;
        // the factor from the units as written (multipliers, scales, the kinds' SI factors), not from the SI form's
        // multipliers (libSBML's, which carry the rounding of roots and powers: litre -> (0.1 m)^3)
        let mut raw = ud_written;
        if (substance_factor || (!species_has_size && amount)) && !raw.is_empty() {
            raw.extend(ud_vol.iter().flatten().cloned());
        }
        if has_value {
            if raw.iter().any(|u| u.offset != 0.0 || kind_name(u) == "Celsius") {
                self.offset = true;
                return false;
            }
            new = convert_value(old, &raw, self.lv);
        }
        for u in siud.iter_mut() {
            u.mult = 1.0;
        }
        if let Some(v) = &ud_vol {
            if species_has_size || conc {
                siud = to_si(&combine(&ud, v, self.lv), self.lv);
            }
        }
        if has_value {
            match what {
                What::Parameter(i) => {
                    let path = self.path_of(model, "listOfParameters", "parameter", *i);
                    at_mut(model, &path).set_attr("value", &math::shortest(new));
                }
                What::Local(r, p) => {
                    let path = self.local_path(model, *r, *p);
                    at_mut(model, &path).set_attr("value", &math::shortest(new));
                }
                What::Compartment(i) => {
                    let path = self.path_of(model, "listOfCompartments", "compartment", *i);
                    let e = at_mut(model, &path);
                    let k = if e.attr("size").is_none() && e.attr("volume").is_some() { "volume" } else { "size" };
                    e.set_attr(k, &math::shortest(new));
                }
                What::Species(i) => {
                    let path = self.path_of(model, "listOfSpecies", "species", *i);
                    let e = at_mut(model, &path);
                    if amount || !species_has_size {
                        e.remove_attr("initialConcentration");
                        e.set_attr("initialAmount", &math::shortest(new));
                    } else {
                        e.set_attr("initialConcentration", &math::shortest(new));
                    }
                }
                What::Cn(path) => {
                    let e = at_mut(model, path);
                    let units = e.attrs.iter().filter(|a| a.ns.is_some()).cloned().collect::<Vec<_>>();
                    let mut c = math::cn(new);
                    c.attrs.extend(units);
                    c.prefix = e.prefix.clone();
                    *e = c;
                }
                What::Model(..) => {}
            }
        }
        match siud.len() {
            0 => true,
            1 => {
                siud[0].mult = 1.0;
                if siud[0].exp_f(self.lv) == 1.0 {
                    let name = kind_name(&siud[0]).to_string();
                    self.set_single(model, what, &name, &siud)
                } else {
                    self.apply_new(model, what, siud)
                }
            }
            _ => {
                siud[0].mult = 1.0;
                self.apply_new(model, what, siud)
            }
        }
    }

    /// The units attribute of the converted element and its current value.
    fn units_attr(&self, model: &Element, what: &What) -> (Vec<usize>, &'static str, String) {
        let (path, attr) = match what {
            What::Parameter(i) => (self.path_of(model, "listOfParameters", "parameter", *i), "units"),
            What::Local(r, p) => (self.local_path(model, *r, *p), "units"),
            What::Compartment(i) => (self.path_of(model, "listOfCompartments", "compartment", *i), "units"),
            What::Species(i) => (self.path_of(model, "listOfSpecies", "species", *i), "substanceUnits"),
            What::Model(_, attr) => (vec![], *attr),
            What::Cn(path) => (path.clone(), "units"),
        };
        let e = at(model, &path);
        let v = if matches!(what, What::Cn(_)) { e.attr_ns(&self.ns, "units") } else { e.attr(attr) };
        (path, attr, v.unwrap_or("").to_string())
    }

    fn set_units(&self, model: &mut Element, what: &What, path: &[usize], attr: &str, v: &str) {
        let ns = self.ns.clone();
        let e = at_mut(model, path);
        if matches!(what, What::Cn(_)) {
            let prefix = e.attrs.iter().find(|a| a.ns.as_deref() == Some(ns.as_str()) && a.name == "units").and_then(|a| a.prefix.clone()).unwrap_or_else(|| "sbml".into());
            e.set_attr_ns(&ns, &prefix, "units", v);
        } else {
            e.set_attr(attr, v);
        }
    }

    /// The model attribute a compartment of these dimensions takes its units from (Level 3).
    fn dims_attr(dims: u32) -> Option<&'static str> {
        match dims {
            1 => Some("lengthUnits"),
            2 => Some("areaUnits"),
            3 => Some("volumeUnits"),
            _ => None,
        }
    }

    /// The units of a converted element whose SI units are one base unit with exponent 1 (`newUnit`).
    fn set_single(&mut self, model: &mut Element, what: &What, unit: &str, siud: &[Unit]) -> bool {
        let (path, attr, old) = self.units_attr(model, what);
        match what {
            What::Compartment(i) if old.is_empty() => {
                let dims = self.dims(self.list_el(model, "listOfCompartments", "compartment", *i));
                if self.level > 2 {
                    let Some(a) = Self::dims_attr(dims) else { return false };
                    model.set_attr(a, unit);
                    return true;
                }
                let key = match dims {
                    1 => "length",
                    2 => "area",
                    3 => "volume",
                    _ => return false,
                };
                let def = self.def(model, key);
                if identical(def.as_deref(), Some(siud), self.lv) || (dims == 1 && def.is_none() && unit == "metre") {
                    return true;
                }
                self.set_units(model, what, &path, attr, unit);
                true
            }
            What::Species(_) if old.is_empty() => {
                if self.level > 2 {
                    model.set_attr("substanceUnits", unit);
                    return true;
                }
                let def = self.def(model, "substance");
                if identical(def.as_deref(), Some(siud), self.lv) || (def.is_none() && unit == "mole") {
                    return true;
                }
                self.set_units(model, what, &path, attr, unit);
                true
            }
            What::Model(_, a) => {
                model.set_attr(a, unit);
                true
            }
            _ => {
                self.set_units(model, what, &path, attr, unit);
                true
            }
        }
    }

    /// libSBML's `applyNewUnitDefinition`.
    fn apply_new(&mut self, model: &mut Element, what: &What, new_ud: Ud) -> bool {
        let (path, attr, old) = self.units_attr(model, what);
        let ns = self.ns.clone();
        if let Some(def) = self.def(model, &old) {
            if identical(Some(&def), Some(&new_ud), self.lv) {
                return true;
            }
        }
        let mut new_id = self.defs(model).into_iter().find(|(_, u)| identical(Some(u), Some(&new_ud), self.lv)).map(|(k, _)| k).unwrap_or_default();
        if new_id.is_empty() && is_variant(&new_ud, Variant::Dimensionless, false, self.level, self.version) {
            new_id = "dimensionless".into();
        }
        let comp_dims = match what {
            What::Compartment(i) => self.dims(self.list_el(model, "listOfCompartments", "compartment", *i)),
            _ => 0,
        };
        if new_id.is_empty() {
            loop {
                new_id = format!("unitSid_{}", self.count);
                self.count += 1;
                if self.def(model, &new_id).is_none() {
                    break;
                }
            }
            let mut changed_id = false;
            match what {
                What::Compartment(_) if old.is_empty() => {
                    if self.level > 2 {
                        let Some(a) = Self::dims_attr(comp_dims) else { return false };
                        model.set_attr(a, &new_id);
                    } else {
                        new_id = match comp_dims {
                            1 => "length",
                            2 => "area",
                            3 => "volume",
                            _ => "12345",
                        }
                        .into();
                        changed_id = true;
                    }
                }
                What::Species(_) if old.is_empty() => {
                    if self.level > 2 {
                        model.set_attr("substanceUnits", &new_id);
                    } else {
                        new_id = "substance".into();
                        changed_id = true;
                    }
                }
                What::Model(_, a) => model.set_attr(a, &new_id),
                _ => self.set_units(model, what, &path, attr, &new_id),
            }
            let list = model.child_or_insert(&ns, "listOfUnitDefinitions", MODEL_ORDER);
            if changed_id {
                list.remove_children(|d| d.is(&ns, "unitDefinition") && d.attr("id") == Some(new_id.as_str()));
            }
            list.children.push(Node::El(ud_element(&new_id, &new_ud, &ns, self.level)));
            return true;
        }
        match what {
            What::Compartment(_) if old.is_empty() => {
                if self.level > 2 {
                    let Some(a) = Self::dims_attr(comp_dims) else { return false };
                    model.set_attr(a, &new_id);
                } else {
                    let builtin = match comp_dims {
                        1 => "length",
                        2 => "area",
                        3 => "volume",
                        _ => "",
                    };
                    if !builtin.is_empty() && new_id != builtin {
                        self.set_units(model, what, &path, attr, &new_id);
                    }
                }
            }
            What::Species(_) if old.is_empty() => {
                if self.level > 2 {
                    model.set_attr("substanceUnits", &new_id);
                } else if new_id != "substance" {
                    self.set_units(model, what, &path, attr, &new_id);
                }
            }
            What::Model(_, a) => model.set_attr(a, &new_id),
            _ => self.set_units(model, what, &path, attr, &new_id),
        }
        true
    }
}

/// The addresses of the numbers with units in a math element (`path`: its address).
fn cns(e: &Element, ns: &str, path: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
    if math::is(e, "cn") && e.attr_ns(ns, "units").is_some() {
        out.push(path.clone());
    }
    for (k, c) in e.elements().enumerate() {
        path.push(k);
        cns(c, ns, path, out);
        path.pop();
    }
}

/// The math of the model in libSBML's `convertCnUnits` order: rules, kinetic laws, events (trigger, delay,
/// priority, assignments), initial assignments, constraints, function definitions.
fn math_paths(model: &Element, ns: &str) -> Vec<Vec<usize>> {
    let mut out = vec![];
    let idx = |name: &str| model.elements().position(|e| e.is(ns, name));
    let math_in = |path: &[usize], out: &mut Vec<Vec<usize>>| {
        let e = at(model, path);
        if let Some(k) = e.elements().position(|c| c.is(MATHML, "math")) {
            let mut p = path.to_vec();
            p.push(k);
            out.push(p);
        }
    };
    let kids = |path: &[usize], f: &dyn Fn(&Element) -> bool| -> Vec<Vec<usize>> {
        at(model, path)
            .elements()
            .enumerate()
            .filter(|(_, e)| f(e))
            .map(|(k, _)| {
                let mut p = path.to_vec();
                p.push(k);
                p
            })
            .collect()
    };
    if let Some(l) = idx("listOfRules") {
        for p in kids(&[l], &|e| e.ns.as_deref() == Some(ns) && e.name.ends_with("Rule")) {
            math_in(&p, &mut out);
        }
    }
    if let Some(l) = idx("listOfReactions") {
        for r in kids(&[l], &|e| e.is(ns, "reaction")) {
            for kl in kids(&r, &|e| e.is(ns, "kineticLaw")) {
                math_in(&kl, &mut out);
            }
        }
    }
    if let Some(l) = idx("listOfEvents") {
        for ev in kids(&[l], &|e| e.is(ns, "event")) {
            for part in ["trigger", "delay", "priority"] {
                for p in kids(&ev, &|e| e.is(ns, part)) {
                    math_in(&p, &mut out);
                }
            }
            for l2 in kids(&ev, &|e| e.is(ns, "listOfEventAssignments")) {
                for ea in kids(&l2, &|e| e.is(ns, "eventAssignment")) {
                    math_in(&ea, &mut out);
                }
            }
        }
    }
    for (list, item) in [("listOfInitialAssignments", "initialAssignment"), ("listOfConstraints", "constraint"), ("listOfFunctionDefinitions", "functionDefinition")] {
        if let Some(l) = idx(list) {
            for p in kids(&[l], &|e| e.is(ns, item)) {
                math_in(&p, &mut out);
            }
        }
    }
    out
}

/// Every unit name the model refers to (any units attribute of a core element, any number's units).
fn used_units(e: &Element, ns: &str, out: &mut Vec<String>) {
    if e.name == "notes" || e.name == "annotation" {
        return;
    }
    for a in &e.attrs {
        let core = a.ns.is_none() || a.ns.as_deref() == Some(ns);
        if core && (a.name == "units" || a.name.ends_with("Units")) {
            out.push(a.value.trim().to_string());
        }
    }
    for c in e.elements() {
        used_units(c, ns, out);
    }
}

/// libSBML's `unacceptable_errors`: the document's issues that stop the conversion.
fn unacceptable(text: &str, model: &Element, ns: &str, level: u32) -> Option<String> {
    // libSBML clears the reader's errors before checkConsistency, so it converts a document the reader found
    // errors in (an unknown required package, a misplaced attribute); the core refuses every invalid source
    let issues = validate::validate(text, &validate::Options::default());
    if let Some(i) = issues.iter().find(|i| i.severity >= Severity::Error) {
        return Some(format!("{} ({})", i.id, i.message));
    }
    if let Some(i) = issues.iter().find(|i| matches!(i.id, 80701 | 99505 | 99506 | 99507 | 10501..=10598)) {
        return Some(format!("{} ({})", i.id, i.message));
    }
    if issues.iter().any(|i| i.id == 80501) {
        for s in items(model, ns, "listOfSpecies", "species") {
            if truth(s, "hasOnlySubstanceUnits") {
                continue;
            }
            let c = items(model, ns, "listOfCompartments", "compartment").into_iter().find(|c| c.attr("id") == s.attr("compartment"));
            if let Some(c) = c {
                let dims = match (level, number(c, "spatialDimensions")) {
                    (l, None) if l < 3 => 3.0,
                    (_, None) => 0.0,
                    (_, Some(v)) => v,
                };
                if dims != 0.0 && Conv::size(c).is_none() {
                    return Some(format!("80501: compartment '{}' of species '{}' has no size", c.attr("id").unwrap_or(""), s.attr("id").unwrap_or("")));
                }
            }
        }
    }
    None
}

/// units (`SBMLUnitsConverter`): see the module docs. Not available (libSBML's refusal): Level 2 Versions 1-2
/// species with `spatialSizeUnits` or events with `timeUnits`; Level 1 and Level 2 Version 1 kinetic laws with
/// `timeUnits` or `substanceUnits`. Refused as invalid: a document with errors, or with undeclared units, unit
/// inconsistencies, parameters without units or (for its concentration species) compartments without size.
pub fn units(s: &mut Sbml, text: &str, p: &Properties) -> Result<bool, Refused> {
    let ns = s.core.clone();
    let (level, version) = (s.level, s.version);
    let model = s.model().ok_or_else(|| refuse(Refusal::InvalidObject, "the document has no model"))?;
    let not_available = |m: &str| Err(refuse(Refusal::NotAvailable, m.to_string()));
    let sp = if level == 1 && version == 1 { "specie" } else { "species" };
    if level == 2 && version < 3 {
        if items(model, &ns, "listOfSpecies", sp).iter().any(|e| e.attr("spatialSizeUnits").is_some()) {
            return not_available("units: a species with spatialSizeUnits (libSBML does not convert them)");
        }
        if items(model, &ns, "listOfEvents", "event").iter().any(|e| e.attr("timeUnits").is_some()) {
            return not_available("units: an event with timeUnits (libSBML does not convert them)");
        }
    }
    if level == 1 || (level == 2 && version == 1) {
        let laws = items(model, &ns, "listOfReactions", "reaction").into_iter().filter_map(|r| r.child(&ns, "kineticLaw")).collect::<Vec<_>>();
        if laws.iter().any(|k| k.attr("timeUnits").is_some() || k.attr("substanceUnits").is_some()) {
            return not_available("units: a kinetic law with timeUnits or substanceUnits (libSBML does not convert them)");
        }
    }
    let before = model.clone();
    let raised = if level == 1 { Some(level1::raise(s)?) } else { None };
    if let Some(why) = unacceptable(text, s.model().expect("model"), &ns, level) {
        return Err(refuse(Refusal::InvalidSource, format!("units: the document's units cannot be converted: {why}")));
    }
    let d = derived(text).ok_or_else(|| refuse(Refusal::InvalidObject, "the document cannot be read"))?;
    let globals: Vec<(&'static str, &'static str, String)> =
        MODEL_UNITS.iter().map(|(k, a)| (*k, *a, s.model().expect("model").attr(a).unwrap_or("").to_string())).collect();
    let mut c = Conv { ns: ns.clone(), level, version, lv: Lv(level), d: &d, count: 0, offset: false };
    let model = s.model_mut().expect("model");
    let n = |m: &Element, list: &str, item: &str| items(m, &ns, list, item).len();
    let mut ok = true;
    for i in 0..n(model, "listOfParameters", "parameter") {
        ok = ok && c.convert(model, &What::Parameter(i));
    }
    for i in 0..n(model, "listOfCompartments", "compartment") {
        ok = ok && c.convert(model, &What::Compartment(i));
    }
    for i in 0..n(model, "listOfSpecies", "species") {
        ok = ok && c.convert(model, &What::Species(i));
    }
    let (list, item) = if level >= 3 { ("listOfLocalParameters", "localParameter") } else { ("listOfParameters", "parameter") };
    let reactions = items(model, &ns, "listOfReactions", "reaction").len();
    for r in 0..reactions {
        let k = items(model, &ns, "listOfReactions", "reaction")[r].child(&ns, "kineticLaw").map_or(0, |kl| items(kl, &ns, list, item).len());
        for j in 0..k {
            ok = ok && c.convert(model, &What::Local(r, j));
        }
    }
    if level > 2 && ok {
        for (key, attr, orig) in &globals {
            if !orig.is_empty() && model.attr(attr).unwrap_or("") == orig.as_str() && ok {
                ok = c.convert(model, &What::Model(key, attr));
            }
        }
        if ok {
            for m in math_paths(model, &ns) {
                let mut found = vec![];
                cns(at(model, &m), &ns, &mut m.clone(), &mut found);
                for path in found {
                    if ok {
                        ok = c.convert(model, &What::Cn(path));
                    }
                }
            }
        }
    }
    if p.flag("removeUnusedUnits", true) {
        let mut used = vec![];
        used_units(model, &ns, &mut used);
        let mut cn_units = vec![];
        model.walk(&mut |e| {
            if math::is(e, "cn") {
                if let Some(u) = e.attr_ns(&ns, "units") {
                    cn_units.push(u.trim().to_string());
                }
            }
        });
        used.extend(cn_units);
        if let Some(l) = model.child_mut(&ns, "listOfUnitDefinitions") {
            l.remove_children(|d| {
                let id = d.attr("id").unwrap_or("");
                d.is(&ns, "unitDefinition") && !builtin(id, level) && !used.iter().any(|u| u == id)
            });
        }
        super::doc::drop_empty_list(model, &ns, "listOfUnitDefinitions");
    }
    if let Some(r) = &raised {
        level1::lower(s, r)?;
    }
    if c.offset {
        return Err(refuse(Refusal::Unsupported, "units: a value in a unit with an offset (Celsius, or a unit's offset) is not converted by scaling (libSBML scales it and drops the offset)"));
    }
    if !ok {
        return Err(refuse(Refusal::Failed, "units: a component's units could not be converted to SI"));
    }
    Ok(s.model().expect("model") != &before)
}

/// libSBML's `Unit::initDefaults` unit of a kind.
fn plain(u: &Unit, lv: Lv) -> bool {
    identical(Some(std::slice::from_ref(u)), Some(&[Unit::new(u.kind)]), lv)
        && u.mult == 1.0
        && u.scale == 0
        && u.offset == 0.0
        && u.exp_f(lv) == 1.0
}

/// Whether a unit definition of this level can say `ud` (Levels 1 and 2 have integer exponents, Level 1 no
/// multiplier).
fn expressible(ud: &[Unit], level: u32) -> bool {
    let lv = Lv(level);
    ud.iter().all(|u| {
        u.offset == 0.0
            && u.mult.is_finite()
            && u.exp.is_finite()
            && (level > 2 || u.exp == f64::from(u.exponent(lv)))
            && (level > 1 || u.mult == 1.0)
    })
}

/// inferUnits (`SBMLInferUnitsConverter`): every model parameter without units gets the units the model's math
/// gives it ([`crate::validate::units::infer_parameter_units`]): a unit definition with those units if there is
/// one, a base unit's name, else a new `unitSid_<n>`. Refused: a document with errors. A parameter whose units
/// cannot be inferred stays without.
///
/// Where libSBML's converter is wrong: inferred units that are a pure number other than 1 (mole per millimole) get
/// a unit definition; libSBML declares them `dimensionless`, losing the factor.
pub fn infer_units(s: &mut Sbml, text: &str) -> Result<bool, Refused> {
    let ns = s.core.clone();
    let (level, version) = (s.level, s.version);
    let lv = Lv(level);
    if s.model().is_none() {
        return Err(refuse(Refusal::InvalidObject, "the document has no model"));
    }
    super::check_source(text)?;
    let raised = if level == 1 { Some(level1::raise(s)?) } else { None };
    let model = s.model_mut().expect("model");
    let mut defs: Vec<(String, Ud)> = items(model, &ns, "listOfUnitDefinitions", "unitDefinition")
        .into_iter()
        .map(|d| (d.attr("id").unwrap_or("").to_string(), ud_of(d, &ns, level, version)))
        .collect();
    let mut set: HashMap<String, String> = HashMap::new();
    let mut new: Vec<(String, Ud)> = vec![];
    let mut count = 0u32;
    validate::with_doc(text, |d| {
        crate::validate::units::infer_parameter_units(d, |id, ud| {
            let existing = defs.iter().find(|(_, u)| identical(Some(u), Some(ud), lv)).map(|(k, _)| k.clone());
            let base = || match ud {
                // a power of dimensionless without a factor is dimensionless
                [u] if kind_name(u) == "dimensionless" && u.mult == 1.0 && u.scale == 0 && u.offset == 0.0 => Some("dimensionless".to_string()),
                [u] if plain(u, lv) && valid_kind(kind_name(u), level, version).is_some() => Some(kind_name(u).to_string()),
                _ => None,
            };
            let name = match existing.or_else(base) {
                Some(n) => n,
                None => {
                    if !expressible(ud, level) {
                        return false;
                    }
                    let n = loop {
                        let n = format!("unitSid_{count}");
                        count += 1;
                        if !defs.iter().any(|(k, _)| *k == n) {
                            break n;
                        }
                    };
                    defs.push((n.clone(), ud.to_vec()));
                    new.push((n.clone(), ud.to_vec()));
                    n
                }
            };
            set.insert(id.to_string(), name);
            true
        });
    })
    .ok_or_else(|| refuse(Refusal::InvalidObject, "the document cannot be read"))?;
    let changed = !set.is_empty();
    if !new.is_empty() {
        let list = model.child_or_insert(&ns, "listOfUnitDefinitions", MODEL_ORDER);
        for (id, ud) in &new {
            let mut e = ud_element(id, ud, &ns, level);
            if level == 2 {
                // libSBML's layout of a new definition: defaults left out, Level 2 Version 1's offset written
                e.walk_mut(&mut |u| {
                    if u.is(&ns, "unit") {
                        for (k, default) in [("scale", "0"), ("multiplier", "1")] {
                            if u.attr(k) == Some(default) {
                                u.remove_attr(k);
                            }
                        }
                        if version == 1 {
                            u.set_attr("offset", "0");
                        }
                    }
                });
            }
            list.children.push(Node::El(e));
        }
    }
    if let Some(l) = model.child_mut(&ns, "listOfParameters") {
        for p in l.elements_mut().filter(|e| e.is(&ns, "parameter")) {
            let key = p.attr("id").or_else(|| p.attr("name")).unwrap_or("");
            if let Some(u) = set.get(key) {
                let u = u.clone();
                p.set_attr("units", &u);
            }
        }
    }
    if let Some(r) = &raised {
        level1::lower(s, r)?;
    }
    Ok(changed)
}
