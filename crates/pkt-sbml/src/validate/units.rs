//! Units: the dimensional analysis of every math element and the unit rules (105xx, the units category's 20xxx,
//! 995xx), with libSBML's semantics so that the verdicts agree:
//!
//! - a unit is a kind with an exponent (a real exponent marks it as derived by the analysis), a scale, a multiplier
//!   and an offset; a product of units is merged by kind ([`simplify`]) and compared after conversion to SI base
//!   units with or without the multipliers ([`equivalent`], [`identical_si`]);
//! - each math element gets its units and two flags: whether some part has no declared units (a number without
//!   units, a parameter without units, a name the model does not define) and whether that can be ignored (in `+`,
//!   `-` and the like, when another operand has units);
//! - a rule comparing two units runs only where neither side has undeclared units (or they can be ignored);
//! - 99505 reports each math element whose units contain undeclared parts.
//!
//! The strict checks (libSBML's strict unit consistency) are the same checks with the strict forms: exact SI
//! identity instead of equivalence, unit kinds without the relaxed variants.

use std::collections::{HashMap, HashSet};

use super::doc::{boolean, double, Doc, El, Kind, Model as DModel, RuleKind};
use super::math::{Math, Node2, Ty};
use super::{rule_info, Log};

/// The rules this module reports. libSBML's checks 99502 (dimensionless arguments), 99503 (powers) and 99504
/// (roots) are among them under the id libSBML reports them with, 10501.
pub const RULES: &[u32] = &[
    10501, 10503, 10511, 10512, 10513, 10514, 10521, 10522, 10523, 10524, 10531, 10532, 10533, 10534, 10541, 10542,
    10551, 10561, 10562, 10563, 10564, 10565, 20217, 20218, 20219, 20220, 20221, 20233, 20507, 20508, 20509, 20511,
    20512, 20513, 20518, 20608, 20616, 20701, 20702, 99127, 99128, 99130, 99505, 99506, 99507, 99508, 99509,
];

/// Unit kinds in libSBML's order (the order units are sorted in for comparisons).
pub(crate) const KINDS: &[&str] = &[
    "ampere", "avogadro", "becquerel", "candela", "Celsius", "coulomb", "dimensionless", "farad", "gram", "gray",
    "henry", "hertz", "item", "joule", "katal", "kelvin", "kilogram", "liter", "litre", "lumen", "lux", "meter",
    "metre", "mole", "newton", "ohm", "pascal", "radian", "second", "siemens", "sievert", "steradian", "tesla", "volt",
    "watt", "weber",
];

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) struct K(pub(crate) u8);

/// An unknown kind (libSBML's `invalid`, last in its order).
const INVALID: K = K(36);

pub(crate) fn kind(name: &str) -> Option<K> {
    KINDS.iter().position(|k| k.eq_ignore_ascii_case(name)).map(|i| K(i as u8))
}

fn k(name: &str) -> K {
    kind(name).expect("unit kind")
}

/// libSBML's `UnitKind_isValidUnitKindString`.
pub(crate) fn valid_kind(name: &str, level: u32, version: u32) -> Option<K> {
    let u = kind(name)?;
    if level == 1 {
        return Some(u);
    }
    if u == k("meter") || u == k("liter") || (version > 1 && u == k("Celsius")) {
        return None;
    }
    Some(u)
}

/// libSBML's `Unit::isUnitKind`: a unit kind's name (looked up without case) except, by exact spelling, `meter`
/// and `liter` from Level 2 on, `Celsius` from Level 2 Version 2 on (and in Level 3) and `avogadro` in Level 2.
pub(super) fn is_unit_kind(name: &str, level: u32, version: u32) -> bool {
    let excluded: &[&str] = match (level, version) {
        (1, _) => &[],
        (2, 1) => &["meter", "liter", "avogadro"],
        (2, _) => &["meter", "liter", "Celsius", "avogadro"],
        _ => &["meter", "liter", "Celsius"],
    };
    !excluded.contains(&name) && kind(name).is_some()
}

/// libSBML's `Unit::isBuiltIn`.
pub(super) fn builtin(name: &str, level: u32) -> bool {
    match level {
        1 => matches!(name, "substance" | "volume" | "time"),
        2 => matches!(name, "substance" | "volume" | "area" | "length" | "time"),
        _ => false,
    }
}

/// |a - b| < sqrt(machine epsilon) (libSBML's `util_isEqual`).
fn util_eq(a: f64, b: f64) -> bool {
    (a - b).abs() < f64::EPSILON.sqrt()
}

/// libSBML's multiplier comparison of two units (relative 1e-10, under a square root).
fn mult_eq(a: f64, b: f64) -> bool {
    let tol = if a < b { a * 1e-10 } else { b * 1e-10 };
    (a - b).abs() < tol.sqrt()
}

/// `x` to 15 significant digits (libSBML rounds multipliers so).
fn trunc15(x: f64) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    format!("{x:.14e}").parse().unwrap_or(x)
}

#[derive(Clone, Debug)]
pub(crate) struct Unit {
    pub(crate) kind: K,
    /// The exponent as a real (libSBML's `mExponentDouble`).
    pub(crate) exp: f64,
    /// The integer exponent (libSBML's `mExponent`, the real truncated).
    pub(crate) exp_int: i32,
    /// Set by the analysis (a real exponent).
    pub(crate) checking: bool,
    pub(crate) scale: i32,
    pub(crate) mult: f64,
    pub(crate) offset: f64,
}

/// The document's level, for the unit arithmetic (exponents are integers below Level 3).
#[derive(Clone, Copy)]
pub(crate) struct Lv(pub(crate) u32);

impl Unit {
    pub(crate) fn new(kind: K) -> Unit {
        Unit { kind, exp: 1.0, exp_int: 1, checking: false, scale: 0, mult: 1.0, offset: 0.0 }
    }
    pub(crate) fn dimensionless() -> Unit {
        Unit::new(k("dimensionless"))
    }
    /// `getExponent()`.
    pub(crate) fn exponent(&self, lv: Lv) -> i32 {
        if lv.0 < 3 {
            self.exp_int
        } else if self.exp.is_nan() || self.exp.ceil() != self.exp.floor() {
            0
        } else {
            self.exp as i32
        }
    }
    /// `getExponentAsDouble()`.
    pub(crate) fn exp_f(&self, lv: Lv) -> f64 {
        if lv.0 > 2 {
            self.exp
        } else {
            self.exp_int as f64
        }
    }
    /// `setExponent(double)`: refused below Level 3 for a non-integer.
    pub(crate) fn set_exp(&mut self, v: f64, lv: Lv) {
        if lv.0 < 3 && v.floor() != v {
            return;
        }
        self.exp = v;
        self.exp_int = v as i32;
    }
    /// `setExponentUnitChecking`.
    fn set_exp_uc(&mut self, v: f64) {
        self.exp = v;
        self.exp_int = v as i32;
        self.checking = true;
    }
    fn remove_scale(&mut self) {
        self.mult = trunc15(self.mult * 10f64.powi(self.scale));
        self.scale = 0;
    }
    pub(crate) fn is_dimensionless(&self) -> bool {
        self.kind == k("dimensionless")
    }
}

pub(crate) type Ud = Vec<Unit>;

fn merge(u1: &mut Unit, u2: &Unit, lv: Lv) {
    if u1.kind != u2.kind || u1.offset != 0.0 || u2.offset != 0.0 {
        return;
    }
    let mut u2 = u2.clone();
    u1.remove_scale();
    u2.remove_scale();
    let e1 = u1.exp_f(lv);
    let e2 = u2.exp_f(lv);
    let new_exp = e1 + e2;
    let mut m1 = u1.mult.powf(e1);
    if util_eq(e1, 0.0) && !util_eq(u1.mult, 1.0) {
        m1 = u1.mult;
    }
    let mut m2 = u2.mult.powf(e2);
    if util_eq(e2, 0.0) && !util_eq(u2.mult, 1.0) {
        m2 = u2.mult;
    }
    let new_mult = if new_exp == 0.0 { m1 * m2 } else { (m1 * m2).powf(1.0 / new_exp) };
    u1.scale = 0;
    u1.set_exp(new_exp, lv);
    u1.mult = trunc15(new_mult);
}

/// libSBML's `UnitDefinition::simplify`.
pub(crate) fn simplify(ud: &mut Ud, lv: Lv) {
    let dimless_present = ud.iter().any(|u| u.is_dimensionless());
    let mut cancel = false;
    let mut dim_saved = 1.0;
    if ud.len() > 1 {
        if dimless_present {
            for n in (0..ud.len()).rev() {
                ud[n].remove_scale();
                if ud[n].is_dimensionless() {
                    let f = ud[n].mult.powf(ud[n].exponent(lv) as f64);
                    if !util_eq(f, 1.0) {
                        cancel = true;
                        dim_saved *= f;
                    }
                    ud.remove(n);
                }
            }
        }
        let mut n = 0;
        while n < ud.len() {
            let mut i = n + 1;
            while i < ud.len() {
                if ud[i].kind == ud[n].kind {
                    let other = ud.remove(i);
                    merge(&mut ud[n], &other, lv);
                } else {
                    i += 1;
                }
            }
            n += 1;
        }
    }
    let mut new_mult = dim_saved;
    for n in (0..ud.len()).rev() {
        let zero = if ud[n].checking { ud[n].exp == 0.0 } else { ud[n].exponent(lv) == 0 };
        if zero {
            new_mult *= ud[n].mult;
            ud.remove(n);
            cancel = true;
        }
    }
    if cancel || (dimless_present && ud.is_empty()) {
        if ud.is_empty() {
            let mut d = Unit::dimensionless();
            d.mult = new_mult;
            ud.push(d);
        } else if !util_eq(new_mult, 1.0) {
            let e = ud[0].exp_f(lv);
            ud[0].mult *= new_mult.powf(1.0 / e);
        }
    }
}

fn reorder(ud: &mut Ud) {
    ud.sort_by_key(|u| u.kind);
}

/// A derived unit in base units: the first part keeps the multiplier (transformed by `m`) and gets the exponent
/// times `f`; the other parts have multiplier 1 and the unit's exponent times their factor.
fn parts(out: &mut Ud, nu: &mut Unit, ue: f64, first: &str, f: f64, m: fn(f64) -> f64, rest: &[(&str, f64)]) {
    nu.kind = k(first);
    nu.mult = trunc15(m(nu.mult));
    let e = nu.exp;
    nu.set_exp_uc(f * e);
    out.push(nu.clone());
    for (kn, g) in rest {
        nu.kind = k(kn);
        nu.mult = 1.0;
        nu.set_exp_uc(g * ue);
        out.push(nu.clone());
    }
}

/// One unit in SI base units (libSBML's `Unit::convertToSI`).
fn unit_to_si(u: &Unit, lv: Lv) -> Ud {
    let mut nu = Unit::new(u.kind);
    if u.checking {
        nu.set_exp_uc(u.exp);
    } else {
        nu.set_exp(u.exponent(lv) as f64, lv);
    }
    nu.scale = u.scale;
    nu.mult = u.mult;
    nu.remove_scale();
    let ue = u.exp;
    let mut out = vec![];
    match KINDS.get(u.kind.0 as usize).copied().unwrap_or("") {
        "avogadro" => {
            nu.kind = k("dimensionless");
            nu.mult = trunc15(nu.mult * 6.02214179e23);
            return vec![nu];
        }
        "becquerel" | "hertz" => {
            nu.kind = k("second");
            let e = nu.exp;
            nu.set_exp_uc(-e);
            nu.mult = trunc15(nu.mult.powf(-1.0));
            return vec![nu];
        }
        "Celsius" => {
            nu.kind = k("kelvin");
            nu.offset = 273.15;
            return vec![nu];
        }
        "dimensionless" | "radian" | "steradian" => {
            nu.kind = k("dimensionless");
            return vec![nu];
        }
        "gram" => {
            nu.kind = k("kilogram");
            nu.mult *= 0.001;
            return vec![nu];
        }
        "liter" | "litre" => {
            nu.kind = k("metre");
            let e = nu.exp;
            nu.set_exp_uc(e * 3.0);
            nu.mult = trunc15((nu.mult * 0.001).powf(1.0 / 3.0));
            return vec![nu];
        }
        "lumen" => {
            nu.kind = k("candela");
            return vec![nu];
        }
        "meter" | "metre" => {
            nu.kind = k("metre");
            return vec![nu];
        }
        "coulomb" | "joule" | "katal" | "lux" | "newton" | "pascal" | "watt" => {
            // the first part keeps the unit's exponent and multiplier as they are
            let (first, rest): (&str, &[(&str, f64)]) = match KINDS[u.kind.0 as usize] {
                "coulomb" => ("ampere", &[("second", 1.0)]),
                "joule" => ("kilogram", &[("metre", 2.0), ("second", -2.0)]),
                "katal" => ("mole", &[("second", -1.0)]),
                "lux" => ("candela", &[("metre", -2.0)]),
                "newton" => ("kilogram", &[("metre", 1.0), ("second", -2.0)]),
                "pascal" => ("kilogram", &[("metre", -1.0), ("second", -2.0)]),
                _ => ("kilogram", &[("metre", 2.0), ("second", -3.0)]),
            };
            nu.kind = k(first);
            out.push(nu.clone());
            for (kn, g) in rest {
                nu.kind = k(kn);
                nu.mult = 1.0;
                nu.set_exp_uc(g * ue);
                out.push(nu.clone());
            }
        }
        "farad" => parts(&mut out, &mut nu, ue, "ampere", 2.0, f64::sqrt, &[("kilogram", -1.0), ("metre", -2.0), ("second", 4.0)]),
        "gray" | "sievert" => parts(&mut out, &mut nu, ue, "metre", 2.0, f64::sqrt, &[("second", -2.0)]),
        "henry" => parts(&mut out, &mut nu, ue, "ampere", -2.0, |m| 1.0 / m.sqrt(), &[("kilogram", 1.0), ("metre", 2.0), ("second", -2.0)]),
        "ohm" => parts(&mut out, &mut nu, ue, "ampere", -2.0, |m| 1.0 / m.sqrt(), &[("kilogram", 1.0), ("metre", 2.0), ("second", -3.0)]),
        "siemens" => parts(&mut out, &mut nu, ue, "ampere", 2.0, f64::sqrt, &[("kilogram", -1.0), ("metre", -2.0), ("second", 3.0)]),
        "tesla" => parts(&mut out, &mut nu, ue, "ampere", -1.0, |m| 1.0 / m, &[("kilogram", 1.0), ("second", -2.0)]),
        "volt" => parts(&mut out, &mut nu, ue, "ampere", -1.0, |m| 1.0 / m, &[("kilogram", 1.0), ("metre", 2.0), ("second", -3.0)]),
        "weber" => parts(&mut out, &mut nu, ue, "ampere", -1.0, |m| 1.0 / m, &[("kilogram", 1.0), ("metre", 2.0), ("second", -2.0)]),
        // ampere, candela, item, kelvin, kilogram, mole, second, invalid
        _ => return vec![nu],
    }
    out
}

/// libSBML's `UnitDefinition::convertToSI` (offsets are dropped).
pub(crate) fn to_si(ud: &[Unit], lv: Lv) -> Ud {
    let mut out = vec![];
    for u in ud {
        for t in unit_to_si(u, lv) {
            let mut nu = Unit::new(t.kind);
            if t.checking {
                nu.set_exp_uc(t.exp);
            } else {
                nu.set_exp(t.exponent(lv) as f64, lv);
            }
            nu.scale = t.scale;
            nu.mult = t.mult;
            out.push(nu);
        }
    }
    simplify(&mut out, lv);
    out
}

/// Same dimensions (multipliers ignored): libSBML's `areEquivalent`; `None` is libSBML's NULL definition.
pub(crate) fn equivalent(a: Option<&[Unit]>, b: Option<&[Unit]>, lv: Lv) -> bool {
    let (a, b) = match (a, b) {
        (None, None) => return true,
        (Some(a), Some(b)) => (a, b),
        _ => return false,
    };
    let mut x = to_si(a, lv);
    let mut y = to_si(b, lv);
    if x.len() != y.len() {
        return false;
    }
    reorder(&mut x);
    reorder(&mut y);
    x.iter().zip(&y).all(|(u1, u2)| {
        if u1.kind != u2.kind {
            return false;
        }
        if u1.is_dimensionless() {
            return true;
        }
        if u1.checking || u2.checking {
            u1.offset == u2.offset && util_eq(u1.exp, u2.exp)
        } else {
            u1.offset == u2.offset && u1.exponent(lv) == u2.exponent(lv)
        }
    })
}

fn extract_multiplier(ud: &mut Ud, lv: Lv) -> f64 {
    let mut m = 1.0;
    for u in ud.iter_mut() {
        u.remove_scale();
        m *= u.mult.powf(u.exp_f(lv));
        u.mult = 1.0;
        u.scale = 0;
    }
    m
}

fn unit_identical(u1: &Unit, u2: &Unit, lv: Lv) -> bool {
    u1.kind == u2.kind
        && mult_eq(u1.mult, u2.mult)
        && u1.scale == u2.scale
        && u1.offset == u2.offset
        && u1.exponent(lv) == u2.exponent(lv)
}

/// libSBML's `areIdentical`.
pub(crate) fn identical(a: Option<&[Unit]>, b: Option<&[Unit]>, lv: Lv) -> bool {
    let (a, b) = match (a, b) {
        (None, None) => return true,
        (Some(a), Some(b)) => (a, b),
        _ => return false,
    };
    let mut x = a.to_vec();
    let mut y = b.to_vec();
    simplify(&mut x, lv);
    simplify(&mut y, lv);
    if x.len() != y.len() {
        return false;
    }
    reorder(&mut x);
    reorder(&mut y);
    if x.len() > 1 && !util_eq(extract_multiplier(&mut x, lv), extract_multiplier(&mut y, lv)) {
        return false;
    }
    x.iter().zip(&y).all(|(u1, u2)| unit_identical(u1, u2, lv))
}

/// libSBML's `areIdenticalSIUnits`.
fn identical_si(a: Option<&[Unit]>, b: Option<&[Unit]>, lv: Lv) -> bool {
    let (a, b) = match (a, b) {
        (None, None) => return true,
        (Some(a), Some(b)) => (a, b),
        _ => return false,
    };
    let mut x = to_si(a, lv);
    let mut y = to_si(b, lv);
    if x.len() != y.len() {
        return false;
    }
    reorder(&mut x);
    reorder(&mut y);
    if x.len() > 1 && !util_eq(extract_multiplier(&mut x, lv), extract_multiplier(&mut y, lv)) {
        return false;
    }
    x.iter().zip(&y).all(|(u1, u2)| (u1.is_dimensionless() && u2.is_dimensionless()) || unit_identical(u1, u2, lv))
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Variant {
    Area,
    Length,
    Substance,
    Time,
    Volume,
    Dimensionless,
    Mass,
}

/// libSBML's `isVariantOf...(relaxed)`.
pub(crate) fn is_variant(ud: &[Unit], v: Variant, relaxed: bool, l: u32, ver: u32) -> bool {
    let lv = Lv(l);
    if v == Variant::Dimensionless && ud.is_empty() {
        return false;
    }
    let mut x = ud.to_vec();
    simplify(&mut x, lv);
    let one = x.len() == 1;
    let metre = |u: &Unit| u.kind == k("metre") || (l == 1 && u.kind == k("meter"));
    let litre = |u: &Unit| u.kind == k("litre") || (l == 1 && u.kind == k("liter"));
    let is = |u: &Unit, n: &str| u.kind == k(n);
    let e1 = |u: &Unit, e: i32| u.exponent(lv) == e;
    match v {
        Variant::Area => one && metre(&x[0]) && (relaxed || e1(&x[0], 2)),
        Variant::Length => one && metre(&x[0]) && (relaxed || e1(&x[0], 1)),
        Variant::Time => one && is(&x[0], "second") && (relaxed || e1(&x[0], 1)),
        Variant::Dimensionless => one && x[0].is_dimensionless(),
        Variant::Volume => {
            if relaxed {
                x.iter().all(|u| litre(u) || metre(u))
            } else {
                one && ((litre(&x[0]) && e1(&x[0], 1)) || (metre(&x[0]) && e1(&x[0], 3)))
            }
        }
        Variant::Mass => {
            if relaxed {
                x.iter().all(|u| is(u, "gram") || is(u, "kilogram"))
            } else {
                one && (is(&x[0], "gram") || is(&x[0], "kilogram")) && e1(&x[0], 1)
            }
        }
        Variant::Substance => {
            let sub = |u: &Unit, mass: bool, avo: bool| {
                is(u, "mole") || is(u, "item") || (mass && (is(u, "gram") || is(u, "kilogram"))) || (avo && is(u, "avogadro"))
            };
            if relaxed {
                x.iter().all(|u| sub(u, true, true))
            } else {
                one && e1(&x[0], 1) && sub(&x[0], l > 2 || (l == 2 && ver > 1), l > 2)
            }
        }
    }
}

/// A unit definition's units as libSBML holds them: with `setExponentUnitChecking` (`checking`), or as they are.
fn read_ud(units: &[El], lv: Lv, checking: bool) -> Ud {
    units
        .iter()
        .map(|x| {
            let mut nu = Unit::new(x.attr("kind").and_then(kind).unwrap_or(INVALID));
            let e = x.attr("exponent").and_then(double).unwrap_or(1.0);
            if lv.0 < 3 {
                nu.exp_int = e as i32;
                nu.exp = nu.exp_int as f64;
            } else {
                nu.exp = e;
                nu.exp_int = e as i32;
            }
            if checking {
                let e = nu.exp;
                nu.set_exp_uc(e);
            }
            nu.scale = x.attr("scale").and_then(|s| s.trim().parse::<i32>().ok()).unwrap_or(0);
            nu.mult = x.attr("multiplier").and_then(double).unwrap_or(1.0);
            nu.offset = x.attr("offset").and_then(double).unwrap_or(0.0);
            nu
        })
        .collect()
}

/// libSBML's `UnitDefinition::isVariantOf<what>()` (not relaxed) of a model unit definition; `what` is one of
/// `substance`, `length`, `area`, `time`, `volume`, `dimensionless`.
pub(super) fn unit_def_is(d: &Doc, units: &[El], what: &str) -> bool {
    let v = match what {
        "substance" => Variant::Substance,
        "length" => Variant::Length,
        "area" => Variant::Area,
        "time" => Variant::Time,
        "volume" => Variant::Volume,
        _ => Variant::Dimensionless,
    };
    is_variant(&read_ud(units, Lv(d.level), false), v, false, d.level, d.version)
}

/// The unit kind a name names (looked up without case, as libSBML's `UnitKind_forName`), by its canonical name.
pub(super) fn canonical_kind(name: &str) -> Option<&'static str> {
    kind(name).map(|k| KINDS[k.0 as usize])
}

/// The formula units of one math element or component (libSBML's `FormulaUnitsData`).
#[derive(Clone)]
struct Fud {
    /// `None`: libSBML's NULL definition (an element without math).
    ud: Option<Ud>,
    undeclared: bool,
    can_ignore: bool,
    per_time: Ud,
    event_time: Ud,
    subs: Ud,
    extent: Ud,
}

impl Default for Fud {
    fn default() -> Fud {
        Fud { ud: None, undeclared: false, can_ignore: true, per_time: vec![], event_time: vec![], subs: vec![], extent: vec![] }
    }
}

impl Fud {
    fn of(ud: Ud) -> Fud {
        Fud { ud: Some(ud), ..Default::default() }
    }
    fn usable(&self) -> bool {
        !self.undeclared || self.can_ignore
    }
    fn ud(&self) -> Option<&[Unit]> {
        self.ud.as_deref()
    }
    fn n(&self) -> usize {
        self.ud.as_ref().map_or(0, |u| u.len())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum T {
    Model,
    Compartment,
    Species,
    Parameter,
    LocalParameter,
    SpeciesReference,
    StoichiometryMath,
    InitialAssignment,
    Constraint,
    Assignment,
    Rate,
    Algebraic,
    KineticLaw,
    Event,
    Trigger,
    Priority,
    EventAssignment,
    Unknown,
}

/// The unit analysis of a document: the formula units of every component and math element.
pub struct Units {
    fuds: HashMap<(String, T), Fud>,
}

fn root(m: &Option<Math>) -> Option<&Node2> {
    m.as_ref().and_then(|m| m.root.as_ref())
}

/// libSBML's `Model::getSpeciesReference`: a reactant or product whose species or id is `name`.
fn model_sref(d: &Doc, name: &str) -> bool {
    d.model.as_ref().is_some_and(|m| {
        m.reactions.iter().any(|r| r.reactants.iter().chain(&r.products).any(|s| s.species == Some(name) || s.el.id == Some(name)))
    })
}

/// The analysis state (libSBML's `UnitFormulaFormatter`).
struct F<'d, 'a> {
    d: &'d Doc<'a>,
    l: u32,
    v: u32,
    undeclared: bool,
    inconsistent: bool,
    /// 0: cannot ignore, 1: can ignore, 2: not decided.
    ignore: u8,
    /// The reaction whose kinetic law is analysed (its local parameters come first).
    kl: Option<usize>,
    values: Option<HashMap<String, (f64, bool)>>,
    /// `values` with the local parameters of the kinetic law of reaction `.0`.
    values_kl: Option<(usize, HashMap<String, (f64, bool)>)>,
    /// The units of a document node and the flags after it, by (node, kinetic law, flags before): the analysis is
    /// a function of these, and remembering it keeps the checks linear in the size of a sum (libSBML's checks
    /// re-derive every operand of a long sum for every operator, which is quadratic).
    memo: HashMap<(u64, Option<usize>, bool, bool, u8), (Ud, bool, bool, u8)>,
    /// Units given to model parameters after the analysis began ([`infer_parameter_units`]).
    assigned: HashMap<String, Ud>,
}

impl<'d, 'a> F<'d, 'a> {
    fn new(d: &'d Doc<'a>) -> F<'d, 'a> {
        F { d, l: d.level, v: d.version, undeclared: false, inconsistent: false, ignore: 2, kl: None, values: None, values_kl: None, memo: HashMap::new(), assigned: HashMap::new() }
    }
    fn lv(&self) -> Lv {
        Lv(self.l)
    }
    fn reset(&mut self) {
        self.inconsistent = false;
        self.undeclared = false;
        self.ignore = 2;
    }
    fn can_ignore(&self) -> bool {
        self.ignore == 1
    }
    fn undeclared_now(&mut self) {
        self.undeclared = true;
        self.ignore = 0;
    }
    fn model_attr(&self, k: &str) -> &'a str {
        self.d.model.as_ref().and_then(|m| m.el.attr(k)).unwrap_or("")
    }
    fn model_has(&self, k: &str) -> bool {
        self.d.model.as_ref().is_some_and(|m| m.el.has(k))
    }

    /// The units of a model unit definition: copied with `setExponentUnitChecking` (`checking`), or as they are.
    fn unit_def(&self, id: &str, checking: bool) -> Option<Ud> {
        Some(read_ud(&self.d.unit_def(id)?.units, self.lv(), checking))
    }

    /// A unit definition's units copied by `setExponent(getExponent())` (libSBML's copy for time and extent).
    fn unit_def_int(&self, id: &str, sign: f64) -> Option<Ud> {
        let lv = self.lv();
        Some(
            self.unit_def(id, false)?
                .into_iter()
                .map(|mut u| {
                    let e = u.exponent(lv) as f64 * sign;
                    u.set_exp(e, lv);
                    u.offset = 0.0;
                    u
                })
                .collect(),
        )
    }

    /// The first unit of a Level 1-2 built-in unit's redefinition (libSBML copies only the first unit).
    fn redefined_first(&self, name: &str, dflt: Unit) -> Ud {
        match self.unit_def(name, true) {
            Some(ud) => ud.into_iter().take(1).collect(),
            None => vec![dflt],
        }
    }

    fn area_unit() -> Unit {
        let mut a = Unit::new(k("metre"));
        a.set_exp_uc(2.0);
        a
    }

    /// libSBML's `getUnitDefinitionFromCompartment`.
    fn compartment_ud(&self, id: &str) -> Option<Ud> {
        let c = self.d.compartment(id)?;
        let mut units = c.el.attr("units").unwrap_or("");
        if units.is_empty() && self.l > 2 {
            let a = match self.d.dims_uint(c) {
                1 => "lengthUnits",
                2 => "areaUnits",
                3 => "volumeUnits",
                _ => "",
            };
            if !a.is_empty() && self.model_has(a) {
                units = self.model_attr(a);
            }
        }
        if units.is_empty() {
            if self.l < 3 {
                return Some(match self.d.dims_uint(c) {
                    0 => vec![Unit::dimensionless()],
                    1 => self.redefined_first("length", Unit::new(k("metre"))),
                    2 => self.redefined_first("area", F::area_unit()),
                    3 => self.redefined_first("volume", Unit::new(k("litre"))),
                    _ => vec![],
                });
            }
            return Some(vec![]);
        }
        if let Some(kd) = valid_kind(units, self.l, self.v) {
            return Some(vec![Unit::new(kd)]);
        }
        let mut ud = self.unit_def(units, true).unwrap_or_default();
        if ud.is_empty() && builtin(units, self.l) {
            match units {
                "volume" => ud.push(Unit::new(k("litre"))),
                "area" => ud.push(F::area_unit()),
                "length" => ud.push(Unit::new(k("metre"))),
                _ => {}
            }
        }
        Some(ud)
    }

    /// A species' substance units attribute (Level 1 `units`), or in Level 3 the model's.
    fn species_substance_attr(&self, s: &El<'a>) -> &'a str {
        let a = if self.l == 1 { s.attr("units") } else { s.attr("substanceUnits") };
        let mut units = a.unwrap_or("");
        if units.is_empty() && self.l > 2 && self.model_has("substanceUnits") {
            units = self.model_attr("substanceUnits");
        }
        units
    }

    /// libSBML's `getUnitDefinitionFromSpecies`.
    fn species_ud(&self, id: &str) -> Option<Ud> {
        let s = self.d.species(id)?;
        let units = self.species_substance_attr(&s.el);
        let mut subs: Ud = if units.is_empty() {
            if self.l < 3 {
                self.redefined_first("substance", Unit::new(k("mole")))
            } else {
                return Some(vec![]);
            }
        } else if let Some(kd) = valid_kind(units, self.l, self.v) {
            vec![Unit::new(kd)]
        } else if let Some(ud) = self.unit_def(units, true) {
            ud
        } else if builtin(units, self.l) {
            if units == "substance" {
                vec![Unit::new(k("mole"))]
            } else {
                vec![]
            }
        } else {
            return Some(vec![]);
        };
        if s.el.attr("hasOnlySubstanceUnits").and_then(boolean).unwrap_or(false) {
            return Some(subs);
        }
        let c = self.d.compartment(s.el.attr("compartment").unwrap_or(""));
        if let Some(c) = c {
            let zero = if self.l < 3 { self.d.dims_uint(c) == 0 } else { c.el.has("spatialDimensions") && self.d.dims_uint(c) == 0 };
            if zero {
                return Some(subs);
            }
        }
        let spatial = s.el.attr("spatialSizeUnits").unwrap_or("");
        let size: Option<Ud> = if spatial.is_empty() {
            let sz = c.and_then(|c| self.compartment_ud(c.el.id()));
            if self.l > 2 && sz.as_ref().is_some_and(|u| u.is_empty()) {
                return Some(vec![]);
            }
            sz
        } else {
            let mut sz = if let Some(kd) = valid_kind(spatial, self.l, self.v) {
                vec![Unit::new(kd)]
            } else {
                self.unit_def(spatial, true).unwrap_or_default()
            };
            if sz.is_empty() && builtin(spatial, self.l) {
                match spatial {
                    "volume" => sz.push(Unit::new(k("litre"))),
                    "area" => sz.push(F::area_unit()),
                    "length" => sz.push(Unit::new(k("metre"))),
                    _ => {}
                }
            }
            Some(sz)
        };
        for mut u in size.unwrap_or_default() {
            let e = u.exp;
            u.set_exp_uc(-e);
            subs.push(u);
        }
        Some(subs)
    }

    /// libSBML's `getUnitDefinitionFromParameter` (a model or kinetic-law parameter).
    fn parameter_ud(&mut self, p: &El) -> Ud {
        let units = p.attr("units").unwrap_or("");
        if units.is_empty() {
            self.undeclared_now();
            return vec![];
        }
        if let Some(kd) = valid_kind(units, self.l, self.v) {
            return vec![Unit::new(kd)];
        }
        let mut ud = self.unit_def(units, true).unwrap_or_default();
        if ud.is_empty() && builtin(units, self.l) {
            match units {
                "substance" => ud.push(Unit::new(k("mole"))),
                "volume" => ud.push(Unit::new(k("litre"))),
                "area" => ud.push(F::area_unit()),
                "length" => ud.push(Unit::new(k("metre"))),
                "time" => ud.push(Unit::new(k("second"))),
                _ => {}
            }
        }
        ud
    }

    /// libSBML's `getTimeUnitDefinition`.
    fn time_ud(&mut self) -> Ud {
        let t: &str = if self.l < 3 {
            if self.d.unit_def("time").is_some() {
                "time"
            } else {
                "second"
            }
        } else {
            self.model_attr("timeUnits")
        };
        if let Some(kd) = valid_kind(t, self.l, self.v) {
            return vec![Unit::new(kd)];
        }
        if let Some(ud) = self.unit_def_int(t, 1.0) {
            return ud;
        }
        self.undeclared_now();
        vec![]
    }

    /// libSBML's `getExtentUnitDefinition`.
    fn extent_ud(&mut self) -> Ud {
        let e = self.model_attr("extentUnits");
        if let Some(kd) = valid_kind(e, self.l, self.v) {
            return vec![Unit::new(kd)];
        }
        if let Some(ud) = self.unit_def_int(e, 1.0) {
            return ud;
        }
        self.undeclared_now();
        vec![]
    }

    /// libSBML's `getUnitDefinitionFromEventTime`.
    fn event_time(&self, e: &El) -> Ud {
        let units = if self.l > 2 { self.model_attr("timeUnits") } else { e.attr("timeUnits").unwrap_or("") };
        if units.is_empty() {
            if self.l < 3 {
                return self.unit_def("time", false).unwrap_or_else(|| vec![Unit::new(k("second"))]);
            }
            return vec![];
        }
        if let Some(kd) = valid_kind(units, self.l, self.v) {
            return vec![Unit::new(kd)];
        }
        let mut ud = self.unit_def(units, true).unwrap_or_default();
        if self.l < 3 && ud.is_empty() && units == "time" {
            ud.push(Unit::new(k("second")));
        }
        ud
    }

    /// The units of an expression (libSBML's `getUnitDefinition`).
    fn ud(&mut self, n: &Node2) -> Ud {
        if n.uid == 0 {
            return self.ud_of(n);
        }
        let key = (n.uid, self.kl, self.undeclared, self.inconsistent, self.ignore);
        if let Some((ud, u, i, g)) = self.memo.get(&key) {
            (self.undeclared, self.inconsistent, self.ignore) = (*u, *i, *g);
            return ud.clone();
        }
        let ud = self.ud_of(n);
        self.memo.insert(key, (ud.clone(), self.undeclared, self.inconsistent, self.ignore));
        ud
    }

    fn ud_of(&mut self, n: &Node2) -> Ud {
        let mut ud = match &n.ty {
            Ty::True | Ty::False => self.dimensionless_return(n),
            Ty::Op(o) => match *o {
                "factorial" | "arccosh" | "arccoth" | "arccsch" | "arcsech" | "arcsinh" | "arctanh" | "arccos" | "arccot"
                | "arccsc" | "arcsec" | "arcsin" | "arctan" | "cosh" | "coth" | "csch" | "sech" | "sinh" | "tanh" | "cos"
                | "cot" | "csc" | "sec" | "sin" | "tan" | "exp" | "ln" | "log" | "and" | "not" | "or" | "xor" | "eq"
                | "geq" | "gt" | "leq" | "lt" | "neq" | "implies" => self.dimensionless_return(n),
                "plus" | "minus" | "abs" | "ceiling" | "floor" | "max" | "min" => self.arg_units_return(n),
                "power" => self.power(n),
                "times" => self.times(n),
                "divide" | "quotient" => self.divide(n),
                "piecewise" => self.piecewise(n),
                "root" => self.root(n),
                "lambda" => vec![Unit::dimensionless()],
                "rem" => match n.kids.first() {
                    Some(c) => self.ud(c),
                    None => vec![],
                },
                _ => vec![],
            },
            Ty::Call(_) => self.function(n),
            Ty::Delay => match n.kids.first() {
                Some(c) => self.ud(c),
                None => vec![],
            },
            Ty::RateOf => {
                let mut ud = match n.kids.first() {
                    Some(c) => self.ud(c),
                    None => vec![],
                };
                for mut u in self.time_ud() {
                    let e = u.exp;
                    u.set_exp_uc(-e);
                    ud.push(u);
                }
                ud
            }
            Ty::Integer(_) | Ty::Real(_) | Ty::RealE(_) | Ty::Rational(..) | Ty::Time | Ty::E | Ty::Pi | Ty::Name(_) => {
                self.other(n)
            }
            _ => vec![],
        };
        if ud.len() > 1 {
            simplify(&mut ud, self.lv());
        }
        if !self.inconsistent && ud.is_empty() {
            self.undeclared_now();
        }
        ud
    }

    /// The body of a call of a function definition with the call's arguments in place (libSBML's
    /// `replaceArgument` on the definition's last child; with no arguments its first child).
    fn expand(&self, n: &Node2, name: &str) -> Option<Node2> {
        let m = root(&self.d.function(name)?.math)?;
        if !m.is_op("lambda") {
            return None;
        }
        let args: Vec<&str> = m.kids.iter().filter(|k| k.bvar).filter_map(|k| k.name()).collect();
        let body = if args.is_empty() { m.kids.first()? } else { m.kids.last()? };
        let k = n.kids.len().min(args.len());
        Some(body.replace_args(&args[..k], &n.kids[..k]))
    }

    fn function(&mut self, n: &Node2) -> Ud {
        let Some(name) = n.name() else { return vec![] };
        let Some(m) = self.d.function(name).and_then(|f| root(&f.math)) else { return vec![] };
        let mut active = HashSet::from([name.to_string()]);
        if recursive(self.d, m, &mut active, &mut HashSet::new()) {
            self.undeclared_now();
            return vec![];
        }
        match self.expand(n, name) {
            Some(b) => self.ud(&b),
            None => vec![],
        }
    }

    fn times(&mut self, n: &Node2) -> Ud {
        let mut cur = self.ignore;
        if n.kids.is_empty() {
            return vec![Unit::dimensionless()];
        }
        let mut ud = self.ud(&n.kids[0]);
        if self.ignore == 0 {
            cur = 0;
        }
        for c in &n.kids[1..] {
            let t = self.ud(c);
            if self.ignore == 0 {
                cur = 0;
            }
            ud.extend(t);
        }
        self.ignore = cur;
        ud
    }

    fn divide(&mut self, n: &Node2) -> Ud {
        let Some(l) = n.kids.first() else { return vec![] };
        let mut ud = self.ud(l);
        if n.kids.len() == 1 {
            return ud;
        }
        let r = n.kids.last().expect("right");
        for mut u in self.ud(r) {
            let e = u.exp;
            u.set_exp_uc(-e);
            ud.push(u);
        }
        ud
    }

    fn power(&mut self, n: &Node2) -> Ud {
        if n.kids.is_empty() || n.kids.len() > 2 {
            return vec![];
        }
        let mut var = self.ud(&n.kids[0]);
        if n.kids.len() == 1 {
            self.undeclared = true;
            return var;
        }
        let (vu, vi) = (self.undeclared, self.ignore);
        let en = &n.kids[1];
        let mut eud = self.ud(en);
        simplify(&mut eud, self.lv());
        let mut inconsistent = false;
        if en.is_integer() || en.is_real() || is_variant(&eud, Variant::Dimensionless, false, self.l, self.v) {
            let ev = self.eval(en, true);
            let lv = self.lv();
            for u in var.iter_mut() {
                let e = u.exp_f(lv);
                u.set_exp_uc(ev * e);
            }
            self.undeclared = vu;
            self.ignore = vi;
        } else if !eud.is_empty() {
            inconsistent = true;
        } else {
            self.undeclared = true;
        }
        if inconsistent {
            var.clear();
            self.inconsistent = true;
        }
        var
    }

    fn piecewise(&mut self, n: &Node2) -> Ud {
        let Some(first) = n.kids.first() else { return vec![] };
        let ud = self.ud(first);
        let mut i = 0;
        while !self.undeclared && i < n.kids.len() {
            i += 2;
            if let Some(c) = n.kids.get(i) {
                let _ = self.ud(c);
            }
        }
        ud
    }

    fn root(&mut self, n: &Node2) -> Ud {
        let Some(arg) = n.kids.last() else { return vec![] };
        let t = self.ud(arg);
        if n.kids.len() == 1 {
            return vec![];
        }
        let child = &n.kids[0];
        let lv = self.lv();
        let mut ud = vec![];
        for mut u in t {
            let mut inconsistent = false;
            if !u.is_dimensionless() {
                let e = u.exponent(lv) as f64;
                if child.is_integer() || child.is_real() {
                    u.set_exp_uc(e / child.value().unwrap_or(f64::NAN));
                } else {
                    let mut t2 = self.ud(child);
                    if !t2.is_empty() {
                        simplify(&mut t2, lv);
                        if is_variant(&t2, Variant::Dimensionless, false, self.l, self.v) {
                            let v = self.eval(child, false);
                            if !v.is_nan() {
                                u.set_exp_uc(e / v);
                            } else {
                                inconsistent = true;
                            }
                        } else {
                            inconsistent = true;
                        }
                    } else {
                        self.undeclared = true;
                    }
                }
            }
            if !inconsistent {
                ud.push(u);
            } else {
                self.inconsistent = true;
            }
        }
        ud
    }

    fn dimensionless_return(&mut self, n: &Node2) -> Ud {
        let (oi, ou) = (self.ignore, self.undeclared);
        let mut count = 0;
        for (i, c) in n.kids.iter().enumerate() {
            let _ = self.ud(c);
            if self.undeclared && !(n.is_op("log") && i == 0) {
                count += 1;
            }
        }
        if count == 0 {
            self.ignore = oi;
            self.undeclared = ou;
        } else if count == n.kids.len() {
            self.ignore = oi;
            self.undeclared = true;
        } else {
            self.ignore = 0;
            self.undeclared = true;
        }
        vec![Unit::dimensionless()]
    }

    fn arg_units_return(&mut self, n: &Node2) -> Ud {
        if n.kids.is_empty() {
            // libSBML reads child 0 of a node without children: nothing
            return vec![];
        }
        let (oi, ou) = (self.ignore, self.undeclared);
        let mut cur_i = self.ignore;
        let mut cur_u = self.undeclared;
        let mut conflict = false;
        let mut i = 0;
        let mut ud = self.ud(&n.kids[0]);
        while self.undeclared && i < n.kids.len() - 1 {
            cur_i = if ou { 0 } else { 1 };
            cur_u = true;
            i += 1;
            self.reset();
            ud = self.ud(&n.kids[i]);
        }
        if self.undeclared && i == n.kids.len() - 1 {
            cur_i = 0;
        } else {
            for c in &n.kids[i + 1..] {
                self.reset();
                let t = self.ud(c);
                if !t.is_empty() && !equivalent(Some(&ud), Some(&t), self.lv()) {
                    conflict = true;
                }
                if self.undeclared {
                    cur_u = true;
                    cur_i = 1;
                }
            }
        }
        if n.kids.len() > 1 {
            self.undeclared = cur_u;
        }
        if oi == 2 {
            self.ignore = cur_i;
        }
        if conflict {
            self.inconsistent = true;
            ud.clear();
        }
        ud
    }

    fn other(&mut self, n: &Node2) -> Ud {
        if n.is_number() {
            let mut ud = vec![];
            match &n.units {
                Some(u) => {
                    if let Some(kd) = valid_kind(u, self.l, self.v) {
                        ud.push(Unit::new(kd));
                        self.undeclared = false;
                        self.ignore = 0;
                    } else if let Some(t) = self.unit_def(u, false) {
                        ud.extend(t);
                        self.undeclared = false;
                        self.ignore = 0;
                    }
                }
                None => self.undeclared_now(),
            }
            return ud;
        }
        match &n.ty {
            Ty::E => {
                self.undeclared_now();
                vec![]
            }
            Ty::Pi => vec![Unit::dimensionless()],
            Ty::Time => self.time_ud(),
            Ty::Name(name) => {
                if let Some(r) = self.kl {
                    let kl = self.d.model.as_ref().and_then(|m| m.reactions.get(r)).and_then(|r| r.kinetic_law.as_ref());
                    if let Some(p) = kl.and_then(|kl| kl.parameters.iter().find(|p| p.id == Some(name.as_str()))) {
                        let p = *p;
                        return self.parameter_ud(&p);
                    }
                }
                if let Some(ud) = self.compartment_ud(name) {
                    return ud;
                }
                if let Some(ud) = self.species_ud(name) {
                    return ud;
                }
                if let Some(p) = self.d.parameter(name) {
                    let el = p.el;
                    if let Some(ud) = self.assigned.get(name.as_str()) {
                        return ud.clone();
                    }
                    return self.parameter_ud(&el);
                }
                if self.l > 2 && model_sref(self.d, name) {
                    return vec![Unit::dimensionless()];
                }
                if self.d.kind(name) == Some(Kind::Reaction) {
                    let mut ud = vec![];
                    if self.l < 3 {
                        ud.extend(self.unit_def("substance", false).unwrap_or_else(|| vec![Unit::new(k("mole"))]));
                        match self.unit_def("time", false) {
                            None => {
                                let mut u = Unit::new(k("second"));
                                u.set_exp_uc(-1.0);
                                ud.push(u);
                            }
                            Some(t) => {
                                let lv = self.lv();
                                for mut u in t {
                                    let e = u.exponent(lv) as f64;
                                    u.set_exp_uc(-e);
                                    ud.push(u);
                                }
                            }
                        }
                    } else {
                        let e = self.model_attr("extentUnits");
                        if let Some(kd) = valid_kind(e, self.l, self.v) {
                            ud.push(Unit::new(kd));
                        } else if let Some(t) = self.unit_def_int(e, 1.0) {
                            ud.extend(t);
                        } else {
                            self.undeclared_now();
                        }
                        let t = self.model_attr("timeUnits");
                        if let Some(kd) = valid_kind(t, self.l, self.v) {
                            let mut u = Unit::new(kd);
                            u.set_exp(-1.0, self.lv());
                            ud.push(u);
                        } else if let Some(x) = self.unit_def_int(t, -1.0) {
                            ud.extend(x);
                        } else {
                            self.undeclared_now();
                        }
                    }
                    return ud;
                }
                vec![]
            }
            _ => vec![],
        }
    }

    /// libSBML's evaluation of an exponent with the model's initial values (`follow`: a value set by a rule, an
    /// initial assignment or a kinetic law is evaluated from that math, as libSBML does when given the model).
    /// The value of `n` at the start (libSBML's `evaluateASTNode`). In a kinetic law its local parameters shadow
    /// the model's components, as the specification has it (libSBML 5.22 looks up the model's only, and so derives
    /// an exponent NaN for `S^n` with `n` local: sbmlteam/libsbml#530).
    fn eval(&mut self, n: &Node2, follow: bool) -> f64 {
        if self.values.is_none() {
            self.values = Some(initial_values(self.d));
        }
        let local = self.kl.and_then(|r| self.d.model.as_ref()?.reactions.get(r)?.kinetic_law.as_ref());
        match local.filter(|k| !k.parameters.is_empty()) {
            Some(k) => {
                if self.values_kl.as_ref().is_none_or(|(r, _)| Some(*r) != self.kl) {
                    let mut v = self.values.clone().expect("values");
                    for p in &k.parameters {
                        let x = p.attr("value").and_then(double);
                        v.insert(p.id().to_string(), x.map_or((f64::NAN, false), |x| (x, true)));
                    }
                    self.values_kl = Some((self.kl.expect("kl"), v));
                }
                eval(n, &self.values_kl.as_ref().expect("values").1, self.d, follow, 0)
            }
            None => eval(n, self.values.as_ref().expect("values"), self.d, follow, 0),
        }
    }
}

/// libSBML's `hasRecursiveFunction`.
fn recursive(d: &Doc, m: &Node2, active: &mut HashSet<String>, checked: &mut HashSet<String>) -> bool {
    if let Ty::Call(c) = &m.ty {
        if let Some(fm) = d.function(c).and_then(|f| root(&f.math)) {
            if active.contains(c) {
                return true;
            }
            if !checked.contains(c) {
                active.insert(c.clone());
                let r = recursive(d, fm, active, checked);
                active.remove(c);
                if r {
                    return true;
                }
                checked.insert(c.clone());
            }
        }
    }
    m.kids.iter().any(|k| recursive(d, k, active, checked))
}

/// libSBML's `shouldUseInitialValue` negated: the value is set by an assignment rule or initial assignment.
fn set_by_math(d: &Doc, id: &str) -> bool {
    let l3v2 = d.level == 3 && d.version == 2;
    let Some(m) = &d.model else { return false };
    let r = m.rules.iter().find(|r| r.kind != RuleKind::Algebraic && r.variable == Some(id));
    let no_rule = r.is_none_or(|r| r.kind == RuleKind::Rate || (l3v2 && root(&r.math).is_none()));
    let ia = d.initial_assignment(id);
    let no_ia = ia.is_none_or(|ia| l3v2 && root(&ia.math).is_none());
    !(no_rule && no_ia)
}

/// libSBML's `getComponentValuesForModel`: id -> (value, set).
fn initial_values(d: &Doc) -> HashMap<String, (f64, bool)> {
    let mut v: HashMap<String, (f64, bool)> = HashMap::new();
    let Some(m) = &d.model else { return v };
    let nan = f64::NAN;
    for c in &m.compartments {
        let size = c.el.attr(if d.level == 1 { "volume" } else { "size" }).and_then(double);
        let x = if set_by_math(d, c.el.id()) {
            (nan, true)
        } else {
            size.map_or((nan, false), |s| (s, true))
        };
        v.entry(c.el.id().to_string()).or_insert(x);
    }
    for s in &m.species {
        let id = s.el.id();
        let x = if set_by_math(d, id) {
            (nan, true)
        } else {
            let amt = s.el.attr("initialAmount").and_then(double);
            let conc = s.el.attr("initialConcentration").and_then(double);
            if amt.is_none() && conc.is_none() {
                (nan, false)
            } else if s.el.attr("hasOnlySubstanceUnits").and_then(boolean).unwrap_or(false) {
                (amt.unwrap_or(if d.level < 3 { 0.0 } else { nan }), true)
            } else if let Some(a) = amt {
                match s.el.attr("compartment").and_then(|c| v.get(c).copied()) {
                    Some((cs, true)) => (a / cs, true),
                    _ => (nan, false),
                }
            } else {
                (conc.unwrap_or(nan), true)
            }
        };
        v.entry(id.to_string()).or_insert(x);
    }
    for p in &m.parameters {
        let id = p.el.id();
        let x = if set_by_math(d, id) {
            (nan, true)
        } else {
            p.el.attr("value").and_then(double).map_or((nan, false), |s| (s, true))
        };
        v.entry(id.to_string()).or_insert(x);
    }
    // species references and reactions, as libSBML: an unset stoichiometry is unknown for a Level 3 reactant and for
    // any product without one; a reactant's stoichiometry math counts only when it has math
    let dflt = if d.level < 3 { 1.0 } else { nan };
    for r in &m.reactions {
        for (sr, product) in r.reactants.iter().map(|s| (s, false)).chain(r.products.iter().map(|s| (s, true))) {
            let id = sr.el.id();
            let math = sr.stoichiometry_math.as_ref();
            let has_math = if product { math.is_some() } else { math.is_some_and(|w| root(&w.math).is_some()) };
            let stoich = sr.el.attr("stoichiometry").and_then(double);
            let x = if !set_by_math(d, id) && !has_math {
                match stoich {
                    Some(s) => (s, true),
                    None if d.level == 1 => (1.0, true),
                    None if !product && d.level < 3 => (dflt, true),
                    None => (nan, false),
                }
            } else if let Some(w) = math {
                (root(&w.math).map_or(nan, |n| eval(n, &v, d, true, 0)), true)
            } else {
                (nan, true)
            };
            v.entry(id.to_string()).or_insert(x);
        }
        v.entry(r.el.id().to_string()).or_insert((nan, true));
    }
    v
}

/// libSBML's `SBMLTransforms::evaluateASTNode`.
fn eval(n: &Node2, vals: &HashMap<String, (f64, bool)>, d: &Doc, follow: bool, depth: usize) -> f64 {
    if depth > 64 {
        return f64::NAN;
    }
    let a = |i: usize| n.kids.get(i).map_or(f64::NAN, |c| eval(c, vals, d, follow, depth + 1));
    let b = |x: bool| if x { 1.0 } else { 0.0 };
    match &n.ty {
        Ty::Integer(_) | Ty::Real(_) | Ty::RealE(_) | Ty::Rational(..) => n.value().unwrap_or(f64::NAN),
        Ty::E => 1f64.exp(),
        Ty::Pi => 4.0 * 1f64.atan(),
        Ty::True => 1.0,
        Ty::False => 0.0,
        Ty::Time => 0.0,
        Ty::Avogadro => 6.02214179e23,
        Ty::Name(s) => {
            let Some(&(x, set)) = vals.get(s) else { return f64::NAN };
            if x.is_nan() && set && follow {
                let m = d.model.as_ref().expect("model");
                if let Some(r) = m.rules.iter().find(|r| r.kind != RuleKind::Algebraic && r.variable == Some(s.as_str())) {
                    if r.kind == RuleKind::Assignment {
                        return root(&r.math).map_or(f64::NAN, |x| eval(x, vals, d, follow, depth + 1));
                    }
                }
                if let Some(ia) = d.initial_assignment(s) {
                    return root(&ia.math).map_or(f64::NAN, |x| eval(x, vals, d, follow, depth + 1));
                }
                if let Some(kl) = m.reactions.iter().find(|r| r.el.id() == s).and_then(|r| r.kinetic_law.as_ref()) {
                    return root(&kl.math).map_or(f64::NAN, |x| eval(x, vals, d, follow, depth + 1));
                }
            }
            x
        }
        Ty::Op(o) => match *o {
            "plus" => n.kids.iter().map(|c| eval(c, vals, d, follow, depth + 1)).sum(),
            "times" => n.kids.iter().map(|c| eval(c, vals, d, follow, depth + 1)).product(),
            "minus" if n.kids.len() == 1 => -a(0),
            "minus" => a(0) - a(1),
            "divide" => a(0) / a(1),
            "power" => a(0).powf(a(1)),
            "root" => a(1).powf(1.0 / a(0)),
            "exp" => a(0).exp(),
            "ln" => a(0).ln(),
            "log" => {
                let arg = a(n.kids.len().saturating_sub(1));
                if n.kids.len() < 2 {
                    arg.log10()
                } else {
                    let base = a(0);
                    if base == 10.0 {
                        arg.log10()
                    } else {
                        arg.ln() / base.ln()
                    }
                }
            }
            "abs" => a(0).abs(),
            "floor" => a(0).floor(),
            "ceiling" => a(0).ceil(),
            "factorial" => {
                let mut i = a(0).floor() as i64;
                let mut r = 1.0;
                while i > 1 {
                    r *= i as f64;
                    i -= 1;
                }
                r
            }
            "sin" => a(0).sin(),
            "cos" => a(0).cos(),
            "tan" => a(0).tan(),
            "eq" => b(a(0) == a(1)),
            "neq" => b(a(0) != a(1)),
            "gt" => b(a(0) > a(1)),
            "lt" => b(a(0) < a(1)),
            "geq" => b(a(0) >= a(1)),
            "leq" => b(a(0) <= a(1)),
            "and" => b(n.kids.iter().all(|c| eval(c, vals, d, follow, depth + 1) != 0.0)),
            "or" => b(n.kids.iter().any(|c| eval(c, vals, d, follow, depth + 1) != 0.0)),
            "not" => b(a(0) == 0.0),
            "piecewise" => {
                let mut i = 0;
                while i + 1 < n.kids.len() {
                    if a(i + 1) == 1.0 {
                        return a(i);
                    }
                    i += 2;
                }
                if n.kids.len() % 2 == 1 {
                    a(n.kids.len() - 1)
                } else {
                    f64::NAN
                }
            }
            _ => f64::NAN,
        },
        Ty::Call(name) => {
            if !follow {
                // libSBML evaluates a call only when given the model; without, the result stays 0
                return 0.0;
            }
            let Some(m) = d.function(name).and_then(|f| root(&f.math)) else { return f64::NAN };
            let Some((args, Some(_))) = m.lambda() else { return f64::NAN };
            let body = if args.is_empty() { m.kids.first() } else { m.kids.last() };
            let Some(body) = body else { return f64::NAN };
            let k = n.kids.len().min(args.len());
            eval(&body.replace_args(&args[..k], &n.kids[..k]), vals, d, follow, depth + 1)
        }
        _ => f64::NAN,
    }
}

impl Units {
    /// The formula units of every component and math element of the document, in libSBML's order (the first of
    /// two entries with the same key is the one looked up).
    pub fn new(d: &Doc) -> Units {
        let mut u = Units { fuds: HashMap::new() };
        let Some(m) = &d.model else { return u };
        let (l, v) = (d.level, d.version);
        let lv = Lv(l);
        let mut f = F::new(d);
        fn put(u: &mut Units, id: &str, t: T, fud: Fud) {
            u.fuds.entry((id.to_string(), t)).or_insert(fud);
        }
        // model-wide units
        let mut area = Unit::new(k("metre"));
        area.set_exp(2.0, lv);
        for (key, attr, dflt) in [
            ("substance", "substanceUnits", Unit::new(k("mole"))),
            ("volume", "volumeUnits", Unit::new(k("litre"))),
            ("area", "areaUnits", area),
            ("length", "lengthUnits", Unit::new(k("metre"))),
            ("time", "timeUnits", Unit::new(k("second"))),
        ] {
            let fud = if l < 3 {
                Fud::of(f.unit_def(key, false).unwrap_or_else(|| vec![dflt]))
            } else {
                let a = f.model_attr(attr);
                let ud = if let Some(kd) = valid_kind(a, l, v) {
                    vec![Unit::new(kd)]
                } else {
                    f.unit_def(a, false).unwrap_or_default()
                };
                let empty = ud.is_empty();
                Fud { ud: Some(ud), undeclared: empty, can_ignore: !empty, ..Default::default() }
            };
            put(&mut u, key, T::Model, fud);
        }
        let extent = if l < 3 {
            Fud { ud: None, undeclared: true, can_ignore: false, ..Default::default() }
        } else {
            let a = f.model_attr("extentUnits");
            let ud = if let Some(kd) = valid_kind(a, l, v) { vec![Unit::new(kd)] } else { f.unit_def_int(a, 1.0).unwrap_or_default() };
            let empty = ud.is_empty();
            Fud { ud: Some(ud), undeclared: empty, can_ignore: !empty, ..Default::default() }
        };
        put(&mut u, "extent", T::Model, extent);
        let time = u.fuds[&("time".to_string(), T::Model)].clone();
        let time_inv = || -> Ud {
            time.ud()
                .unwrap_or(&[])
                .iter()
                .map(|t| {
                    let mut t = t.clone();
                    let e = t.exponent(lv) as f64;
                    t.set_exp(-e, lv);
                    t
                })
                .collect()
        };
        let per_time = |ud: &[Unit]| -> Ud {
            if time.undeclared {
                return vec![];
            }
            let mut x = ud.to_vec();
            x.extend(time_inv());
            simplify(&mut x, lv);
            x
        };
        let spt = if l < 3 {
            let mut x = u.fuds[&("substance".to_string(), T::Model)].ud().unwrap_or(&[]).to_vec();
            x.extend(time_inv());
            Fud::of(x)
        } else {
            let ex = &u.fuds[&("extent".to_string(), T::Model)];
            let mut fud = Fud::of(ex.ud().unwrap_or(&[]).to_vec());
            if ex.undeclared || time.undeclared {
                fud.undeclared = true;
                fud.can_ignore = false;
            }
            fud.ud.as_mut().expect("ud").extend(time_inv());
            if fud.n() == 0 {
                fud.undeclared = true;
                fud.can_ignore = false;
            }
            fud
        };
        put(&mut u, "subs_per_time", T::Unknown, spt);
        // components
        for c in &m.compartments {
            let ud = f.compartment_ud(c.el.id()).unwrap_or_default();
            let empty = ud.is_empty();
            let pt = per_time(&ud);
            put(&mut u, c.el.id(), T::Compartment, Fud { ud: Some(ud), undeclared: empty, can_ignore: !empty, per_time: pt, ..Default::default() });
        }
        for s in &m.species {
            let ud = if d.compartment(s.el.attr("compartment").unwrap_or("")).is_none() {
                vec![]
            } else {
                f.species_ud(s.el.id()).unwrap_or_default()
            };
            let empty = ud.is_empty();
            let pt = per_time(&ud);
            put(&mut u, s.el.id(), T::Species, Fud { ud: Some(ud), undeclared: empty, can_ignore: !empty, per_time: pt, ..Default::default() });
        }
        for p in &m.parameters {
            f.reset();
            let ud = f.parameter_ud(&p.el);
            let pt = per_time(&ud);
            let fud = Fud { ud: Some(ud), undeclared: f.undeclared, can_ignore: f.can_ignore(), per_time: pt, ..Default::default() };
            put(&mut u, p.el.id(), T::Parameter, fud);
        }
        if l > 2 {
            for s in &m.species {
                f.reset();
                let units = f.species_substance_attr(&s.el);
                let subs = if units.is_empty() {
                    f.undeclared_now();
                    vec![]
                } else if let Some(kd) = valid_kind(units, l, v) {
                    vec![Unit::new(kd)]
                } else {
                    f.unit_def(units, true).unwrap_or_default()
                };
                let (und, ign) = if subs.is_empty() { (true, false) } else { (f.undeclared, f.can_ignore()) };
                put(&mut u, &format!("{}subs", s.el.id()), T::Species, Fud { subs, undeclared: und, can_ignore: ign, ..Default::default() });
                f.reset();
                let ext = f.extent_ud();
                let mut out = vec![];
                if !ext.is_empty() {
                    let cf = s.el.attr("conversionFactor").or_else(|| d.model.as_ref().and_then(|m| m.el.attr("conversionFactor")));
                    let conv = cf.and_then(|c| d.parameter(c)).map(|p| p.el).map(|el| f.parameter_ud(&el));
                    match conv {
                        Some(cu) if !cu.is_empty() => {
                            out.extend(ext);
                            out.extend(cu);
                            simplify(&mut out, lv);
                        }
                        _ => f.undeclared_now(),
                    }
                }
                let (und, ign) = if out.is_empty() { (true, false) } else { (f.undeclared, f.can_ignore()) };
                put(&mut u, &format!("{}extent", s.el.id()), T::Species, Fud { extent: out, undeclared: und, can_ignore: ign, ..Default::default() });
            }
        }
        // math
        let of_math = |f: &mut F, r: Option<&Node2>, kl: Option<usize>| -> Fud {
            match r {
                None => Fud::default(),
                Some(r) => {
                    f.reset();
                    f.kl = kl;
                    let ud = f.ud(r);
                    f.kl = None;
                    Fud { ud: Some(ud), undeclared: f.undeclared, can_ignore: f.can_ignore(), ..Default::default() }
                }
            }
        };
        for ia in &m.initial_assignments {
            let fud = of_math(&mut f, root(&ia.math), None);
            put(&mut u, ia.el.attr("symbol").unwrap_or(""), T::InitialAssignment, fud);
        }
        for (i, c) in m.constraints.iter().enumerate() {
            let fud = of_math(&mut f, root(&c.math), None);
            put(&mut u, &format!("constraint_{i}"), T::Constraint, fud);
        }
        let mut alg = 0;
        for r in &m.rules {
            let fud = of_math(&mut f, root(&r.math), None);
            match r.kind {
                RuleKind::Algebraic => {
                    put(&mut u, &format!("alg_rule_{alg}"), T::Algebraic, fud);
                    alg += 1;
                }
                RuleKind::Assignment => put(&mut u, r.variable.unwrap_or(""), T::Assignment, fud),
                RuleKind::Rate => put(&mut u, r.variable.unwrap_or(""), T::Rate, fud),
            }
        }
        for (i, r) in m.reactions.iter().enumerate() {
            if let Some(kl) = &r.kinetic_law {
                let fud = of_math(&mut f, root(&kl.math), Some(i));
                put(&mut u, r.el.id(), T::KineticLaw, fud);
                for p in &kl.parameters {
                    let units = p.attr("units").unwrap_or("");
                    let fud = if units.is_empty() {
                        Fud { ud: None, undeclared: true, can_ignore: false, ..Default::default() }
                    } else if let Some(kd) = valid_kind(units, l, v) {
                        Fud { ud: Some(vec![Unit::new(kd)]), can_ignore: false, ..Default::default() }
                    } else if let Some(ud) = f.unit_def(units, false) {
                        Fud { ud: Some(ud), can_ignore: false, ..Default::default() }
                    } else {
                        Fud { ud: None, undeclared: true, can_ignore: false, ..Default::default() }
                    };
                    put(&mut u, &format!("{}_{}", p.id(), r.el.id()), T::LocalParameter, fud);
                }
            }
            for s in r.reactants.iter().chain(&r.products) {
                if let Some(sm) = &s.stoichiometry_math {
                    let fud = of_math(&mut f, root(&sm.math), None);
                    put(&mut u, s.species.unwrap_or(""), T::StoichiometryMath, fud);
                } else if l > 2 {
                    if let Some(id) = s.el.id {
                        let ud = vec![Unit::dimensionless()];
                        let pt = per_time(&ud);
                        put(&mut u, id, T::SpeciesReference, Fud { ud: Some(ud), per_time: pt, ..Default::default() });
                    }
                }
            }
        }
        for (i, e) in m.events.iter().enumerate() {
            let eid = format!("event_{i}");
            if let Some(t) = &e.trigger {
                let fud = of_math(&mut f, root(&t.math), None);
                put(&mut u, &eid, T::Trigger, fud);
            }
            if let Some(dl) = &e.delay {
                let mut fud = of_math(&mut f, root(&dl.math), None);
                f.reset();
                let et = f.event_time(&e.el);
                if et.is_empty() {
                    fud.undeclared = true;
                    fud.can_ignore = false;
                }
                fud.event_time = et;
                put(&mut u, &eid, T::Event, fud);
            }
            if let Some(p) = &e.priority {
                let fud = of_math(&mut f, root(&p.math), None);
                put(&mut u, &eid, T::Priority, fud);
            }
            for ea in &e.assignments {
                let fud = of_math(&mut f, root(&ea.math), None);
                put(&mut u, &format!("{}{}", ea.el.attr("variable").unwrap_or(""), eid), T::EventAssignment, fud);
            }
        }
        u
    }

    fn get(&self, id: &str, t: T) -> Option<&Fud> {
        self.fuds.get(&(id.to_string(), t))
    }

    /// The derived unit definition of a component by (id, type): `T::Parameter`, `T::Compartment`, `T::Species`;
    /// `T::LocalParameter` under the id `<parameter id>_<reaction id>` (see [`Units::local_parameter`]); `T::Model` under `substance`, `volume`,
    /// `area`, `length`, `time` and `extent` (the keys libSBML's `UnitFormulaFormatter` uses). `None`: not derived
    /// (an element without units, or not in the document).
    #[allow(dead_code)] // for the converters
    pub(crate) fn derived(&self, id: &str, t: T) -> Option<&[Unit]> {
        self.get(id, t).and_then(Fud::ud)
    }

    /// The derived unit definition of a kinetic law's local parameter.
    #[allow(dead_code)] // for the converters
    pub(crate) fn local_parameter(&self, parameter: &str, reaction: &str) -> Option<&[Unit]> {
        self.derived(&format!("{parameter}_{reaction}"), T::LocalParameter)
    }

    /// The unit checks (libSBML's unit consistency validator).
    pub fn check(&self, d: &Doc, log: &mut Log) {
        self.run(d, log, false);
    }

    /// The strict unit checks (libSBML's strict unit consistency validator; issues under the same rule ids).
    pub fn check_strict(&self, d: &Doc, log: &mut Log) {
        self.run(d, log, true);
    }

    fn run(&self, d: &Doc, log: &mut Log, strict: bool) {
        let Some(m) = &d.model else { return };
        let (l, v) = (d.level, d.version);
        let lv = Lv(l);
        let relaxed = !strict;
        let mattr = |k: &str| m.el.attr(k);
        let uds = |id: &str| -> Option<Ud> { d.unit_def(id).and_then(|_| F::new(d).unit_def(id, false)) };
        let var_of = |def: &Option<Ud>, x: Variant, r: bool| def.as_ref().is_some_and(|u| is_variant(u, x, r, l, v));

        // the model's unit attributes (Level 3)
        let subs_kinds: &[&str] = &["mole", "item", "dimensionless", "avogadro", "kilogram", "gram"];
        let mut model_rule = |id: u32, attr: &str, kinds: &[&str], var: Variant| {
            if l < 3 {
                return;
            }
            let Some(units) = mattr(attr) else { return };
            let def = uds(units);
            if !(kinds.contains(&units) || var_of(&def, var, relaxed) || var_of(&def, Variant::Dimensionless, relaxed)) {
                log.add(id, m.el.pos(), format!("the model's {attr} '{units}' are not units of the required kind"));
            }
        };
        model_rule(20217, "timeUnits", &["second", "dimensionless"], Variant::Time);
        model_rule(20218, "volumeUnits", &["litre", "dimensionless"], Variant::Volume);
        model_rule(20219, "areaUnits", &["dimensionless"], Variant::Area);
        model_rule(20220, "lengthUnits", &["metre", "dimensionless"], Variant::Length);
        model_rule(20221, "extentUnits", subs_kinds, Variant::Substance);
        if !strict {
            model_rule(20233, "substanceUnits", subs_kinds, Variant::Substance);
        }

        // compartment units
        for c in &m.compartments {
            let Some(units) = c.el.attr("units") else { continue };
            let dims = d.dims_uint(c);
            let def = uds(units);
            // Levels 1-2 always use the strict variants
            let r = l > 2 && relaxed;
            let dl = |x: Variant| var_of(&def, x, r) || (l > 2 || v > 1) && var_of(&def, Variant::Dimensionless, r);
            let (id, ok) = match dims {
                1 if l > 1 && !strict => {
                    let named = if l == 2 { units == "length" || units == "metre" } else { units == "metre" };
                    let dimless = !(l == 2 && v == 1) && units == "dimensionless";
                    (20507, named || dimless || dl(Variant::Length))
                }
                2 if l > 1 && !strict => {
                    let named = l == 2 && units == "area";
                    let dimless = !(l == 2 && v == 1) && units == "dimensionless";
                    (20508, named || dimless || dl(Variant::Area))
                }
                3 => {
                    let named = match l {
                        1 => units == "volume" || units == "litre" || units == "liter",
                        2 => units == "volume" || units == "litre",
                        _ => units == "litre",
                    };
                    let dimless = !(l == 1 || (l == 2 && v == 1)) && units == "dimensionless";
                    let var = if l == 1 || (l == 2 && v == 1) { var_of(&def, Variant::Volume, r) } else { dl(Variant::Volume) };
                    (20509, named || dimless || var)
                }
                _ => continue,
            };
            if !ok {
                log.add(id, c.el.pos(), format!("compartment '{}' has units '{units}' of the wrong kind", c.el.id()));
            }
        }

        // species substance units
        for s in &m.species {
            let a = if l == 1 { s.el.attr("units") } else { s.el.attr("substanceUnits") };
            let Some(units) = a else { continue };
            let def = uds(units);
            let r = l > 2 && relaxed;
            let var = |x: Variant| var_of(&def, x, r);
            let ok = if l == 1 || (l == 2 && v == 1) {
                matches!(units, "substance" | "item" | "mole") || var(Variant::Substance)
            } else if l == 2 {
                matches!(units, "substance" | "item" | "mole" | "dimensionless" | "gram" | "kilogram")
                    || var(Variant::Substance)
                    || var(Variant::Dimensionless)
                    || var(Variant::Mass)
            } else {
                matches!(units, "item" | "mole" | "dimensionless" | "gram" | "kilogram" | "avogadro")
                    || var(Variant::Substance)
                    || var(Variant::Dimensionless)
                    || var(Variant::Mass)
            };
            if !ok {
                log.add(20608, s.el.pos(), format!("species '{}' has substance units '{units}' of the wrong kind", s.el.id()));
            }
        }

        // parameter units: a unit kind, a built-in unit or a unit definition
        for p in &m.parameters {
            if let Some(units) = p.el.attr("units") {
                if !is_unit_kind(units, l, v) && !builtin(units, l) && d.unit_def(units).is_none() {
                    log.add(20701, p.el.pos(), format!("parameter '{}' has units '{units}' that are not defined", p.el.id()));
                }
            }
        }
        if l > 2 {
            if let Some(units) = mattr("substanceUnits") {
                let def = uds(units);
                if !(subs_kinds.contains(&units) || var_of(&def, Variant::Substance, relaxed) || var_of(&def, Variant::Dimensionless, relaxed)) {
                    log.add(99130, m.el.pos(), format!("the model's substanceUnits '{units}' are not units of substance"));
                }
            }
        }
        if !strict && (l == 1 || (l == 2 && v == 1)) {
            for r in &m.reactions {
                let Some(kl) = &r.kinetic_law else { continue };
                if let Some(units) = kl.el.attr("substanceUnits") {
                    if !(matches!(units, "substance" | "item" | "mole") || var_of(&uds(units), Variant::Substance, false)) {
                        log.add(99127, kl.el.pos(), format!("the substanceUnits of reaction '{}' are not units of substance", r.el.id()));
                    }
                }
                if let Some(units) = kl.el.attr("timeUnits") {
                    if !(matches!(units, "time" | "second") || var_of(&uds(units), Variant::Time, false)) {
                        log.add(99128, kl.el.pos(), format!("the timeUnits of reaction '{}' are not units of time", r.el.id()));
                    }
                }
            }
        }

        // 99505: math with undeclared units
        let und = |fud: Option<&Fud>| fud.is_some_and(|f| f.undeclared);
        let event_key = |var: &str, i: usize, e: &El| if strict { format!("{var}{}", e.attr("id").unwrap_or("")) } else { format!("{var}event_{i}") };
        for r in &m.rules {
            let t = match r.kind {
                RuleKind::Assignment => T::Assignment,
                RuleKind::Rate => T::Rate,
                RuleKind::Algebraic => continue,
            };
            if root(&r.math).is_some() && und(self.get(r.variable.unwrap_or(""), t)) {
                log.add(99505, r.el.pos(), "the units of the rule's math cannot be fully checked: undeclared units");
            }
        }
        for ia in &m.initial_assignments {
            if root(&ia.math).is_some() && und(self.get(ia.el.attr("symbol").unwrap_or(""), T::InitialAssignment)) {
                log.add(99505, ia.el.pos(), "the units of the initial assignment's math cannot be fully checked: undeclared units");
            }
        }
        for r in &m.reactions {
            if let Some(kl) = &r.kinetic_law {
                if root(&kl.math).is_some() && und(self.get(r.el.id(), T::KineticLaw)) {
                    log.add(99505, kl.el.pos(), format!("the units of the kinetic law of reaction '{}' cannot be fully checked", r.el.id()));
                }
            }
        }
        for (i, e) in m.events.iter().enumerate() {
            let eid = format!("event_{i}");
            if let Some(dl) = &e.delay {
                if strict || root(&dl.math).is_some() {
                    if let Some(f) = self.get(&eid, T::Event) {
                        if !f.event_time.is_empty() && f.undeclared {
                            log.add(99505, e.el.pos(), "the units of the event's delay cannot be fully checked: undeclared units");
                        }
                    }
                }
            }
            if let Some(p) = &e.priority {
                if und(self.get(&eid, T::Priority)) {
                    log.add(99505, p.el.pos(), "the units of the event's priority cannot be fully checked: undeclared units");
                }
            }
            if !strict {
                if let Some(t) = &e.trigger {
                    if und(self.get(&eid, T::Trigger)) {
                        log.add(99505, t.el.pos(), "the units of the event's trigger cannot be fully checked: undeclared units");
                    }
                }
            }
            for ea in &e.assignments {
                let var = ea.el.attr("variable").unwrap_or("");
                if root(&ea.math).is_some() && und(self.get(&event_key(var, i, &e.el), T::EventAssignment)) {
                    log.add(99505, ea.el.pos(), "the units of the event assignment's math cannot be fully checked: undeclared units");
                }
            }
        }
        if !strict {
            for (i, c) in m.constraints.iter().enumerate() {
                if und(self.get(&format!("constraint_{i}"), T::Constraint)) {
                    log.add(99505, c.el.pos(), "the units of the constraint's math cannot be fully checked: undeclared units");
                }
            }
            // libSBML's visitor stops a list at the first item whose type has no check in the validator, and the
            // unit validator has none for species references: only the first reactant's and the first product's
            // stoichiometry math is reached
            let firsts = m.reactions.iter().flat_map(|r| r.reactants.first().into_iter().chain(r.products.first()));
            for s in firsts {
                if let Some(sm) = &s.stoichiometry_math {
                    if und(self.get(s.species.unwrap_or(""), T::StoichiometryMath)) {
                        log.add(99505, sm.el.pos(), "the units of the stoichiometry math cannot be fully checked: undeclared units");
                    }
                }
            }
        }

        // 99508: Level 3 components whose units cannot be determined
        if l > 2 {
            for (id, el, t) in m
                .compartments
                .iter()
                .map(|c| (c.el.id(), c.el, T::Compartment))
                .chain(m.species.iter().map(|s| (s.el.id(), s.el, T::Species)))
                .chain(m.parameters.iter().map(|p| (p.el.id(), p.el, T::Parameter)))
            {
                if self.get(id, t).is_some_and(|f| f.n() == 0) {
                    log.add(99508, el.pos(), format!("the units of '{id}' cannot be determined"));
                }
            }
            let time_used = !m.rules.is_empty() || !m.constraints.is_empty() || !m.events.is_empty() || m.reactions.iter().any(|r| r.kinetic_law.is_some());
            if time_used && mattr("timeUnits").is_none() {
                log.add(99506, m.el.pos(), "the model's timeUnits are not set, so the units of time cannot be checked");
            }
            if m.reactions.iter().any(|r| r.kinetic_law.is_some()) && mattr("extentUnits").is_none() {
                log.add(99507, m.el.pos(), "the model's extentUnits are not set, so the units of reactions cannot be checked");
            }
        }

        // 99509: math left out where Level 3 Version 2 allows it
        if !strict && l == 3 && v > 1 {
            let no_math = |x: &Option<Math>| root(x).is_none();
            for ia in m.initial_assignments.iter().filter(|x| no_math(&x.math)) {
                log.add(99509, ia.el.pos(), "the initial assignment has no math");
            }
            for r in m.rules.iter().filter(|x| no_math(&x.math)) {
                log.add(99509, r.el.pos(), "the rule has no math");
            }
            for kl in m.reactions.iter().filter_map(|r| r.kinetic_law.as_ref()).filter(|x| no_math(&x.math)) {
                log.add(99509, kl.el.pos(), "the kinetic law has no math");
            }
            for c in m.constraints.iter().filter(|x| no_math(&x.math)) {
                log.add(99509, c.el.pos(), "the constraint has no math");
            }
            for e in &m.events {
                for x in [&e.trigger, &e.priority, &e.delay].into_iter().flatten().filter(|x| no_math(&x.math)) {
                    log.add(99509, x.el.pos(), "the element has no math");
                }
                for ea in e.assignments.iter().filter(|x| no_math(&x.math)) {
                    log.add(99509, ea.el.pos(), "the event assignment has no math");
                }
            }
            for fd in m.function_defs.iter().filter(|x| no_math(&x.math)) {
                log.add(99509, fd.el.pos(), "the function definition has no math");
            }
        }

        // 10501, 99502, 99503, 99504: the math of every element
        let mut f = F::new(d);
        let mut visit = |log: &mut Log, r: &Node2, at: (u32, u32), kl: Option<usize>| {
            f.kl = kl;
            arguments(&mut f, log, r, at);
            dimensionless_args(&mut f, log, r, at);
            power_check(&mut f, log, r, at, kl);
            root_check(&mut f, log, r, at);
            f.kl = None;
        };
        for r in &m.rules {
            if let Some(x) = root(&r.math) {
                visit(log, x, r.el.pos(), None);
            }
        }
        for (i, r) in m.reactions.iter().enumerate() {
            if let Some(kl) = &r.kinetic_law {
                if let Some(x) = root(&kl.math) {
                    visit(log, x, kl.el.pos(), Some(i));
                }
            }
            for s in r.products.iter().chain(&r.reactants) {
                if let Some(x) = s.stoichiometry_math.as_ref().and_then(|s| root(&s.math)) {
                    visit(log, x, s.el.pos(), None);
                }
            }
        }
        for e in &m.events {
            for x in [&e.trigger, &e.delay].into_iter().flatten() {
                if let Some(r) = root(&x.math) {
                    visit(log, r, e.el.pos(), None);
                }
            }
            for ea in &e.assignments {
                if let Some(r) = root(&ea.math) {
                    visit(log, r, ea.el.pos(), None);
                }
            }
        }
        for ia in &m.initial_assignments {
            if let Some(r) = root(&ia.math) {
                visit(log, r, ia.el.pos(), None);
            }
        }
        for c in &m.constraints {
            if let Some(r) = root(&c.math) {
                visit(log, r, c.el.pos(), None);
            }
        }

        // 10503: kinetic laws of different units (Level 3)
        if l > 2 && m.reactions.len() >= 2 {
            let declared: Vec<(usize, &Fud)> = m
                .reactions
                .iter()
                .enumerate()
                .filter(|(_, r)| r.kinetic_law.as_ref().is_some_and(|k| root(&k.math).is_some()))
                .filter_map(|(i, r)| self.get(r.el.id(), T::KineticLaw).map(|f| (i, f)))
                .filter(|(_, f)| !f.undeclared)
                .collect();
            if let Some((_, first)) = declared.first() {
                for (i, f) in &declared[1..] {
                    if !equivalent(first.ud(), f.ud(), lv) {
                        let r = &m.reactions[*i];
                        let kl = r.kinetic_law.as_ref().expect("kinetic law");
                        log.add(10503, kl.el.pos(), format!("the kinetic law of reaction '{}' has other units than the first kinetic law", r.el.id()));
                    }
                }
            }
        }

        // 105xx: the math's units against the variable's
        let same = |a: Option<&[Unit]>, b: Option<&[Unit]>| if strict { identical_si(a, b, lv) } else { equivalent(a, b, lv) };
        let check_var = |log: &mut Log, ids: [u32; 4], var: &str, fm: Option<&Fud>, pos: (u32, u32), rate: bool| {
            let Some(fm) = fm else { return };
            let (id, vu) = if d.compartment(var).is_some() {
                (ids[0], self.get(var, T::Compartment))
            } else if d.species(var).is_some() {
                (ids[1], self.get(var, T::Species))
            } else if let Some(p) = d.parameter(var) {
                if !p.el.has("units") {
                    return;
                }
                (ids[2], self.get(var, T::Parameter))
            } else if l > 2 && model_sref(d, var) {
                if !fm.usable() {
                    return;
                }
                if rate {
                    let Some(vu) = self.get(var, T::SpeciesReference) else { return };
                    if vu.per_time.is_empty() {
                        return;
                    }
                    if !same(fm.ud(), Some(&vu.per_time)) {
                        log.add(ids[3], pos, format!("the rate of change of '{var}' is not in units of dimensionless per time"));
                    }
                } else if !fm.ud().is_some_and(|u| is_variant(u, Variant::Dimensionless, false, l, v)) {
                    log.add(ids[3], pos, format!("the units of the math for '{var}' are not dimensionless"));
                }
                return;
            } else {
                return;
            };
            let Some(vu) = vu else { return };
            if id != ids[2] && vu.n() == 0 {
                return;
            }
            if rate && vu.per_time.is_empty() {
                return;
            }
            if !fm.usable() {
                return;
            }
            let target = if rate { Some(vu.per_time.as_slice()) } else { vu.ud() };
            if !same(fm.ud(), target) {
                log.add(id, pos, format!("the units of the math for '{var}' are not the units of '{var}'"));
            }
        };
        for r in &m.rules {
            if root(&r.math).is_none() {
                continue;
            }
            let var = r.variable.unwrap_or("");
            match r.kind {
                RuleKind::Assignment => check_var(log, [10511, 10512, 10513, 10514], var, self.get(var, T::Assignment), r.el.pos(), false),
                RuleKind::Rate => check_var(log, [10531, 10532, 10533, 10534], var, self.get(var, T::Rate), r.el.pos(), true),
                RuleKind::Algebraic => {}
            }
        }
        for ia in &m.initial_assignments {
            if root(&ia.math).is_some() {
                let var = ia.el.attr("symbol").unwrap_or("");
                check_var(log, [10521, 10522, 10523, 10524], var, self.get(var, T::InitialAssignment), ia.el.pos(), false);
            }
        }
        for (i, e) in m.events.iter().enumerate() {
            let eid = format!("event_{i}");
            for ea in &e.assignments {
                if root(&ea.math).is_some() {
                    let var = ea.el.attr("variable").unwrap_or("");
                    check_var(log, [10561, 10562, 10563, 10564], var, self.get(&event_key(var, i, &e.el), T::EventAssignment), ea.el.pos(), false);
                }
            }
            if let Some(dl) = &e.delay {
                if strict || root(&dl.math).is_some() {
                    if let Some(f) = self.get(&eid, T::Event) {
                        let ok = if strict { identical_si(f.ud(), Some(&f.event_time), lv) } else { identical(f.ud(), Some(&f.event_time), lv) };
                        if f.usable() && !ok {
                            log.add(10551, e.el.pos(), "the units of the event's delay are not the units of time");
                        }
                    }
                }
            }
            if let Some(p) = &e.priority {
                if root(&p.math).is_some() {
                    if let Some(f) = self.get(&eid, T::Priority) {
                        if f.usable() && !f.ud().is_some_and(|u| is_variant(u, Variant::Dimensionless, false, l, v)) {
                            log.add(10565, p.el.pos(), "the units of the event's priority are not dimensionless");
                        }
                    }
                }
            }
        }
        if let Some(spt) = self.get("subs_per_time", T::Unknown) {
            for r in &m.reactions {
                let Some(kl) = &r.kinetic_law else { continue };
                if root(&kl.math).is_none() {
                    continue;
                }
                let Some(fm) = self.get(r.el.id(), T::KineticLaw) else { continue };
                if fm.usable() && spt.usable() && !identical_si(fm.ud(), spt.ud(), lv) {
                    log.add(10541, kl.el.pos(), format!("the units of the kinetic law of reaction '{}' are not substance per time", r.el.id()));
                }
            }
        }
        if l > 2 {
            for s in &m.species {
                let id = s.el.id();
                if !model_sref(d, id) {
                    continue;
                }
                let (Some(fs), Some(fe)) = (self.get(&format!("{id}subs"), T::Species), self.get(&format!("{id}extent"), T::Species)) else {
                    continue;
                };
                if fs.usable() && fe.usable() && !same(Some(&fs.subs), Some(&fe.extent)) {
                    log.add(10542, s.el.pos(), format!("the substance units of species '{id}' are not its extent units times its conversion factor"));
                }
            }
        }

        // Level 3 components without units
        if l > 2 {
            for c in &m.compartments {
                let dims = d.dims(c);
                if !c.el.has("units") {
                    for (dd, attr, id) in [(1.0, "lengthUnits", 20511), (2.0, "areaUnits", 20512), (3.0, "volumeUnits", 20513)] {
                        if dims == dd && mattr(attr).is_none() {
                            log.add(id, c.el.pos(), format!("compartment '{}' has no units and the model no {attr}", c.el.id()));
                        }
                    }
                    if !c.el.has("spatialDimensions") {
                        log.add(20518, c.el.pos(), format!("compartment '{}' has neither units nor spatial dimensions", c.el.id()));
                    }
                }
            }
            for s in &m.species {
                if !s.el.has("substanceUnits") && mattr("substanceUnits").is_none() {
                    log.add(20616, s.el.pos(), format!("species '{}' has no substance units and the model none", s.el.id()));
                }
            }
            for p in &m.parameters {
                if !p.el.has("units") {
                    log.add(20702, p.el.pos(), format!("parameter '{}' has no units", p.el.id()));
                }
            }
            if strict {
                for kl in m.reactions.iter().filter_map(|r| r.kinetic_law.as_ref()) {
                    for p in kl.parameters.iter().filter(|p| !p.has("units")) {
                        log.add(20702, p.pos(), format!("local parameter '{}' has no units", p.id()));
                    }
                }
            }
        }
    }
}

/// 99502, 99503 and 99504 are libSBML's internal ids for warnings it reports as 10501 (with the internal id's
/// severity), as `SBMLError` maps them.
/// The units libSBML's inference gives each model parameter that has none (`Parameter::inferUnits`: from the math
/// that assigns it, then the rules, kinetic laws and events in which it is the one unknown), in document order.
/// `accept(id, units)` says whether the caller declares them; accepted units count as declared for the parameters
/// after it (libSBML sets them on the model as it goes, its formula units staying those of the source).
///
/// Unlike libSBML 5.22 nothing is inferred where the premise does not hold: a factor or divisor naming something
/// whose units are not declared (`time` without time units, say; libSBML takes it as dimensionless), an unknown
/// left-hand side (a rate rule without time units), a parameter hidden by a kinetic law's local one, and negated
/// exponents keep their fraction (libSBML's `divide` takes the integer exponent). Powers are not inverted (libSBML
/// inverts none read from MathML either).
pub(crate) fn infer_parameter_units(d: &Doc, mut accept: impl FnMut(&str, &[Unit]) -> bool) {
    let Some(m) = &d.model else { return };
    let units = Units::new(d);
    let mut inf = Infer { d, units: &units, f: F::new(d) };
    for p in &m.parameters {
        let id = p.el.id();
        if p.el.attr("units").is_some() || inf.f.assigned.contains_key(id) {
            continue;
        }
        let Some(ud) = inf.infer(id) else { continue };
        if !ud.is_empty() && accept(id, &ud) {
            inf.f.assigned.insert(id.to_string(), ud);
            inf.f.memo.clear();
        }
    }
}

struct Infer<'u, 'd, 'a> {
    d: &'d Doc<'a>,
    units: &'u Units,
    f: F<'d, 'a>,
}

/// Whether `n` names `id` (libSBML's `containsVariable`).
fn names(n: &Node2, id: &str) -> bool {
    matches!(&n.ty, Ty::Name(s) if s == id) || n.kids.iter().any(|k| names(k, id))
}

impl<'u, 'd, 'a> Infer<'u, 'd, 'a> {
    fn infer(&mut self, id: &str) -> Option<Ud> {
        self.from_assignments(id).or_else(|| self.from_rules(id)).or_else(|| self.from_reactions(id)).or_else(|| self.from_events(id))
    }

    fn model(&self) -> &'d DModel<'a> {
        self.d.model.as_ref().expect("model")
    }

    fn usable(&self, id: &str, t: T) -> Option<&'u Fud> {
        self.units.get(id, t).filter(|f| f.usable())
    }

    /// The parameter is the variable of an initial assignment, assignment rule, rate rule or event assignment.
    fn from_assignments(&mut self, id: &str) -> Option<Ud> {
        let m = self.model();
        let assigned = if m.initial_assignments.iter().any(|a| a.el.attr("symbol") == Some(id)) {
            self.usable(id, T::InitialAssignment)
        } else {
            self.usable(id, T::Assignment)
        };
        let mut out = assigned.and_then(|f| f.ud.clone());
        if m.rules.iter().any(|r| r.kind == RuleKind::Rate && r.variable == Some(id)) {
            let time = self.units.get("time", T::Model);
            if let (Some(rate), Some(time)) = (self.usable(id, T::Rate), time) {
                if !time.undeclared && rate.n() > 0 && time.n() > 0 {
                    let mut ud = rate.ud.clone().expect("units");
                    ud.extend(time.ud.clone().expect("units"));
                    simplify(&mut ud, self.f.lv());
                    out = Some(ud);
                }
            }
        }
        if out.is_none() {
            for (i, e) in m.events.iter().enumerate() {
                if e.assignments.iter().any(|a| a.el.attr("variable") == Some(id)) {
                    out = self.usable(&format!("{id}event_{i}"), T::EventAssignment).and_then(|f| f.ud.clone());
                    if out.is_some() {
                        break;
                    }
                }
            }
        }
        out
    }

    /// libSBML's `getFormulaUnitsDataForVariable`.
    fn variable(&self, symbol: &str) -> Option<&'u Fud> {
        let t = if self.d.parameter(symbol).is_some() {
            T::Parameter
        } else if self.d.compartment(symbol).is_some() {
            T::Compartment
        } else if self.d.species(symbol).is_some() {
            T::Species
        } else {
            T::SpeciesReference
        };
        self.usable(symbol, t)
    }

    fn from_rules(&mut self, id: &str) -> Option<Ud> {
        let m = self.model();
        for ia in &m.initial_assignments {
            let Some(math) = root(&ia.math).filter(|x| self.determines(x, id, None)) else { continue };
            if let Some(fud) = self.variable(ia.el.attr("symbol").unwrap_or("")) {
                return self.solve(fud.ud.clone()?, math, id, None);
            }
        }
        for r in &m.rules {
            let Some(math) = root(&r.math).filter(|x| self.determines(x, id, None)) else { continue };
            if let Some(fud) = self.variable(r.variable.unwrap_or("")) {
                let lhs = match r.kind {
                    RuleKind::Rate => fud.per_time.clone(),
                    _ => fud.ud.clone()?,
                };
                return self.solve(lhs, math, id, None);
            }
        }
        None
    }

    fn from_reactions(&mut self, id: &str) -> Option<Ud> {
        let m = self.model();
        for (i, r) in m.reactions.iter().enumerate() {
            let Some(kl) = &r.kinetic_law else { continue };
            if kl.parameters.iter().any(|p| p.id() == id) {
                continue;
            }
            let Some(math) = root(&kl.math).filter(|x| self.determines(x, id, Some(i))) else { continue };
            let Some(fud) = self.usable("subs_per_time", T::Unknown) else { continue };
            let found = fud.ud.clone().and_then(|u| self.solve(u, math, id, Some(i)));
            if found.is_some() {
                return found;
            }
        }
        None
    }

    fn from_events(&mut self, id: &str) -> Option<Ud> {
        let m = self.model();
        for (i, e) in m.events.iter().enumerate() {
            let mut out = None;
            for ea in &e.assignments {
                let Some(math) = root(&ea.math).filter(|x| self.determines(x, id, None)) else { continue };
                if let Some(fud) = self.variable(ea.el.attr("variable").unwrap_or("")) {
                    out = fud.ud.clone().and_then(|u| self.solve(u, math, id, None));
                }
            }
            let mut delayed = false;
            if let Some(math) = e.delay.as_ref().and_then(|x| root(&x.math)).filter(|x| self.determines(x, id, None)) {
                if let Some(fud) = self.units.get(&format!("event_{i}"), T::Event).filter(|f| !f.event_time.is_empty()) {
                    out = self.solve(fud.event_time.clone(), math, id, None);
                    delayed = true;
                }
            }
            if !delayed {
                if let Some(math) = e.priority.as_ref().and_then(|x| root(&x.math)).filter(|x| self.determines(x, id, None)) {
                    out = self.solve(vec![Unit::dimensionless()], math, id, None);
                }
            }
            if out.is_some() {
                return out;
            }
        }
        None
    }

    /// `id` is the one name of `math` without units (libSBML's `variableCanBeDeterminedFromMath`; in a kinetic law
    /// its local parameters hide the model's names).
    fn determines(&mut self, math: &Node2, id: &str, kl: Option<usize>) -> bool {
        if !names(math, id) {
            return false;
        }
        let m = self.model();
        let locals = kl.and_then(|r| Some((&m.reactions[r], m.reactions[r].kinetic_law.as_ref()?)));
        let mut vars = HashSet::new();
        math.walk(&mut |n| {
            if let Ty::Name(s) = &n.ty {
                vars.insert(s.as_str());
            }
        });
        let empty = |u: &Units, id: &str, t: T| u.get(id, t).is_none_or(|f| f.n() == 0);
        let mut unknown = 0;
        for v in vars {
            let without = if let Some((r, _)) = locals.filter(|(_, k)| k.parameters.iter().any(|p| p.id() == v)) {
                empty(self.units, &format!("{v}_{}", r.el.id()), T::LocalParameter)
            } else if let Some(p) = self.d.parameter(v) {
                p.el.attr("units").is_none() && !self.f.assigned.contains_key(v)
            } else if self.d.species(v).is_some() {
                empty(self.units, v, T::Species)
            } else if self.d.compartment(v).is_some() {
                empty(self.units, v, T::Compartment)
            } else if (self.f.l > 2 || (self.f.l == 2 && self.f.v > 1)) && m.reactions.iter().any(|r| r.el.id() == v && r.kinetic_law.is_some()) {
                empty(self.units, v, T::KineticLaw)
            } else {
                false
            };
            unknown += usize::from(without);
        }
        unknown == 1
    }

    /// Every name (and `time`) in `n` has declared units.
    fn declared(&mut self, n: &Node2) -> bool {
        match &n.ty {
            Ty::Name(_) | Ty::Time | Ty::RateOf => {
                self.f.reset();
                let ud = self.f.ud(n);
                !ud.is_empty() && !self.f.undeclared
            }
            _ => n.kids.iter().all(|k| self.declared(k)),
        }
    }

    /// The units of `id` in `math`, whose value has the units `expected` (libSBML's `inferUnitDefinition`): the
    /// operations around `id` are inverted one by one.
    fn solve(&mut self, mut expected: Ud, math: &Node2, id: &str, kl: Option<usize>) -> Option<Ud> {
        if expected.is_empty() {
            return None;
        }
        // the outermost operation as a tree of two-argument ones (libSBML's `reduceToBinary`)
        let mut tree = math.clone();
        if tree.kids.len() > 2 {
            let mut args = math.kids.iter().cloned();
            let mut left = args.next().expect("argument");
            for right in args {
                left = Node2 { ty: math.ty.clone(), kids: vec![left, right], units: None, bvar: false, pos: math.pos, uid: 0 };
            }
            tree = left;
        }
        let mut n = &tree;
        loop {
            if matches!(&n.ty, Ty::Name(s) if s == id) {
                return Some(expected);
            }
            if n.kids.len() != 2 {
                return None;
            }
            let at = usize::from(!names(&n.kids[0], id));
            let (with, other) = (&n.kids[at], &n.kids[1 - at]);
            if !names(with, id) || names(other, id) {
                // libSBML goes on into the first of two occurrences, giving units that hold for neither
                return None;
            }
            expected = match n.op()? {
                "plus" | "minus" => expected,
                op @ ("times" | "divide") => {
                    self.f.kl = kl;
                    let ok = self.declared(other);
                    self.f.reset();
                    let other = self.f.ud(other);
                    self.f.kl = None;
                    if !ok {
                        return None;
                    }
                    let lv = self.f.lv();
                    let inverse = |u: Ud| -> Ud {
                        u.into_iter()
                            .map(|mut u| {
                                u.exp = -u.exp_f(lv);
                                u.exp_int = u.exp as i32;
                                u
                            })
                            .collect()
                    };
                    let (mut a, b) = match (op, at) {
                        ("times", _) => (expected, inverse(other)),
                        (_, 0) => (expected, other),
                        _ => (other, inverse(expected)),
                    };
                    a.extend(b);
                    simplify(&mut a, lv);
                    a
                }
                _ => return None,
            };
            n = with;
        }
    }
}

fn log_as_10501(log: &mut Log, id: u32, at: (u32, u32), msg: &str) {
    if let Some((_, severity)) = rule_info(id, log.level, log.version) {
        log.add_as(10501, severity, at, msg);
    }
}

/// The body to check for a call of a function definition (libSBML's `UnitsBase::checkFunction`): none if the body
/// is the function's own name.
fn call_body(f: &F, n: &Node2, name: &str) -> Option<Node2> {
    let b = f.expand(n, name)?;
    if b.name() == Some(name) {
        return None;
    }
    Some(b)
}

/// 10501: the arguments of `+`, `-`, comparisons and the like have the same units; `delay`'s second argument is
/// a time; `piecewise`'s pieces have the same units and its conditions are dimensionless.
fn arguments(f: &mut F, log: &mut Log, n: &Node2, at: (u32, u32)) {
    let lv = f.lv();
    match &n.ty {
        Ty::Op("plus" | "minus" | "abs" | "ceiling" | "floor" | "eq" | "geq" | "gt" | "leq" | "lt" | "neq") => {
            if n.kids.is_empty() {
                return;
            }
            f.reset();
            let mut i = 0;
            let mut ud = f.ud(&n.kids[0]);
            while (f.undeclared || ud.is_empty()) && i < n.kids.len() - 1 {
                i += 1;
                f.reset();
                ud = f.ud(&n.kids[i]);
            }
            for c in &n.kids[i + 1..] {
                f.reset();
                let t = f.ud(c);
                if !f.undeclared && !identical_si(Some(&ud), Some(&t), lv) {
                    log.add(10501, at, "the arguments of an operator that needs the same units have different units");
                }
            }
            for c in &n.kids {
                arguments(f, log, c, at);
            }
        }
        Ty::Delay => {
            if n.kids.len() != 2 {
                return;
            }
            f.reset();
            let t = f.ud(&n.kids[1]);
            if !f.undeclared && !equivalent(Some(&[Unit::new(k("second"))]), Some(&t), lv) {
                log.add(10501, at, "the delay of a delay function is not in units of time");
            }
            arguments(f, log, &n.kids[0], at);
        }
        Ty::Op("piecewise") => {
            if n.kids.is_empty() {
                return;
            }
            f.reset();
            let first = f.ud(&n.kids[0]);
            for c in n.kids.iter().skip(2).step_by(2) {
                let t = f.ud(c);
                if !f.undeclared && !equivalent(Some(&first), Some(&t), lv) {
                    log.add(10501, at, "the pieces of a piecewise function have different units");
                }
            }
            for c in n.kids.iter().skip(1).step_by(2) {
                let t = f.ud(c);
                if !equivalent(Some(&t), Some(&[Unit::dimensionless()]), lv) {
                    log.add(10501, at, "a condition of a piecewise function is not dimensionless");
                }
            }
            for c in &n.kids {
                arguments(f, log, c, at);
            }
        }
        Ty::Call(name) => {
            if let Some(b) = call_body(f, n, name) {
                arguments(f, log, &b, at);
            }
        }
        _ => {
            for c in &n.kids {
                arguments(f, log, c, at);
            }
        }
    }
}

/// 99502: the argument of a function that needs a dimensionless argument (trigonometric, exponential,
/// logarithmic, factorial) is dimensionless. libSBML checks the first child only (a logarithm's base) and does not
/// look inside such a function.
fn dimensionless_args(f: &mut F, log: &mut Log, n: &Node2, at: (u32, u32)) {
    match &n.ty {
        Ty::Op(
            "arccosh" | "arccoth" | "arccsch" | "arcsech" | "arcsinh" | "arctanh" | "arccos" | "arccot" | "arccsc" | "arcsec"
            | "arcsin" | "arctan" | "cosh" | "coth" | "csch" | "sech" | "sinh" | "tanh" | "cos" | "cot" | "csc" | "sec" | "sin"
            | "tan" | "exp" | "ln" | "log" | "factorial",
        ) => {
            let Some(c) = n.kids.first() else { return };
            f.reset();
            let t = f.ud(c);
            if !t.is_empty() && !f.undeclared && !equivalent(Some(&[Unit::dimensionless()]), Some(&t), f.lv()) {
                log_as_10501(log, 99502, at, "the argument of a function that needs a dimensionless argument has units");
            }
        }
        Ty::Call(name) => {
            if let Some(b) = call_body(f, n, name) {
                dimensionless_args(f, log, &b, at);
            }
        }
        _ => {
            for c in &n.kids {
                dimensionless_args(f, log, c, at);
            }
        }
    }
}

/// 99503: a power of a quantity with units has a dimensionless exponent that gives whole exponents.
fn power_check(f: &mut F, log: &mut Log, n: &Node2, at: (u32, u32), kl: Option<usize>) {
    match &n.ty {
        Ty::Op("power") => {
            if n.kids.len() != 2 {
                return;
            }
            let (l, v) = (f.l, f.v);
            let lv = f.lv();
            let dim = [Unit::dimensionless()];
            f.reset();
            let arg = f.ud(&n.kids[0]);
            let und_arg = f.undeclared;
            let child = &n.kids[1];
            f.reset();
            let pw = f.ud(child);
            let und_pw = f.undeclared;
            let msg = "the power of a quantity with units has an exponent that does not give whole exponents";
            if !und_pw && !equivalent(Some(&dim), Some(&pw), lv) {
                log_as_10501(log, 99503, at, msg);
            }
            if !und_arg && !equivalent(Some(&dim), Some(&arg), lv) {
                let (mut integer, mut rational, mut expression) = (false, false, false);
                if matches!(child.ty, Ty::Rational(..)) {
                    rational = true;
                } else if child.is_integer() {
                    integer = true;
                } else if child.is_real() {
                    let x = child.value().unwrap_or(f64::NAN);
                    if x.ceil() == x {
                        integer = true;
                    }
                } else if !child.kids.is_empty() {
                    let mut t = f.ud(child);
                    simplify(&mut t, lv);
                    if is_variant(&t, Variant::Dimensionless, false, l, v) {
                        let x = f.eval(child, false);
                        if x.is_nan() || x.floor() != x {
                            expression = true;
                        } else {
                            integer = true;
                        }
                    } else {
                        expression = true;
                    }
                } else if let Some(name) = child.name() {
                    let d = f.d;
                    let local = kl
                        .and_then(|r| d.model.as_ref().and_then(|m| m.reactions.get(r)))
                        .and_then(|r| r.kinetic_law.as_ref())
                        .and_then(|k| k.parameters.iter().find(|p| p.id == Some(name)).copied());
                    let param = local.or_else(|| d.parameter(name).map(|p| p.el));
                    if let Some(p) = param {
                        if equivalent(Some(&dim), Some(&pw), lv) || und_pw {
                            let x = p.attr("value").and_then(double).unwrap_or(if l < 3 { 0.0 } else { f64::NAN });
                            if x != 0.0 && x.ceil() == x {
                                integer = true;
                            }
                        } else {
                            log_as_10501(log, 99503, at, msg);
                        }
                    } else if l > 2 && model_sref(d, name) {
                        let x = f.eval(child, true);
                        if x.is_nan() {
                            expression = true;
                        } else if x.ceil() == x {
                            integer = true;
                        }
                    }
                }
                if rational {
                    if let Ty::Rational(num, den) = child.ty {
                        if den != 0 && arg.iter().any(|u| (u.exponent(lv) as i64 * num) % den != 0) {
                            log_as_10501(log, 99503, at, msg);
                        }
                    }
                } else if expression {
                    log_as_10501(log, 99503, at, msg);
                } else if !integer && l < 3 {
                    log_as_10501(log, 99503, at, msg);
                }
            }
            power_check(f, log, &n.kids[0], at, kl);
        }
        Ty::Call(name) => {
            if let Some(b) = call_body(f, n, name) {
                power_check(f, log, &b, at, kl);
            }
        }
        _ => {
            for c in &n.kids {
                power_check(f, log, c, at, kl);
            }
        }
    }
}

/// 99504: a root of a quantity with units gives whole exponents. libSBML takes the first child (the degree) as the
/// quantity and the second as the degree; this keeps that, so the verdicts agree.
fn root_check(f: &mut F, log: &mut Log, n: &Node2, at: (u32, u32)) {
    match &n.ty {
        Ty::Op("root") => {
            if n.kids.len() != 2 {
                return;
            }
            let lv = f.lv();
            let dim = [Unit::dimensionless()];
            f.reset();
            let arg = f.ud(&n.kids[0]);
            let und = f.undeclared;
            let child = &n.kids[1];
            let msg = "the root of a quantity with units does not give whole exponents";
            if !und && !equivalent(Some(&dim), Some(&arg), lv) {
                let mut degree = 1i64;
                let (mut integer, mut rational) = (false, false);
                if matches!(child.ty, Ty::Rational(..)) {
                    rational = true;
                } else if child.is_integer() {
                    integer = true;
                    degree = child.value().unwrap_or(1.0) as i64;
                } else if child.is_real() {
                    let x = child.value().unwrap_or(f64::NAN);
                    if x.ceil() == x {
                        integer = true;
                        degree = x as i64;
                    } else {
                        log_as_10501(log, 99504, at, msg);
                    }
                } else {
                    log_as_10501(log, 99504, at, msg);
                }
                if rational {
                    if let Ty::Rational(num, den) = child.ty {
                        if den != 0 && arg.iter().any(|u| (u.exponent(lv) as i64 * num) % den != 0) {
                            log_as_10501(log, 99504, at, msg);
                        }
                    }
                } else if integer && degree != 0 && arg.iter().any(|u| u.exponent(lv) as i64 % degree != 0) {
                    log_as_10501(log, 99504, at, msg);
                }
            }
            // libSBML continues into the first child outside the kinetic law's local parameters
            let saved = f.kl.take();
            root_check(f, log, &n.kids[0], at);
            f.kl = saved;
        }
        Ty::Call(name) => {
            if let Some(b) = call_body(f, n, name) {
                root_check(f, log, &b, at);
            }
        }
        _ => {
            for c in &n.kids {
                root_check(f, log, c, at);
            }
        }
    }
}

#[cfg(test)]
mod exposed {
    use super::*;

    #[test]
    fn derived_units_by_id_and_type() {
        let text = r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="m" timeUnits="second">
    <listOfCompartments><compartment id="c" spatialDimensions="3" size="1" units="litre" constant="true"/></listOfCompartments>
    <listOfParameters><parameter id="p" value="1" units="second" constant="true"/></listOfParameters>
  </model>
</sbml>"#;
        let got = crate::validate::with_doc(text, |d| {
            let u = Units::new(d);
            let kinds = |x: Option<&[Unit]>| x.map(|x| x.iter().map(|u| KINDS[u.kind.0 as usize]).collect::<Vec<_>>());
            (kinds(u.derived("p", T::Parameter)), kinds(u.derived("c", T::Compartment)), kinds(u.derived("time", T::Model)))
        });
        assert_eq!(got, Some((Some(vec!["second"]), Some(vec!["litre"]), Some(vec!["second"]))));
        let lv = Lv(3);
        let ud = to_si(&[Unit::new(kind("litre").unwrap())], lv);
        assert_eq!(KINDS[ud[0].kind.0 as usize], "metre");
        assert!(is_variant(&[Unit::dimensionless()], Variant::Dimensionless, false, 3, 2));
    }
}
