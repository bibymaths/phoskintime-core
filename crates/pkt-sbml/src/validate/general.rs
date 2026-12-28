//! General consistency (libSBML's category "general SBML consistency", its `ConsistencyValidator`): references
//! that must resolve (compartments, species, parameters, function definitions, unit definitions, types), values and
//! attributes that must agree (zero-dimensional compartments, boundary species, constant variables, unit
//! redefinitions), math that must be boolean (constraints, triggers) or may only use its arguments (function
//! definitions), and cycles (compartments' `outside`, function definitions calling themselves, initial values and
//! rules depending on themselves, `rateOf` cycles).
//!
//! Ported check by check from libSBML 5.22 (each with the conditions under which libSBML applies it); a rule reported
//! by a per-object constraint is reported at most once per object, one reported by a model-wide check once per
//! finding, as libSBML does. Cycles follow libSBML's dependency maps: a direct self reference is reported where it is
//! (counting each occurrence), a cycle once per pair of its members.

use std::collections::{BTreeMap, HashSet};
use std::ops::Bound;

use super::doc::{boolean, double, Doc, El, Reaction, RuleKind, SpeciesRef, N};
use super::math::{Math, Node2, Ty};
use super::units::{canonical_kind, is_unit_kind, unit_def_is};
use super::Log;

pub const RULES: &[u32] = &[
    10214, 20204, 20216, 20301, 20302, 20303, 20304, 20305, 20306, 20401, 20402, 20403, 20404, 20405, 20406, 20407,
    20408, 20410, 20411, 20412, 20501, 20502, 20503, 20504, 20505, 20506, 20510, 20601, 20602, 20603, 20604, 20605,
    20606, 20607, 20609, 20610, 20611, 20612, 20613, 20614, 20615, 20617, 20705, 20801, 20802, 20803, 20804, 20806,
    20901, 20902, 20903, 20904, 20906, 20907, 20911, 20912, 21001, 21007, 21101, 21107, 21111, 21113, 21121, 21124,
    21125, 21126, 21130, 21131, 21173, 21201, 21202, 21203, 21204, 21206, 21207, 21209, 21210, 21211, 21212,
    21213, 21231, 99106, 99129, 99131, 99301, 99302, 99304,
];

fn flag(e: &El, k: &str, default: bool) -> bool {
    e.attr(k).and_then(boolean).unwrap_or(default)
}

fn root(m: &Option<Math>) -> Option<&Node2> {
    m.as_ref().and_then(|m| m.root.as_ref())
}

/// libSBML's `ASTNode_isName` (a `<ci>`, `time` or `avogadro`).
fn is_name(n: &Node2) -> bool {
    matches!(n.ty, Ty::Name(_) | Ty::Time | Ty::Avogadro)
}

/// The `<ci>` names of a tree in libSBML's order (`getListOfNodes(ASTNode_isName)`: a lambda's bound variables
/// included).
fn names(n: &Node2) -> Vec<&str> {
    let mut out = vec![];
    n.walk(&mut |x| {
        if let Ty::Name(s) = &x.ty {
            out.push(s.as_str());
        }
    });
    out
}

/// The name of a node libSBML's `ASTNode_isFunction` holds for (a call, or a built-in function by its MathML name).
fn function_name(n: &Node2) -> Option<&str> {
    match &n.ty {
        Ty::Call(s) => Some(s),
        Ty::Op(o) if !matches!(*o, "plus" | "minus" | "times" | "divide" | "power" | "lambda") && !is_logical(o) && !is_relational(o) => {
            Some(o)
        }
        _ => None,
    }
}

/// Every node of a tree for which `f` holds, depth first.
fn nodes<'n>(n: &'n Node2, f: impl Fn(&Node2) -> bool) -> Vec<&'n Node2> {
    let mut out = vec![];
    n.walk(&mut |x| {
        if f(x) {
            out.push(x)
        }
    });
    out
}

fn is_logical(o: &str) -> bool {
    matches!(o, "and" | "or" | "xor" | "not" | "implies")
}

fn is_relational(o: &str) -> bool {
    matches!(o, "eq" | "neq" | "gt" | "lt" | "geq" | "leq")
}

/// `ASTNode::isBoolean`.
fn ast_boolean(n: &Node2) -> bool {
    match &n.ty {
        Ty::True | Ty::False => true,
        Ty::Op(o) => is_logical(o) || is_relational(o),
        _ => false,
    }
}

/// libSBML's `Model::isBoolean`: a logical or relational expression, a boolean constant, a call of a function whose
/// body is boolean, or a piecewise whose values are all boolean.
fn model_boolean(d: &Doc, n: &Node2, depth: usize) -> bool {
    if ast_boolean(n) {
        return true;
    }
    match &n.ty {
        Ty::Call(name) => {
            let body = d.function(name).and_then(|f| root(&f.math)).and_then(|m| m.lambda()).and_then(|l| l.1);
            depth < 64 && body.is_some_and(|b| model_boolean(d, b, depth + 1))
        }
        Ty::Op("piecewise") => n.kids.iter().step_by(2).all(|k| model_boolean(d, k, depth)),
        _ => false,
    }
}

/// libSBML's `std::multimap<string, string>` of dependencies, iterated in key order and, within a key, in the order
/// of insertion; walking it while inserting visits the entries inserted after the current one, as the C++ loop does.
#[derive(Default)]
struct Deps {
    map: BTreeMap<(String, u64), String>,
    pairs: HashSet<(String, String)>,
    seq: u64,
}

impl Deps {
    fn insert(&mut self, a: &str, b: &str) {
        self.seq += 1;
        self.map.insert((a.to_string(), self.seq), b.to_string());
        self.pairs.insert((a.to_string(), b.to_string()));
    }
    fn contains(&self, a: &str, b: &str) -> bool {
        self.pairs.contains(&(a.to_string(), b.to_string()))
    }
    fn entries(&self) -> Vec<(String, String)> {
        self.map.iter().map(|((a, _), b)| (a.clone(), b.clone())).collect()
    }
    fn range(&self, a: &str) -> Vec<String> {
        self.map.range((a.to_string(), 0)..).take_while(|((k, _), _)| k == a).map(|(_, b)| b.clone()).collect()
    }
    /// `determineAllDependencies`: for each (x, y) and each (y, z), adds (x, z) unless present.
    fn close(&mut self) {
        let mut cur: Option<(String, u64)> = None;
        loop {
            let next = match &cur {
                None => self.map.iter().next(),
                Some(k) => self.map.range((Bound::Excluded(k.clone()), Bound::Unbounded)).next(),
            };
            let Some((key, y)) = next.map(|(k, v)| (k.clone(), v.clone())) else { break };
            let mut seq = 0;
            loop {
                let inner = self.map.range((y.clone(), seq)..).next().filter(|((k, _), _)| *k == y);
                let Some(((_, s), z)) = inner.map(|(k, v)| (k.clone(), v.clone())) else { break };
                if !self.contains(&key.0, &z) {
                    self.insert(&key.0, &z);
                }
                seq = s + 1;
            }
            cur = Some(key);
        }
    }
    /// The ids x with (x, x), in the map's order.
    fn cyclic(&self) -> Vec<String> {
        let mut out: Vec<String> = vec![];
        for (a, b) in self.entries() {
            if a == b && !out.contains(&a) {
                out.push(a);
            }
        }
        out
    }
    /// `determineCycles` of the assignment and function checks: each pair of cyclic ids, once.
    fn cycle_pairs(&self) -> Vec<(String, String)> {
        let vars = self.cyclic();
        let mut logged: Vec<(String, String)> = vec![];
        for id in &vars {
            for y in self.range(id) {
                if y != *id && vars.contains(&y) && !logged.iter().any(|(a, b)| (a == id && *b == y) || (*a == y && b == id)) {
                    logged.push((id.clone(), y));
                }
            }
        }
        logged
    }
}

/// The functions a Level 1 formula may call besides the model's components (99129's list: the functions and the
/// predefined rate laws libSBML knows, by exact name).
const L1_FUNCTIONS: &[&str] = &[
    "abs", "acos", "asin", "atan", "ceil", "cos", "exp", "floor", "log", "log10", "pow", "sqr", "sqrt", "sin", "tan",
    "mass", "uui", "uur", "uuhr", "isouur", "hilli", "hillr", "hillmr", "hillmmr", "usii", "usir", "uai", "ucii", "ucir",
    "unii", "unir", "uuci", "uucr", "umi", "umr", "uaii", "uar", "ucti", "uctr", "umai", "umar", "uhmi", "uhmr", "ualii",
    "ordubr", "ordbur", "ordbbr", "ppbr",
];

/// 99129: a Level 1 kinetic law, assignment or rate rule formula names something that is neither a compartment,
/// species, parameter (or the kinetic law's own parameter) nor a known function; or its math is a `delay` call or
/// a call named like a compartment, species or parameter.
fn level1_names(d: &Doc, log: &mut Log) {
    let Some(m) = &d.model else { return };
    if d.level != 1 {
        return;
    }
    let component = |n: &str| d.compartment(n).is_some() || d.species(n).is_some() || d.parameter(n).is_some();
    let mut one = |el: &El, math: &Option<Math>, local: &[El], what: &str| {
        let Some(f) = el.attr("formula").filter(|f| !f.is_empty()) else { return };
        let head = root(math).is_some_and(|r| match &r.ty {
            Ty::Delay | Ty::RateOf => true,
            Ty::Call(n) => component(n),
            _ => false,
        });
        let unknown = super::formula::names(f)
            .iter()
            .any(|n| !component(n) && !local.iter().any(|p| p.id() == n) && !L1_FUNCTIONS.contains(&n.as_str()));
        if head || unknown {
            log.add(99129, el.pos(), format!("The <{what}> with the formula '{f}' uses one or more undefined functions."));
        }
    };
    for r in &m.reactions {
        if let Some(k) = &r.kinetic_law {
            one(&k.el, &k.math, &k.parameters, "kineticLaw");
        }
    }
    for r in m.rules.iter().filter(|r| r.kind != RuleKind::Algebraic) {
        one(&r.el, &r.math, &[], "rule");
    }
}

pub fn check(d: &Doc, log: &mut Log) {
    level1_names(d, log);
    let Some(m) = &d.model else { return };
    let (l, v) = (d.level, d.version);
    let l2v = |min: u32| l > 2 || (l == 2 && v >= min);

    // Model
    if l > 1 && !m.species.is_empty() && m.compartments.is_empty() {
        log.add(20204, m.el.pos(), "the model has species but no compartments");
    }
    if l > 2 {
        if let Some(f) = m.el.attr("conversionFactor") {
            match d.parameter(f) {
                None => log.add(20216, m.el.pos(), format!("the conversion factor '{f}' is not a parameter")),
                Some(p) if !flag(&p.el, "constant", true) => {
                    log.add(20705, m.el.pos(), format!("the conversion factor '{f}' is not constant"))
                }
                _ => {}
            }
        }
    }

    function_definitions(d, log);
    unit_definitions(d, log);
    compartments(d, log);
    species(d, log);
    initial_assignments(d, log);
    rules(d, log);
    for c in &m.constraints {
        if l2v(2) && l > 1 {
            if let Some(r) = root(&c.math) {
                if !model_boolean(d, r, 0) {
                    log.add(21001, c.el.pos(), "a constraint's math is not boolean");
                }
            }
        }
        if (l, v) == (3, 1) && root(&c.math).is_none() {
            log.add(21007, c.el.pos(), "a constraint has no math");
        }
    }
    reactions(d, log);
    events(d, log);
    function_apply(d, log);
    assignment_cycles(d, log);
    assignment_rule_ordering(d, log);
    rate_of_cycles(d, log);
}

fn function_definitions(d: &Doc, log: &mut Log) {
    let m = d.model.as_ref().expect("model");
    let (l, v) = (d.level, d.version);
    let mut seen: Vec<&str> = vec![];
    for f in &m.function_defs {
        let math = root(&f.math);
        let lam = math.and_then(|x| x.lambda());
        let body = lam.as_ref().and_then(|x| x.1);
        let args: Vec<&str> = lam.as_ref().map(|x| x.0.clone()).unwrap_or_default();
        if l > 1 {
            if let Some(x) = math {
                let semantics = l == 2 && v < 3 && lambda_xml(f.el.node).is_some_and(|x| x.1);
                if !x.is_op("lambda") || semantics {
                    log.add(20301, f.el.pos(), format!("the math of function '{}' is not a lambda", f.el.id()));
                }
            }
        }
        // 20302 (Level 2 Versions 1-3): calls only of functions defined before (or itself)
        if l == 2 && v < 4 {
            seen.push(f.el.id());
            if let Some(b) = body {
                for c in nodes(b, |n| matches!(n.ty, Ty::Call(_))) {
                    let name = c.name().unwrap_or("");
                    if !seen.contains(&name) {
                        log.add(20302, f.el.pos(), format!("function '{}' calls '{name}', not defined before it", f.el.id()));
                    }
                }
            }
        }
        // 20304: only the arguments (time allowed in Level 2 Versions 1-2), no delay (L2V5, L3V2+), no rateOf
        if l > 1 {
            if let Some(b) = body {
                for n in nodes(b, is_name) {
                    let bound = matches!(&n.ty, Ty::Name(s) if args.contains(&s.as_str()));
                    if bound {
                        continue;
                    }
                    if matches!(n.ty, Ty::Time) && !(l > 2 || (l == 2 && v > 2)) {
                        continue;
                    }
                    log.add(20304, f.el.pos(), format!("function '{}' uses a name that is not an argument", f.el.id()));
                }
                if (l == 2 && v == 5) || (l == 3 && v > 1) {
                    for _ in nodes(b, |n| matches!(n.ty, Ty::Delay)) {
                        log.add(20304, f.el.pos(), format!("function '{}' uses delay", f.el.id()));
                    }
                }
                if (l, v) >= (3, 2) {
                    for _ in nodes(b, |n| matches!(n.ty, Ty::RateOf)) {
                        log.add(20304, f.el.pos(), format!("function '{}' uses rateOf", f.el.id()));
                    }
                }
            }
        }
        // 20305: the body returns a boolean or a number
        if l > 1 && body.is_none() && lam.is_some() && body_element(f.el.node) {
            log.add(20305, f.el.pos(), format!("the body of function '{}' returns neither a number nor a boolean", f.el.id()));
        }
        if l > 1 {
            if let Some(b) = body {
                let special = b.kids.is_empty()
                    && ((matches!(&b.ty, Ty::Name(s) if args.contains(&s.as_str()))) || (args.is_empty() && matches!(b.ty, Ty::Time)));
                let ok = special
                    || ast_boolean(b)
                    || b.is_number()
                    || matches!(b.ty, Ty::E | Ty::Pi | Ty::Avogadro | Ty::Call(_) | Ty::Delay | Ty::RateOf)
                    || matches!(b.ty, Ty::Op(o) if o != "lambda");
                if !ok {
                    log.add(20305, f.el.pos(), format!("the body of function '{}' returns neither a number nor a boolean", f.el.id()));
                }
            }
        }
        if (l, v) == (3, 1) && math.is_none() {
            log.add(20306, f.el.pos(), format!("function '{}' has no math", f.el.id()));
        }
        if l > 1 {
            if let Some(b) = body {
                if !nodes(b, |n| matches!(n.ty, Ty::Time)).is_empty() {
                    log.add(99301, f.el.pos(), format!("function '{}' uses time", f.el.id()));
                }
            }
            if lam.is_some() && body.is_none() && !body_element(f.el.node) {
                log.add(99302, f.el.pos(), format!("function '{}' has no body", f.el.id()));
            }
            if lam.is_some() && bvar_not_ci(f.el.node) {
                log.add(99304, f.el.pos(), format!("an argument of function '{}' is not a name", f.el.id()));
            }
        }
    }
    function_recursion(d, log);
}

/// The function's `<lambda>` element, and whether a `<semantics>` holds it.
fn lambda_xml<'a>(f: N<'a>) -> Option<(N<'a>, bool)> {
    let el = |n: &N| n.is_element();
    let math = f.children().find(|c| el(c) && c.tag_name().name() == "math")?;
    let mut lam = math.children().find(el)?;
    let semantics = lam.tag_name().name() == "semantics";
    if semantics {
        lam = lam.children().find(el)?;
    }
    (lam.tag_name().name() == "lambda").then_some((lam, semantics))
}

/// A `<bvar>` of the function's lambda holding something other than a `<ci>`.
fn bvar_not_ci(f: N) -> bool {
    let Some((lam, _)) = lambda_xml(f) else { return false };
    lam.children()
        .filter(|c| c.is_element() && c.tag_name().name() == "bvar")
        .any(|b| b.children().find(|c| c.is_element()).is_some_and(|c| c.tag_name().name() != "ci"))
}

/// The lambda has a body element (one the math reader may not have read, such as an empty `<apply/>`, which
/// libSBML reads as a node of unknown type).
fn body_element(f: N) -> bool {
    lambda_xml(f).is_some_and(|(lam, _)| lam.children().any(|c| c.is_element() && c.tag_name().name() != "bvar"))
}

/// 20303, libSBML's `FunctionDefinitionRecursion`.
fn function_recursion(d: &Doc, log: &mut Log) {
    let m = d.model.as_ref().expect("model");
    let mut deps = Deps::default();
    for f in &m.function_defs {
        if let Some(x) = root(&f.math) {
            for c in nodes(x, |n| function_name(n).is_some()) {
                let name = function_name(c).unwrap_or("");
                if d.function(name).is_some() {
                    deps.insert(f.el.id(), name);
                }
            }
        }
    }
    let at = |id: &str| m.function_defs.iter().find(|f| f.el.id() == id).map(|f| f.el.pos());
    for (a, b) in deps.entries() {
        if a == b {
            if let Some(p) = at(&a) {
                log.add(20303, p, format!("function '{a}' calls itself"));
            }
        }
    }
    deps.close();
    for (a, b) in deps.cycle_pairs() {
        if let Some(p) = at(&a) {
            log.add(20303, p, format!("functions '{a}' and '{b}' call each other"));
        }
    }
}

fn unit_definitions(d: &Doc, log: &mut Log) {
    let m = d.model.as_ref().expect("model");
    let (l, v) = (d.level, d.version);
    let old = l == 1 || (l == 2 && v == 1);
    for u in &m.unit_defs {
        let id = u.el.id();
        let at = u.el.pos();
        let n = u.units.len();
        let kind0 = u.units.first().and_then(|x| x.attr("kind")).and_then(canonical_kind);
        let one_dimless = n == 1 && kind0 == Some("dimensionless");
        let is = |w| unit_def_is(d, &u.units, w);
        let litre = |k: Option<&str>| k == Some("litre") || (l == 1 && k == Some("liter"));
        let metre = |k: Option<&str>| k == Some("metre") || (l == 1 && k == Some("meter"));
        let exponent = || u.units[0].attr("exponent").and_then(double).unwrap_or(1.0) as i64;
        if is_unit_kind(id, l, v) {
            log.add(20401, at, format!("the unit definition '{id}' redefines a unit kind"));
        }
        for (name, rule) in [("substance", 20402), ("length", 20403), ("area", 20404), ("time", 20405)] {
            if id == name && !(is(name) || (!old && one_dimless)) {
                log.add(rule, at, format!("the redefinition of '{name}' is not a variant of {name}"));
            }
        }
        if id == "volume" {
            let ok = if l == 1 || (l == 2 && v < 4) {
                if n == 1 {
                    match (l, v) {
                        (1, _) => litre(kind0),
                        (2, 1) => litre(kind0) || metre(kind0),
                        _ => litre(kind0) || metre(kind0) || one_dimless,
                    }
                } else {
                    match (l, v) {
                        (1, _) => false,
                        (2, 1) => is("volume"),
                        _ => one_dimless || is("volume"),
                    }
                }
            } else {
                one_dimless || is("volume")
            };
            if !ok {
                log.add(20406, at, "the redefinition of 'volume' is not a variant of volume");
            }
            if (l == 1 || (l == 2 && v < 4)) && n == 1 && litre(kind0) && exponent() != 1 {
                log.add(20407, at, "the redefinition of 'volume' in litres has an exponent other than 1");
            }
            if l == 2 && v < 4 && n == 1 && metre(kind0) && exponent() != 3 {
                log.add(20408, at, "the redefinition of 'volume' in metres has an exponent other than 3");
            }
        }
        for x in &u.units {
            let k = x.attr("kind").and_then(canonical_kind);
            if k != Some("Celsius") && !is_unit_kind(k.unwrap_or("(Invalid UnitKind)"), l, v) {
                log.add(20410, at, format!("a unit of '{id}' has a kind that is not a base unit"));
                break;
            }
        }
        if l2v(d, 2) && u.units.iter().any(|x| x.attr("offset").and_then(double).unwrap_or(0.0) != 0.0) {
            log.add(20411, at, format!("a unit of '{id}' has an offset"));
        }
        if l2v(d, 2) {
            for x in &u.units {
                if x.attr("kind").and_then(canonical_kind) == Some("Celsius") {
                    log.add(20412, x.pos(), "a unit is Celsius");
                }
            }
        }
    }
    if l2v(d, 2) {
        let celsius = |e: &El| e.attr("units").and_then(canonical_kind) == Some("Celsius");
        for p in &m.parameters {
            if celsius(&p.el) {
                log.add(20412, p.el.pos(), format!("parameter '{}' is in Celsius", p.el.id()));
            }
        }
        if l == 2 {
            for r in &m.reactions {
                for p in r.kinetic_law.iter().flat_map(|k| &k.parameters) {
                    if celsius(p) {
                        log.add(20412, p.pos(), format!("parameter '{}' is in Celsius", p.id()));
                    }
                }
            }
        }
    }
}

/// Level 2 Version `min`+ or Level 3.
fn l2v(d: &Doc, min: u32) -> bool {
    d.level > 2 || (d.level == 2 && d.version >= min)
}

fn compartments(d: &Doc, log: &mut Log) {
    let m = d.model.as_ref().expect("model");
    let l = d.level;
    for c in &m.compartments {
        let at = c.el.pos();
        let id = c.el.id();
        let zero = if l == 2 { d.dims_uint(c) == 0 } else { d.dims(c) == 0.0 };
        if l > 1 && zero {
            if c.el.has("size") {
                log.add(20501, at, format!("the zero-dimensional compartment '{id}' has a size"));
            }
            if c.el.has("units") {
                log.add(20502, at, format!("the zero-dimensional compartment '{id}' has units"));
            }
            if !flag(&c.el, "constant", true) {
                log.add(20503, at, format!("the zero-dimensional compartment '{id}' is not constant"));
            }
        }
        if let Some(o) = c.el.attr("outside") {
            match d.compartment(o) {
                None => log.add(20504, at, format!("the outside '{o}' of compartment '{id}' is not a compartment")),
                Some(oc) => {
                    if l > 1 && d.dims_uint(c) == 0 && d.dims_uint(oc) != 0 {
                        log.add(20506, at, format!("the zero-dimensional compartment '{id}' is inside one that is not"));
                    }
                }
            }
        }
        if l2v(d, 2) && l > 1 {
            if let Some(t) = c.el.attr("compartmentType") {
                if !m.compartment_types.iter().any(|x| x.id == Some(t)) {
                    log.add(20510, at, format!("the compartment type '{t}' of '{id}' is not defined"));
                }
            }
        }
    }
    // 20505, libSBML's `CompartmentOutsideCycles`
    let mut cycles: Vec<Vec<&str>> = vec![];
    for c0 in &m.compartments {
        let mut visited: Vec<&str> = vec![];
        let mut c = Some(c0);
        while let Some(x) = c {
            let id = x.el.id();
            if cycles.iter().any(|cy| cy.contains(&id)) {
                break;
            }
            if let Some(i) = visited.iter().position(|v| *v == id) {
                let cycle = visited[i..].to_vec();
                cycles.push(cycle);
                log.add(20505, x.el.pos(), format!("compartment '{id}' is outside itself"));
                break;
            }
            visited.push(id);
            c = x.el.attr("outside").and_then(|o| d.compartment(o));
        }
    }
}

fn species(d: &Doc, log: &mut Log) {
    let m = d.model.as_ref().expect("model");
    let (l, v) = (d.level, d.version);
    for s in &m.species {
        let at = s.el.pos();
        let id = s.el.id();
        let comp = s.el.attr("compartment").and_then(|c| d.compartment(c));
        let dims = comp.map(|c| d.dims_uint(c));
        if let Some(c) = s.el.attr("compartment") {
            if comp.is_none() {
                log.add(20601, at, format!("the compartment '{c}' of species '{id}' is not a compartment"));
            }
        }
        let ssu = s.el.attr("spatialSizeUnits");
        if l == 2 && v < 3 {
            if flag(&s.el, "hasOnlySubstanceUnits", false) && ssu.is_some() {
                log.add(20602, at, format!("species '{id}' has only substance units and spatial size units"));
            }
            if dims == Some(0) && ssu.is_some() {
                log.add(20603, at, format!("species '{id}' in a zero-dimensional compartment has spatial size units"));
            }
            if let (Some(u), Some(dd)) = (ssu, dims) {
                let defn = d.unit_def(u);
                let var = |w| defn.is_some_and(|x| unit_def_is(d, &x.units, w));
                let dl = v == 2 && (u == "dimensionless" || var("dimensionless"));
                let (rule, ok) = match dd {
                    1 => (20605, u == "length" || u == "metre" || var("length") || dl),
                    2 => (20606, u == "area" || var("area") || dl),
                    3 => (20607, u == "volume" || u == "litre" || var("volume") || dl),
                    _ => (0, true),
                };
                if !ok {
                    log.add(rule, at, format!("the spatial size units '{u}' of species '{id}' do not fit its compartment"));
                }
            }
        }
        if l > 1 && dims == Some(0) && s.el.has("initialConcentration") {
            log.add(20604, at, format!("species '{id}' in a zero-dimensional compartment has an initial concentration"));
        }
        if l > 1 && s.el.has("initialAmount") && s.el.has("initialConcentration") {
            log.add(20609, at, format!("species '{id}' has both an initial amount and concentration"));
        }
        if l2v(d, 2) && l > 1 {
            if let Some(t) = s.el.attr("speciesType") {
                if !m.species_types.iter().any(|x| x.id == Some(t)) {
                    log.add(20612, at, format!("the species type '{t}' of '{id}' is not defined"));
                }
            }
        }
        if l < 3 && !s.el.has("compartment") {
            log.add(20614, at, format!("species '{id}' has no compartment"));
        }
        if l2v(d, 3) && l > 1 && ssu.is_some() {
            log.add(20615, at, format!("species '{id}' has spatial size units"));
        }
        if l > 2 {
            if let Some(f) = s.el.attr("conversionFactor") {
                match d.parameter(f) {
                    None => log.add(20617, at, format!("the conversion factor '{f}' of species '{id}' is not a parameter")),
                    Some(p) if !flag(&p.el, "constant", true) => {
                        log.add(20705, at, format!("the conversion factor '{f}' of species '{id}' is not constant"))
                    }
                    _ => {}
                }
            }
        }
    }
    // 20610, libSBML's `SpeciesReactionOrRule`
    let ruled: Vec<&str> = m.rules.iter().filter(|r| r.kind != RuleKind::Algebraic).filter_map(|r| r.variable).collect();
    for s in &m.species {
        let id = s.el.id();
        if !flag(&s.el, "boundaryCondition", false) && ruled.contains(&id) {
            for r in &m.reactions {
                for x in r.reactants.iter().chain(&r.products) {
                    if x.species == Some(id) {
                        log.add(20610, s.el.pos(), format!("species '{id}' is set by a rule and changed by reaction '{}'", r.el.id()));
                    }
                }
            }
        }
    }
    // 20613, libSBML's `UniqueSpeciesTypesInCompartment` (Level 2 Versions 2-5)
    if l == 2 && v > 1 {
        for c in &m.compartments {
            let mut types: Vec<&str> = vec![];
            for s in m.species.iter().filter(|s| s.el.attr("compartment").unwrap_or("") == c.el.id()) {
                if let Some(t) = s.el.attr("speciesType") {
                    if types.contains(&t) {
                        log.add(20613, s.el.pos(), format!("compartment '{}' has two species of type '{t}'", c.el.id()));
                    } else {
                        types.push(t);
                    }
                }
            }
        }
    }
}

/// libSBML's `Model::getSpeciesReference(id)`: the first reactant or product (reaction by reaction) whose id or
/// species is `id`.
fn model_sref<'d>(d: &'d Doc, id: &str) -> Option<&'d SpeciesRef<'d>> {
    d.model.as_ref()?.reactions.iter().find_map(|r| sref(&r.reactants, id).or_else(|| sref(&r.products, id)))
}

/// `ListOfSpeciesReferences::get(id)`: the first whose id or species is `id`.
fn sref<'s, 'a>(list: &'s [SpeciesRef<'a>], id: &str) -> Option<&'s SpeciesRef<'a>> {
    list.iter().find(|s| s.el.id == Some(id) || s.species == Some(id))
}

/// A variable that exists (compartment, species, parameter and in Level 3 a species reference)
fn variable_exists(d: &Doc, id: &str, srefs: bool) -> bool {
    d.compartment(id).is_some() || d.species(id).is_some() || d.parameter(id).is_some() || (srefs && model_sref(d, id).is_some())
}

/// For 20903, 20904 and 21212: `None` if `id` is none of the variables, else whether it may change.
fn variable_not_constant(d: &Doc, id: &str, srefs: bool) -> Option<bool> {
    let c = d.compartment(id);
    let s = d.species(id);
    let p = d.parameter(id);
    let r = if srefs { model_sref(d, id) } else { None };
    if c.is_none() && s.is_none() && p.is_none() && r.is_none() {
        return None;
    }
    Some(
        c.is_some_and(|x| !flag(&x.el, "constant", true))
            || s.is_some_and(|x| !flag(&x.el, "constant", false))
            || p.is_some_and(|x| !flag(&x.el, "constant", true))
            || r.is_some_and(|x| !flag(&x.el, "constant", false)),
    )
}

fn initial_assignments(d: &Doc, log: &mut Log) {
    let m = d.model.as_ref().expect("model");
    let (l, v) = (d.level, d.version);
    let mut symbols: HashSet<&str> = HashSet::new();
    for ia in &m.initial_assignments {
        let at = ia.el.pos();
        let sym = ia.el.attr("symbol");
        if let Some(s) = sym {
            if !variable_exists(d, s, l != 2) {
                log.add(20801, at, format!("the symbol '{s}' of an initial assignment is not a variable"));
            }
            if !symbols.insert(s) {
                log.add(20802, at, format!("a second initial assignment sets '{s}'"));
            }
            if (l, v) == (2, 5) && d.compartment(s).is_some_and(|c| d.dims_uint(c) == 0) {
                log.add(20806, at, format!("an initial assignment sets the zero-dimensional compartment '{s}'"));
            }
        }
        if (l, v) == (3, 1) && root(&ia.math).is_none() {
            log.add(20804, at, "an initial assignment has no math");
        }
        // 20803, libSBML's `UniqueVarsInInitialAssignmentsAndRules`: per initial assignment, its symbol and the
        // assignment rules' variables
        let mut seen: HashSet<&str> = HashSet::new();
        if let Some(s) = sym {
            seen.insert(s);
        }
        for r in m.rules.iter().filter(|r| r.kind == RuleKind::Assignment) {
            let var = r.variable.unwrap_or("");
            if !seen.insert(var) {
                log.add(20803, r.el.pos(), format!("'{var}' is set by an initial assignment and an assignment rule"));
            }
        }
    }
}

fn rules(d: &Doc, log: &mut Log) {
    let m = d.model.as_ref().expect("model");
    let (l, v) = (d.level, d.version);
    for r in &m.rules {
        let at = r.el.pos();
        if let Some(var) = r.variable {
            let (exists, constant) = match r.kind {
                RuleKind::Assignment => (20901, 20903),
                RuleKind::Rate => (20902, 20904),
                RuleKind::Algebraic => (0, 0),
            };
            if exists != 0 {
                if !variable_exists(d, var, l > 2) {
                    log.add(exists, at, format!("the variable '{var}' of a rule is not a variable"));
                }
                if l > 1 && variable_not_constant(d, var, l > 2) == Some(false) {
                    log.add(constant, at, format!("a rule sets the constant '{var}'"));
                }
                if (l, v) == (2, 5) && d.compartment(var).is_some_and(|c| d.dims_uint(c) == 0) {
                    log.add(20911, at, format!("a rule sets the zero-dimensional compartment '{var}'"));
                }
            }
        }
        if (l, v) == (3, 1) && root(&r.math).is_none() {
            log.add(20907, at, "a rule has no math");
        }
    }
}

fn reactions(d: &Doc, log: &mut Log) {
    let m = d.model.as_ref().expect("model");
    let (l, v) = (d.level, d.version);
    for r in &m.reactions {
        let at = r.el.pos();
        let rid = r.el.id();
        if r.reactants.is_empty() && r.products.is_empty() {
            log.add(21101, at, format!("reaction '{rid}' has no reactants or products"));
        }
        if l > 2 {
            if let Some(c) = r.el.attr("compartment") {
                if d.compartment(c).is_none() {
                    log.add(21107, at, format!("the compartment '{c}' of reaction '{rid}' is not a compartment"));
                }
            }
        }
        // 21152 (Level 3 Version 2: a fast reaction) never fires on a read document: libSBML reads `fast` in Level 3
        // Version 1 only, and refuses the attribute in Version 2 while reading (21110)
        // libSBML applies its species reference constraints to modifiers too (each but 21111 excludes them)
        for s in r.reactants.iter().chain(&r.products).chain(&r.modifiers) {
            let sp = s.species.unwrap_or("");
            match d.species(sp) {
                None => log.add(21111, s.el.pos(), format!("the species '{sp}' of a reference in '{rid}' is not a species")),
                Some(_) if s.modifier => {}
                Some(x) => {
                    if l > 1 && flag(&x.el, "constant", false) && !flag(&x.el, "boundaryCondition", false) {
                        log.add(20611, s.el.pos(), format!("the constant non-boundary species '{sp}' takes part in '{rid}'"));
                    }
                }
            }
            if l > 1 && !s.modifier {
                if let Some(sm) = &s.stoichiometry_math {
                    if s.el.has("stoichiometry") {
                        log.add(21113, s.el.pos(), format!("a reference in '{rid}' has stoichiometry and stoichiometryMath"));
                    }
                    if l == 2 && root(&sm.math).is_none() {
                        log.add(99131, s.el.pos(), format!("the stoichiometryMath of a reference in '{rid}' has no math"));
                    }
                }
            }
        }
        if let Some(k) = &r.kinetic_law {
            if l > 1 && !k.parameters.is_empty() && k.parameters.iter().any(|p| !flag(p, "constant", true)) {
                log.add(21124, k.el.pos(), format!("a parameter of the kinetic law of '{rid}' is not constant"));
            }
            if l2v(d, 2) && l > 1 {
                if k.el.has("substanceUnits") {
                    log.add(21125, k.el.pos(), format!("the kinetic law of '{rid}' has substance units"));
                }
                if k.el.has("timeUnits") {
                    log.add(21126, k.el.pos(), format!("the kinetic law of '{rid}' has time units"));
                }
            }
            if l > 1 && !(l == 3 && v != 1) && root(&k.math).is_none() {
                log.add(21130, k.el.pos(), format!("the kinetic law of '{rid}' has no math"));
            }
            if l > 2 {
                for p in &k.parameters {
                    let Some(id) = p.id else { continue };
                    let hit = [&r.reactants, &r.products, &r.modifiers]
                        .iter()
                        .any(|list| sref(list, id).is_some_and(|s| s.species == Some(id)));
                    if hit {
                        log.add(21173, p.pos(), format!("the local parameter '{id}' of '{rid}' has the id of one of its species"));
                    }
                }
            }
        }
        reaction_vars(d, r, log);
    }
}

/// 21121 (`KineticLawVars`) and 21131 (`StoichiometryMathVars`): the species a reaction's math uses are its
/// reactants, products or modifiers.
fn reaction_vars(d: &Doc, r: &Reaction, log: &mut Log) {
    let listed: Vec<&str> = r.reactants.iter().chain(&r.products).chain(&r.modifiers).map(|s| s.species.unwrap_or("")).collect();
    if let Some(k) = &r.kinetic_law {
        if let Some(x) = root(&k.math) {
            for name in names(x) {
                if k.parameters.iter().any(|p| p.id == Some(name)) {
                    continue;
                }
                if d.species(name).is_some() && !listed.contains(&name) {
                    log.add(21121, r.el.pos(), format!("the kinetic law of '{}' uses species '{name}', not in the reaction", r.el.id()));
                }
            }
        }
    }
    if d.level > 1 {
        for s in r.reactants.iter().chain(&r.products) {
            if let Some(x) = s.stoichiometry_math.as_ref().and_then(|sm| root(&sm.math)) {
                for name in names(x) {
                    if d.species(name).is_some() && !listed.contains(&name) {
                        log.add(21131, r.el.pos(), format!("a stoichiometryMath in '{}' uses species '{name}', not in the reaction", r.el.id()));
                    }
                }
            }
        }
    }
}

fn events(d: &Doc, log: &mut Log) {
    let m = d.model.as_ref().expect("model");
    let (l, v) = (d.level, d.version);
    for e in &m.events {
        let at = e.el.pos();
        if !(l == 3 && v != 1) && e.trigger.is_none() {
            log.add(21201, at, "an event has no trigger");
        }
        if let Some(t) = &e.trigger {
            if let Some(x) = root(&t.math) {
                if !model_boolean(d, x, 0) {
                    log.add(21202, t.el.pos(), "a trigger is not boolean");
                }
            } else if (l, v) == (3, 1) {
                log.add(21209, t.el.pos(), "a trigger has no math");
            }
        }
        if l < 3 && e.assignments.is_empty() {
            log.add(21203, at, "an event has no event assignments");
        }
        if let Some(u) = e.el.attr("timeUnits") {
            if l == 2 && v < 3 {
                let defn = d.unit_def(u);
                let var = |w| defn.is_some_and(|x| unit_def_is(d, &x.units, w));
                let ok = u == "time" || u == "second" || var("time") || (v == 2 && (u == "dimensionless" || var("dimensionless")));
                if !ok {
                    log.add(21204, at, format!("the time units '{u}' of an event are not a variant of time"));
                }
            }
            // (99206, timeUnits from Level 2 Version 3 on, is never logged from a document: libSBML reads the
            // attribute only before Level 2 Version 3 and refuses it while reading after, 10103 / 21225)
        }
        if l2v(d, 4) && l > 1 && !flag(&e.el, "useValuesFromTriggerTime", true) && e.delay.is_none() {
            log.add(21206, at, "an event uses values from its execution time but has no delay");
        }
        if l == 3 && e.delay.is_some() && !e.el.has("useValuesFromTriggerTime") {
            log.add(21207, at, "an event with a delay has no useValuesFromTriggerTime");
        }
        if (l, v) == (3, 1) {
            if let Some(x) = &e.delay {
                if root(&x.math).is_none() {
                    log.add(21210, x.el.pos(), "a delay has no math");
                }
            }
            if let Some(x) = &e.priority {
                if root(&x.math).is_none() {
                    log.add(21231, x.el.pos(), "a priority has no math");
                }
            }
        }
        for a in &e.assignments {
            let ap = a.el.pos();
            if let Some(var) = a.el.attr("variable") {
                if !variable_exists(d, var, l != 2) {
                    log.add(21211, ap, format!("the variable '{var}' of an event assignment is not a variable"));
                }
                if variable_not_constant(d, var, true) == Some(false) {
                    log.add(21212, ap, format!("an event assignment sets the constant '{var}'"));
                }
            }
            if (l, v) == (3, 1) && root(&a.math).is_none() {
                log.add(21213, ap, "an event assignment has no math");
            }
        }
    }
}

/// 10214, libSBML's `FunctionApplyMathCheck` in the general checks: every call names a function definition.
fn function_apply(d: &Doc, log: &mut Log) {
    if d.level == 1 {
        return;
    }
    let m = d.model.as_ref().expect("model");
    fn walk(d: &Doc, n: &Node2, at: (u32, u32), log: &mut Log) {
        if let Ty::Call(name) = &n.ty {
            if d.function(name).is_none() {
                log.add(10214, at, format!("'{name}' is called but is not a function definition"));
            }
            return;
        }
        for k in &n.kids {
            walk(d, k, at, log);
        }
    }
    let go = |math: &Option<Math>, at: (u32, u32), log: &mut Log| {
        if let Some(x) = root(math) {
            walk(d, x, at, log);
        }
    };
    for r in &m.rules {
        go(&r.math, r.el.pos(), log);
    }
    for r in &m.reactions {
        if let Some(k) = &r.kinetic_law {
            go(&k.math, k.el.pos(), log);
        }
        for s in r.products.iter().chain(&r.reactants) {
            if let Some(sm) = &s.stoichiometry_math {
                go(&sm.math, s.el.pos(), log);
            }
        }
    }
    for e in &m.events {
        for x in [&e.trigger, &e.delay, &e.priority].into_iter().flatten() {
            go(&x.math, e.el.pos(), log);
        }
        for a in &e.assignments {
            go(&a.math, a.el.pos(), log);
        }
    }
    for x in m.initial_assignments.iter().chain(&m.constraints) {
        go(&x.math, x.el.pos(), log);
    }
    if l2v(d, 4) {
        for f in &m.function_defs {
            go(&f.math, f.el.pos(), log);
        }
    }
}

/// 20906, libSBML's `AssignmentCycles`: initial assignments, kinetic laws and assignment rules that depend on
/// themselves (directly or through each other), and an initial assignment or assignment rule of a compartment's size
/// that uses the concentration of a species in it (sbmlteam/libsbml#483: the implicit dependency of a concentration
/// on its compartment's size).
fn assignment_cycles(d: &Doc, log: &mut Log) {
    let (l, v) = (d.level, d.version);
    if l == 1 || (l == 2 && v == 1) {
        return;
    }
    let m = d.model.as_ref().expect("model");
    let reaction = |id: &str| m.reactions.iter().find(|r| r.el.id == Some(id));
    let rule = |id: &str| m.rules.iter().find(|r| r.variable == Some(id));
    let ia = |id: &str| m.initial_assignments.iter().find(|x| x.el.attr("symbol") == Some(id));
    let counts = |name: &str| reaction(name).is_some() || rule(name).is_some_and(|r| r.kind == RuleKind::Assignment) || ia(name).is_some();
    let mut deps = Deps::default();
    for x in &m.initial_assignments {
        if let Some(t) = root(&x.math) {
            let this = x.el.attr("symbol").unwrap_or("");
            for name in names(t) {
                if counts(name) {
                    deps.insert(this, name);
                }
            }
        }
    }
    for r in &m.reactions {
        let Some(k) = &r.kinetic_law else { continue };
        if let Some(t) = root(&k.math) {
            for name in names(t) {
                if k.parameters.iter().any(|p| p.id == Some(name)) {
                    continue;
                }
                if counts(name) {
                    deps.insert(r.el.id(), name);
                }
            }
        }
    }
    for r in m.rules.iter().filter(|r| r.kind == RuleKind::Assignment) {
        if let Some(t) = root(&r.math) {
            let this = r.variable.unwrap_or("");
            for name in names(t) {
                if counts(name) {
                    deps.insert(this, name);
                }
            }
        }
    }
    let object = |id: &str| {
        ia(id).map(|x| x.el.pos()).or_else(|| reaction(id).map(|x| x.el.pos())).or_else(|| rule(id).map(|x| x.el.pos()))
    };
    for (a, b) in deps.entries() {
        if a == b {
            if let Some(p) = object(&a) {
                log.add(20906, p, format!("the math of '{a}' refers to '{a}'"));
            }
        }
    }
    deps.close();
    for (a, b) in deps.cycle_pairs() {
        let other = ia(&b).is_some() || reaction(&b).is_some() || rule(&b).is_some();
        if let (Some(p), true) = (object(&a), other) {
            log.add(20906, p, format!("the math of '{a}' and of '{b}' depend on each other"));
        }
    }
    // the implicit reference of a concentration to its compartment's size
    let mut refs: Vec<(&str, &str)> = vec![];
    let sized = |id: &str| d.compartment(id).is_some_and(|c| d.dims_uint(c) > 0);
    let assigned = m
        .initial_assignments
        .iter()
        .map(|x| (x.el.attr("symbol").unwrap_or(""), &x.math))
        .chain(m.rules.iter().filter(|r| r.kind == RuleKind::Assignment).map(|r| (r.variable.unwrap_or(""), &r.math)));
    for (id, math) in assigned {
        let Some(t) = root(math) else { continue };
        if sized(id) {
            for name in names(t) {
                if !name.is_empty() && !refs.contains(&(id, name)) {
                    refs.push((id, name));
                }
            }
        }
    }
    for c in &m.compartments {
        let cid = c.el.id();
        for (_, name) in refs.iter().filter(|(a, _)| *a == cid) {
            let Some(s) = d.species(name) else { continue };
            if s.el.attr("compartment") != Some(cid) {
                continue;
            }
            let hosu = flag(&s.el, "hasOnlySubstanceUnits", false);
            if !hosu || (!s.el.has("initialAmount") && s.el.has("initialConcentration")) {
                let p = ia(cid).map(|x| x.el.pos()).or_else(|| rule(cid).map(|x| x.el.pos()));
                if let Some(p) = p {
                    log.add(20906, p, format!("the size of '{cid}' depends on the concentration of '{name}' in it"));
                }
            }
        }
    }
}

/// 99106 (Level 1, Level 2 Version 1), libSBML's `AssignmentRuleOrdering`: an assignment rule uses its own variable
/// or one assigned by a later rule. (As in libSBML, the later rule's position among the assignment rules is compared
/// with this rule's among all rules.)
fn assignment_rule_ordering(d: &Doc, log: &mut Log) {
    let m = d.model.as_ref().expect("model");
    let vars: Vec<&str> = m.rules.iter().filter(|r| r.kind == RuleKind::Assignment).map(|r| r.variable.unwrap_or("")).collect();
    for (n, r) in m.rules.iter().enumerate() {
        if r.kind != RuleKind::Assignment {
            continue;
        }
        let Some(t) = root(&r.math) else { continue };
        let var = r.variable.unwrap_or("");
        let ns = names(t);
        for name in &ns {
            if *name == var {
                log.add(99106, r.el.pos(), format!("the rule for '{var}' uses '{var}'"));
            }
        }
        for name in &ns {
            if let Some(i) = vars.iter().position(|x| x == name) {
                if i > n {
                    log.add(99106, r.el.pos(), format!("the rule for '{var}' uses '{name}', assigned by a later rule"));
                }
            }
        }
    }
}

/// 20912 (Level 3 Version 2+), libSBML's `RateOfCycles`: `rateOf` of a variable whose rate depends on the expression
/// using it.
fn rate_of_cycles(d: &Doc, log: &mut Log) {
    if d.level < 3 || (d.level == 3 && d.version == 1) {
        return;
    }
    let m = d.model.as_ref().expect("model");
    let rule = |id: &str| m.rules.iter().find(|r| r.variable == Some(id));
    let rate_rule = |id: &str| rule(id).is_some_and(|r| r.kind == RuleKind::Rate);
    let by_reaction =
        |id: &str| d.species(id).is_some() && m.reactions.iter().any(|r| sref(&r.reactants, id).is_some() || sref(&r.products, id).is_some());
    let rate_ofs = |t: &Node2| -> Vec<String> {
        nodes(t, |n| matches!(n.ty, Ty::RateOf)).iter().filter_map(|n| n.kids.first()).map(|k| k.name().unwrap_or("").to_string()).collect()
    };
    let has_rate_of = |t: &Node2| !nodes(t, |n| matches!(n.ty, Ty::RateOf)).is_empty();
    let edge = |id: &str| {
        if let Some(r) = d.assignment_rule(id) {
            root(&r.math).is_some_and(has_rate_of)
        } else if let Some(x) = d.initial_assignment(id) {
            root(&x.math).is_some_and(has_rate_of)
        } else {
            false
        }
    };
    let mut deps = Deps::default();
    for r in &m.rules {
        let Some(t) = root(&r.math) else { continue };
        let this = r.variable.unwrap_or("");
        match r.kind {
            RuleKind::Rate | RuleKind::Assignment => {
                for name in rate_ofs(t) {
                    if rate_rule(&name) || by_reaction(&name) {
                        deps.insert(this, &name);
                    }
                }
                if r.kind == RuleKind::Rate {
                    for name in names(t) {
                        if edge(name) {
                            deps.insert(this, name);
                        }
                    }
                }
            }
            RuleKind::Algebraic => {}
        }
    }
    for x in &m.initial_assignments {
        let Some(t) = root(&x.math) else { continue };
        for name in rate_ofs(t) {
            if rate_rule(&name) || by_reaction(&name) {
                deps.insert(x.el.attr("symbol").unwrap_or(""), &name);
            }
        }
    }
    for r in &m.reactions {
        let Some(k) = &r.kinetic_law else { continue };
        let Some(t) = root(&k.math) else { continue };
        let local = |n: &str| k.parameters.iter().any(|p| p.id == Some(n));
        let add = |deps: &mut Deps, name: &str| {
            for s in r.reactants.iter().chain(&r.products) {
                deps.insert(s.species.unwrap_or(""), name);
            }
        };
        for name in rate_ofs(t) {
            if local(&name) {
                continue;
            }
            if rate_rule(&name) || by_reaction(&name) {
                add(&mut deps, &name);
            }
        }
        for name in names(t) {
            if !local(name) && edge(name) {
                add(&mut deps, name);
            }
        }
    }
    let object = |id: &str| {
        d.species(id)
            .map(|s| s.el.pos())
            .or_else(|| rule(id).map(|r| r.el.pos()))
            .or_else(|| d.initial_assignment(id).map(|x| x.el.pos()))
    };
    for (a, b) in deps.entries() {
        if a == b {
            let p = if d.species(&a).is_some() {
                d.species(&a).filter(|_| !m.reactions.is_empty()).map(|s| s.el.pos())
            } else {
                rule(&a).map(|r| r.el.pos())
            };
            if let Some(p) = p {
                log.add(20912, p, format!("the rate of '{a}' depends on rateOf('{a}')"));
            }
        }
    }
    deps.close();
    let mut cycles: Vec<Vec<String>> = vec![];
    for id in deps.cyclic() {
        let mut c = vec![id.clone()];
        c.extend(deps.range(&id).into_iter().filter(|y| *y != id));
        let same = |a: &Vec<String>, b: &Vec<String>| a.len() == b.len() && a.iter().all(|x| b.contains(x));
        if c.len() > 1 && !cycles.iter().any(|x| same(&c, x)) {
            if let Some(p) = object(&c[0]) {
                log.add(20912, p, format!("'{}' is in a rateOf cycle", c[0]));
            }
            cycles.push(c);
        }
    }
}

