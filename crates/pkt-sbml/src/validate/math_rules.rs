//! The MathML consistency rules (libSBML's MathML consistency validator: 10208-10225 but 10220, which is raised
//! while reading), as libSBML 5.22 applies them.
//!
//! Each rule walks every math of the model in libSBML's order (`MathMLBase::check_`: rules; per reaction its kinetic
//! law, then the products' and the reactants' stoichiometry math; per event its trigger, delay, priority and event
//! assignments; initial assignments; constraints; then function definitions, which only 10214 checks) and logs at
//! the element that holds the math (the event for a trigger, delay or priority; the species reference for a
//! stoichiometry math). A rule keeps its own state over the model as libSBML's does: the bodies of the functions it
//! has followed into from a call (each body is checked once, at its first call, with that call's arguments put in
//! for the bound variables when the body is a logical operator or a piecewise) and the "returns a number" answers
//! per function. The rules follow libSBML's code where it is narrower than the specification text (for example
//! 10209 looks only at the direct arguments of a logical operator, 10218 does not look inside the arguments of a
//! function call); each such place is commented.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::super::doc::{boolean, Doc, RuleKind, N};
use super::super::units::is_unit_kind;
use super::super::Log;
use super::{Node2, Ty};

/// What holds a math (the part of libSBML's type code the rules look at).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    KineticLaw,
    Rule,
    InitialAssignment,
    EventAssignment,
    SpeciesRef,
    Event,
    Constraint,
    FunctionDef,
}

/// The element a finding is logged at.
#[derive(Clone, Copy)]
struct Sb<'a> {
    node: N<'a>,
    kind: Kind,
}

/// One rule's walk over the model: libSBML's `MathMLBase` state.
struct Cx<'d, 'a> {
    d: &'d Doc<'a>,
    /// Ids of every kinetic law's local parameters (all reactions).
    local: HashSet<&'a str>,
    /// Ids of the reactants and products (`Model::getSpeciesReference`).
    srefs: HashSet<&'a str>,
    /// The reaction whose kinetic law is being checked.
    kl: usize,
    /// Whether the event math being checked is a trigger.
    trigger: bool,
    /// Functions whose body was checked from a call.
    checked: HashSet<String>,
    /// Bodies being checked (a recursive function would recurse without end in libSBML; general rules report it
    /// first).
    open: HashSet<String>,
    /// Per function: whether its body returns a number.
    numeric: HashMap<String, bool>,
    /// The equation matching of the model (10224, 10225), once computed; `None` inside: libSBML fails on it.
    matching: Option<Option<BTreeMap<String, Vec<String>>>>,
    found: Vec<((u32, u32), String)>,
}

type Check = for<'d, 'a, 'n> fn(&mut Cx<'d, 'a>, &'n Node2, Sb<'a>);

impl<'d, 'a> Cx<'d, 'a> {
    fn lv(&self) -> (u32, u32) {
        (self.d.level, self.d.version)
    }
    fn l3v2(&self) -> bool {
        self.d.level == 3 && self.d.version > 1
    }
    fn log(&mut self, sb: Sb<'a>, what: &str) {
        let el = sb.node.tag_name().name();
        let id = match sb.kind {
            Kind::InitialAssignment | Kind::EventAssignment | Kind::Rule => None,
            _ => sb.node.attribute("id").or(if self.d.level == 1 { sb.node.attribute("name") } else { None }),
        };
        let who = match id {
            Some(i) => format!("<{el}> with id '{i}'"),
            None => format!("<{el}>"),
        };
        self.found.push((super::super::doc::pos(sb.node), format!("The math of the {who} {what}.")));
    }
}

// ---- libSBML's ASTNode predicates on the tree ----

/// `isName`: `<ci>`, the time and avogadro csymbols.
fn is_name(n: &Node2) -> bool {
    matches!(n.ty, Ty::Name(_) | Ty::Time | Ty::Avogadro) && n.kids.is_empty()
}
/// `AST_NAME`: a `<ci>`.
fn ci(n: &Node2) -> Option<&str> {
    match &n.ty {
        Ty::Name(s) => Some(s),
        _ => None,
    }
}
fn is_logical(n: &Node2) -> bool {
    matches!(n.op(), Some("and" | "or" | "xor" | "not" | "implies"))
}
fn is_relational(n: &Node2) -> bool {
    matches!(n.op(), Some("eq" | "neq" | "gt" | "lt" | "geq" | "leq"))
}
fn is_boolean(n: &Node2) -> bool {
    is_logical(n) || is_relational(n) || matches!(n.ty, Ty::True | Ty::False)
}
/// `isOperator`: plus, minus, times, divide (`<power/>` is a function in libSBML's reading).
fn is_operator(n: &Node2) -> bool {
    matches!(n.op(), Some("plus" | "minus" | "times" | "divide"))
}
/// `isFunction`: user functions, the built-in functions from abs to tanh (delay and piecewise included), and the
/// Level 3 Version 2 functions (max, min, quotient, rateOf, rem, implies).
fn is_function(n: &Node2) -> bool {
    match &n.ty {
        Ty::Call(_) | Ty::Delay | Ty::RateOf | Ty::Unknown(_) => true,
        Ty::Op(o) => !matches!(
            *o,
            "plus" | "minus" | "times" | "divide" | "and" | "or" | "xor" | "not" | "eq" | "neq" | "gt" | "lt" | "geq"
                | "leq" | "lambda"
        ),
        _ => false,
    }
}
fn is_piecewise(n: &Node2) -> bool {
    n.is_op("piecewise")
}
fn call(n: &Node2) -> Option<&str> {
    match &n.ty {
        Ty::Call(s) => Some(s),
        _ => None,
    }
}

/// A function definition's lambda (libSBML's `getBody`/`getArgument`): its bound variable names and its body.
fn lambda<'x>(d: &'x Doc, name: &str) -> Option<(Vec<&'x str>, Option<&'x Node2>)> {
    let root = d.function(name)?.math.as_ref()?.root.as_ref()?;
    if !root.is_op("lambda") {
        return Some((vec![], None));
    }
    let nb = root.kids.iter().filter(|k| k.bvar).count();
    let nc = root.kids.len();
    let body = if nc > 0 && nb < nc { root.kids.last() } else { None };
    // getArgument(n) is the lambda's n-th child (assumed to be a bound variable)
    let args = root.kids.iter().take(nb).map(|k| ci(k).unwrap_or("")).collect();
    Some((args, body))
}

/// libSBML's `replaceArgument`: each name equal to `bvar` is replaced by a copy of `arg` (a replaced node is not
/// looked into again).
fn replace_argument(n: &mut Node2, bvar: &str, arg: &Node2) {
    if n.kids.is_empty() && ci(n) == Some(bvar) {
        *n = arg.clone();
        return;
    }
    for k in n.kids.iter_mut() {
        if k.kids.is_empty() && ci(k) == Some(bvar) {
            *k = arg.clone();
        } else {
            replace_argument(k, bvar, arg);
        }
    }
}

fn children<'d, 'a>(c: &mut Cx<'d, 'a>, f: Check, n: &Node2, sb: Sb<'a>) {
    for k in &n.kids {
        f(c, k, sb);
    }
}

/// `MathMLBase::checkFunction`: the first call of a function checks its body (with this call's arguments in place
/// of the bound variables if the body is a logical operator or a piecewise), then the call's arguments; a function
/// without a definition (or a body) is not looked into, nor are its arguments.
fn check_function<'d, 'a>(c: &mut Cx<'d, 'a>, f: Check, n: &Node2, sb: Sb<'a>) {
    let name = call(n).unwrap_or("");
    if c.checked.contains(name) || c.open.contains(name) {
        children(c, f, n, sb);
        return;
    }
    let d = c.d;
    let Some((args, Some(body))) = lambda(d, name) else { return };
    let mut b = body.clone();
    if is_logical(&b) || is_piecewise(&b) {
        for (i, a) in args.iter().enumerate() {
            if let Some(k) = n.kids.get(i) {
                replace_argument(&mut b, a, k);
            }
        }
    }
    c.open.insert(name.to_string());
    f(c, &b, sb);
    c.open.remove(name);
    c.checked.insert(name.to_string());
    children(c, f, n, sb);
}

/// `MathMLBase::returnsNumeric`.
fn returns_numeric(c: &mut Cx, n: &Node2) -> bool {
    if n.kids.is_empty() {
        if n.is_number() || is_name(n) || matches!(n.ty, Ty::E | Ty::Pi) {
            return true;
        }
        if call(n).is_some() {
            return numeric_function(c, n);
        }
        return matches!(n.op(), Some("plus" | "times" | "piecewise"));
    }
    if is_operator(n) || is_function(n) {
        if call(n).is_some() {
            return numeric_function(c, n);
        }
        if is_piecewise(n) {
            return returns_numeric(c, &n.kids[0]);
        }
        // every argument is evaluated (no short cut), as libSBML counts them
        let mut all = true;
        for k in &n.kids {
            all &= returns_numeric(c, k);
        }
        return all;
    }
    false
}

/// `MathMLBase::checkNumericFunction`: the body returns a number and (unless it is a piecewise) so do the
/// arguments; a call of an unknown function counts as numeric (another rule reports it).
fn numeric_function(c: &mut Cx, n: &Node2) -> bool {
    let name = call(n).unwrap_or("").to_string();
    let d = c.d;
    let Some((_, Some(body))) = lambda(d, &name) else { return true };
    let v = match c.numeric.get(&name) {
        Some(&v) => v,
        None => {
            if !c.open.insert(name.clone()) {
                return true;
            }
            let v = returns_numeric(c, body);
            c.open.remove(&name);
            c.numeric.insert(name, v);
            v
        }
    };
    if !v || is_piecewise(body) {
        return v;
    }
    let mut all = true;
    for k in &n.kids {
        all &= returns_numeric(c, k);
    }
    all
}

/// `ASTNode::returnsBoolean`: only a node given the model (the root of a document math, or a piece's condition)
/// follows a call into the function's body; deeper nodes have no model and a call there is not Boolean.
fn returns_boolean(d: &Doc, n: &Node2, model: bool) -> bool {
    if is_boolean(n) {
        return true;
    }
    if let Some(name) = call(n) {
        if !model {
            return false;
        }
        return match lambda(d, name) {
            Some((_, Some(body))) => returns_boolean(d, body, false),
            _ => false,
        };
    }
    if is_piecewise(n) {
        return n.kids.iter().step_by(2).all(|k| returns_boolean(d, k, false));
    }
    false
}

// ---- model lookups (libSBML's Model getters) ----

fn local_param(c: &Cx, name: &str) -> bool {
    let Some(m) = &c.d.model else { return false };
    m.reactions.get(c.kl).and_then(|r| r.kinetic_law.as_ref()).is_some_and(|k| k.parameters.iter().any(|p| p.id == Some(name)))
}
fn reaction(d: &Doc, name: &str) -> bool {
    d.kind(name) == Some(super::super::doc::Kind::Reaction)
}
/// `Model::getSpeciesReference`: a reactant or product (not a modifier) with this id.
fn species_ref(c: &Cx, name: &str) -> bool {
    c.srefs.contains(name)
}
fn known(d: &Doc, name: &str) -> bool {
    d.compartment(name).is_some() || d.species(name).is_some() || d.parameter(name).is_some()
}

// ---- the rules ----

/// 10208: a lambda outside a function definition.
fn lambda_math<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    if n.is_op("lambda") {
        c.log(sb, "uses a lambda function");
    } else {
        children(c, lambda_math, n, sb);
    }
}

/// 10209: the arguments of and, or, xor, not are Boolean. As libSBML: only the operator's direct arguments are
/// looked at (an argument that is a function call is checked as a call), not deeper; `implies` is not checked.
fn logical_args<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    if c.l3v2() {
        return;
    }
    if matches!(n.op(), Some("and" | "or" | "xor" | "not")) {
        for k in &n.kids {
            if call(k).is_some() {
                logical_args(c, k, sb);
            } else if !is_boolean(k) {
                c.log(sb, "uses an argument to a logical operator that is not Boolean");
            }
        }
    } else if call(n).is_some() {
        check_function(c, logical_args, n, sb);
    } else {
        children(c, logical_args, n, sb);
    }
}

const NUMERIC_OPS: &[&str] = &[
    "plus", "minus", "times", "divide", "power", "root", "abs", "exp", "ln", "log", "ceiling", "floor", "factorial",
    "cos", "cot", "csc", "sec", "sin", "tan", "cosh", "coth", "csch", "sech", "sinh", "tanh", "arccosh", "arccoth",
    "arccsch", "arcsech", "arcsinh", "arctanh", "arccos", "arccot", "arccsc", "arcsec", "arcsin", "arctan",
];

/// 10210: the arguments of the numeric operators are numeric (one finding per argument that is not; as libSBML,
/// the arguments themselves are not looked into further).
fn numeric_args<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    if c.l3v2() {
        return;
    }
    if n.op().is_some_and(|o| NUMERIC_OPS.contains(&o)) {
        for k in &n.kids {
            if !returns_numeric(c, k) {
                c.log(sb, "uses an argument to an operator that expects a numeric value");
            }
        }
    } else if call(n).is_some() {
        check_function(c, numeric_args, n, sb);
    } else {
        children(c, numeric_args, n, sb);
    }
}

/// 10211: the two arguments of eq and neq have the same type (not looked into further).
fn equality_args<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    if c.l3v2() {
        return;
    }
    if matches!(n.op(), Some("eq" | "neq")) {
        if n.kids.len() == 2 {
            let (l, r) = (&n.kids[0], &n.kids[1]);
            if (returns_numeric(c, l) && !returns_numeric(c, r)) || (is_boolean(l) && !is_boolean(r)) {
                c.log(sb, "uses arguments of different types in an equality");
            }
        }
    } else if call(n).is_some() {
        check_function(c, equality_args, n, sb);
    } else {
        children(c, equality_args, n, sb);
    }
}

/// 10212: the values of a piecewise have the type of its first value (not looked into further).
fn piecewise_values<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    if is_piecewise(n) {
        let Some(first) = n.kids.first() else { return };
        for k in n.kids.iter().step_by(2) {
            if (returns_numeric(c, k) && !returns_numeric(c, first)) || (is_boolean(k) && !is_boolean(first)) {
                c.log(sb, "uses a piecewise whose values are not all of the same type");
            }
        }
    } else if call(n).is_some() {
        check_function(c, piecewise_values, n, sb);
    } else {
        children(c, piecewise_values, n, sb);
    }
}

/// 10213: the condition of each piece is Boolean (not looked into further).
fn piece_boolean<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    if c.l3v2() {
        return;
    }
    if is_piecewise(n) {
        let pieces = n.kids.len() - n.kids.len() % 2;
        for i in (1..pieces).step_by(2) {
            if !returns_boolean(c.d, &n.kids[i], true) {
                c.log(sb, "uses a piece whose condition is not Boolean");
            }
        }
    } else if call(n).is_some() {
        check_function(c, piece_boolean, n, sb);
    } else {
        children(c, piece_boolean, n, sb);
    }
}

/// 10214: a function call names a function definition (the call's arguments are not looked into). libSBML's
/// general consistency validator has the same check; both report it (in Level 2 Version 1, where it is a warning
/// and the general checks do not stop, a document has it twice).
fn function_apply<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    if let Some(name) = call(n) {
        if c.d.function(name).is_none() {
            c.log(sb, &format!("uses '{name}', which is not the id of a function definition, as a function"));
        }
    } else {
        children(c, function_apply, n, sb);
    }
}

/// 10214 on a function definition's own math: Level 2 Version 4 and later.
fn function_apply_fd<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    let (l, v) = c.lv();
    if l > 2 || (l == 2 && v > 3) {
        function_apply(c, n, sb);
    }
}

/// 10215: a `<ci>` names a compartment, species, parameter, reaction (not in L2V1) or species reference (Level 3),
/// or in a kinetic law one of its local parameters. Any local parameter's id is left to 10216.
fn ci_element<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    let Some(name) = ci(n) else {
        children(c, ci_element, n, sb);
        return;
    };
    if c.local.contains(name) {
        return;
    }
    let (l, v) = c.lv();
    let d = c.d;
    let found = known(d, name) || (!(l == 2 && v == 1) && reaction(d, name)) || (l > 2 && species_ref(c, name));
    if !found && !(sb.kind == Kind::KineticLaw && local_param(c, name)) {
        let what = if l == 2 && v == 1 {
            "species/compartment/parameter"
        } else if l < 3 {
            "species/compartment/parameter/reaction"
        } else {
            "species/compartment/parameter/reaction/speciesReference"
        };
        c.log(sb, &format!("uses '{name}' that is not the id of a {what}"));
    }
}

/// 10216: a local parameter's id is used only in its own kinetic law.
fn local_parameter<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    let Some(name) = ci(n) else {
        children(c, local_parameter, n, sb);
        return;
    };
    let (l, v) = c.lv();
    let d = c.d;
    if known(d, name) || reaction(d, name) {
        return;
    }
    if (l >= 3 || (l == 2 && v == 5)) && species_ref(c, name) {
        return;
    }
    let local = c.local.contains(name);
    let bad = if sb.kind == Kind::KineticLaw { !local_param(c, name) && local } else { local };
    if bad {
        c.log(sb, &format!("uses '{name}' that is the id of a local parameter"));
    }
}

/// 10217: the math of a kinetic law, rule, initial assignment, event assignment, stoichiometry math, delay or
/// priority returns a number (the whole math only; a lambda is left to 10208).
fn numeric_return<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    if n.is_op("lambda") {
        return;
    }
    let check = match sb.kind {
        Kind::KineticLaw | Kind::InitialAssignment | Kind::Rule | Kind::EventAssignment | Kind::SpeciesRef => true,
        Kind::Event => !c.trigger,
        _ => false,
    };
    if check && !returns_numeric(c, n) {
        c.log(sb, "does not return a numeric result");
    }
}

/// 10218: operators have the number of arguments they take. As libSBML: the arguments of a function call, of a
/// piecewise and of a unary operator with the wrong count are not looked into; in Level 2 Versions 1-3 a call's
/// argument count is checked against its function's lambda here (10219 from Level 2 Version 4).
fn number_args<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    let k = n.kids.len();
    let bad = |c: &mut Cx<'d, 'a>| c.log(sb, "uses an operator with the wrong number of arguments");
    match &n.ty {
        Ty::RateOf => unary(c, n, sb),
        Ty::Delay => {
            if k != 2 {
                bad(c);
            }
            children(c, number_args, n, sb);
        }
        Ty::Call(name) => {
            let (l, v) = c.lv();
            if l < 3 && v < 4 {
                if let Some(root) = c.d.function(name).and_then(|f| f.math.as_ref()).and_then(|m| m.root.as_ref()) {
                    if k + 1 != root.kids.len() {
                        bad(c);
                    }
                }
            }
        }
        Ty::Op(o) => match *o {
            "abs" | "arccos" | "arccosh" | "arccot" | "arccoth" | "arccsc" | "arccsch" | "arcsec" | "arcsech" | "arcsin"
            | "arcsinh" | "arctan" | "arctanh" | "ceiling" | "cos" | "cosh" | "cot" | "coth" | "csc" | "csch" | "exp"
            | "factorial" | "floor" | "ln" | "sec" | "sech" | "sin" | "sinh" | "tan" | "tanh" | "not" => unary(c, n, sb),
            "divide" | "power" | "neq" | "log" => {
                if k != 2 {
                    bad(c);
                }
                children(c, number_args, n, sb);
            }
            "eq" | "geq" | "gt" | "leq" | "lt" => {
                if k < 2 {
                    bad(c);
                }
                children(c, number_args, n, sb);
            }
            "piecewise" => {
                if k == 0 {
                    bad(c);
                }
            }
            "root" | "minus" => {
                if !(1..=2).contains(&k) {
                    bad(c);
                }
                children(c, number_args, n, sb);
            }
            _ => children(c, number_args, n, sb),
        },
        _ => children(c, number_args, n, sb),
    }
}

fn unary<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    if n.kids.len() != 1 {
        c.log(sb, "uses an operator with the wrong number of arguments");
    } else {
        number_args(c, &n.kids[0], sb);
    }
}

/// 10219: a call has as many arguments as its function's lambda has bound variables (Level 2 Version 4 and later;
/// the call's arguments are not looked into).
fn function_args<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    let Some(name) = call(n) else {
        children(c, function_args, n, sb);
        return;
    };
    let (l, v) = c.lv();
    if l > 2 || (l == 2 && v > 3) {
        if let Some((args, _)) = lambda(c.d, name) {
            if n.kids.len() != args.len() {
                c.log(sb, &format!("calls '{name}' with the wrong number of arguments"));
            }
        }
    }
}

/// 10221: a `<cn>`'s units are a base unit or a unit definition (into function bodies from their first call).
fn cn_units<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    if n.is_number() {
        if let Some(u) = n.units.as_deref().filter(|u| !u.is_empty()) {
            let (l, v) = c.lv();
            if !is_unit_kind(u, l, v) && c.d.unit_def(u).is_none() {
                c.log(sb, &format!("contains a <cn> element with an unknown unit definition: '{u}'"));
            }
        }
    } else if call(n).is_some() {
        check_function(c, cn_units, n, sb);
    } else {
        children(c, cn_units, n, sb);
    }
}

/// 10222 (Level 2 Version 5): a `<ci>` does not name a compartment of 0 spatial dimensions.
fn not_0d<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    if c.lv() != (2, 5) {
        return;
    }
    let Some(name) = ci(n) else {
        children(c, not_0d, n, sb);
        return;
    };
    let d = c.d;
    if d.compartment(name).is_some_and(|x| d.dims_uint(x) == 0) {
        c.log(sb, &format!("uses '{name}' that is the id of a 0D compartment"));
    }
}

/// 10223 (Level 3 Version 2+): the argument of rateOf is a `<ci>` naming a compartment, species, parameter or
/// species reference (or a local parameter of the kinetic law).
fn rate_of_target<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    if c.d.level != 3 || c.d.version < 2 {
        return;
    }
    if n.ty != Ty::RateOf {
        children(c, rate_of_target, n, sb);
        return;
    }
    if n.kids.len() != 1 {
        return;
    }
    let Some(name) = ci(&n.kids[0]) else {
        c.log(sb, "contains an argument to rateOf that is not a <ci> element");
        return;
    };
    let d = c.d;
    if !(known(d, name) || species_ref(c, name)) && !(sb.kind == Kind::KineticLaw && local_param(c, name)) {
        c.log(sb, &format!("uses '{name}' in rateOf that is not the id of a species/compartment/parameter/speciesReference"));
    }
}

/// 10224 (Level 3 Version 2+): the argument of rateOf is not set by an assignment rule nor matched to an algebraic
/// rule (libSBML's equation matching).
fn rate_of_assignment<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    if c.d.level != 3 || c.d.version < 2 {
        return;
    }
    if n.ty != Ty::RateOf {
        children(c, rate_of_assignment, n, sb);
        return;
    }
    let Some(name) = n.kids.first().and_then(ci) else { return };
    if c.d.assignment_rule(name).is_some() {
        c.log(sb, &format!("uses '{name}' in rateOf that is also the variable of an assignmentRule"));
    } else {
        for _ in algebraic_matches(c, name) {
            c.log(sb, &format!("uses '{name}' in rateOf that is also assigned via an algebraicRule"));
        }
    }
}

/// 10225 (Level 3 Version 2+): a species (not of substance units only) in rateOf is not in a compartment set by an
/// assignment rule or matched to an algebraic rule.
fn rate_of_compartment<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    if c.d.level != 3 || c.d.version < 2 {
        return;
    }
    if n.ty != Ty::RateOf {
        children(c, rate_of_compartment, n, sb);
        return;
    }
    let Some(name) = n.kids.first().and_then(ci) else { return };
    let d = c.d;
    let Some(s) = d.species(name) else { return };
    if s.el.attr("hasOnlySubstanceUnits").and_then(boolean).unwrap_or(false) {
        return;
    }
    let comp = s.el.attr("compartment").unwrap_or("");
    if d.assignment_rule(comp).is_some() {
        c.log(sb, &format!("uses the species '{name}' whose compartment is the variable of an assignmentRule"));
    } else {
        for _ in algebraic_matches(c, comp) {
            c.log(sb, &format!("uses the species '{name}' whose compartment is assigned via an algebraicRule"));
        }
    }
}

/// The algebraic rules (`rule_<index>`) the equation matching pairs `var` with (at most one).
fn algebraic_matches(c: &mut Cx, var: &str) -> Vec<usize> {
    let d = c.d;
    let Some(m) = &d.model else { return vec![] };
    if !m.rules.iter().any(|r| r.kind == RuleKind::Algebraic) {
        return vec![];
    }
    let matching = c.matching.get_or_insert_with(|| equation_matching(d));
    let Some(mm) = matching else { return vec![] };
    let got = mm.get(var);
    m.rules
        .iter()
        .enumerate()
        .filter(|(i, r)| r.kind == RuleKind::Algebraic && got.is_some_and(|g| g.len() == 1 && g[0] == format!("rule_{i}")))
        .map(|(i, _)| i)
        .collect()
}

// ---- libSBML's EquationMatching (OverDeterminedCheck.cpp), as libSBML computes it ----

fn attr_bool(n: N, k: &str, dflt: bool) -> bool {
    n.attribute(k).and_then(boolean).unwrap_or(dflt)
}

/// The variable -> equations map of libSBML's bipartite matching, with libSBML's greedy start and its layered
/// augmenting search (ids compared as libSBML compares them); `None` where libSBML's code would fail (an empty
/// list read at position 0) or not end.
fn equation_matching(d: &Doc) -> Option<BTreeMap<String, Vec<String>>> {
    let m = d.model.as_ref()?;
    let l3 = d.level == 3;
    let l2 = d.level == 2;
    let species_eq = |id: &str| {
        d.species(id).is_some_and(|s| !attr_bool(s.el.node, "boundaryCondition", false) && !attr_bool(s.el.node, "constant", false))
    };
    let kl_reactions: Vec<usize> = (0..m.reactions.len()).filter(|&i| m.reactions[i].kinetic_law.is_some()).collect();
    // equation vertices
    let mut eqs: Vec<String> = vec![];
    for &i in &kl_reactions {
        let r = &m.reactions[i];
        for s in r.reactants.iter().chain(&r.products) {
            let id = s.species.unwrap_or("");
            d.species(id)?;
            if species_eq(id) && !eqs.iter().any(|e| e == id) {
                eqs.push(id.to_string());
            }
        }
    }
    for i in 0..m.rules.len() {
        eqs.push(format!("rule_{i}"));
    }
    for &i in &kl_reactions {
        eqs.push(format!("KL_{i}"));
    }
    // variable vertices
    let mut vars: Vec<String> = vec![];
    for x in &m.compartments {
        if !attr_bool(x.el.node, "constant", l2) {
            vars.push(x.el.id().to_string());
        }
    }
    for x in &m.species {
        if !attr_bool(x.el.node, "constant", false) {
            vars.push(x.el.id().to_string());
        }
    }
    for x in &m.parameters {
        if !attr_bool(x.el.node, "constant", l2) {
            vars.push(x.el.id().to_string());
        }
    }
    for r in &m.reactions {
        if r.kinetic_law.is_some() {
            vars.push(r.el.id().to_string());
        }
        if l3 {
            for s in r.reactants.iter().chain(&r.products) {
                if !attr_bool(s.el.node, "constant", false) {
                    vars.push(s.el.id().to_string());
                }
            }
        }
    }
    let has = |l: &[String], x: &str| l.iter().any(|y| y == x);
    // edges
    let mut graph: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut added: Vec<String> = vec![];
    let mut count = 0usize;
    for &i in &kl_reactions {
        let r = &m.reactions[i];
        for s in r.reactants.iter().chain(&r.products) {
            let id = s.species.unwrap_or("");
            if has(&eqs, id) && has(&vars, id) && !has(&added, id) {
                graph.insert(eqs.get(count)?.clone(), vec![id.to_string()]);
                added.push(id.to_string());
                count += 1;
            }
        }
    }
    let names = |root: Option<&Node2>, out: &mut Vec<String>| {
        if let Some(r) = root {
            r.walk(&mut |n| {
                if let Some(s) = ci(n) {
                    if has(&vars, s) {
                        out.push(s.to_string());
                    }
                }
            });
        }
    };
    for r in &m.rules {
        let mut joined = vec![];
        if r.kind != RuleKind::Algebraic {
            if let Some(v) = r.variable.filter(|v| has(&vars, v)) {
                joined.push(v.to_string());
            }
        }
        names(r.math.as_ref().and_then(|x| x.root.as_ref()), &mut joined);
        graph.insert(eqs.get(count)?.clone(), joined);
        count += 1;
    }
    for &i in &kl_reactions {
        let r = &m.reactions[i];
        let mut joined = vec![];
        if has(&vars, r.el.id()) {
            joined.push(r.el.id().to_string());
        }
        names(r.kinetic_law.as_ref().and_then(|k| k.math.as_ref()).and_then(|x| x.root.as_ref()), &mut joined);
        graph.insert(eqs.get(count)?.clone(), joined);
        count += 1;
    }
    Matcher::run(eqs, graph)
}

struct Matcher {
    graph: BTreeMap<String, Vec<String>>,
    matching: BTreeMap<String, Vec<String>>,
    var_neigh: BTreeMap<String, Vec<String>>,
    eqn_neigh: BTreeMap<String, Vec<String>>,
    visited: Vec<String>,
    revisited: BTreeMap<String, Vec<String>>,
    budget: usize,
}

const UNMATCHED: &str = "unmatched";

impl Matcher {
    fn run(eqs: Vec<String>, graph: BTreeMap<String, Vec<String>>) -> Option<BTreeMap<String, Vec<String>>> {
        let mut s = Matcher {
            graph,
            matching: BTreeMap::new(),
            var_neigh: BTreeMap::new(),
            eqn_neigh: BTreeMap::new(),
            visited: vec![],
            revisited: BTreeMap::new(),
            budget: 1_000_000,
        };
        // greedy start
        for e in &eqs {
            let g = s.graph.entry(e.clone()).or_default().clone();
            if let Some(v) = g.into_iter().find(|v| !s.matching.contains_key(v)) {
                s.matching.insert(v, vec![e.clone()]);
            }
        }
        let mut layer: Vec<String> = vec![];
        let mut maximal = 1;
        while maximal == 1 {
            s.tick()?;
            let mut unmatch: Vec<String> = vec![];
            s.var_neigh.clear();
            // the equations in the matching (libSBML then compares variables against this list)
            let in_matching: Vec<String> = s.matching.values().map(|l| l.first().cloned()).collect::<Option<_>>()?;
            for e in &eqs {
                if !in_matching.contains(e) {
                    s.eqn_neigh.insert(e.clone(), vec![UNMATCHED.into()]);
                    layer.push(e.clone());
                }
            }
            while !layer.is_empty() && unmatch.is_empty() {
                s.tick()?;
                let mut new_layer: BTreeMap<String, Vec<String>> = BTreeMap::new();
                let seen: Vec<String> = s.var_neigh.keys().cloned().collect();
                for e in &layer {
                    let g = s.graph.entry(e.clone()).or_default().clone();
                    for v in g {
                        if !seen.contains(&v) {
                            new_layer.entry(v).or_default().push(e.clone());
                        }
                    }
                }
                layer.clear();
                let mut temp: Vec<String> = vec![];
                for (v, l) in new_layer {
                    s.var_neigh.insert(v.clone(), l);
                    if in_matching.contains(&v) {
                        let e0 = s.matching.entry(v.clone()).or_default().first().cloned()?;
                        layer.push(e0.clone());
                        temp.push(v);
                        s.eqn_neigh.insert(e0, temp.clone());
                    } else {
                        unmatch.push(v);
                    }
                }
            }
            if unmatch.is_empty() {
                maximal = 0;
            } else {
                for u in &unmatch {
                    maximal = s.recurse(u)?;
                    if maximal == 2 {
                        // libSBML then reads the first equation matched to `u`, which fails if there is none
                        s.matching.get(u).and_then(|l| l.first())?;
                        break;
                    }
                }
            }
        }
        Some(s.matching)
    }

    fn tick(&mut self) -> Option<()> {
        self.budget = self.budget.checked_sub(1)?;
        Some(())
    }

    fn recurse(&mut self, v: &str) -> Option<u32> {
        self.tick()?;
        let mut rec = 0;
        let eqn_keys: Vec<String> = self.eqn_neigh.keys().cloned().collect();
        let Some(l) = self.var_neigh.remove(v) else { return Some(0) };
        for e in &l {
            if !eqn_keys.contains(e) {
                continue;
            }
            let pu = self.eqn_neigh.remove(e).unwrap_or_default();
            if pu.is_empty() {
                break;
            }
            if pu.len() == 1 && pu[0] == UNMATCHED {
                let mut repeat = false;
                if !self.visited.iter().any(|x| x == v) {
                    self.visited.push(v.to_string());
                    self.revisited.insert(v.to_string(), l.clone());
                } else {
                    let mut prev = self.revisited.get(v).cloned().unwrap_or_default();
                    for x in &l {
                        if prev.contains(x) {
                            repeat = true;
                        } else {
                            prev.push(x.clone());
                        }
                        if repeat {
                            break;
                        }
                    }
                }
                if repeat {
                    return Some(2);
                }
                self.matching.insert(v.to_string(), l.clone());
                rec = 1;
            } else if self.recurse(&pu[0])? != 0 {
                self.matching.insert(v.to_string(), l.clone());
                rec = 1;
            }
        }
        Some(rec)
    }
}

// ---- the walk over the model ----

/// One rule over every math of the model (`MathMLBase::check_`); `fd` checks the function definitions' math.
fn run(d: &Doc, log: &mut Log, id: u32, f: Check, fd: Option<Check>) {
    let Some(m) = &d.model else { return };
    if d.level == 1 {
        return;
    }
    let mut c = Cx {
        d,
        local: HashSet::new(),
        srefs: HashSet::new(),
        kl: 0,
        trigger: false,
        checked: HashSet::new(),
        open: HashSet::new(),
        numeric: HashMap::new(),
        matching: None,
        found: vec![],
    };
    for r in &m.reactions {
        if let Some(k) = &r.kinetic_law {
            c.local.extend(k.parameters.iter().map(|p| p.id()));
        }
        c.srefs.extend(r.reactants.iter().chain(&r.products).filter_map(|s| s.el.id));
    }
    fn root(x: &Option<super::Math>) -> Option<&Node2> {
        x.as_ref().and_then(|m| m.root.as_ref())
    }
    for r in &m.rules {
        if let Some(n) = root(&r.math) {
            f(&mut c, n, Sb { node: r.el.node, kind: Kind::Rule });
        }
    }
    for (i, r) in m.reactions.iter().enumerate() {
        if let Some(k) = &r.kinetic_law {
            if let Some(n) = root(&k.math) {
                c.kl = i;
                f(&mut c, n, Sb { node: k.el.node, kind: Kind::KineticLaw });
            }
        }
        for s in r.products.iter().chain(&r.reactants) {
            if let Some(n) = s.stoichiometry_math.as_ref().and_then(|w| root(&w.math)) {
                f(&mut c, n, Sb { node: s.el.node, kind: Kind::SpeciesRef });
            }
        }
    }
    for e in &m.events {
        c.trigger = false;
        let ev = Sb { node: e.el.node, kind: Kind::Event };
        if let Some(n) = e.trigger.as_ref().and_then(|w| root(&w.math)) {
            c.trigger = true;
            f(&mut c, n, ev);
        }
        for w in [&e.delay, &e.priority] {
            if let Some(n) = w.as_ref().and_then(|w| root(&w.math)) {
                c.trigger = false;
                f(&mut c, n, ev);
            }
        }
        for a in &e.assignments {
            if let Some(n) = root(&a.math) {
                f(&mut c, n, Sb { node: a.el.node, kind: Kind::EventAssignment });
            }
        }
    }
    for a in &m.initial_assignments {
        if let Some(n) = root(&a.math) {
            f(&mut c, n, Sb { node: a.el.node, kind: Kind::InitialAssignment });
        }
    }
    for a in &m.constraints {
        if let Some(n) = root(&a.math) {
            f(&mut c, n, Sb { node: a.el.node, kind: Kind::Constraint });
        }
    }
    if let Some(g) = fd {
        for x in &m.function_defs {
            if let Some(n) = root(&x.math) {
                g(&mut c, n, Sb { node: x.el.node, kind: Kind::FunctionDef });
            }
        }
    }
    for (pos, msg) in c.found {
        log.add(id, pos, msg);
    }
}

/// 10218 from libSBML's l3v2extendedmath package validator: max and min take any number of arguments, quotient, rem
/// and implies two, rateOf one, which is a `<ci>`. Every node is looked into (function bodies are not).
fn em_number_args<'d, 'a>(c: &mut Cx<'d, 'a>, n: &Node2, sb: Sb<'a>) {
    let k = n.kids.len();
    let bad = match &n.ty {
        Ty::RateOf => k != 1 || ci(&n.kids[0]).is_none(),
        Ty::Op("quotient" | "rem" | "implies") => k != 2,
        _ => false,
    };
    if bad {
        c.log(sb, "has an inappropriate number of arguments");
    }
    children(c, em_number_args, n, sb);
}

/// The URI of libSBML's l3v2extendedmath package (Level 3 Version 1).
const L3V2EM: &str = "http://www.sbml.org/sbml/level3/version1/l3v2extendedmath/version1";

/// The MathML checks of libSBML's l3v2extendedmath package validator, which runs after the core checks whatever they
/// found (libSBML's `SBMLDocument::checkConsistency` calls each document plugin). libSBML attaches one plugin per
/// namespace declaration on `<sbml>` of the Level 3 Version 2 core URI or the package's URI (a document that also
/// declares `xmlns:sbml` for the core gets two), and each plugin validates the document once.
pub fn check_packages(d: &Doc, log: &mut Log) {
    if d.level != 3 {
        return;
    }
    let core = super::super::doc::core_ns(3, 2).unwrap_or("");
    let plugins = d.sbml.namespaces().filter(|ns| ns.uri() == core || ns.uri() == L3V2EM).count();
    for _ in 0..plugins {
        run(d, log, 10218, em_number_args, None);
    }
}

/// The MathML consistency checks, in libSBML's order (by rule id, each over the whole model).
pub fn check(d: &Doc, log: &mut Log) {
    run(d, log, 10208, lambda_math, None);
    run(d, log, 10209, logical_args, None);
    run(d, log, 10210, numeric_args, None);
    run(d, log, 10211, equality_args, None);
    run(d, log, 10212, piecewise_values, None);
    run(d, log, 10213, piece_boolean, None);
    run(d, log, 10214, function_apply, Some(function_apply_fd));
    run(d, log, 10215, ci_element, None);
    run(d, log, 10216, local_parameter, None);
    run(d, log, 10217, numeric_return, None);
    run(d, log, 10218, number_args, None);
    run(d, log, 10219, function_args, None);
    run(d, log, 10221, cn_units, None);
    run(d, log, 10222, not_0d, None);
    run(d, log, 10223, rate_of_target, None);
    run(d, log, 10224, rate_of_assignment, None);
    run(d, log, 10225, rate_of_compartment, None);
}

#[cfg(test)]
mod tests {
    use crate::validate::{validate, Options};

    fn l2v4(m: &str) -> String {
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?><sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4"><model id="m"><listOfCompartments><compartment id="c" size="1"/></listOfCompartments><listOfParameters><parameter id="p" value="1" constant="false"/><parameter id="k" value="1"/></listOfParameters><listOfRules><assignmentRule variable="p"><math xmlns="http://www.w3.org/1998/Math/MathML">{m}</math></assignmentRule></listOfRules></model></sbml>"#
        )
    }

    fn ids(m: &str) -> Vec<u32> {
        validate(&l2v4(m), &Options::default()).into_iter().map(|i| i.id).filter(|i| (10200..10300).contains(i)).collect()
    }

    /// `<apply><apply><times/>a b</apply></apply>` is read as libSBML reads it (the inner product), so it is numeric.
    #[test]
    fn apply_of_apply_is_the_inner_apply() {
        assert!(ids("<apply><apply><times/><ci>k</ci><ci>k</ci></apply></apply>").is_empty());
        // the outer arguments join the inner node: times(times(k, k), true) has a Boolean argument
        assert_eq!(ids("<apply><apply><times/><ci>k</ci><ci>k</ci></apply><true/></apply>"), vec![10210, 10217]);
    }

    /// 10209 looks only at a logical operator's direct arguments (libSBML), not at deeper ones.
    #[test]
    fn logical_args_are_direct_only() {
        let m = "<piecewise><piece><cn>1</cn><apply><and/><apply><gt/><apply><and/><cn>1</cn><true/></apply><cn>0</cn></apply><true/></apply></piece><otherwise><cn>0</cn></otherwise></piecewise>";
        assert!(!ids(m).contains(&10209));
    }
}
