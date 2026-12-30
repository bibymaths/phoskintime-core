//! Expressions: libsbml's abstract syntax tree as far as the format needs it ([`Ast`], read from MathML by
//! `mathml` and from PEtab formulas by `l3`), and its translation into the format's JSON trees ([`walk`], the
//! Python exporter's `Expr._walk`), with the helpers of `sbml_import.py` (`_flat`, `_substitute`, `symbols`,
//! `time_breakpoints`, `check_expr`, `validate`).

use std::collections::{BTreeSet, HashMap};

use crate::json::J;
use crate::{unsupported, Error};

/// Operators of the expression language and their arity (`None`: variadic, at least one argument).
pub const OPS: &[(&str, Option<usize>)] = &[
    ("+", None),
    ("*", None),
    ("-", Some(2)),
    ("/", Some(2)),
    ("neg", Some(1)),
    ("pow", Some(2)),
    ("exp", Some(1)),
    ("ln", Some(1)),
    ("log10", Some(1)),
    ("sqrt", Some(1)),
    ("abs", Some(1)),
    ("floor", Some(1)),
    ("ceil", Some(1)),
    ("sin", Some(1)),
    ("cos", Some(1)),
    ("tan", Some(1)),
    ("sinh", Some(1)),
    ("cosh", Some(1)),
    ("tanh", Some(1)),
    ("asin", Some(1)),
    ("acos", Some(1)),
    ("atan", Some(1)),
    ("factorial", Some(1)),
    ("min", None),
    ("max", None),
    ("piecewise", None),
    ("lt", Some(2)),
    ("leq", Some(2)),
    ("gt", Some(2)),
    ("geq", Some(2)),
    ("eq", Some(2)),
    ("neq", Some(2)),
    ("and", None),
    ("or", None),
    ("xor", None),
    ("not", Some(1)),
    ("delay", Some(2)),
];

/// The operator of an [`Ast::Op`] node: libsbml's AST types that the translation distinguishes.
#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Plus,
    Minus,
    Times,
    Divide,
    Power,
    Root,
    Log,
    Ln,
    Exp,
    Abs,
    Floor,
    Ceiling,
    Sin,
    Cos,
    Tan,
    Sinh,
    Cosh,
    Tanh,
    Piecewise,
    Lt,
    Leq,
    Gt,
    Geq,
    Eq,
    Neq,
    And,
    Or,
    Xor,
    Not,
    Max,
    Min,
    Delay,
    RateOf,
    /// any other MathML operator (refused by name)
    Other(String),
}

/// libsbml's AST as far as the translation reads it. Numbers carry libsbml's `getValue()` (integers: the
/// integer as a float; e-notation: mantissa x pow(10, exponent); rationals: numerator / denominator).
#[derive(Clone, Debug, PartialEq)]
pub enum Ast {
    Num(f64),
    Name(String),
    Time,
    Avogadro,
    Pi,
    E,
    True,
    False,
    Op(Kind, Vec<Ast>),
    /// a call of a function definition
    Call(String, Vec<Ast>),
    /// a function definition's lambda: argument names, body
    Lambda(Vec<String>, Box<Ast>),
}

/// Function definitions for inlining: name -> (argument names, body).
pub type Functions = HashMap<String, (Vec<String>, J)>;

fn arr(op: &str, kids: Vec<J>) -> J {
    let mut v = Vec::with_capacity(kids.len() + 1);
    v.push(J::s(op));
    v.extend(kids);
    J::Arr(v)
}

fn op_name(k: &Kind) -> Option<&'static str> {
    Some(match k {
        Kind::Divide => "/",
        Kind::Power => "pow",
        Kind::Exp => "exp",
        Kind::Ln => "ln",
        Kind::Abs => "abs",
        Kind::Floor => "floor",
        Kind::Ceiling => "ceil",
        Kind::Sin => "sin",
        Kind::Cos => "cos",
        Kind::Tan => "tan",
        Kind::Sinh => "sinh",
        Kind::Cosh => "cosh",
        Kind::Tanh => "tanh",
        Kind::Piecewise => "piecewise",
        Kind::Lt => "lt",
        Kind::Leq => "leq",
        Kind::Gt => "gt",
        Kind::Geq => "geq",
        Kind::Eq => "eq",
        Kind::Neq => "neq",
        Kind::And => "and",
        Kind::Or => "or",
        Kind::Xor => "xor",
        Kind::Not => "not",
        Kind::Max => "max",
        Kind::Min => "min",
        _ => return None,
    })
}

/// `_rel_chain`: SBML relations are n-ary (a < b < c); the format's are binary: a chain becomes an `and`.
fn rel_chain(op: &str, args: Vec<J>, at: &str) -> Result<J, Error> {
    if args.len() == 2 {
        return Ok(arr(op, args));
    }
    if args.len() < 2 {
        return Err(unsupported(&format!("relation '{op}' with {} argument(s)", args.len()), at));
    }
    let pairs = (0..args.len() - 1).map(|i| arr(op, vec![args[i].clone(), args[i + 1].clone()])).collect();
    Ok(arr("and", pairs))
}

/// `_flat`: `op` over `kids`, a nested left operand of the same `op` merged in.
pub fn flat(op: &str, kids: Vec<J>) -> J {
    if let Some(J::Arr(first)) = kids.first() {
        if first.first() == Some(&J::s(op)) {
            let mut v = first.clone();
            v.extend(kids.into_iter().skip(1));
            return J::Arr(v);
        }
    }
    arr(op, kids)
}

/// `Expr._walk`: libsbml AST -> expression tree, function definitions inlined, names renamed by `rename`.
pub fn walk(n: &Ast, at: &str, rename: &HashMap<String, String>, functions: &Functions) -> Result<J, Error> {
    let kids: Vec<J> = match n {
        Ast::Op(_, k) | Ast::Call(_, k) => k.iter().map(|c| walk(c, at, rename, functions)).collect::<Result<_, _>>()?,
        _ => vec![],
    };
    Ok(match n {
        Ast::Num(v) => J::Float(*v),
        Ast::Name(s) => J::Str(rename.get(s).cloned().unwrap_or_else(|| s.clone())),
        Ast::Time => J::s("time"),
        Ast::Pi => J::Float(std::f64::consts::PI),
        Ast::E => J::Float(std::f64::consts::E),
        Ast::True => J::Float(1.0),
        Ast::False => J::Float(0.0),
        // PEtab formulas only, as the Python exporter (SBML's csymbol is read as its value, `mathml`)
        Ast::Avogadro => return Err(unsupported("csymbol avogadro", at)),
        Ast::Lambda(..) => return Err(unsupported("MathML element 'lambda'", at)),
        Ast::Call(name, _) => {
            let Some((args, body)) = functions.get(name) else {
                return Err(unsupported(&format!("call of unknown function '{name}'"), at));
            };
            if args.len() != kids.len() {
                return Err(unsupported(
                    &format!("function '{name}' called with {} arguments, needs {}", kids.len(), args.len()),
                    at,
                ));
            }
            let env: HashMap<String, J> = args.iter().cloned().zip(kids).collect();
            substitute(body, &env)
        }
        Ast::Op(k, _) => match k {
            Kind::Delay => {
                if kids.len() != 2 {
                    return Err(unsupported(&format!("delay with {} arguments", kids.len()), at));
                }
                arr("delay", kids)
            }
            // the reader replaces it by the derivative (`rates`), once all of the model is read
            Kind::RateOf => {
                if kids.len() != 1 {
                    return Err(unsupported("rateOf() with other than 1 argument", at));
                }
                arr(RATE_OF, kids)
            }
            Kind::Minus => match kids.len() {
                1 => arr("neg", kids),
                2 => arr("-", kids),
                m => return Err(unsupported(&format!("minus with {m} arguments"), at)),
            },
            Kind::Plus => match kids.len() {
                0 => J::Float(0.0),
                1 => kids.into_iter().next().expect("one"),
                _ => flat("+", kids),
            },
            Kind::Times => match kids.len() {
                0 => J::Float(1.0),
                1 => kids.into_iter().next().expect("one"),
                _ => flat("*", kids),
            },
            Kind::Log => match kids.len() {
                1 => arr("log10", kids),
                2 => {
                    let mut it = kids.into_iter();
                    let (base, x) = (it.next().expect("base"), it.next().expect("x"));
                    if base == J::Float(10.0) {
                        arr("log10", vec![x])
                    } else {
                        arr("/", vec![arr("ln", vec![x]), arr("ln", vec![base])])
                    }
                }
                m => return Err(Error::Invalid(format!("{at}: log with {m} arguments"))),
            },
            Kind::Root => match kids.len() {
                1 => arr("sqrt", kids),
                2 => {
                    let mut it = kids.into_iter();
                    let (deg, x) = (it.next().expect("degree"), it.next().expect("x"));
                    if deg == J::Float(2.0) {
                        arr("sqrt", vec![x])
                    } else {
                        arr("pow", vec![x, arr("/", vec![J::Float(1.0), deg])])
                    }
                }
                m => return Err(Error::Invalid(format!("{at}: root with {m} arguments"))),
            },
            Kind::Other(name) => expand(name, kids, at)?,
            _ => {
                let op = op_name(k).expect("named operator");
                if matches!(op, "lt" | "leq" | "gt" | "geq" | "eq") {
                    return rel_chain(op, kids, at);
                }
                if op == "neq" && kids.len() != 2 {
                    return Err(unsupported("neq with other than 2 arguments", at));
                }
                if op == "pow" && kids.len() != 2 {
                    return Err(unsupported(&format!("power with {} arguments", kids.len()), at));
                }
                if op == "piecewise" && kids.is_empty() {
                    return Err(unsupported("empty piecewise", at));
                }
                if op == "xor" && kids.is_empty() {
                    return Ok(J::Float(0.0));
                }
                if (op == "and" || op == "or") && kids.is_empty() {
                    return Ok(J::Float(if op == "and" { 1.0 } else { 0.0 }));
                }
                arr(op, kids)
            }
        },
    })
}

/// The operator of `rateOf(x)` until `rates` replaces it.
pub(crate) const RATE_OF: &str = "rateOf";

/// The MathML functions the format has no operator for, in the operators it has.
fn expand(name: &str, kids: Vec<J>, at: &str) -> Result<J, Error> {
    let n = if matches!(name, "quotient" | "rem" | "implies") { 2 } else { 1 };
    if kids.len() != n {
        return Err(unsupported(&format!("MathML element '{name}' with {} arguments", kids.len()), at));
    }
    let mut it = kids.into_iter();
    let x = it.next().expect("one argument");
    let y = it.next();
    let num = J::Float;
    let op = |o: &str, a: &[&J]| arr(o, a.iter().map(|&a| a.clone()).collect());
    let inv = |a: &J| op("/", &[&num(1.0), a]);
    let ln = |a: J| arr("ln", vec![a]);
    // toward zero, as SBML defines quotient and rem
    let quotient = |a: &J, b: &J| {
        let q = op("/", &[a, b]);
        op("piecewise", &[&op("floor", &[&q]), &op("geq", &[&q, &num(0.0)]), &op("ceil", &[&q])])
    };
    let root = |a: &J, c: f64| op("sqrt", &[&op("+", &[&op("*", &[a, a]), &num(c)])]);
    // ln(x + sqrt(x^2 + 1)), evaluated on |x| (no cancellation for x < 0)
    let asinh = |x: &J| {
        let a = op("abs", &[x]);
        let v = ln(op("+", &[&a, &root(x, 1.0)]));
        op("piecewise", &[&v, &op("geq", &[x, &num(0.0)]), &op("neg", &[&v])])
    };
    let half_ln = |a: J, b: J| op("*", &[&num(0.5), &ln(arr("/", vec![a, b]))]);
    Ok(match name {
        "implies" => {
            let y = y.expect("two");
            op("or", &[&op("not", &[&x]), &y])
        }
        "quotient" => quotient(&x, &y.expect("two")),
        "rem" => {
            let y = y.expect("two");
            op("-", &[&x, &op("*", &[&y, &quotient(&x, &y)])])
        }
        "sec" => inv(&op("cos", &[&x])),
        "csc" => inv(&op("sin", &[&x])),
        "cot" => op("/", &[&op("cos", &[&x]), &op("sin", &[&x])]),
        "sech" => inv(&op("cosh", &[&x])),
        "csch" => inv(&op("sinh", &[&x])),
        "coth" => op("/", &[&op("cosh", &[&x]), &op("sinh", &[&x])]),
        "arcsin" => op("asin", &[&x]),
        "arccos" => op("acos", &[&x]),
        "arctan" => op("atan", &[&x]),
        "factorial" => op("factorial", &[&x]),
        "arcsec" => op("acos", &[&inv(&x)]),
        "arccsc" => op("asin", &[&inv(&x)]),
        // in (-pi/2, pi/2], as MathML's principal value atan(1/x)
        "arccot" => op("atan", &[&inv(&x)]),
        "arcsinh" => asinh(&x),
        "arccsch" => asinh(&inv(&x)),
        "arccosh" => ln(op("+", &[&x, &root(&x, -1.0)])),
        "arcsech" => {
            let r = inv(&x);
            ln(op("+", &[&r, &root(&r, -1.0)]))
        }
        "arctanh" => half_ln(op("+", &[&num(1.0), &x]), op("-", &[&num(1.0), &x])),
        "arccoth" => half_ln(op("+", &[&x, &num(1.0)]), op("-", &[&x, &num(1.0)])),
        _ => return Err(unsupported(&format!("MathML element '{name}'"), at)),
    })
}

/// `_substitute`: symbols replaced by the terms of `env` (operators untouched).
pub fn substitute(e: &J, env: &HashMap<String, J>) -> J {
    match e {
        J::Str(s) => env.get(s).cloned().unwrap_or_else(|| e.clone()),
        J::Arr(v) if !v.is_empty() => {
            let mut out = Vec::with_capacity(v.len());
            out.push(v[0].clone());
            out.extend(v[1..].iter().map(|x| substitute(x, env)));
            J::Arr(out)
        }
        _ => e.clone(),
    }
}

/// `symbols`: the symbols an expression reads.
pub fn symbols(e: &J, out: &mut BTreeSet<String>) {
    match e {
        J::Str(s) => {
            out.insert(s.clone());
        }
        J::Arr(v) => {
            for x in v.iter().skip(1) {
                symbols(x, out);
            }
        }
        _ => {}
    }
}

fn is_time(e: &J) -> bool {
    if e == &J::s("time") {
        return true;
    }
    if let J::Arr(v) = e {
        return v.len() == 3
            && (v[0] == J::s("/") || v[0] == J::s("*"))
            && v[1] == J::s("time")
            && v[2] == J::Float(1.0);
    }
    false
}

/// The `c` of `e` if it is tau = ln(1 + time/c) with a literal c > 0 (c = 1 for ln(1 + time)), directly or through
/// assignment rules (`rules`: target -> math; `depth` ends a cycle, which `validate` refuses later).
fn tau_scale(e: &J, rules: &HashMap<&str, &J>, depth: usize) -> Option<f64> {
    if depth > rules.len() {
        return None;
    }
    if let J::Str(s) = e {
        return tau_scale(rules.get(s.as_str())?, rules, depth + 1);
    }
    let J::Arr(v) = e else { return None };
    if v.len() != 2 || v[0] != J::s("ln") {
        return None;
    }
    let J::Arr(sum) = &v[1] else { return None };
    if sum.len() != 3 || sum[0] != J::s("+") {
        return None;
    }
    let x = match (&sum[1], &sum[2]) {
        (J::Float(one), x) | (x, J::Float(one)) if *one == 1.0 => x,
        _ => return None,
    };
    if x == &J::s("time") {
        return Some(1.0);
    }
    match x {
        J::Arr(q) if q.len() == 3 && q[0] == J::s("/") && q[1] == J::s("time") => match q[2] {
            J::Float(c) if c > 0.0 && c.is_finite() => Some(c),
            _ => None,
        },
        _ => None,
    }
}

/// The time of the knot tau = k: c (exp(k) - 1) rounded to 12 significant digits, so that the last bits of the
/// platform's `exp_m1` (and of the Python exporter's) do not show and a data time comes back as written.
fn tau_time(k: f64, c: f64) -> f64 {
    format!("{:.11e}", c * k.exp_m1()).parse().expect("a formatted number")
}

/// `time_breakpoints`: the times `c` of the comparisons `time <op> c` (or `c <op> time`), and the times of the
/// knots of comparisons of tau = ln(1 + time/c) with a literal ([`tau_scale`]), appended to `out` if not there yet
/// (a Python set of floats: equal values once, the first kept).
pub fn time_breakpoints(e: &J, rules: &HashMap<&str, &J>, out: &mut Vec<f64>) -> Result<(), Error> {
    if let J::Arr(v) = e {
        if v.len() == 3 {
            if let Some(op) = v[0].as_str() {
                if matches!(op, "lt" | "leq" | "gt" | "geq" | "eq" | "neq") {
                    let c = match (&v[1], &v[2]) {
                        (a, J::Float(b)) if is_time(a) => Some(*b),
                        (J::Float(a), b) if is_time(b) => Some(*a),
                        (a, J::Float(k)) => tau_scale(a, rules, 0).map(|s| if k.is_nan() { *k } else { tau_time(*k, s) }),
                        (J::Float(k), b) => tau_scale(b, rules, 0).map(|s| if k.is_nan() { *k } else { tau_time(*k, s) }),
                        _ => None,
                    };
                    if let Some(c) = c {
                        if c.is_nan() {
                            // refused by the Python exporter too (sbml_import.time_breakpoints)
                            return Err(unsupported("a comparison of the time with NaN", ""));
                        }
                        if !out.contains(&c) {
                            out.push(c);
                        }
                    }
                }
            }
        }
        for x in v.iter().skip(1) {
            time_breakpoints(x, rules, out)?;
        }
    }
    Ok(())
}

/// `check_expr`: an error unless `e` is a well-formed expression of the format.
pub fn check_expr(e: &J, at: &str) -> Result<(), Error> {
    match e {
        J::Float(_) | J::Str(_) => Ok(()),
        J::Arr(v) => {
            let Some(J::Str(op)) = v.first() else {
                return Err(unsupported("operator <empty>", at));
            };
            let Some(&(_, arity)) = OPS.iter().find(|(o, _)| o == op) else {
                return Err(unsupported(&format!("operator '{op}'"), at));
            };
            let n = v.len() - 1;
            if arity.is_some_and(|a| n != a) || (arity.is_none() && n < 1) {
                return Err(unsupported(&format!("operator '{op}' with {n} argument(s)"), at));
            }
            for x in &v[1..] {
                check_expr(x, at)?;
            }
            Ok(())
        }
        J::Int(_) => Ok(()),
        other => Err(unsupported(&format!("expression node {}", crate::json::dumps(other)), at)),
    }
}

fn field<'a>(o: &'a J, k: &str) -> Result<&'a J, Error> {
    o.get(k).ok_or_else(|| Error::Invalid(format!("missing field '{k}'")))
}

fn str_of<'a>(o: &'a J, k: &str) -> Result<&'a str, Error> {
    field(o, k)?.as_str().ok_or_else(|| Error::Invalid(format!("field '{k}' is no string")))
}

fn list<'a>(o: &'a J, k: &str) -> Result<&'a [J], Error> {
    Ok(field(o, k)?.as_arr().map(|v| v.as_slice()).unwrap_or(&[]))
}

/// The feature [`validate`] names a state, constant or discrete variable without a value by.
pub(crate) const NO_VALUE: &str = "value not set and no initial assignment";

/// `validate`: an error unless the model is a valid, self-consistent core model.
pub fn validate(model: &J) -> Result<(), Error> {
    if model.get("format") != Some(&J::s(crate::FORMAT)) {
        return Err(Error::Invalid(format!("not a {} document", crate::FORMAT)));
    }
    let mut defined: HashMap<String, &'static str> = HashMap::new();
    let mut define = |name: &str, kind: &'static str| -> Result<(), Error> {
        if name == "time" {
            return Err(Error::Invalid("'time' is reserved".into()));
        }
        if let Some(k) = defined.get(name) {
            return Err(Error::Invalid(format!("'{name}' defined twice ({k}, {kind})")));
        }
        defined.insert(name.to_string(), kind);
        Ok(())
    };
    for c in list(model, "constants")? {
        define(str_of(c, "id")?, "constant")?;
    }
    for c in list(model, "discrete")? {
        define(str_of(c, "id")?, "discrete")?;
    }
    for s in list(model, "states")? {
        define(str_of(s, "id")?, "state")?;
    }
    for a in list(model, "assignments")? {
        define(str_of(a, "target")?, "assignment")?;
    }
    let reads = |e: &J, at: &str| -> Result<(), Error> {
        check_expr(e, at)?;
        let mut s = BTreeSet::new();
        symbols(e, &mut s);
        for x in s {
            if x != "time" && !defined.contains_key(&x) {
                return Err(Error::Invalid(format!("{at}: unknown symbol '{x}'")));
            }
        }
        Ok(())
    };
    for a in list(model, "assignments")? {
        reads(field(a, "math")?, &format!("assignment {}", str_of(a, "target")?))?;
    }
    for a in list(model, "initial_assignments")? {
        let t = str_of(a, "target")?;
        if !defined.contains_key(t) || defined[t] == "assignment" {
            return Err(Error::Invalid(format!("initial assignment to '{t}', which is no constant, discrete or state")));
        }
        reads(field(a, "math")?, &format!("initial assignment {t}"))?;
    }
    for r in list(model, "reactions")? {
        let id = str_of(r, "id")?;
        reads(field(r, "rate")?, &format!("reaction {id}"))?;
        for term in list(r, "stoichiometry")? {
            let sp = term.as_arr().and_then(|t| t.first()).and_then(|s| s.as_str()).unwrap_or("");
            if defined.get(sp) != Some(&"state") {
                return Err(Error::Invalid(format!("reaction {id}: '{sp}' is no state")));
            }
        }
    }
    for r in list(model, "rate_rules")? {
        let t = str_of(r, "target")?;
        if defined.get(t) != Some(&"state") {
            return Err(Error::Invalid(format!("rate rule of '{t}', which is no state")));
        }
        reads(field(r, "math")?, &format!("rate rule {t}"))?;
    }
    let mut algebraic: BTreeSet<&str> = BTreeSet::new();
    for r in model.get("algebraic_rules").and_then(|a| a.as_arr()).map(Vec::as_slice).unwrap_or(&[]) {
        let t = str_of(r, "target")?;
        if defined.get(t) != Some(&"state") {
            return Err(Error::Invalid(format!("algebraic rule determining '{t}', which is no state")));
        }
        algebraic.insert(t);
        reads(field(r, "math")?, &format!("algebraic rule of {t}"))?;
    }
    for ev in list(model, "events")? {
        let id = str_of(ev, "id")?;
        reads(field(ev, "trigger")?, &format!("event {id}"))?;
        for k in ["delay", "priority"] {
            if let Some(x) = ev.get(k) {
                reads(x, &format!("event {id} {k}"))?;
            }
        }
        for a in list(ev, "assignments")? {
            let t = str_of(a, "target")?;
            if !matches!(defined.get(t), Some(&"state") | Some(&"discrete") | Some(&"constant")) {
                return Err(Error::Invalid(format!("event {id} assigns '{t}', which is no state or variable")));
            }
            reads(field(a, "math")?, &format!("event {id}"))?;
        }
    }
    if let Some(obs) = model.get("observables").and_then(|o| o.as_arr()) {
        for o in obs {
            let id = str_of(o, "id")?;
            reads(field(o, "math")?, &format!("observable {id}"))?;
            if let Some(nz) = o.get("noise") {
                if nz != &J::Null {
                    reads(nz, &format!("observable {id} noise"))?;
                }
            }
        }
    }
    let with_ia: BTreeSet<&str> =
        list(model, "initial_assignments")?.iter().filter_map(|a| a.get("target").and_then(|t| t.as_str())).collect();
    for (kind, key) in [("constants", "value"), ("discrete", "value"), ("states", "initial")] {
        for c in list(model, kind)? {
            let id = str_of(c, "id")?;
            if c.get(key) == Some(&J::Null) && !with_ia.contains(id) && !algebraic.contains(id) {
                return Err(unsupported(NO_VALUE, id));
            }
        }
    }
    if let Some(order) = model.get("state_order").and_then(|o| o.as_arr()) {
        let missing: Vec<&str> =
            order.iter().filter_map(|s| s.as_str()).filter(|s| defined.get(*s) != Some(&"state")).collect();
        if !missing.is_empty() {
            return Err(Error::Invalid(format!("state_order names {} non-states", missing.len())));
        }
    }
    // assignment rules must have no cycle
    let targets: BTreeSet<String> =
        list(model, "assignments")?.iter().filter_map(|a| a.get("target").and_then(|t| t.as_str())).map(String::from).collect();
    let mut deps: Vec<(String, Vec<String>)> = vec![];
    for a in list(model, "assignments")? {
        let mut s = BTreeSet::new();
        symbols(field(a, "math")?, &mut s);
        deps.push((str_of(a, "target")?.to_string(), s.into_iter().filter(|x| targets.contains(x)).collect()));
    }
    let index: HashMap<&str, usize> = deps.iter().enumerate().map(|(k, (t, _))| (t.as_str(), k)).collect();
    let mut seen = vec![0u8; deps.len()];
    // iterative depth-first search (a long chain of rules must not overflow the stack)
    for start in 0..deps.len() {
        if seen[start] != 0 {
            continue;
        }
        let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
        seen[start] = 1;
        while let Some(&mut (n, ref mut next)) = stack.last_mut() {
            if *next < deps[n].1.len() {
                let d = index[deps[n].1[*next].as_str()];
                *next += 1;
                match seen[d] {
                    1 => return Err(unsupported("cycle of assignment rules", &deps[d].0)),
                    0 => {
                        seen[d] = 1;
                        stack.push((d, 0));
                    }
                    _ => {}
                }
            } else {
                seen[n] = 2;
                stack.pop();
            }
        }
    }
    Ok(())
}
