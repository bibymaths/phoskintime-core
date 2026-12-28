//! MathML as the converters edit it: elements of the XML tree ([`super::xml`]) in the MathML namespace. Names,
//! substitution (simultaneous, sbmlteam/libsbml#299), structural equality (libSBML's `ASTNode::exactlyEqual`), and
//! libSBML's numeric evaluation of an expression (`SBMLTransforms::evaluateASTNode`, used by
//! expandInitialAssignments), with the specification's meaning where libSBML's evaluator had bugs (log with any
//! base, sbmlteam/libsbml#524; n-ary and/or/xor).

use std::collections::HashMap;

use super::doc::MATHML;
use super::xml::{Element, Node};
use crate::mathml::{e_notation, real};

const SYMBOLS: &str = "http://www.sbml.org/sbml/symbols/";

/// The csymbol definition URLs SBML defines.
pub const TIME: &str = "http://www.sbml.org/sbml/symbols/time";
pub const AVOGADRO: &str = "http://www.sbml.org/sbml/symbols/avogadro";
pub const DELAY: &str = "http://www.sbml.org/sbml/symbols/delay";
pub const RATE_OF: &str = "http://www.sbml.org/sbml/symbols/rateOf";

pub fn is(e: &Element, name: &str) -> bool {
    e.is(MATHML, name)
}

/// A MathML element.
pub fn el(name: &str) -> Element {
    Element::new(MATHML, name)
}

/// `<ci> name </ci>`.
pub fn ci(name: &str) -> Element {
    let mut e = el("ci");
    e.set_text(&format!(" {name} "));
    e
}

/// A number as libSBML writes an `AST_REAL` (`<cn> v </cn>`); integers that are exact as `type="integer"`.
pub fn cn(v: f64) -> Element {
    let mut e = el("cn");
    if v.is_nan() {
        return el("notanumber");
    }
    if v.is_infinite() {
        let inf = el("infinity");
        if v > 0.0 {
            return inf;
        }
        return apply("minus", vec![inf]);
    }
    e.set_text(&format!(" {} ", shortest(v)));
    e
}

/// An integer `<cn type="integer">`.
pub fn cn_int(v: i64) -> Element {
    let mut e = el("cn");
    e.set_attr("type", "integer");
    e.set_text(&format!(" {v} "));
    e
}

/// The shortest decimal digits that read back as `v` (XML Schema double).
pub fn shortest(v: f64) -> String {
    if v.is_nan() {
        return "NaN".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "INF" } else { "-INF" }.into();
    }
    let s = format!("{v:e}");
    // Rust's `{:e}` is the shortest round trip: write it as libSBML's %g would where that is the same value
    let plain = format!("{v}");
    if plain.len() <= s.len() && plain.parse::<f64>() == Ok(v) {
        plain
    } else {
        s
    }
}

/// `<apply><op/> args </apply>`.
pub fn apply(op: &str, args: Vec<Element>) -> Element {
    let mut a = el("apply");
    a.children.push(Node::El(el(op)));
    a.children.extend(args.into_iter().map(Node::El));
    a
}

/// `<math>` around one expression.
pub fn math(body: Element) -> Element {
    let mut m = el("math");
    m.children.push(Node::El(body));
    m
}

/// The name of a `<ci>` (trimmed).
pub fn name(e: &Element) -> Option<String> {
    is(e, "ci").then(|| e.text().trim().to_string())
}

/// The expression of a `<math>` element.
pub fn body(m: &Element) -> Option<&Element> {
    m.elements().next()
}

/// The `<math>` child of an SBML element.
pub fn math_of(e: &Element) -> Option<&Element> {
    e.child(MATHML, "math")
}

pub fn math_of_mut(e: &mut Element) -> Option<&mut Element> {
    e.child_mut(MATHML, "math")
}

/// The head and arguments of an `<apply>`.
pub fn head(e: &Element) -> Option<(&Element, Vec<&Element>)> {
    if !is(e, "apply") {
        return None;
    }
    let mut it = e.elements();
    let h = it.next()?;
    Some((h, it.filter(|c| !matches!(c.name.as_str(), "degree" | "logbase") || c.ns.as_deref() != Some(MATHML)).collect()))
}

/// The function called by an `<apply>` whose head is a `<ci>`.
pub fn call(e: &Element) -> Option<String> {
    head(e).and_then(|(h, _)| name(h))
}

/// Whether `e` is a csymbol with this definition URL.
pub fn csymbol(e: &Element, url: &str) -> bool {
    is(e, "csymbol") && e.attr("definitionURL").map(str::trim) == Some(url)
}

/// The ids read by an expression (`<ci>` names, in order of appearance, once each).
pub fn names(e: &Element, out: &mut Vec<String>) {
    if let Some(n) = name(e) {
        if !out.contains(&n) {
            out.push(n);
        }
        return;
    }
    if is(e, "bvar") {
        return;
    }
    // a call's function is not a name (libSBML: AST_FUNCTION)
    let skip = usize::from(is(e, "apply") && e.elements().next().is_some_and(|h| is(h, "ci")));
    for c in e.elements().skip(skip) {
        names(c, out);
    }
}

/// libSBML's `isName` names: `<ci>` names and the time and avogadro csymbols (by the text they carry).
pub fn symbol_names(e: &Element, out: &mut Vec<String>) {
    let n = name(e).or_else(|| (csymbol(e, TIME) || csymbol(e, AVOGADRO)).then(|| e.text().trim().to_string()));
    if let Some(n) = n {
        if !out.contains(&n) {
            out.push(n);
        }
    }
    for c in e.elements() {
        symbol_names(c, out);
    }
}

/// Whether the expression calls one of these functions.
pub fn calls_any(e: &Element, ids: &[String]) -> bool {
    if call(e).is_some_and(|f| ids.contains(&f)) {
        return true;
    }
    e.elements().any(|c| calls_any(c, ids))
}

/// `e` with every `<ci>` named in `map` replaced by a copy of its value, all at once (an argument that names
/// another bound variable is not substituted again).
pub fn substitute(e: &Element, map: &HashMap<String, Element>) -> Element {
    if let Some(n) = name(e) {
        if let Some(v) = map.get(&n) {
            return v.clone();
        }
        return e.clone();
    }
    let mut out = e.clone();
    out.children = e
        .children
        .iter()
        .map(|c| match c {
            Node::El(x) => Node::El(substitute(x, map)),
            other => other.clone(),
        })
        .collect();
    out
}

/// Renames the `<ci>` references `old` to `new`; whether any was renamed.
pub fn rename(e: &mut Element, old: &str, new: &str) -> bool {
    if name(e).as_deref() == Some(old) {
        e.set_text(&format!(" {new} "));
        return true;
    }
    let mut any = false;
    for c in e.elements_mut() {
        any |= rename(c, old, new);
    }
    any
}

/// A `<cn>`'s value as libSBML reads it.
pub fn cn_value(e: &Element) -> Option<f64> {
    if !is(e, "cn") {
        return None;
    }
    let mut parts = vec![String::new()];
    for c in &e.children {
        match c {
            Node::Text(t) => parts.last_mut().expect("part").push_str(t),
            Node::El(x) if x.name == "sep" => parts.push(String::new()),
            _ => {}
        }
    }
    let int = |s: &str| s.trim().parse::<i64>().ok();
    match e.attr("type").map(str::trim).unwrap_or("real") {
        "integer" => int(&parts[0]).map(|v| v as f64),
        "e-notation" => Some(e_notation(real(&parts[0], "").ok()?, int(parts.get(1)?)?)),
        "rational" => Some(int(&parts[0])? as f64 / int(parts.get(1)?)? as f64),
        _ => {
            let t = parts[0].trim();
            match t {
                "INF" | "+INF" | "inf" | "Infinity" => Some(f64::INFINITY),
                "-INF" | "-inf" | "-Infinity" => Some(f64::NEG_INFINITY),
                "NaN" | "nan" => Some(f64::NAN),
                _ => real(t, "").ok(),
            }
        }
    }
}

/// libSBML's `util_isEqual`: |a - b| < sqrt(DBL_EPSILON) (an absolute tolerance).
fn util_is_equal(a: f64, b: f64) -> bool {
    (a - b).abs() < f64::EPSILON.sqrt()
}

/// Structural equality of two expressions (libSBML's `ASTNode::exactlyEqual`): same elements, names and
/// csymbols; numbers equal by value; whitespace ignored.
pub fn equal(a: &Element, b: &Element) -> bool {
    if let (Some(x), Some(y)) = (cn_value(a), cn_value(b)) {
        return x == y || util_is_equal(x, y);
    }
    if a.ns != b.ns || a.name != b.name {
        return false;
    }
    if is(a, "ci") {
        return name(a) == name(b);
    }
    if is(a, "csymbol") {
        return a.attr("definitionURL").map(str::trim) == b.attr("definitionURL").map(str::trim);
    }
    let (x, y): (Vec<&Element>, Vec<&Element>) = (a.elements().collect(), b.elements().collect());
    x.len() == y.len() && x.iter().zip(&y).all(|(p, q)| equal(p, q))
}

/// Replaces every subexpression of `e` equal to `what` by a copy of `with` (libSBML's
/// `ExpressionAnalyser::replaceExpressionInNodeWithNode`); whether any was replaced.
pub fn replace_expression(e: &mut Element, what: &Element, with: &Element) -> bool {
    if equal(e, what) {
        *e = with.clone();
        return true;
    }
    let mut any = false;
    // an <apply>'s operator is not an expression of its own
    let skip_head = is(e, "apply");
    for (k, c) in e.elements_mut().enumerate() {
        if skip_head && k == 0 {
            continue;
        }
        any |= replace_expression(c, what, with);
    }
    any
}

/// Function definitions for evaluation: id -> (arguments, body).
pub type Fds = HashMap<String, (Vec<String>, Element)>;

/// The arguments and body of a function definition's `<math>` (its lambda).
pub fn lambda(m: &Element) -> Option<(Vec<String>, Element)> {
    let l = body(m).filter(|l| is(l, "lambda"))?;
    let mut args = vec![];
    let mut b = None;
    for c in l.elements() {
        if is(c, "bvar") {
            args.push(c.elements().next().and_then(name)?);
        } else {
            b = Some(c.clone());
        }
    }
    Some((args, b?))
}

/// The value of an expression as libSBML evaluates it, with `value` giving the value of a name (NaN: none).
/// Calls of function definitions are expanded; delay and rateOf give NaN; time is 0.
pub fn eval(e: &Element, value: &mut dyn FnMut(&str) -> f64, fds: &Fds) -> f64 {
    let nan = f64::NAN;
    if let Some(v) = cn_value(e) {
        return v;
    }
    if let Some(n) = name(e) {
        return value(&n);
    }
    match e.name.as_str() {
        "csymbol" => {
            return if csymbol(e, TIME) {
                0.0
            } else if csymbol(e, AVOGADRO) {
                6.02214179e23
            } else {
                nan
            }
        }
        "true" => return 1.0,
        "false" => return 0.0,
        "pi" => return 4.0 * 1.0f64.atan(),
        "exponentiale" => return 1.0f64.exp(),
        "infinity" => return f64::INFINITY,
        "notanumber" => return nan,
        "piecewise" => return piecewise(e, value, fds),
        "math" | "semantics" => return e.elements().next().map_or(nan, |c| eval(c, value, fds)),
        "apply" => {}
        _ => return nan,
    }
    let Some((h, args)) = head(e) else { return nan };
    if let Some(f) = name(h) {
        let Some((params, b)) = fds.get(&f) else { return nan };
        let map: HashMap<String, Element> = params.iter().cloned().zip(args.iter().map(|a| (*a).clone())).collect();
        return eval(&substitute(b, &map), value, fds);
    }
    if is(h, "csymbol") {
        return nan; // delay, rateOf, distrib functions
    }
    let qualifier = |q: &str| e.elements().find(|c| is(c, q)).and_then(|c| c.elements().next());
    let ev = |k: usize, value: &mut dyn FnMut(&str) -> f64| args.get(k).map_or(nan, |a| eval(a, value, fds));
    let n = args.len();
    let bool_of = |v: f64| v != 0.0;
    match h.name.as_str() {
        "plus" => (0..n).fold(0.0, |s, k| if k == 0 { ev(0, value) } else { s + ev(k, value) }),
        "times" => (0..n).fold(1.0, |s, k| if k == 0 { ev(0, value) } else { s * ev(k, value) }),
        "minus" => {
            if n == 1 {
                -ev(0, value)
            } else {
                ev(0, value) - ev(1, value)
            }
        }
        "divide" => ev(0, value) / ev(1, value),
        "power" => ev(0, value).powf(ev(1, value)),
        "root" => {
            let deg = qualifier("degree").map_or(2.0, |d| eval(d, value, fds));
            ev(0, value).powf(1.0 / deg)
        }
        "log" => {
            let arg = ev(0, value);
            match qualifier("logbase") {
                None => arg.log10(),
                Some(b) => {
                    let base = eval(b, value, fds);
                    if base == 10.0 {
                        arg.log10()
                    } else {
                        arg.ln() / base.ln()
                    }
                }
            }
        }
        "abs" => ev(0, value).abs(),
        "arccos" => ev(0, value).acos(),
        "arccosh" => {
            let v = ev(0, value);
            (v + (v - 1.0).powf(0.5) * (v + 1.0).powf(0.5)).ln()
        }
        "arccot" => (1.0 / ev(0, value)).atan(),
        "arccoth" => {
            let v = ev(0, value);
            0.5 * ((v + 1.0) / (v - 1.0)).ln()
        }
        "arccsc" => (1.0 / ev(0, value)).asin(),
        "arccsch" => {
            let v = ev(0, value);
            ((1.0 + (1.0 + v.powf(2.0)).powf(0.5)) / v).ln()
        }
        "arcsec" => (1.0 / ev(0, value)).acos(),
        "arcsech" => {
            let v = ev(0, value);
            ((1.0 + (1.0 - v.powf(2.0)).powf(0.5)) / v).ln()
        }
        "arcsin" => ev(0, value).asin(),
        "arcsinh" => {
            let v = ev(0, value);
            (v + (1.0 + v.powf(2.0)).powf(0.5)).ln()
        }
        "arctan" => ev(0, value).atan(),
        "arctanh" => {
            let v = ev(0, value);
            0.5 * ((1.0 + v) / (1.0 - v)).ln()
        }
        "ceiling" => ev(0, value).ceil(),
        "floor" => ev(0, value).floor(),
        "cos" => ev(0, value).cos(),
        "cosh" => ev(0, value).cosh(),
        "cot" => 1.0 / ev(0, value).tan(),
        "coth" => {
            let v = ev(0, value);
            v.cosh() / v.sinh()
        }
        "csc" => 1.0 / ev(0, value).sin(),
        "csch" => 1.0 / ev(0, value).sinh(),
        "sec" => 1.0 / ev(0, value).cos(),
        "sech" => 1.0 / ev(0, value).cosh(),
        "sin" => ev(0, value).sin(),
        "sinh" => ev(0, value).sinh(),
        "tan" => ev(0, value).tan(),
        "tanh" => ev(0, value).tanh(),
        "exp" => ev(0, value).exp(),
        "ln" => ev(0, value).ln(),
        "factorial" => {
            let mut i = ev(0, value).floor() as i64;
            let mut r = 1.0;
            while i > 1 {
                r *= i as f64;
                i -= 1;
            }
            r
        }
        "and" => {
            let mut r = true;
            for k in 0..n {
                r &= bool_of(ev(k, value));
            }
            if n == 1 {
                ev(0, value)
            } else {
                f64::from(u8::from(r))
            }
        }
        "or" => {
            let mut r = false;
            for k in 0..n {
                r |= bool_of(ev(k, value));
            }
            if n == 1 {
                ev(0, value)
            } else {
                f64::from(u8::from(r))
            }
        }
        "xor" => {
            let mut r = false;
            for k in 0..n {
                r ^= bool_of(ev(k, value));
            }
            if n == 1 {
                ev(0, value)
            } else {
                f64::from(u8::from(r))
            }
        }
        "not" => f64::from(u8::from(!bool_of(ev(0, value)))),
        "implies" => {
            if n < 2 {
                if n == 0 {
                    0.0
                } else {
                    ev(0, value)
                }
            } else {
                let a = ev(0, value);
                let b = ev(1, value);
                f64::from(u8::from(!bool_of(a) || bool_of(b)))
            }
        }
        op @ ("eq" | "neq" | "gt" | "lt" | "geq" | "leq") => {
            if n < 2 {
                return 0.0;
            }
            let vals: Vec<f64> = (0..n).map(|k| ev(k, value)).collect();
            let ok = vals.windows(2).all(|w| match op {
                "eq" => w[0] == w[1],
                "neq" => w[0] != w[1],
                "gt" => w[0] > w[1],
                "lt" => w[0] < w[1],
                "geq" => w[0] >= w[1],
                _ => w[0] <= w[1],
            });
            f64::from(u8::from(ok))
        }
        "max" | "min" => {
            let mut r = ev(0, value);
            for k in 1..n {
                let v = ev(k, value);
                if (h.name == "max" && v > r) || (h.name == "min" && v < r) {
                    r = v;
                }
            }
            r
        }
        "rem" => {
            if n < 2 {
                return 0.0;
            }
            let (a, b) = (ev(0, value), ev(1, value));
            a - (a / b).floor() * b
        }
        "quotient" => {
            if n < 2 {
                return 0.0;
            }
            (ev(0, value) / ev(1, value)).floor()
        }
        _ => nan,
    }
}

fn piecewise(e: &Element, value: &mut dyn FnMut(&str) -> f64, fds: &Fds) -> f64 {
    let mut result = f64::NAN;
    let mut assigned = false;
    let mut otherwise = None;
    for c in e.elements() {
        if is(c, "piece") {
            let parts: Vec<&Element> = c.elements().collect();
            if parts.len() != 2 {
                return f64::NAN;
            }
            let v = eval(parts[0], value, fds);
            let b = eval(parts[1], value, fds);
            if b == 1.0 {
                if assigned {
                    if v != result {
                        result = f64::NAN;
                    }
                } else {
                    result = v;
                    assigned = true;
                }
            }
        } else if is(c, "otherwise") {
            otherwise = c.elements().next();
        }
    }
    if !assigned {
        result = otherwise.map_or(f64::NAN, |o| eval(o, value, fds));
    }
    result
}

// ------------------------------------------------------------------------------------------- Level 1 formulas

/// The precedence of an expression as libSBML's `ASTNode::getPrecedence` gives it: unary minus 5, `+ -` 2, `* /` 3,
/// `^` 4, else 6.
fn precedence(e: &Element) -> u8 {
    let Some((h, args)) = head(e) else { return 6 };
    match h.name.as_str() {
        "minus" if args.len() == 1 => 5,
        "plus" | "minus" => 2,
        "times" | "divide" => 3,
        "power" => 4,
        _ => 6,
    }
}

const OPERATORS: &[(&str, char)] = &[("plus", '+'), ("minus", '-'), ("times", '*'), ("divide", '/'), ("power", '^')];

fn operator(e: &Element) -> Option<(&'static str, char)> {
    let (h, _) = head(e)?;
    OPERATORS.iter().copied().find(|(n, _)| is(h, n))
}

/// An expression as a Level 1 infix formula, laid out as libSBML's `SBML_formulaToString` does (its grouping rule:
/// a child in parentheses where it binds less than its parent, or as the right operand of the same precedence
/// unless both are the same associative operator); numbers in their shortest form that reads back as the same
/// double. What Level 1 cannot say (logic, relations, piecewise, csymbols, constants, calls, logarithms of other
/// bases, roots of other degrees, numbers that are not finite) is named in the error.
pub fn formula(e: &Element) -> Result<String, String> {
    let mut out = String::new();
    visit(None, e, &mut out)?;
    Ok(out)
}

fn grouped(parent: Option<&Element>, child: &Element) -> bool {
    let Some(p) = parent else { return false };
    if operator(p).is_none() {
        return false;
    }
    let (pp, cp) = (precedence(p), precedence(child));
    if pp > cp {
        return true;
    }
    if pp == cp {
        let last = head(p).and_then(|(_, a)| a.last().copied());
        if last.is_some_and(|l| std::ptr::eq(l, child)) {
            let (pt, ct) = (operator(p).map(|o| o.0), operator(child).map(|o| o.0));
            return pt != ct || matches!(pt, Some("minus" | "divide"));
        }
    }
    false
}

fn visit(parent: Option<&Element>, e: &Element, out: &mut String) -> Result<(), String> {
    if let Some(v) = cn_value(e) {
        if !v.is_finite() {
            return Err(format!("the number {v}"));
        }
        if v == 0.0 && v.is_sign_negative() {
            out.push_str("-0");
        } else if e.attr("type").map(str::trim) == Some("integer") {
            out.push_str(&format!("{}", v as i64));
        } else {
            out.push_str(&shortest(v));
        }
        return Ok(());
    }
    if let Some(n) = name(e) {
        out.push_str(&n);
        return Ok(());
    }
    let Some((h, args)) = head(e) else { return Err(format!("MathML '{}'", e.name)) };
    if h.ns.as_deref() != Some(MATHML) || is(h, "ci") || is(h, "csymbol") {
        return Err(format!("a call of '{}'", name(h).unwrap_or_else(|| h.text().trim().to_string())));
    }
    let qualifier = |q: &str| e.elements().find(|c| is(c, q)).and_then(|c| c.elements().next());
    let function = |f: &str, out: &mut String| -> Result<(), String> {
        out.push_str(f);
        out.push('(');
        for (k, a) in args.iter().enumerate() {
            if k > 0 {
                out.push_str(", ");
            }
            visit(Some(e), a, out)?;
        }
        out.push(')');
        Ok(())
    };
    match h.name.as_str() {
        "log" | "root" => {
            let (q, f, plain) = if h.name == "log" { ("logbase", "log10", 10.0) } else { ("degree", "sqrt", 2.0) };
            if args.len() != 1 || qualifier(q).is_some_and(|b| cn_value(b) != Some(plain)) {
                return Err(format!("{} with this {q}", h.name));
            }
            return function(f, out);
        }
        "abs" | "floor" | "exp" | "sin" | "cos" | "tan" => return function(&h.name, out),
        "ceiling" => return function("ceil", out),
        "ln" => return function("log", out),
        _ => {}
    }
    let Some((op, c)) = operator(e) else { return Err(format!("MathML '{}'", h.name)) };
    match (op, args.len()) {
        ("minus", 1) => {
            out.push('-');
            return visit(Some(e), args[0], out);
        }
        ("plus" | "times", 1) => return visit(Some(e), args[0], out),
        ("plus", 0) => {
            out.push('0');
            return Ok(());
        }
        ("times", 0) => {
            out.push('1');
            return Ok(());
        }
        (_, n) if n < 2 => return Err(format!("'{op}' with {n} argument(s)")),
        _ => {}
    }
    let group = grouped(parent, e);
    if group {
        out.push('(');
    }
    for (k, a) in args.iter().enumerate() {
        if k > 0 {
            if c == '^' {
                out.push('^');
            } else {
                out.push(' ');
                out.push(c);
                out.push(' ');
            }
        }
        visit(Some(e), a, out)?;
    }
    if group {
        out.push(')');
    }
    Ok(())
}

/// Whether the expression uses a csymbol (`definitionURL` under SBML's symbols).
pub fn uses_csymbol(e: &Element, url: &str) -> bool {
    csymbol(e, url) || e.elements().any(|c| uses_csymbol(c, url))
}

/// Whether a definition URL is one of SBML's csymbols.
pub fn is_sbml_symbol(url: &str) -> bool {
    url.trim().starts_with(SYMBOLS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::xml::parse;

    fn m(s: &str) -> Element {
        parse(&format!("<math xmlns=\"{MATHML}\">{s}</math>")).expect("xml").root.elements().next().expect("body").clone()
    }

    #[test]
    fn substitution_is_simultaneous() {
        // f(x, y) = x - y called as f(y, x): libsbml#299
        let body = m("<apply><minus/><ci>x</ci><ci>y</ci></apply>");
        let map: HashMap<String, Element> = [("x".to_string(), ci("y")), ("y".to_string(), ci("x"))].into();
        let out = substitute(&body, &map);
        let mut n = vec![];
        names(&out, &mut n);
        assert_eq!(n, vec!["y", "x"]);
    }

    #[test]
    fn log_base_two_and_rate_rule_values() {
        // libsbml#524: log with base 2 is log2, not log10
        let e = m("<apply><log/><logbase><cn>2</cn></logbase><cn>8</cn></apply>");
        let v = eval(&e, &mut |_| f64::NAN, &Fds::new());
        assert!((v - 3.0).abs() < 1e-15, "{v}");
        let e = m("<apply><log/><cn>1000</cn></apply>");
        assert_eq!(eval(&e, &mut |_| f64::NAN, &Fds::new()), 3.0);
    }

    #[test]
    fn nary_logic_reads_every_argument() {
        let e = m("<apply><and/><true/><true/><false/></apply>");
        assert_eq!(eval(&e, &mut |_| f64::NAN, &Fds::new()), 0.0);
    }

    #[test]
    fn equality_by_value() {
        assert!(equal(&m("<cn type=\"integer\">2</cn>"), &m("<cn>2.0</cn>")));
        assert!(!equal(&m("<ci>a</ci>"), &m("<ci>b</ci>")));
        assert!(equal(&m("<apply><times/><ci>k</ci><ci> A </ci></apply>"), &m("<apply><times/><ci>k</ci><ci>A</ci></apply>")));
    }
}
