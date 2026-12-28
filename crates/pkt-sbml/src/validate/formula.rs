//! Level 1 formulas as libSBML reads them for the validator (`SBML_parseFormula`: `FormulaTokenizer`, the
//! `FormulaParser` grammar, `ASTNode::canonicalize`), into the tree the MathML reader gives ([`super::math`]).
//!
//! Precedence, high to low: names, calls, parentheses; unary `-` (a number's sign folded into it); `^`; `*` `/`;
//! `+` `-`; all binary operators left to right. Names are canonicalized as libSBML does: `pi`, `exponentiale`,
//! `true`, `false` (any case) are constants; calls of the Level 1 functions (`acos`, `asin`, `atan`, `ceil`, `log`
//! and `log10` of one argument, `pow`, `sqr` and `sqrt` of one argument) and of MathML's functions, logical and
//! relational operators (any case) are those operators; other calls are calls of a function. `NaN` and `Inf` (any
//! case) are numbers. A formula that does not parse has no tree.

use super::math::{Math, Node2, Ty};

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(Ty),
    Name(String),
    Op(u8),
    End,
    Unknown,
}

fn node(ty: Ty, pos: (u32, u32)) -> Node2 {
    // apart from the MathML reader's numbers
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1 << 62);
    let uid = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Node2 { ty, kids: vec![], units: None, bvar: false, pos, uid }
}

/// `strtol` of the digits at the start of `s` (after an optional sign); 0 without any, saturating like it.
fn strtol(s: &[u8]) -> i64 {
    let (neg, d) = match s.first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let mut v: i64 = 0;
    for c in d.iter().take_while(|c| c.is_ascii_digit()) {
        v = v.saturating_mul(10).saturating_add((c - b'0') as i64);
    }
    if neg {
        -v
    } else {
        v
    }
}

/// `strtod` of a number token's mantissa (digits with at most one '.').
fn strtod(s: &[u8]) -> f64 {
    let t = std::str::from_utf8(s).unwrap_or("");
    let t = if t.ends_with('.') { &t[..t.len() - 1] } else { t };
    let t = if t.starts_with('.') { format!("0{t}") } else { t.to_string() };
    t.parse().unwrap_or(0.0)
}

fn lex(f: &str) -> Vec<Tok> {
    let b = f.as_bytes();
    let mut i = 0;
    let mut out = vec![];
    // libSBML's formula is a C string: it ends at a NUL
    let len = b.iter().position(|c| *c == 0).unwrap_or(b.len());
    let at = |i: usize| if i < len { b[i] } else { 0 };
    loop {
        while matches!(at(i), b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
            i += 1;
        }
        let c = at(i);
        if c == 0 {
            out.push(Tok::End);
            return out;
        }
        if b"+-*/^(),".contains(&c) {
            out.push(Tok::Op(c));
            i += 1;
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let s = i;
            i += 1;
            while at(i).is_ascii_alphanumeric() || at(i) == b'_' {
                i += 1;
            }
            let name = String::from_utf8_lossy(&b[s..i]).to_string();
            out.push(if name.eq_ignore_ascii_case("nan") {
                Tok::Num(Ty::Real(f64::NAN))
            } else if name.eq_ignore_ascii_case("inf") {
                Tok::Num(Ty::Real(f64::INFINITY))
            } else {
                Tok::Name(name)
            });
        } else if c == b'.' || c.is_ascii_digit() {
            let s = i;
            let (mut dot, mut exp, mut sgn, mut exppos) = (false, false, false, 0);
            loop {
                let c = at(i);
                if c == b'.' && !dot {
                    dot = true;
                } else if (c == b'e' || c == b'E') && !exp {
                    exp = true;
                    exppos = i;
                } else if (c == b'+' || c == b'-') && exp && !sgn && exppos + 1 == i {
                    sgn = true;
                } else if !c.is_ascii_digit() {
                    break;
                }
                i += 1;
            }
            let n = i - s;
            if n == dot as usize + exp as usize + sgn as usize {
                out.push(Tok::Unknown);
            } else if dot || exp {
                if exp {
                    let m = strtod(&b[s..exppos]);
                    let e = strtol(&b[exppos + 1..i]);
                    out.push(Tok::Num(Ty::RealE(m * 10f64.powf(e as f64))));
                } else {
                    out.push(Tok::Num(Ty::Real(strtod(&b[s..i]))));
                }
            } else {
                out.push(Tok::Num(Ty::Integer(strtol(&b[s..i]))));
            }
        } else {
            out.push(Tok::Unknown);
            i += 1;
        }
    }
}

const CONSTANTS: &[(&str, Ty)] = &[("exponentiale", Ty::E), ("false", Ty::False), ("pi", Ty::Pi), ("true", Ty::True)];

/// MathML's functions, logical and relational operators by their names (`canonicalizeFunction`,
/// `canonicalizeLogical`, `canonicalizeRelational`); `delay` is its symbol.
const FUNCTIONS: &[&str] = &[
    "abs", "arccos", "arccosh", "arccot", "arccoth", "arccsc", "arccsch", "arcsec", "arcsech", "arcsin", "arcsinh",
    "arctan", "arctanh", "ceiling", "cos", "cosh", "cot", "coth", "csc", "csch", "exp", "factorial", "floor", "ln",
    "log", "piecewise", "power", "root", "sec", "sech", "sin", "sinh", "tan", "tanh", "and", "not", "or", "xor", "eq",
    "geq", "gt", "leq", "lt", "neq",
];

struct P {
    t: Vec<Tok>,
    i: usize,
    pos: (u32, u32),
}

impl P {
    fn peek(&self) -> &Tok {
        &self.t[self.i.min(self.t.len() - 1)]
    }
    fn next(&mut self) -> Tok {
        let t = self.peek().clone();
        self.i += 1;
        t
    }

    fn binary(&mut self, min: u8) -> Option<Node2> {
        let mut l = self.unary()?;
        loop {
            let (op, prec) = match self.peek() {
                Tok::Op(b'+') => ("plus", 2),
                Tok::Op(b'-') => ("minus", 2),
                Tok::Op(b'*') => ("times", 3),
                Tok::Op(b'/') => ("divide", 3),
                Tok::Op(b'^') => ("power", 4),
                _ => return Some(l),
            };
            if prec < min {
                return Some(l);
            }
            self.i += 1;
            let r = self.binary(prec + 1)?;
            let mut x = node(Ty::Op(op), self.pos);
            x.kids = vec![l, r];
            l = x;
        }
    }

    fn unary(&mut self) -> Option<Node2> {
        if self.peek() == &Tok::Op(b'-') {
            self.i += 1;
            let mut e = self.unary()?;
            match &mut e.ty {
                Ty::Integer(v) => *v = v.wrapping_neg(),
                Ty::Real(v) | Ty::RealE(v) => *v = -*v,
                _ => {
                    let mut x = node(Ty::Op("minus"), self.pos);
                    x.kids = vec![e];
                    return Some(x);
                }
            }
            return Some(e);
        }
        self.primary()
    }

    fn primary(&mut self) -> Option<Node2> {
        match self.next() {
            Tok::Num(t) => Some(node(t, self.pos)),
            Tok::Op(b'(') => {
                let e = self.binary(0)?;
                (self.next() == Tok::Op(b')')).then_some(e)
            }
            Tok::Name(n) => {
                if self.peek() != &Tok::Op(b'(') {
                    let ty = CONSTANTS
                        .iter()
                        .find(|(c, _)| c.eq_ignore_ascii_case(&n))
                        .map_or(Ty::Name(n), |(_, t)| t.clone());
                    return Some(node(ty, self.pos));
                }
                self.i += 1;
                let mut args = vec![];
                if self.peek() == &Tok::Op(b')') {
                    self.i += 1;
                } else {
                    loop {
                        args.push(self.binary(0)?);
                        match self.next() {
                            Tok::Op(b',') => continue,
                            Tok::Op(b')') => break,
                            _ => return None,
                        }
                    }
                }
                Some(self.call(n, args))
            }
            _ => None,
        }
    }

    /// `canonicalizeFunction` and the rest (`canonicalizeFunctionL1` first).
    fn call(&self, n: String, mut args: Vec<Node2>) -> Node2 {
        let is = |s: &str| n.eq_ignore_ascii_case(s);
        let one = args.len() == 1;
        let num = |v| node(Ty::Integer(v), self.pos);
        let ty = if is("acos") {
            Ty::Op("arccos")
        } else if is("asin") {
            Ty::Op("arcsin")
        } else if is("atan") {
            Ty::Op("arctan")
        } else if is("ceil") {
            Ty::Op("ceiling")
        } else if is("log") && one {
            Ty::Op("ln")
        } else if is("log10") && one {
            args.insert(0, num(10));
            Ty::Op("log")
        } else if is("pow") {
            Ty::Op("power")
        } else if is("sqr") && one {
            args.push(num(2));
            Ty::Op("power")
        } else if is("sqrt") && one {
            args.insert(0, num(2));
            Ty::Op("root")
        } else if is("lambda") {
            Ty::Op("lambda")
        } else if is("delay") {
            Ty::Delay
        } else if let Some(f) = FUNCTIONS.iter().find(|f| is(f)) {
            Ty::Op(f)
        } else {
            Ty::Call(n)
        };
        let mut x = node(ty, self.pos);
        x.kids = args;
        x
    }
}

/// The names among a formula's tokens (`FormulaTokenizer`'s `TT_NAME`; `NaN` and `Inf` are numbers).
pub fn names(formula: &str) -> Vec<String> {
    lex(formula)
        .into_iter()
        .filter_map(|t| match t {
            Tok::Name(n) => Some(n),
            _ => None,
        })
        .collect()
}

/// The tree of a Level 1 formula (`None` if libSBML cannot parse it); every node at `pos`, the formula's element.
pub fn parse(formula: &str, pos: (u32, u32)) -> Option<Node2> {
    let mut p = P { t: lex(formula), i: 0, pos };
    let e = p.binary(0)?;
    (p.peek() == &Tok::End).then_some(e)
}

/// The math of a Level 1 element with a `formula`: what libSBML's `getMath` gives (no formula, an empty one: none).
pub fn math(formula: Option<&str>, pos: (u32, u32)) -> Option<Math> {
    let f = formula.filter(|f| !f.is_empty())?;
    Some(Math { root: parse(f, pos), pos })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn show(n: &Node2) -> String {
        let h = match &n.ty {
            Ty::Integer(i) => format!("i{i}"),
            Ty::Real(v) | Ty::RealE(v) => format!("r{v}"),
            Ty::Name(s) => s.clone(),
            Ty::Call(s) => format!("call:{s}"),
            Ty::Op(o) => o.to_string(),
            t => format!("{t:?}"),
        };
        if n.kids.is_empty() {
            h
        } else {
            format!("{h}({})", n.kids.iter().map(show).collect::<Vec<_>>().join(","))
        }
    }

    fn p(f: &str) -> String {
        parse(f, (0, 0)).map_or("NULL".into(), |n| show(&n))
    }

    // the trees libSBML 5.22's parseFormula gives for these
    #[test]
    fn as_libsbml_parses() {
        let cases = [
            ("-a^2", "power(minus(a),i2)"),
            ("a^b^c", "power(power(a,b),c)"),
            ("a-b-c", "minus(minus(a,b),c)"),
            ("-2", "i-2"),
            ("-(2)", "i-2"),
            ("2^-3", "power(i2,i-3)"),
            ("a*-b", "times(a,minus(b))"),
            ("--a", "minus(minus(a))"),
            ("f()", "call:f"),
            ("log10(x)", "log(i10,x)"),
            ("LOG(x)", "ln(x)"),
            ("PI", "Pi"),
            ("pi()", "call:pi"),
            ("1e", "r1"),
            ("1.e5", "r100000"),
            (".5", "r0.5"),
            ("Inf", "rinf"),
            ("a+", "NULL"),
            ("a b", "NULL"),
            ("sqr(x)", "power(x,i2)"),
            ("sqrt(x,y)", "call:sqrt(x,y)"),
            ("exp", "exp"),
            ("-2.5e3", "r-2500"),
            ("1e+", "r1"),
            ("3e-2", "r0.03"),
            ("a/b*c", "times(divide(a,b),c)"),
            ("lambda(x,x+1)", "lambda(x,plus(x,i1))"),
            ("delay(x,1)", "Delay(x,i1)"),
            ("and(a,b)", "and(a,b)"),
            ("1.2.3", "NULL"),
            ("piecewise(1,a,2)", "piecewise(i1,a,i2)"),
            ("time", "time"),
            ("f(,)", "NULL"),
            ("Sin(x)", "sin(x)"),
            ("a^-b^c", "power(power(a,minus(b)),c)"),
            ("- 2 ^ 2", "power(i-2,i2)"),
            ("x - -2", "minus(x,i-2)"),
            (".", "NULL"),
            ("a $ b", "NULL"),
        ];
        for (f, want) in cases {
            assert_eq!(p(f), want, "{f}");
        }
        assert!(matches!(parse("nan", (0, 0)).map(|n| n.ty), Some(Ty::Real(v)) if v.is_nan()));
    }
}
