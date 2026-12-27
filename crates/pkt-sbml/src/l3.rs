//! PEtab formulas: SBML's Level 3 infix syntax -> [`Ast`], as libsbml's `parseL3FormulaWithSettings` reads it with
//! `log` as the natural logarithm (PEtab), for the subset the format can express:
//!
//! - precedence, low to high: `&&` / `||` (one level, left to right), comparisons, `+` / `-`, `*` / `/`, unary
//!   `-` / `+` / `!`, `^` (right to left; its exponent may carry a unary sign), calls and parentheses;
//! - `a + b + c`, `a * b * c`, `a && b && c`, `a || b || c` are one n-ary node, as is a left operand of the same
//!   operator in parentheses or written as a call (`(a + b) + c`, `plus(a, b) + c`); `a - b - c` and `a / b / c`
//!   nest; a unary `+` disappears;
//! - names of constants and functions compare case-insensitively (`Pi`, `TIME`, `EXP(x)`), as libsbml's default;
//!   `log(x)` is `ln`, `log(b, x)` the base-b logarithm, `log10(x)` / `sqrt(x)` libsbml's two-argument forms;
//! - numbers: digits only an integer, with a point a real, with an exponent libsbml's e-notation
//!   (mantissa x pow(10, exponent)).
//!
//! Refused (an error, never a guess): units after numbers, chained comparisons (`a < b < c`), `%`, numbers whose
//! exponent exceeds 308 or whose value overflows, integers beyond 64 bits, functions the format has no operator for.

use crate::expr::{Ast, Kind};
use crate::mathml::e_notation;
use crate::{unsupported, Error};

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(Ast),
    Ident(String),
    LParen,
    RParen,
    Comma,
    Op(&'static str),
    End,
}

fn lex(s: &str, at: &str) -> Result<Vec<Tok>, Error> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut out = vec![];
    let bad = |i: usize| Error::Invalid(format!("{at}: formula {s:?} not parsed at position {i}"));
    while i < b.len() {
        let c = b[i];
        if matches!(c, b' ' | b'\t' | b'\n' | b'\r') {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || (c == b'.' && b.get(i + 1).is_some_and(|d| d.is_ascii_digit())) {
            let s0 = i;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            let mut point = false;
            if i < b.len() && b[i] == b'.' {
                point = true;
                i += 1;
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let mant = &s[s0..i];
            let mut exp: Option<i64> = None;
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                let mut j = i + 1;
                if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
                    j += 1;
                }
                let e0 = j;
                while j < b.len() && b[j].is_ascii_digit() {
                    j += 1;
                }
                if j == e0 {
                    return Err(bad(i));
                }
                exp = Some(s[i + 1..j].parse::<i64>().map_err(|_| bad(i))?);
                i = j;
            }
            // a unit, another exponent or point, a name glued to the number: refused
            if i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'.') {
                return Err(unsupported(&format!("formula {s:?}: text right after a number (units?)"), at));
            }
            let v = match exp {
                Some(e) => {
                    if e > 308 {
                        return Err(unsupported(&format!("formula {s:?}: exponent {e} beyond 308"), at));
                    }
                    let m = mant.parse::<f64>().map_err(|_| bad(s0))?;
                    let v = e_notation(m, e);
                    if !v.is_finite() {
                        return Err(unsupported(&format!("formula {s:?}: number overflows"), at));
                    }
                    v
                }
                None if point => mant.parse::<f64>().map_err(|_| bad(s0))?,
                None => mant
                    .parse::<i64>()
                    .map_err(|_| unsupported(&format!("formula {s:?}: integer {mant} beyond 64 bits"), at))?
                    as f64,
            };
            out.push(Tok::Num(Ast::Num(v)));
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let s0 = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Ident(s[s0..i].to_string()));
            continue;
        }
        // bytes, not a &str slice: a multi-byte character may start at i + 1 (refused below, never a panic)
        let two = b.get(i..i + 2).unwrap_or(&[]);
        let op2 = ["&&", "||", "==", "!=", "<=", ">="].into_iter().find(|o| o.as_bytes() == two);
        if let Some(o) = op2 {
            out.push(Tok::Op(o));
            i += 2;
            continue;
        }
        let t = match c {
            b'(' => Tok::LParen,
            b')' => Tok::RParen,
            b',' => Tok::Comma,
            b'+' => Tok::Op("+"),
            b'-' => Tok::Op("-"),
            b'*' => Tok::Op("*"),
            b'/' => Tok::Op("/"),
            b'^' => Tok::Op("^"),
            b'<' => Tok::Op("<"),
            b'>' => Tok::Op(">"),
            b'!' => Tok::Op("!"),
            b'%' => return Err(unsupported(&format!("formula {s:?}: '%'"), at)),
            _ => return Err(bad(i)),
        };
        out.push(t);
        i += 1;
    }
    out.push(Tok::End);
    Ok(out)
}

struct P<'a> {
    t: Vec<Tok>,
    i: usize,
    src: &'a str,
    at: &'a str,
    /// `log(x, b)` with the base last (PEtab's math), not libsbml's `log(b, x)`
    base_last: bool,
}

/// Merge `b` into `a` when `a` is already an n-ary node of `kind` (libsbml's L3 parser), else a binary node.
fn merge(kind: Kind, a: Ast, b: Ast) -> Ast {
    match a {
        Ast::Op(k, mut kids) if k == kind => {
            kids.push(b);
            Ast::Op(k, kids)
        }
        a => Ast::Op(kind, vec![a, b]),
    }
}

impl P<'_> {
    fn peek(&self) -> &Tok {
        &self.t[self.i]
    }

    fn next(&mut self) -> Tok {
        let t = self.t[self.i].clone();
        if self.i + 1 < self.t.len() {
            self.i += 1;
        }
        t
    }

    fn err(&self) -> Error {
        Error::Invalid(format!("{}: formula {:?} not parsed (token {})", self.at, self.src, self.i))
    }

    fn logical(&mut self) -> Result<Ast, Error> {
        let mut a = self.relational()?;
        loop {
            let kind = match self.peek() {
                Tok::Op("&&") => Kind::And,
                Tok::Op("||") => Kind::Or,
                _ => return Ok(a),
            };
            self.next();
            let b = self.relational()?;
            a = merge(kind, a, b);
        }
    }

    fn relational(&mut self) -> Result<Ast, Error> {
        let a = self.additive()?;
        let kind = match self.peek() {
            Tok::Op("==") => Kind::Eq,
            Tok::Op("!=") => Kind::Neq,
            Tok::Op("<") => Kind::Lt,
            Tok::Op(">") => Kind::Gt,
            Tok::Op("<=") => Kind::Leq,
            Tok::Op(">=") => Kind::Geq,
            _ => return Ok(a),
        };
        self.next();
        let b = self.additive()?;
        if matches!(self.peek(), Tok::Op("==" | "!=" | "<" | ">" | "<=" | ">=")) {
            return Err(unsupported(&format!("formula {:?}: a chained comparison", self.src), self.at));
        }
        Ok(Ast::Op(kind, vec![a, b]))
    }

    fn additive(&mut self) -> Result<Ast, Error> {
        let mut a = self.multiplicative()?;
        loop {
            match self.peek() {
                Tok::Op("+") => {
                    self.next();
                    let b = self.multiplicative()?;
                    a = merge(Kind::Plus, a, b);
                }
                Tok::Op("-") => {
                    self.next();
                    let b = self.multiplicative()?;
                    a = Ast::Op(Kind::Minus, vec![a, b]);
                }
                _ => return Ok(a),
            }
        }
    }

    fn multiplicative(&mut self) -> Result<Ast, Error> {
        let mut a = self.unary()?;
        loop {
            match self.peek() {
                Tok::Op("*") => {
                    self.next();
                    let b = self.unary()?;
                    a = merge(Kind::Times, a, b);
                }
                Tok::Op("/") => {
                    self.next();
                    let b = self.unary()?;
                    a = Ast::Op(Kind::Divide, vec![a, b]);
                }
                _ => return Ok(a),
            }
        }
    }

    fn unary(&mut self) -> Result<Ast, Error> {
        match self.peek() {
            Tok::Op("-") => {
                self.next();
                Ok(Ast::Op(Kind::Minus, vec![self.unary()?]))
            }
            Tok::Op("+") => {
                self.next();
                self.unary()
            }
            Tok::Op("!") => {
                self.next();
                Ok(Ast::Op(Kind::Not, vec![self.unary()?]))
            }
            _ => self.power(),
        }
    }

    fn power(&mut self) -> Result<Ast, Error> {
        let base = self.primary()?;
        if self.peek() == &Tok::Op("^") {
            self.next();
            let e = self.unary()?;
            return Ok(Ast::Op(Kind::Power, vec![base, e]));
        }
        Ok(base)
    }

    fn primary(&mut self) -> Result<Ast, Error> {
        match self.next() {
            Tok::Num(a) => Ok(a),
            Tok::LParen => {
                let e = self.logical()?;
                if self.next() != Tok::RParen {
                    return Err(self.err());
                }
                Ok(e)
            }
            Tok::Ident(name) => {
                if self.peek() == &Tok::LParen {
                    self.next();
                    let mut args = vec![];
                    if self.peek() != &Tok::RParen {
                        loop {
                            args.push(self.logical()?);
                            match self.next() {
                                Tok::Comma => continue,
                                Tok::RParen => break,
                                _ => return Err(self.err()),
                            }
                        }
                    } else {
                        self.next();
                    }
                    return self.call(&name, args);
                }
                Ok(match name.to_ascii_lowercase().as_str() {
                    "time" => Ast::Time,
                    "avogadro" => Ast::Avogadro,
                    "pi" => Ast::Pi,
                    "exponentiale" => Ast::E,
                    "true" => Ast::True,
                    "false" => Ast::False,
                    "inf" | "infinity" => Ast::Num(f64::INFINITY),
                    "nan" | "notanumber" => Ast::Num(f64::NAN),
                    _ => Ast::Name(name),
                })
            }
            _ => Err(self.err()),
        }
    }

    fn call(&self, name: &str, args: Vec<Ast>) -> Result<Ast, Error> {
        let n = args.len();
        let arity = |ok: bool| -> Result<(), Error> {
            if ok {
                Ok(())
            } else {
                Err(Error::Invalid(format!("{}: formula {:?}: {name}() with {n} argument(s)", self.at, self.src)))
            }
        };
        let one = |k: Kind, args: Vec<Ast>| -> Result<Ast, Error> {
            arity(n == 1)?;
            Ok(Ast::Op(k, args))
        };
        let lname = name.to_ascii_lowercase();
        let mut args = args;
        if self.base_last && lname == "log" && n == 2 {
            args.reverse();
        }
        Ok(match lname.as_str() {
            "abs" => one(Kind::Abs, args)?,
            "ceil" | "ceiling" => one(Kind::Ceiling, args)?,
            "floor" => one(Kind::Floor, args)?,
            "exp" => one(Kind::Exp, args)?,
            "ln" => one(Kind::Ln, args)?,
            "sin" => one(Kind::Sin, args)?,
            "cos" => one(Kind::Cos, args)?,
            "tan" => one(Kind::Tan, args)?,
            "sinh" => one(Kind::Sinh, args)?,
            "cosh" => one(Kind::Cosh, args)?,
            "tanh" => one(Kind::Tanh, args)?,
            "not" => one(Kind::Not, args)?,
            "log" => match n {
                1 => Ast::Op(Kind::Ln, args),
                2 => Ast::Op(Kind::Log, args),
                _ => return Err(arity(false).unwrap_err()),
            },
            "log10" => {
                arity(n == 1)?;
                let mut kids = vec![Ast::Num(10.0)];
                kids.extend(args);
                Ast::Op(Kind::Log, kids)
            }
            "sqrt" => {
                arity(n == 1)?;
                let mut kids = vec![Ast::Num(2.0)];
                kids.extend(args);
                Ast::Op(Kind::Root, kids)
            }
            "root" => {
                arity(n == 1 || n == 2)?;
                Ast::Op(Kind::Root, args)
            }
            "pow" | "power" => {
                arity(n == 2)?;
                Ast::Op(Kind::Power, args)
            }
            "divide" => {
                arity(n == 2)?;
                Ast::Op(Kind::Divide, args)
            }
            "minus" => {
                arity(n == 1 || n == 2)?;
                Ast::Op(Kind::Minus, args)
            }
            "neq" => {
                arity(n == 2)?;
                Ast::Op(Kind::Neq, args)
            }
            "eq" | "lt" | "gt" | "leq" | "geq" => {
                arity(n >= 2)?;
                if n > 2 {
                    return Err(unsupported(&format!("formula {:?}: a chained comparison", self.src), self.at));
                }
                let k = match lname.as_str() {
                    "eq" => Kind::Eq,
                    "lt" => Kind::Lt,
                    "gt" => Kind::Gt,
                    "leq" => Kind::Leq,
                    _ => Kind::Geq,
                };
                Ast::Op(k, args)
            }
            "piecewise" => {
                arity(n >= 1)?;
                Ast::Op(Kind::Piecewise, args)
            }
            "max" | "min" => {
                arity(n >= 1)?;
                Ast::Op(if lname == "max" { Kind::Max } else { Kind::Min }, args)
            }
            "plus" => Ast::Op(Kind::Plus, args),
            "times" => Ast::Op(Kind::Times, args),
            "and" => Ast::Op(Kind::And, args),
            "or" => Ast::Op(Kind::Or, args),
            "xor" => {
                arity(n >= 1)?;
                Ast::Op(Kind::Xor, args)
            }
            _ => return Err(unsupported(&format!("call of unknown function '{name}'"), self.at)),
        })
    }
}

/// A PEtab formula -> [`Ast`].
pub fn parse(src: &str, at: &str) -> Result<Ast, Error> {
    parse_with(src, at, false)
}

/// [`parse`], reading `log(a, b)` as PEtab defines it (the base `b` last) if `base_last`.
pub fn parse_with(src: &str, at: &str, base_last: bool) -> Result<Ast, Error> {
    let t = lex(src, at)?;
    let mut p = P { t, i: 0, src, at, base_last };
    let e = p.logical()?;
    if p.peek() != &Tok::End {
        return Err(p.err());
    }
    Ok(e)
}
