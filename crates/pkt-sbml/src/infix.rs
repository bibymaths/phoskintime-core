//! SBML Level 1's formulas (its specification, "Formulas" and "Predefined Functions"): [`parse`] reads one into the
//! [`Ast`] that MathML gives, so both translate alike; [`print`] writes an expression of the format as one, or names
//! what Level 1 cannot say. The predefined rate laws are expanded into their tables' formulas.
//!
//! Precedence, high to low: names, calls and parentheses; unary `-` (tighter than `^`); `^` (left to right);
//! `*` `/`; `+` `-`. `log` is the natural logarithm. There are no comparisons, no logic and no model time.

use std::collections::HashMap;

use crate::expr::{Ast, Kind};
use crate::json::J;
use crate::{unsupported, Error};

/// The names Level 1 reserves: no component may have one (version 2's table, and version 1's extra ones).
pub const RESERVED: &str = "abs cos hillr massr pow tan ucii umai usii uur acos exp isouur not ppbr time ucir umar usir \
volume asin floor log or sin uai ucti umi uuci xor atan hilli log10 ordbbr sqr uaii uctr umr uucr ceil hillmmr mass \
ordbur sqrt ualii uhmi unii uuhr and hillmr massi ordubr substance uar uhmr unir uui";

/// A rate law: its name, the versions whose table defines it with all its symbols, arguments and formula.
struct Law(&'static str, &'static [i128], &'static str, &'static str);

/// No predefined rate law's formula is higher.
const LAW_HEIGHT: usize = 16;

const BOTH: &[i128] = &[1, 2];
const V1: &[i128] = &[1];
const V2: &[i128] = &[2];

/// The rate laws by their specification's tables. Not listed (refused as unknown): version 1's `massr` (where its
/// substrates end is not said) and its `ucii`, `ucir`, `unir`, `hillmr`, `hillmmr`, `ordbbr` (their argument lists
/// leave out symbols of their formulas). `mass` / `massi` are variadic, [`mass`].
const LAWS: &[Law] = &[
    Law("uui", BOTH, "S Vm Km", "Vm*S/(Km+S)"),
    Law("uur", BOTH, "S P Vf Vr KmS KmP", "(Vf*S/KmS - Vr*P/KmP)/(1 + S/KmS + P/KmP)"),
    Law("uuhr", BOTH, "S P Vf Km1 Km2 Keq", "(Vf/Km1)*(S - P/Keq)/(1 + S/Km1 + P/Km2)"),
    Law("isouur", V1, "S P Vf KmS KmP Kii Keq", "Vf*(S - P/Keq)/(S*(1 + P/Kii) + KmS*(1 + P/KmP))"),
    Law("isouur", V2, "S P Vf KmS KmP Kii Keq", "Vf*(S - P/Keq)/(S*(1 + P/Kii) + KmS*(1 + P/KmP))"),
    Law("hilli", BOTH, "S V S05 h", "V*pow(S,h)/(pow(S05,h) + pow(S,h))"),
    Law("hillr", BOTH, "S P Vf S05 P05 h Keq", "(Vf*S/S05)*(1 - P/(S*Keq))*pow(S/S05 + P/P05, h-1)/(1 + pow(S/S05 + P/P05, h))"),
    Law("hillmr", V2, "S P M S05 P05 M05 Vf Keq h a", "(Vf*S/S05)*(1 - P/(S*Keq))*pow(S/S05 + P/P05, h-1)/(pow(S/S05 + P/P05, h) + (1 + pow(M/M05, h))/(1 + a*pow(M/M05, h)))"),
    Law("hillmmr", V2, "S P M S05 P05 M05 Ma Ma05 Mb Mb05 Vf Keq h a b a1 a2 a12", "(Vf*S/S05)*(1 - P/(S*Keq))*pow(S/S05 + P/P05, h-1)/(pow(S/S05 + P/P05, h) + (1 + pow(Ma/Ma05, h) + pow(Mb/Mb05, h))/(1 + a1*pow(Ma/Ma05, h) + a2*pow(Mb/Mb05, h) + a1*a2*a12*pow(Ma/Ma05, h)*pow(Mb/Mb05, h)))"),
    Law("usii", BOTH, "S V Km Ki", "V*(S/Km)/(1 + S/Km + pow(S,2)/Ki)"),
    Law("usir", BOTH, "S P Vf Vr KmS KmP Ki", "(Vf*S/KmS + Vr*P/KmP)/(1 + S/KmS + P/KmP + pow(S,2)/Ki)"),
    Law("uai", BOTH, "S V Ksa Ksc", "V*pow(S/Ksa, 2)/(1 + S/Ksc + pow(S/Ksa, 2) + S/Ksa)"),
    Law("ucii", V2, "S I V Km Ki", "(V*S/Km)/(1 + S/Km + I/Ki)"),
    Law("ucir", V2, "S P I Vf Vr KmS KmP Ki", "(Vf*S/KmS - Vr*P/KmP)/(1 + S/KmS + P/KmP + I/Ki)"),
    Law("unii", BOTH, "S I V Km Ki", "(V*S/Km)/(1 + I/Ki + (S/Km)*(1 + I/Ki))"),
    Law("unir", V2, "S P I Vf Vr KmS KmP Ki", "(Vf*S/KmS - Vr*P/KmP)/(1 + I/Ki + (S/KmS + P/KmP)*(1 + I/Ki))"),
    Law("uuci", BOTH, "S I V Km Ki", "(V*S/Km)/(1 + (S/Km)*(1 + I/Ki))"),
    Law("uucr", BOTH, "S P I Vf Vr KmS KmP Ki", "(Vf*S/KmS - Vr*P/KmP)/(1 + (S/KmS + P/KmP)*(1 + I/Ki))"),
    Law("umi", BOTH, "S I V Km Kis Kic", "(V*S/Km)/(1 + I/Kis + (S/Km)*(1 + I/Kic))"),
    Law("umr", BOTH, "S P I Vf Vr KmS KmP Kis Kic", "(Vf*S/KmS - Vr*P/KmP)/(1 + I/Kis + (S/KmS + P/KmP)*(1 + I/Kic))"),
    // version 1 calls the specific activation `uai` too: the number of arguments tells them apart
    Law("uai", V1, "S Ac V Km Ka", "(V*S/Km)/(1 + S/Km + Ka/Ac)"),
    Law("uaii", V2, "S Ac V Km Ka", "(V*S/Km)/(1 + S/Km + Ka/Ac)"),
    Law("uar", BOTH, "S P Ac Vf Vr KmS KmP Ka", "(Vf*S/KmS - Vr*P/KmP)/(1 + S/KmS + P/KmP + Ka/Ac)"),
    Law("ucti", BOTH, "S Ac V Km Ka", "(V*S/Km)/(1 + Ka/Ac + (S/Km)*(1 + Ka/Ac))"),
    Law("uctr", BOTH, "S P Ac Vf Vr KmS KmP Ka", "(Vf*S/KmS - Vr*P/KmP)/(1 + Ka/Ac + (S/KmS + P/KmP)*(1 + Ka/Ac))"),
    Law("umai", BOTH, "S Ac V Km Kas Kac", "(V*S/Km)/(1 + Kas/Ac + (S/Km)*(1 + Kac/Ac))"),
    Law("umar", BOTH, "S P Ac Vf Vr KmS KmP Kas Kac", "(Vf*S/KmS - Vr*P/KmP)/(1 + Kas/Ac + (S/KmS + P/KmP)*(1 + Kac/Ac))"),
    Law("uhmi", BOTH, "S M V Km Kd a b", "(V*S/Km)*(1 + b*M/(a*Kd))/(1 + M/Kd + (S/Km)*(1 + M/(a*Kd)))"),
    Law("uhmr", BOTH, "S P M Vf Vr KmS KmP Kd a b", "(Vf*S/KmS - Vr*P/KmP)*(1 + b*M/(a*Kd))/(1 + M/Kd + (S/KmS + P/KmP)*(1 + M/(a*Kd)))"),
    // version 2 adds the factor S/Ks
    Law("ualii", V1, "S I V Ks Kii n L", "V*pow(1 + S/Ks, n-1)/(L*pow(1 + I/Kii, n) + pow(1 + S/Ks, n))"),
    Law("ualii", V2, "S I V Ks Kii n L", "V*(S/Ks)*pow(1 + S/Ks, n-1)/(L*pow(1 + I/Kii, n) + pow(1 + S/Ks, n))"),
    Law("ordubr", BOTH, "A P Q Vf Vr KmA KmQ KmP KiP Keq", "Vf*(A - P*Q/Keq)/(KmA + A*(1 + P/KiP) + (Vf/(Vr*Keq))*(KmQ*P + KmP*Q + P*Q))"),
    Law("ordbur", BOTH, "A B P Vf Vr KmA KmB KmP KiA Keq", "Vf*(A*B - P/Keq)/(A*B + KmA*B + KmB*A + (Vf/(Vr*Keq))*(KmP + P*(1 + A/KiA)))"),
    Law("ordbbr", V2, "A B P Q Vf Vr KmA KmB KmP KmQ KiA KiB KiP Keq", "Vf*(A*B - P*Q/Keq)/(A*B*(1 + P/KiP) + KmB*(A + KiA) + KmA*B + (Vf/(Vr*Keq))*(KmQ*P*(1 + A/KiA) + Q*(KmP*(1 + KmA*B/(KiA*KmB) + P*(1 + B/KiB)))))"),
    Law("ppbr", BOTH, "A B P Q Vf Vr KmA KmB KmP KmQ KiA KiQ Keq", "Vf*(A*B - P*Q/Keq)/(A*B + KmB*A + KmA*B*(1 + Q/KiQ) + (Vf/(Vr*Keq))*(KmQ*P*(1 + A/KiA) + Q*(KmP + P)))"),
];

#[derive(Clone, Debug, PartialEq)]
enum Tok<'a> {
    Num(f64),
    Name(&'a str),
    /// `( ) , + - * / ^`
    Sym(u8),
    End,
}

struct P<'a> {
    t: Vec<Tok<'a>>,
    i: usize,
    src: &'a str,
    at: &'a str,
    version: i128,
    /// open parentheses, calls and minus signs
    nest: usize,
}

/// The highest expression tree read (what reads and writes expressions recurses over it).
const MAX_HEIGHT: usize = 512;

/// An expression and the height of its tree.
type Sized = (Ast, usize);

fn lex<'a>(s: &'a str, at: &str) -> Result<Vec<Tok<'a>>, Error> {
    let b = s.as_bytes();
    let bad = |i: usize| Error::Invalid(format!("{at}: formula {s:?} not parsed at position {i}"));
    let digits = |mut i: usize| {
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        i
    };
    let (mut i, mut out) = (0, vec![]);
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() || c == b'.' {
            let start = i;
            i = digits(i);
            if b.get(i) == Some(&b'.') {
                i = digits(i + 1);
            }
            if matches!(b.get(i), Some(b'e' | b'E')) {
                i += 1;
                if matches!(b.get(i), Some(b'+' | b'-')) {
                    i += 1;
                }
                i = digits(i);
            }
            if b.get(i).is_some_and(|c| c.is_ascii_alphabetic() || *c == b'_' || *c == b'.') {
                return Err(bad(i));
            }
            let x: f64 = s[start..i].parse().map_err(|_| bad(start))?;
            if !x.is_finite() {
                return Err(bad(start));
            }
            out.push(Tok::Num(x));
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Name(&s[start..i]));
        } else if b"(),+-*/^".contains(&c) {
            out.push(Tok::Sym(c));
            i += 1;
        } else {
            return Err(bad(i));
        }
    }
    out.push(Tok::End);
    Ok(out)
}

fn op2(k: Kind, a: Ast, b: Ast) -> Ast {
    Ast::Op(k, vec![a, b])
}

impl<'a> P<'a> {
    fn peek(&self) -> &Tok<'a> {
        &self.t[self.i]
    }

    fn next(&mut self) -> Tok<'a> {
        let t = self.t[self.i].clone();
        self.i = (self.i + 1).min(self.t.len() - 1);
        t
    }

    fn eat(&mut self, c: u8) -> bool {
        let found = self.peek() == &Tok::Sym(c);
        if found {
            self.next();
        }
        found
    }

    fn err(&self) -> Error {
        Error::Invalid(format!("{}: formula {:?} not parsed (token {})", self.at, self.src, self.i))
    }

    fn bounded(&self, h: usize) -> Result<usize, Error> {
        if h > MAX_HEIGHT {
            return Err(unsupported(&format!("a formula nested more than {MAX_HEIGHT} deep"), self.at));
        }
        Ok(h)
    }

    /// `a k b`; a sum or product that continues one stays one node (as the reader merges them).
    fn join(&self, k: Kind, (a, ha): Sized, (b, hb): Sized) -> Result<Sized, Error> {
        let h = (ha + 1).max(hb + 1);
        match a {
            Ast::Op(first, mut x) if first == k && matches!(k, Kind::Plus | Kind::Times) => {
                x.push(b);
                Ok((Ast::Op(first, x), self.bounded(ha.max(hb + 1))?))
            }
            a => Ok((op2(k, a, b), self.bounded(h)?)),
        }
    }

    fn sum(&mut self) -> Result<Sized, Error> {
        let mut a = self.product()?;
        loop {
            let k = if self.eat(b'+') {
                Kind::Plus
            } else if self.eat(b'-') {
                Kind::Minus
            } else {
                return Ok(a);
            };
            let b = self.product()?;
            a = self.join(k, a, b)?;
        }
    }

    fn product(&mut self) -> Result<Sized, Error> {
        let mut a = self.power()?;
        loop {
            let k = if self.eat(b'*') {
                Kind::Times
            } else if self.eat(b'/') {
                Kind::Divide
            } else {
                return Ok(a);
            };
            let b = self.power()?;
            a = self.join(k, a, b)?;
        }
    }

    fn power(&mut self) -> Result<Sized, Error> {
        let mut a = self.unary()?;
        while self.eat(b'^') {
            let b = self.unary()?;
            a = self.join(Kind::Power, a, b)?;
        }
        Ok(a)
    }

    fn unary(&mut self) -> Result<Sized, Error> {
        self.nest = self.bounded(self.nest + 1)?;
        let out = self.primary();
        self.nest -= 1;
        out
    }

    fn primary(&mut self) -> Result<Sized, Error> {
        if self.eat(b'-') {
            // a minus before digits is part of the number
            if let Tok::Num(x) = *self.peek() {
                self.next();
                return Ok((Ast::Num(-x), 1));
            }
            let (a, h) = self.unary()?;
            return Ok((Ast::Op(Kind::Minus, vec![a]), self.bounded(h + 1)?));
        }
        match self.next() {
            Tok::Num(x) => Ok((Ast::Num(x), 1)),
            Tok::Sym(b'(') => {
                let e = self.sum()?;
                if !self.eat(b')') {
                    return Err(self.err());
                }
                Ok(e)
            }
            Tok::Name(name) => {
                if !self.eat(b'(') {
                    if name == "time" {
                        return Err(unsupported("'time' in a Level 1 formula (Level 1 has no model time)", self.at));
                    }
                    return Ok((Ast::Name(name.to_string()), 1));
                }
                let (mut args, mut h) = (vec![], 0);
                if !self.eat(b')') {
                    loop {
                        let (a, ha) = self.sum()?;
                        args.push(a);
                        h = h.max(ha);
                        if self.eat(b')') {
                            break;
                        }
                        if !self.eat(b',') {
                            return Err(self.err());
                        }
                    }
                }
                // a rate law's own formula is a few levels high
                let (a, law) = self.call(name, args)?;
                Ok((a, self.bounded(h + law)?))
            }
            _ => Err(self.err()),
        }
    }

    /// The call, and what it adds to the height of its arguments.
    fn call(&self, name: &str, args: Vec<Ast>) -> Result<Sized, Error> {
        let n = args.len();
        let one = |k: Kind, args: Vec<Ast>| {
            if args.len() == 1 {
                Ok(Ast::Op(k, args))
            } else {
                Err(Error::Invalid(format!("{}: formula {:?}: {name}() with {n} argument(s)", self.at, self.src)))
            }
        };
        let with = |first: f64, k: Kind, args: Vec<Ast>| {
            one(k.clone(), args).map(|a| match a {
                Ast::Op(k, mut x) => {
                    x.insert(0, Ast::Num(first));
                    Ast::Op(k, x)
                }
                a => a,
            })
        };
        let mut added = 1;
        let call = match name {
            "abs" => one(Kind::Abs, args),
            "ceil" => one(Kind::Ceiling, args),
            "floor" => one(Kind::Floor, args),
            "exp" => one(Kind::Exp, args),
            "log" => one(Kind::Ln, args),
            "log10" => with(10.0, Kind::Log, args),
            "sqrt" => with(2.0, Kind::Root, args),
            "sin" => one(Kind::Sin, args),
            "cos" => one(Kind::Cos, args),
            "tan" => one(Kind::Tan, args),
            "sqr" => one(Kind::Power, args).map(|a| match a {
                Ast::Op(k, mut x) => {
                    x.push(Ast::Num(2.0));
                    Ast::Op(k, x)
                }
                a => a,
            }),
            "pow" if n == 2 => Ok(Ast::Op(Kind::Power, args)),
            "mass" if self.version == 2 => self.mass(name, args),
            "massi" if self.version == 1 => self.mass(name, args),
            _ => {
                added = LAW_HEIGHT;
                self.law(name, args)
            }
        };
        Ok((call?, added))
    }

    /// Irreversible mass action: the rate constant (last) times every substrate.
    fn mass(&self, name: &str, mut args: Vec<Ast>) -> Result<Ast, Error> {
        if args.len() < 2 {
            return Err(unsupported(&format!("rate law '{name}' with {} arguments", args.len()), self.at));
        }
        let k = args.pop().expect("a rate constant");
        args.insert(0, k);
        Ok(Ast::Op(Kind::Times, args))
    }

    fn law(&self, name: &str, args: Vec<Ast>) -> Result<Ast, Error> {
        let known: Vec<&Law> = LAWS.iter().filter(|l| l.0 == name && l.1.contains(&self.version)).collect();
        if known.is_empty() {
            return Err(unsupported(&format!("function '{name}' in a Level 1 Version {} formula", self.version), self.at));
        }
        let Some(law) = known.iter().find(|l| l.2.split(' ').count() == args.len()) else {
            return Err(unsupported(&format!("rate law '{name}' with {} arguments", args.len()), self.at));
        };
        let body = parse(law.3, self.version, self.at)?;
        Ok(substitute(&body, &law.2.split(' ').zip(args).collect()))
    }
}

fn substitute(e: &Ast, env: &HashMap<&str, Ast>) -> Ast {
    match e {
        Ast::Name(n) => env.get(n.as_str()).cloned().unwrap_or_else(|| e.clone()),
        Ast::Op(k, x) => Ast::Op(k.clone(), x.iter().map(|x| substitute(x, env)).collect()),
        other => other.clone(),
    }
}

/// A formula of a Level 1 Version `version` document.
pub fn parse(src: &str, version: i128, at: &str) -> Result<Ast, Error> {
    let t = lex(src, at)?;
    let mut p = P { t, i: 0, src, at, version, nest: 0 };
    let e = p.sum()?.0;
    if p.peek() != &Tok::End {
        return Err(p.err());
    }
    Ok(e)
}

/// Binding strength of what [`print`] writes.
const SUM: u8 = 1;
const PRODUCT: u8 = 2;
const UNARY: u8 = 4;
const ATOM: u8 = 5;

/// An expression of the format as a Level 1 formula, which [`parse`] reads back as the same expression; an error
/// naming what Level 1 cannot say.
pub fn print(e: &J) -> Result<String, Error> {
    let mut out = String::new();
    write(e, SUM, &mut out)?;
    Ok(out)
}

fn no(what: &str) -> Error {
    unsupported(&format!("{what} in a Level 1 formula"), "")
}

/// Writes `e`, in parentheses if it binds less than `min`.
fn write(e: &J, min: u8, out: &mut String) -> Result<(), Error> {
    let level = match e {
        J::Float(_) | J::Int(_) if e.as_f64().is_some_and(f64::is_sign_negative) => UNARY,
        J::Arr(v) => match v.first().and_then(J::as_str) {
            Some("+" | "-") => SUM,
            Some("*" | "/") => PRODUCT,
            Some("neg") => UNARY,
            _ => ATOM,
        },
        _ => ATOM,
    };
    if level < min {
        out.push('(');
        write(e, SUM, out)?;
        out.push(')');
        return Ok(());
    }
    match e {
        J::Float(_) | J::Int(_) => {
            let x = e.as_f64().expect("a number");
            if !x.is_finite() {
                return Err(no("a number that is not finite"));
            }
            out.push_str(&format!("{x:?}"));
        }
        J::Str(s) if s == "time" => return Err(no("the model time")),
        J::Str(s) => out.push_str(s),
        J::Arr(v) => {
            let op = v.first().and_then(J::as_str).ok_or_else(|| no("an operator that is no string"))?;
            let x = &v[1..];
            match op {
                "+" | "*" | "-" | "/" => {
                    // left to right: the first operand may bind as this operator does, the others must bind more
                    let same = x.first().and_then(J::as_arr).and_then(|a| a.first()).and_then(J::as_str) == Some(op);
                    if x.len() < 2 || (same && matches!(op, "+" | "*")) {
                        return Err(no(&format!("a nested or one-argument '{op}'")));
                    }
                    for (i, a) in x.iter().enumerate() {
                        if i > 0 {
                            out.push_str(&format!(" {op} "));
                        }
                        write(a, level + u8::from(i > 0), out)?;
                    }
                }
                "neg" => {
                    out.push('-');
                    // `-2` is the number: a negated number keeps its parentheses
                    let number = matches!(x[0], J::Float(_) | J::Int(_));
                    write(&x[0], if number { ATOM + 1 } else { ATOM }, out)?;
                }
                "pow" | "exp" | "ln" | "log10" | "sqrt" | "abs" | "floor" | "ceil" | "sin" | "cos" | "tan" => {
                    out.push_str(if op == "ln" { "log" } else { op });
                    out.push('(');
                    for (i, a) in x.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        write(a, SUM, out)?;
                    }
                    out.push(')');
                }
                other => return Err(no(&format!("'{other}'"))),
            }
        }
        _ => return Err(no("a value that is no expression")),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expr::walk;

    fn tree(f: &str, v: i128) -> J {
        walk(&parse(f, v, "test").unwrap_or_else(|e| panic!("{f}: {e}")), "test", &Default::default(), &Default::default())
            .unwrap_or_else(|e| panic!("{f}: {e}"))
    }

    #[test]
    fn printed_reads_back() {
        for f in ["a - b - c", "a - (b - c)", "a / b / c", "a / (b * c)", "a * (b / c)", "(a + b) * c", "a + (b + c)",
            "-a^2", "-(a*b)", "-(-a)", "-(2) * -2", "pow(a, -1.5) + log(b) + log10(b) + sqrt(c) - exp(abs(d))", "a - -b"]
        {
            let e = tree(f, 2);
            let printed = print(&e).unwrap_or_else(|x| panic!("{f}: {x}"));
            assert_eq!(tree(&printed, 2), e, "{f} -> {printed}");
        }
    }

    /// Every formula of the Test Suite's Level 1 files (`PKT_SBML_TEST_SUITE=<suite>/semantic`) is parsed, and what
    /// is printed from it reads back as the same expression.
    #[test]
    #[ignore = "needs the SBML Test Suite"]
    fn test_suite_formulas() {
        let suite = std::env::var("PKT_SBML_TEST_SUITE").expect("PKT_SBML_TEST_SUITE");
        let (mut count, mut refused, mut failed) = (0, 0, vec![]);
        for case in std::fs::read_dir(suite).expect("suite") {
            let case = case.expect("case").path();
            for version in [1, 2] {
                let name = case.file_name().expect("name").to_string_lossy().into_owned();
                let Ok(text) = std::fs::read_to_string(case.join(format!("{name}-sbml-l1v{version}.xml"))) else { continue };
                let doc = roxmltree::Document::parse(&text).expect("XML");
                for f in doc.descendants().filter_map(|n| n.attribute("formula")) {
                    count += 1;
                    // the functions the format does not have are refused by name (acos, asin, atan)
                    let parsed = parse(f, version, "test").and_then(|a| walk(&a, "test", &Default::default(), &Default::default()));
                    let e = match parsed {
                        Ok(e) => e,
                        Err(Error::Unsupported { .. }) => {
                            refused += 1;
                            continue;
                        }
                        Err(x) => panic!("{name}: {f}: {x}"),
                    };
                    if print(&e).map(|p| tree(&p, version)).ok().as_ref() != Some(&e) {
                        failed.push(format!("{name} v{version}: {f}"));
                    }
                }
            }
        }
        println!("{count} formulas, {refused} refused, {} failed", failed.len());
        assert!(count > 0 && failed.is_empty(), "{failed:?}");
    }

    /// Every law of the tables parses with the arguments its row names, and reads no other symbol.
    #[test]
    fn laws_are_closed() {
        for Law(name, versions, args, _) in LAWS {
            for &v in *versions {
                let call = format!("{name}({})", args.split(' ').map(|a| format!("x_{a}")).collect::<Vec<_>>().join(", "));
                let mut read = Default::default();
                crate::expr::symbols(&tree(&call, v), &mut read);
                // the table gives hillmmr the arguments M, M05, a, b that its formula does not use
                let unused = if *name == "hillmmr" { 4 } else { 0 };
                assert_eq!(read.len() + unused, args.split(' ').count(), "{name} v{v}: {read:?}");
                assert!(read.iter().all(|s| s.starts_with("x_")), "{name} v{v}: {read:?}");
            }
        }
    }
}
