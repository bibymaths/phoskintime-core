//! MathML (the content subset SBML Level 3 uses) -> [`Ast`], as libsbml reads it: `<log/>` without `<logbase>`
//! gets the base 10 as its first child, `<root/>` without `<degree>` the degree 2; `<cn>` values are libsbml's
//! (`e-notation`: mantissa x pow(10, exponent); `rational`: numerator / denominator); a nested `<plus/>` stays
//! nested (the translation merges it). Anything else is refused by name.

use roxmltree::Node;

use crate::expr::{Ast, Kind};
use crate::{unsupported, Error};

/// The MathML namespace.
pub const MATHML: &str = "http://www.w3.org/1998/Math/MathML";
const SYMBOLS: &str = "http://www.sbml.org/sbml/symbols/";

fn elements<'a, 'i>(n: Node<'a, 'i>) -> impl Iterator<Item = Node<'a, 'i>> {
    n.children().filter(|c| c.is_element())
}

fn text(n: Node) -> String {
    n.children().filter(|c| c.is_text()).filter_map(|c| c.text()).collect()
}

/// `mantissa * pow(10, exponent)` as libsbml computes an e-notation value (the C library's `pow`; the base is
/// hidden from the optimizer so that `pow(10, x)` is not rewritten into `exp10(x)`).
pub fn e_notation(mantissa: f64, exponent: i64) -> f64 {
    mantissa * std::hint::black_box(10.0f64).powf(exponent as f64)
}

/// A real number as libsbml's `strtod` reads it (no hexadecimal form).
pub fn real(s: &str, at: &str) -> Result<f64, Error> {
    let t = s.trim();
    let l = t.to_ascii_lowercase();
    let body = l.trim_start_matches(['+', '-']);
    if body.starts_with("0x") {
        return Err(unsupported(&format!("hexadecimal number {t:?}"), at));
    }
    t.parse::<f64>().map_err(|_| Error::Invalid(format!("{at}: not a number: {t:?}")))
}

fn integer(s: &str, at: &str) -> Result<i64, Error> {
    let t = s.trim();
    t.parse::<i64>().map_err(|_| unsupported(&format!("integer {t:?} (not an integer of 64 bits)"), at))
}

fn single<'a, 'i>(n: Node<'a, 'i>, at: &str) -> Result<Node<'a, 'i>, Error> {
    let mut it = elements(n);
    match (it.next(), it.next()) {
        (Some(c), None) => Ok(c),
        _ => Err(Error::Invalid(format!("{at}: <{}> needs exactly one element", n.tag_name().name()))),
    }
}

/// The `<math>` child of an SBML element (`None` if it has none), read.
/// `v2`: the document is SBML Level 3 Version 2 (whose MathML adds `max` and `min`).
pub fn math_of(parent: Node, at: &str, v2: bool) -> Result<Option<Ast>, Error> {
    match parent.children().find(|c| c.is_element() && c.tag_name().name() == "math") {
        None => Ok(None),
        Some(m) => read(m, at, v2).map(Some),
    }
}

fn kind_of(name: &str) -> Kind {
    match name {
        "plus" => Kind::Plus,
        "minus" => Kind::Minus,
        "times" => Kind::Times,
        "divide" => Kind::Divide,
        "power" => Kind::Power,
        "abs" => Kind::Abs,
        "exp" => Kind::Exp,
        "ln" => Kind::Ln,
        "floor" => Kind::Floor,
        "ceiling" => Kind::Ceiling,
        "sin" => Kind::Sin,
        "cos" => Kind::Cos,
        "tan" => Kind::Tan,
        "sinh" => Kind::Sinh,
        "cosh" => Kind::Cosh,
        "tanh" => Kind::Tanh,
        "and" => Kind::And,
        "or" => Kind::Or,
        "xor" => Kind::Xor,
        "not" => Kind::Not,
        "eq" => Kind::Eq,
        "neq" => Kind::Neq,
        "gt" => Kind::Gt,
        "lt" => Kind::Lt,
        "geq" => Kind::Geq,
        "leq" => Kind::Leq,
        "max" => Kind::Max,
        "min" => Kind::Min,
        other => Kind::Other(other.to_string()),
    }
}

/// A MathML element -> [`Ast`] (`v2` as in [`math_of`]).
pub fn read(n: Node, at: &str, v2: bool) -> Result<Ast, Error> {
    if n.tag_name().namespace() != Some(MATHML) {
        return Err(unsupported(&format!("element <{}> inside MathML", n.tag_name().name()), at));
    }
    Ok(match n.tag_name().name() {
        "math" => read(single(n, at)?, at, v2)?,
        "cn" => cn(n, at)?,
        "ci" => Ast::Name(text(n).trim().to_string()),
        "csymbol" => match n.attribute("definitionURL").and_then(|u| u.strip_prefix(SYMBOLS)) {
            Some("time") => Ast::Time,
            // SBML's value of the csymbol (Level 3 specification)
            Some("avogadro") => Ast::Num(6.022_141_79e23),
            _ => return Err(unsupported(&format!("csymbol {:?}", n.attribute("definitionURL").unwrap_or("")), at)),
        },
        "true" => Ast::True,
        "false" => Ast::False,
        "pi" => Ast::Pi,
        "exponentiale" => Ast::E,
        "infinity" => Ast::Num(f64::INFINITY),
        "notanumber" => Ast::Num(f64::NAN),
        "apply" => apply(n, at, v2)?,
        "piecewise" => {
            let mut kids = vec![];
            for c in elements(n) {
                match c.tag_name().name() {
                    "piece" => {
                        let parts: Vec<Node> = elements(c).collect();
                        if parts.len() != 2 {
                            return Err(Error::Invalid(format!("{at}: <piece> needs a value and a condition")));
                        }
                        kids.push(read(parts[0], at, v2)?);
                        kids.push(read(parts[1], at, v2)?);
                    }
                    "otherwise" => kids.push(read(single(c, at)?, at, v2)?),
                    other => return Err(unsupported(&format!("<{other}> in a piecewise"), at)),
                }
            }
            Ast::Op(Kind::Piecewise, kids)
        }
        "lambda" => {
            let mut args = vec![];
            let mut body = None;
            for c in elements(n) {
                if c.tag_name().name() == "bvar" {
                    let ci = single(c, at)?;
                    if ci.tag_name().name() != "ci" {
                        return Err(Error::Invalid(format!("{at}: <bvar> without <ci>")));
                    }
                    if body.is_some() {
                        return Err(Error::Invalid(format!("{at}: <bvar> after the lambda's body")));
                    }
                    args.push(text(ci).trim().to_string());
                } else if body.is_none() {
                    body = Some(read(c, at, v2)?);
                } else {
                    return Err(Error::Invalid(format!("{at}: a lambda with two bodies")));
                }
            }
            let body = body.ok_or_else(|| Error::Invalid(format!("{at}: a lambda without body")))?;
            Ast::Lambda(args, Box::new(body))
        }
        other => return Err(unsupported(&format!("MathML element '{other}'"), at)),
    })
}

fn cn(n: Node, at: &str) -> Result<Ast, Error> {
    if let Some(b) = n.attribute("base") {
        if b.trim() != "10" {
            return Err(unsupported(&format!("<cn base=\"{b}\">"), at));
        }
    }
    let mut parts = vec![String::new()];
    for c in n.children() {
        if c.is_text() {
            parts.last_mut().expect("a part").push_str(c.text().unwrap_or(""));
        } else if c.is_element() {
            if c.tag_name().name() == "sep" {
                parts.push(String::new());
            } else {
                return Err(unsupported(&format!("<{}> inside <cn>", c.tag_name().name()), at));
            }
        }
    }
    let ty = n.attribute("type").unwrap_or("real");
    let want = if matches!(ty, "e-notation" | "rational") { 2 } else { 1 };
    if parts.len() != want {
        return Err(Error::Invalid(format!("{at}: <cn type=\"{ty}\"> with {} parts", parts.len())));
    }
    Ok(Ast::Num(match ty {
        "real" => real(&parts[0], at)?,
        "integer" => integer(&parts[0], at)? as f64,
        "e-notation" => e_notation(real(&parts[0], at)?, integer(&parts[1], at)?),
        "rational" => integer(&parts[0], at)? as f64 / integer(&parts[1], at)? as f64,
        other => return Err(unsupported(&format!("<cn type=\"{other}\">"), at)),
    }))
}

fn apply(n: Node, at: &str, v2: bool) -> Result<Ast, Error> {
    let mut it = elements(n);
    let head = it.next().ok_or_else(|| Error::Invalid(format!("{at}: empty <apply>")))?;
    let mut qualifier: Option<(String, Ast)> = None;
    let mut args = vec![];
    for c in it {
        match c.tag_name().name() {
            q @ ("degree" | "logbase") => {
                if qualifier.is_some() {
                    return Err(Error::Invalid(format!("{at}: two qualifiers in one <apply>")));
                }
                qualifier = Some((q.to_string(), read(single(c, at)?, at, v2)?));
            }
            "bvar" => return Err(unsupported("<bvar> in an <apply>", at)),
            _ => args.push(read(c, at, v2)?),
        }
    }
    if head.tag_name().namespace() != Some(MATHML) {
        return Err(unsupported(&format!("element <{}> inside MathML", head.tag_name().name()), at));
    }
    let hname = head.tag_name().name();
    // an <apply> around a lone <apply> is that inner one, as libSBML reads it
    if hname == "apply" && args.is_empty() && qualifier.is_none() {
        return apply(head, at, v2);
    }
    let check_q = |want: &str| -> Result<(), Error> {
        match &qualifier {
            Some((q, _)) if q != want => Err(unsupported(&format!("<{q}> on <{hname}>"), at)),
            _ => Ok(()),
        }
    };
    Ok(match hname {
        "ci" => {
            check_q("")?;
            Ast::Call(text(head).trim().to_string(), args)
        }
        "csymbol" => {
            check_q("")?;
            match head.attribute("definitionURL").and_then(|u| u.strip_prefix(SYMBOLS)) {
                Some("delay") => Ast::Op(Kind::Delay, args),
                Some("rateOf") => Ast::Op(Kind::RateOf, args),
                _ => return Err(unsupported(&format!("csymbol {:?}", head.attribute("definitionURL").unwrap_or("")), at)),
            }
        }
        "root" => {
            check_q("degree")?;
            let deg = qualifier.map(|q| q.1).unwrap_or(Ast::Num(2.0));
            let mut kids = vec![deg];
            kids.extend(args);
            Ast::Op(Kind::Root, kids)
        }
        "log" => {
            check_q("logbase")?;
            let base = qualifier.map(|q| q.1).unwrap_or(Ast::Num(10.0));
            let mut kids = vec![base];
            kids.extend(args);
            Ast::Op(Kind::Log, kids)
        }
        other => {
            check_q("")?;
            if !v2 && matches!(other, "max" | "min") {
                // libsbml refuses them on reading a Version 1 document: MathML of Level 3 Version 2
                return Err(unsupported(&format!("MathML <{other}> in SBML Level 3 Version 1 (it is Version 2)"), at));
            }
            Ast::Op(kind_of(other), args)
        }
    })
}
