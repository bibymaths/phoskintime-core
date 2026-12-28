//! MathML as the validator reads it: an expression tree with libSBML's node types (so that the rules see what
//! libSBML's rules see: a `<logbase>` or `<degree>` is a child where it stands; `<log/>` or `<root/>` with one
//! argument gets the base 10 or the degree 2, with units `dimensionless`, as its first child; a unary `<minus/>` is a
//! minus with one child; an n-ary `<plus/>` or `<times/>` is binary nodes nested to the left; `<infinity/>` and
//! `<notanumber/>` are reals), and the MathML consistency rules (102xx) on it ([`check`], in `math_rules.rs`).

use roxmltree::Node;

use super::doc::{Doc, N};

#[path = "math_rules.rs"]
mod rules;
pub use rules::{check, check_packages};
use super::Log;

pub const MATHML: &str = "http://www.w3.org/1998/Math/MathML";
const SYMBOLS: &str = "http://www.sbml.org/sbml/symbols/";

/// The rules of this module (libSBML's MathML consistency validator; 10220 is raised while reading).
pub const RULES: &[u32] = &[
    10208, 10209, 10210, 10211, 10212, 10213, 10214, 10215, 10216, 10217, 10218, 10219, 10221, 10222, 10223, 10224, 10225,
];

#[derive(Clone, Debug, PartialEq)]
pub enum Ty {
    Integer(i64),
    Real(f64),
    /// `e-notation` (mantissa, exponent) and its value.
    RealE(f64),
    Rational(i64, i64),
    Name(String),
    Time,
    Avogadro,
    E,
    Pi,
    True,
    False,
    /// An operator or built-in function, by its MathML element name (`plus`, `times`, `log`, `piecewise`,
    /// `lambda`, ...).
    Op(&'static str),
    /// A call of a function definition (`<apply><ci>f</ci>...`).
    Call(String),
    Delay,
    RateOf,
    /// A `<csymbol>` of an unknown definitionURL, or an element this reader does not know.
    Unknown(String),
}

#[derive(Clone, Debug)]
pub struct Node2 {
    pub ty: Ty,
    pub kids: Vec<Node2>,
    /// Level 3: a `<cn>`'s `sbml:units`.
    pub units: Option<String>,
    /// A lambda's `<bvar>` (an argument name).
    pub bvar: bool,
    pub pos: (u32, u32),
    /// A number unique to a node read from the document (0 for a node made by [`Node2::replace_args`]), so that
    /// analyses can remember results per node without keying them by address.
    pub uid: u64,
}

impl Node2 {
    fn new(ty: Ty, pos: (u32, u32)) -> Node2 {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let uid = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed).max(1);
        Node2 { ty, kids: vec![], units: None, bvar: false, pos, uid }
    }

    pub fn is_number(&self) -> bool {
        matches!(self.ty, Ty::Integer(_) | Ty::Real(_) | Ty::RealE(_) | Ty::Rational(..))
    }
    pub fn is_integer(&self) -> bool {
        matches!(self.ty, Ty::Integer(_))
    }
    pub fn is_real(&self) -> bool {
        matches!(self.ty, Ty::Real(_) | Ty::RealE(_) | Ty::Rational(..))
    }
    pub fn value(&self) -> Option<f64> {
        Some(match self.ty {
            Ty::Integer(i) => i as f64,
            Ty::Real(v) | Ty::RealE(v) => v,
            Ty::Rational(n, d) => n as f64 / d as f64,
            _ => return None,
        })
    }
    pub fn name(&self) -> Option<&str> {
        match &self.ty {
            Ty::Name(n) | Ty::Call(n) => Some(n),
            _ => None,
        }
    }
    pub fn op(&self) -> Option<&'static str> {
        match self.ty {
            Ty::Op(o) => Some(o),
            _ => None,
        }
    }
    pub fn is_op(&self, o: &str) -> bool {
        self.op() == Some(o)
    }

    /// Every node of the tree, depth first (pre-order).
    pub fn walk<'s>(&'s self, f: &mut impl FnMut(&'s Node2)) {
        f(self);
        for k in &self.kids {
            k.walk(f);
        }
    }

    /// The names (`<ci>`) used in the tree (bvars excluded).
    pub fn names(&self) -> Vec<&str> {
        let mut out = vec![];
        self.walk(&mut |n| {
            if let Ty::Name(s) = &n.ty {
                if !n.bvar {
                    out.push(s.as_str());
                }
            }
        });
        out
    }

    /// A lambda's argument names and body.
    pub fn lambda(&self) -> Option<(Vec<&str>, Option<&Node2>)> {
        if !self.is_op("lambda") {
            return None;
        }
        let args = self.kids.iter().filter(|k| k.bvar).filter_map(|k| k.name()).collect();
        Some((args, self.kids.iter().find(|k| !k.bvar)))
    }

    /// The tree with each name in `args` replaced by the matching node of `with` (libSBML's `replaceArgument`).
    pub fn replace_args(&self, args: &[&str], with: &[Node2]) -> Node2 {
        if let Ty::Name(n) = &self.ty {
            if let Some(i) = args.iter().position(|a| a == n) {
                if let Some(w) = with.get(i) {
                    return w.clone();
                }
            }
        }
        let mut c = Node2 { kids: vec![], ..self.clone_top() };
        c.uid = 0;
        c.kids = self.kids.iter().map(|k| k.replace_args(args, with)).collect();
        c
    }

    /// The node without its children.
    fn clone_top(&self) -> Node2 {
        Node2 { ty: self.ty.clone(), kids: vec![], units: self.units.clone(), bvar: self.bvar, pos: self.pos, uid: self.uid }
    }
}

/// The math of an element: its tree (`None`: an empty `<math/>`, or one libSBML cannot read).
#[derive(Clone, Debug)]
pub struct Math {
    pub root: Option<Node2>,
    pub pos: (u32, u32),
}

fn pos(n: N) -> (u32, u32) {
    super::doc::pos(n)
}

fn elements<'a>(n: N<'a>) -> impl Iterator<Item = N<'a>> {
    n.children().filter(|c| c.is_element())
}

fn text(n: Node) -> String {
    n.children().filter(|c| c.is_text()).filter_map(|c| c.text()).collect()
}

/// Reads a `<math>` element.
pub fn read(m: N, d: &Doc, log: &mut Log) -> Math {
    let mut r = Reader { d, log };
    let root = elements(m).next().and_then(|c| r.node(c));
    Math { root, pos: pos(m) }
}

struct Reader<'d, 'a, 'l> {
    d: &'d Doc<'a>,
    log: &'l mut Log,
}

const OPS: &[&str] = &[
    "plus", "minus", "times", "divide", "power", "root", "abs", "exp", "ln", "log", "floor", "ceiling", "factorial",
    "and", "or", "xor", "not", "eq", "neq", "gt", "lt", "geq", "leq", "sin", "cos", "tan", "sec", "csc", "cot", "sinh",
    "cosh", "tanh", "sech", "csch", "coth", "arcsin", "arccos", "arctan", "arcsec", "arccsc", "arccot", "arcsinh",
    "arccosh", "arctanh", "arcsech", "arccsch", "arccoth", "max", "min", "rem", "quotient", "implies",
];

fn op_name(s: &str) -> Option<&'static str> {
    OPS.iter().find(|o| **o == s).copied()
}

impl Reader<'_, '_, '_> {
    fn node(&mut self, n: N) -> Option<Node2> {
        let p = pos(n);
        let name = n.tag_name().name();
        Some(match name {
            "cn" => {
                let ty = n.attribute("type").unwrap_or("real");
                let parts: Vec<String> = {
                    let mut parts = vec![String::new()];
                    for c in n.children() {
                        if c.is_text() {
                            parts.last_mut().expect("part").push_str(c.text().unwrap_or(""));
                        } else if c.is_element() && c.tag_name().name() == "sep" {
                            parts.push(String::new());
                        }
                    }
                    parts
                };
                let f = |s: &str| s.trim().parse::<f64>().unwrap_or(f64::NAN);
                let i = |s: &str| s.trim().parse::<i64>().unwrap_or(0);
                let t = match ty {
                    "integer" => Ty::Integer(i(&parts[0])),
                    "e-notation" => {
                        let m = f(&parts[0]);
                        let e = parts.get(1).map(|s| i(s)).unwrap_or(0);
                        Ty::RealE(m * 10f64.powf(e as f64))
                    }
                    "rational" => Ty::Rational(i(&parts[0]), parts.get(1).map(|s| i(s)).unwrap_or(1)),
                    _ => Ty::Real(f(&parts[0])),
                };
                let mut x = Node2::new(t, p);
                x.units = n.attributes().find(|a| a.name() == "units" && a.namespace().is_some()).map(|a| a.value().to_string());
                x
            }
            "ci" => Node2::new(Ty::Name(text(n).trim().to_string()), p),
            "csymbol" => {
                let url = n.attribute("definitionURL").unwrap_or("");
                let t = match url.strip_prefix(SYMBOLS) {
                    Some("time") => Ty::Time,
                    Some("avogadro") => Ty::Avogadro,
                    Some("delay") => Ty::Delay,
                    Some("rateOf") => Ty::RateOf,
                    _ => Ty::Unknown(url.to_string()),
                };
                Node2::new(t, p)
            }
            "true" => Node2::new(Ty::True, p),
            "false" => Node2::new(Ty::False, p),
            "pi" => Node2::new(Ty::Pi, p),
            "exponentiale" => Node2::new(Ty::E, p),
            "infinity" => Node2::new(Ty::Real(f64::INFINITY), p),
            "notanumber" => Node2::new(Ty::Real(f64::NAN), p),
            "semantics" => return elements(n).next().and_then(|c| self.node(c)),
            "apply" => {
                let mut it = elements(n);
                // an empty `<apply/>`: libSBML reads a node of unknown type without children
                let Some(head) = it.next() else { return Some(Node2::new(Ty::Unknown("apply".into()), p)) };
                // `<apply><apply>...</apply> args</apply>`: libSBML reads the inner apply into the node and adds the
                // outer arguments to it (an n-ary plus or times again nested to the left)
                if head.tag_name().name() == "apply" {
                    let mut x = self.node(head)?;
                    for c in it {
                        let k = match c.tag_name().name() {
                            "degree" | "logbase" => elements(c).next().and_then(|e| self.node(e)),
                            _ => self.node(c),
                        };
                        let Some(k) = k else { continue };
                        if matches!(x.ty, Ty::Op("plus" | "times")) && x.kids.len() == 2 {
                            let mut up = Node2::new(x.ty.clone(), x.pos);
                            up.kids = std::mem::take(&mut x.kids);
                            x.kids.push(up);
                        }
                        x.kids.push(k);
                    }
                    return Some(x);
                }
                // a `<degree>` or `<logbase>` is a child in its place (libSBML reads it so)
                let mut kids = vec![];
                for c in it {
                    let k = match c.tag_name().name() {
                        "degree" | "logbase" => elements(c).next().and_then(|e| self.node(e)),
                        _ => self.node(c),
                    };
                    if let Some(k) = k {
                        kids.push(k);
                    }
                }
                let hp = pos(head);
                let ty = match head.tag_name().name() {
                    "ci" => Ty::Call(text(head).trim().to_string()),
                    "csymbol" => match head.attribute("definitionURL").unwrap_or("").strip_prefix(SYMBOLS) {
                        Some("delay") => Ty::Delay,
                        Some("rateOf") => Ty::RateOf,
                        Some("time") => Ty::Time,
                        Some("avogadro") => Ty::Avogadro,
                        _ => Ty::Unknown(head.attribute("definitionURL").unwrap_or("").to_string()),
                    },
                    h => match op_name(h) {
                        Some(o) => Ty::Op(o),
                        None => Ty::Unknown(h.to_string()),
                    },
                };
                // libSBML's defaults for a logarithm or root of one argument: base 10, degree 2, both dimensionless
                if kids.len() == 1 {
                    let dflt = match ty {
                        Ty::Op("log") => Some(10),
                        Ty::Op("root") => Some(2),
                        _ => None,
                    };
                    if let Some(v) = dflt {
                        let mut b = Node2::new(Ty::Integer(v), hp);
                        b.units = Some("dimensionless".into());
                        kids.insert(0, b);
                    }
                }
                // libSBML reads an n-ary `<plus/>` or `<times/>` as binary nodes nested to the left:
                // plus(a, b, c) is plus(plus(a, b), c)
                if matches!(ty, Ty::Op("plus" | "times")) && kids.len() > 2 {
                    let mut it = kids.into_iter();
                    let mut acc = Node2::new(ty.clone(), hp);
                    acc.kids.extend(it.by_ref().take(2));
                    for k in it {
                        let mut up = Node2::new(ty.clone(), hp);
                        up.kids = vec![acc, k];
                        acc = up;
                    }
                    return Some(acc);
                }
                let mut x = Node2::new(ty, hp);
                x.kids = kids;
                x
            }
            "piecewise" => {
                let mut x = Node2::new(Ty::Op("piecewise"), p);
                for c in elements(n) {
                    match c.tag_name().name() {
                        "piece" => {
                            for e in elements(c) {
                                if let Some(k) = self.node(e) {
                                    x.kids.push(k);
                                }
                            }
                        }
                        "otherwise" => {
                            if let Some(k) = elements(c).next().and_then(|e| self.node(e)) {
                                x.kids.push(k);
                            }
                        }
                        _ => {}
                    }
                }
                x
            }
            "lambda" => {
                let mut x = Node2::new(Ty::Op("lambda"), p);
                for c in elements(n) {
                    if c.tag_name().name() == "bvar" {
                        if let Some(ci) = elements(c).next() {
                            let mut b = Node2::new(Ty::Name(text(ci).trim().to_string()), pos(ci));
                            b.bvar = true;
                            x.kids.push(b);
                        }
                    } else if let Some(k) = self.node(c) {
                        x.kids.push(k);
                    }
                }
                x
            }
            other => {
                let _ = (&self.d, &mut self.log);
                Node2::new(Ty::Unknown(other.to_string()), p)
            }
        })
    }
}

