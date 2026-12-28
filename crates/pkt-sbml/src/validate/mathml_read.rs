//! libSBML's MathML reader (`readMathML` in math/MathML.cpp) as far as it reports problems: it reads a `<math>`
//! element as a stream of XML tokens (start, end, text; an empty element is one token that both starts and ends)
//! and logs 10201-10207, 10220, 10218 (a `<piece>` or `<otherwise>` with the wrong number of children), 10311 (a
//! `<cn>` units syntax) and 99219-99225 while it builds the expression. Ported over the same token stream, so
//! its recoveries (and their knock-on errors) are libSBML's.

use roxmltree::Node;

use super::schema::internal_sid;
use super::Log;

/// The rules this reader reports.
pub const RULES: &[u32] = &[10201, 10202, 10203, 10204, 10205, 10206, 10207, 10220, 99219, 99220, 99221, 99222, 99223, 99224, 99225];

type N<'a> = Node<'a, 'a>;

/// libSBML's `MATHML_ELEMENTS` (searched ignoring case).
const ELEMENTS: &[&str] = &[
    "abs", "and", "annotation", "annotation-xml", "apply", "arccos", "arccosh", "arccot", "arccoth", "arccsc", "arccsch",
    "arcsec", "arcsech", "arcsin", "arcsinh", "arctan", "arctanh", "bvar", "ceiling", "ci", "cn", "cos", "cosh", "cot",
    "coth", "csc", "csch", "csymbol", "degree", "divide", "eq", "exp", "exponentiale", "factorial", "false", "floor",
    "geq", "gt", "infinity", "lambda", "leq", "ln", "log", "logbase", "lt", "math", "minus", "neq", "not", "notanumber",
    "or", "otherwise", "pi", "piece", "piecewise", "plus", "power", "root", "sec", "sech", "semantics", "sep", "sin",
    "sinh", "tan", "tanh", "times", "true", "xor",
];

/// The l3v2extendedmath elements (core in Level 3 Version 2).
const EXTENDED: &[&str] = &["max", "min", "quotient", "rateOf", "rem", "implies"];

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Start,
    Empty,
    End,
    Text,
    Eof,
}

#[derive(Clone, Copy)]
struct Tok<'a> {
    kind: Kind,
    name: &'a str,
    uri: &'a str,
    prefix: &'a str,
    node: Option<N<'a>>,
    pos: (u32, u32),
}

impl<'a> Tok<'a> {
    fn is_start(&self) -> bool {
        matches!(self.kind, Kind::Start | Kind::Empty)
    }
    fn is_end(&self) -> bool {
        matches!(self.kind, Kind::End | Kind::Empty)
    }
    fn is_end_for(&self, e: &Tok) -> bool {
        self.kind == Kind::End && self.name == e.name && self.uri == e.uri
    }
    fn chars(&self) -> &'a str {
        match (self.kind, self.node) {
            (Kind::Text, Some(n)) => n.text().unwrap_or(""),
            _ => "",
        }
    }
    fn attr(&self, k: &str) -> Option<&'a str> {
        let n = self.node?;
        if !self.is_start() {
            return None;
        }
        n.attributes().find(|a| a.name() == k).map(|a| a.value())
    }
}

#[derive(Clone, Copy, PartialEq, Default)]
enum Ty {
    #[default]
    Unknown,
    Name,
    Function,
    Number,
    True,
    False,
    Pi,
    E,
    Piecewise,
    Lambda,
    Plus,
    Times,
    Log,
    Root,
    Other,
}

#[derive(Default)]
struct Ast {
    ty: Ty,
    children: usize,
}

struct Reader<'a, 'l> {
    toks: Vec<Tok<'a>>,
    i: usize,
    l: u32,
    v: u32,
    log: &'l mut Log,
}

use super::doc::pos_at as line_col;

fn tokens<'a>(n: N<'a>, out: &mut Vec<Tok<'a>>) {
    let text = n.document().input_text();
    let r = n.range();
    if n.is_text() {
        out.push(Tok { kind: Kind::Text, name: "", uri: "", prefix: "", node: Some(n), pos: line_col(text, r.start) });
        return;
    }
    if !n.is_element() {
        return;
    }
    let name = n.tag_name().name();
    let uri = n.tag_name().namespace().unwrap_or("");
    let raw = &text[r.start + 1..];
    let qend = raw.find(|c: char| c.is_ascii_whitespace() || c == '>' || c == '/').unwrap_or(raw.len());
    let prefix = raw[..qend].split_once(':').map_or("", |(p, _)| p);
    let empty = text[..r.end].ends_with("/>");
    let pos = line_col(text, r.start);
    out.push(Tok { kind: if empty { Kind::Empty } else { Kind::Start }, name, uri, prefix, node: Some(n), pos });
    if empty {
        return;
    }
    for c in n.children() {
        tokens(c, out);
    }
    let end = text[..r.end].rfind("</").unwrap_or(r.start);
    out.push(Tok { kind: Kind::End, name, uri, prefix, node: Some(n), pos: line_col(text, end) });
}

/// Reads one `<math>` element as libSBML does; `prefix` is the prefix its elements must have (non-empty only when
/// the MathML namespace is declared, with that prefix, on `<sbml>` and not on the `<math>`).
pub fn read(math: N, prefix: &str, level: u32, version: u32, log: &mut Log) {
    let mut toks = vec![];
    tokens(math, &mut toks);
    let mut r = Reader { toks, i: 0, l: level, v: version, log };
    r.read_top(prefix);
}

fn is_node_tag(name: &str) -> bool {
    matches!(
        name,
        "apply" | "cn" | "ci" | "csymbol" | "true" | "false" | "notanumber" | "pi" | "infinity" | "exponentiale" | "semantics" | "piecewise"
    )
}

impl<'a, 'l> Reader<'a, 'l> {
    fn good(&self) -> bool {
        self.i < self.toks.len()
    }
    fn peek(&self) -> Tok<'a> {
        self.toks.get(self.i).copied().unwrap_or(Tok { kind: Kind::Eof, name: "", uri: "", prefix: "", node: None, pos: (0, 0) })
    }
    fn next(&mut self) -> Tok<'a> {
        let t = self.peek();
        if self.good() {
            self.i += 1;
        }
        t
    }
    fn skip_text(&mut self) {
        while self.good() && self.peek().kind == Kind::Text {
            self.next();
        }
    }
    fn skip_past_end(&mut self, e: &Tok) {
        if e.is_end() {
            return;
        }
        while self.good() && !self.peek().is_end_for(e) {
            self.next();
        }
        self.next();
    }
    fn err(&mut self, id: u32, t: &Tok, msg: impl Into<String>) {
        self.log.add(id, t.pos, msg);
    }
    fn check_prefix(&mut self, t: &Tok, reqd: &str) {
        if !reqd.is_empty() && t.prefix != reqd {
            let m = format!("Element <{}> should have prefix \"{reqd}\".", t.name);
            self.err(10201, t, m);
        }
    }

    fn read_top(&mut self, reqd: &str) {
        self.skip_text();
        let first = self.peek();
        self.check_prefix(&first, reqd);
        if first.name != "math" {
            let mut node = Ast::default();
            self.read_node(&mut node, reqd);
            return;
        }
        let elem = self.next();
        if elem.kind == Kind::Empty {
            return;
        }
        self.skip_text();
        let n1 = self.peek();
        self.check_prefix(&n1, reqd);
        let mut node = Ast::default();
        if is_node_tag(n1.name) || n1.name == "lambda" {
            self.read_node(&mut node, reqd);
        } else {
            let m = format!("<{}> cannot be used directly following a <math> tag.", n1.name);
            self.err(99224, &n1, m);
        }
        self.skip_text();
        let e1 = self.peek();
        if !e1.is_end_for(&elem) && !self.log.issues.iter().any(|i| i.id == 99219) {
            let m = format!("Unexpected element encountered. The element <{}> should not be encountered here.", e1.name);
            self.err(10201, &elem, m);
        }
        self.skip_past_end(&elem);
    }

    fn read_node(&mut self, node: &mut Ast, reqd: &str) {
        let (l, v) = (self.l, self.v);
        self.skip_text();
        let p = self.peek();
        if p.name == "math" && p.is_end() {
            self.check_prefix(&p, reqd);
            self.skip_past_end(&p);
            return;
        }
        let elem = self.next();
        let name = elem.name;
        let mut found = ELEMENTS.iter().any(|e| e.eq_ignore_ascii_case(name));
        if !found && l > 2 && v > 1 && EXTENDED.contains(&name) {
            found = true;
        }
        if !found {
            self.err(10202, &elem, format!("<{name}> is not valid in SBML Level {l} Version {v}."));
        }
        self.check_prefix(&elem, reqd);
        let has = |k: &str| elem.attr(k).is_some_and(|x| !x.is_empty());
        if has("type") && name != "cn" {
            self.err(10206, &elem, "");
        }
        if has("encoding") && name != "csymbol" {
            self.err(10203, &elem, "");
        }
        if has("definitionURL") {
            let ok = name == "csymbol" || name == "semantics" || ((l > 2 || (l == 2 && v == 5)) && name == "ci");
            if !ok {
                self.err(10204, &elem, "");
            }
        }
        if has("units") {
            if l > 2 {
                if name != "cn" {
                    self.err(10220, &elem, "");
                }
            } else {
                self.err(99225, &elem, "");
            }
        }
        if name == "apply" || name == "lambda" || name == "piecewise" {
            if name == "apply" {
                if elem.is_end() {
                    return;
                }
                self.skip_text();
                let nn = self.peek().name;
                if matches!(nn, "bvar" | "piece" | "otherwise" | "logbase" | "degree" | "lambda" | "semantics") {
                    let m = format!("<{nn}> is not an operator and cannot be used directly following an <apply> tag.");
                    self.err(99219, &elem, m);
                }
                self.read_node(node, reqd);
                if node.ty == Ty::Name {
                    node.ty = Ty::Function;
                }
                match node.ty {
                    Ty::Number => {
                        self.err(99219, &elem, "A number is not an operator and cannot be used directly following an <apply> tag.");
                        return;
                    }
                    Ty::True | Ty::False | Ty::Pi | Ty::E => {
                        self.err(99219, &elem, "A constant is not an operator and cannot be used directly following an <apply> tag.");
                        return;
                    }
                    Ty::Piecewise => {
                        self.err(99219, &elem, "A <piecewise> element is not an operator and cannot be used directly following an <apply> tag.");
                        return;
                    }
                    _ => {}
                }
            } else if name == "lambda" {
                node.ty = Ty::Lambda;
            } else {
                node.ty = Ty::Piecewise;
            }
            while self.good() && !self.peek().is_end_for(&elem) {
                self.skip_text();
                if self.peek().is_end_for(&elem) {
                    continue;
                }
                let ty = node.ty;
                if (ty == Ty::Plus || ty == Ty::Times) && node.children == 2 {
                    // reduceBinary: the two children become one
                    node.children = 1;
                }
                if ty == Ty::True || ty == Ty::False {
                    break;
                }
                let mut child = Ast::default();
                let mut add = true;
                let pk = self.peek();
                if pk.name == "math" && pk.is_start() {
                    self.err(99224, &elem, "<math> incorrectly used.");
                    add = false;
                }
                self.read_node(&mut child, reqd);
                self.skip_text();
                let nn = self.peek().name;
                if elem.name == "lambda" && nn != "lambda" && nn != "bvar" && !is_node_tag(nn) {
                    let m = format!("<{nn}> cannot be used directly following a <bvar> element.");
                    self.err(99224, &elem, m);
                }
                if nn == "math" {
                    break;
                }
                if add {
                    node.children += 1;
                }
                if nn == "piece" {
                    if node.children % 2 != 0 {
                        self.err(10218, &elem, "The <piece> element should have two child elements.");
                    }
                } else if nn == "otherwise" && node.children % 2 != 1 {
                    self.err(10218, &elem, "The <otherwise> element should have one child element.");
                }
                if nn == "piece" && self.good() {
                    self.next();
                }
            }
        } else if name == "bvar" {
            self.read_node(node, reqd);
        } else if matches!(name, "degree" | "logbase" | "piece" | "otherwise") {
            self.read_node(node, reqd);
            if name == "piece" {
                return;
            }
        } else if name == "semantics" {
            self.read_node(node, reqd);
            self.skip_text();
            while self.good() && !self.peek().is_end_for(&elem) {
                let e1 = self.peek();
                if is_node_tag(e1.name) && e1.is_start() {
                    let m = format!("Unexpected element encountered. The element <{}> should not be encountered here.", e1.name);
                    self.err(10201, &e1, m);
                    self.skip_past_end(&e1);
                }
                let pn = self.peek().name;
                if pn == "annotation" || pn == "annotation-xml" {
                    // XMLNode(stream): the element and its content
                    let a = self.next();
                    if a.is_start() && !a.is_end() {
                        let mut depth = 1usize;
                        while self.good() && depth > 0 {
                            let t = self.next();
                            match t.kind {
                                Kind::Start => depth += 1,
                                Kind::End => depth -= 1,
                                _ => {}
                            }
                        }
                    }
                } else {
                    self.next();
                }
            }
        } else {
            self.set_type(node, &elem);
        }
        // checkFunctionArgs: log(x) and root(x) get their default first argument
        if node.children == 1 && (node.ty == Ty::Log || node.ty == Ty::Root) {
            node.children = 2;
        }
        if name == "otherwise" {
            while self.peek().kind == Kind::Text {
                self.next();
            }
            if !self.peek().is_end_for(&elem) {
                self.err(10218, &elem, "The <otherwise> element should have one child element.");
            }
        }
        self.skip_past_end(&elem);
    }

    fn set_type(&mut self, node: &mut Ast, elem: &Tok<'a>) {
        let name = elem.name;
        match name {
            "ci" | "csymbol" => {
                if name == "csymbol" {
                    let url = elem.attr("definitionURL").unwrap_or("");
                    let ty = match url {
                        "http://www.sbml.org/sbml/symbols/time" => Some((Ty::Name, false)),
                        "http://www.sbml.org/sbml/symbols/delay" => Some((Ty::Function, false)),
                        "http://www.sbml.org/sbml/symbols/avogadro" => Some((Ty::Name, true)),
                        "http://www.sbml.org/sbml/symbols/rateOf" => Some((Ty::Function, true)),
                        _ => None,
                    };
                    match ty {
                        Some((t, l3)) if self.l >= 2 && !(self.l < 3 && l3) => node.ty = t,
                        _ => self.err(10205, elem, ""),
                    }
                } else {
                    node.ty = Ty::Name;
                }
                self.next();
            }
            "cn" => self.set_type_cn(node, elem),
            "notanumber" | "infinity" => node.ty = Ty::Number,
            _ => {
                let lower = name.to_ascii_lowercase();
                node.ty = match lower.as_str() {
                    "true" => Ty::True,
                    "false" => Ty::False,
                    "pi" => Ty::Pi,
                    "exponentiale" => Ty::E,
                    "plus" => Ty::Plus,
                    "times" => Ty::Times,
                    "log" => Ty::Log,
                    "root" => Ty::Root,
                    "piecewise" => Ty::Piecewise,
                    "lambda" => Ty::Lambda,
                    "apply" => Ty::Function,
                    "ci" => Ty::Name,
                    "annotation" | "annotation-xml" | "bvar" | "degree" | "logbase" | "otherwise" | "piece" | "semantics" | "sep"
                    | "math" => Ty::Unknown,
                    l if ELEMENTS.contains(&l) => Ty::Other,
                    _ if self.l > 2 && self.v > 1 && EXTENDED.contains(&name) => Ty::Other,
                    _ => node.ty,
                };
            }
        }
    }

    fn set_type_cn(&mut self, node: &mut Ast, elem: &Tok<'a>) {
        let ty = elem.attr("type").unwrap_or("real");
        let units = elem.attr("units").unwrap_or("");
        if !internal_sid(units) {
            self.err(10311, elem, format!("The units attribute '{units}' does not conform to the syntax."));
        }
        match ty {
            "real" => {
                let t = self.next().chars();
                node.ty = Ty::Number;
                if !read_double(t).is_some_and(f64::is_finite) {
                    self.err(99220, elem, "");
                }
            }
            "integer" => {
                let t = self.next().chars();
                node.ty = Ty::Number;
                if read_int(t).is_none() {
                    self.err(99221, elem, "");
                }
            }
            "e-notation" => {
                let m = read_double(self.next().chars());
                let mut e: Option<i64> = Some(0);
                if self.peek().name == "sep" {
                    self.next();
                    e = read_long(self.next().chars());
                }
                node.ty = Ty::Number;
                let ok = match (m, e) {
                    (Some(m), Some(e)) => (m * 10f64.powf(e as f64)).is_finite() || m == 0.0,
                    _ => false,
                };
                if !ok {
                    self.err(99222, elem, "");
                }
            }
            "rational" => {
                let n = read_int(self.next().chars());
                let mut d = Some(1);
                if self.peek().name == "sep" {
                    self.next();
                    d = read_int(self.next().chars());
                }
                node.ty = Ty::Number;
                if n.is_none() || d.is_none() {
                    self.err(99223, elem, "");
                }
            }
            _ => self.err(10207, elem, ""),
        }
    }
}

/// C++ `istream >> double` (libstdc++): leading white space, then the longest decimal number; `None` if there is
/// none or it overflows.
fn read_double(s: &str) -> Option<f64> {
    let s = s.trim_start_matches([' ', '\t', '\n', '\r', '\u{b}', '\u{c}']);
    let b = s.as_bytes();
    let mut i = 0;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let d0 = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    let mut digits = i - d0;
    if i < b.len() && b[i] == b'.' {
        i += 1;
        let f0 = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        digits += i - f0;
    }
    if digits == 0 {
        return None;
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let mut j = i + 1;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
            j += 1;
        }
        let e0 = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j > e0 {
            i = j;
        } else {
            // libstdc++ reads the 'e' (and sign) and then fails
            return None;
        }
    }
    let v: f64 = s[..i].parse().ok()?;
    v.is_finite().then_some(v)
}

/// C++ `istream >> long`: leading white space, sign, digits; `None` if none or out of range.
fn read_long(s: &str) -> Option<i64> {
    let s = s.trim_start_matches([' ', '\t', '\n', '\r', '\u{b}', '\u{c}']);
    let b = s.as_bytes();
    let mut i = 0;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    let d0 = i;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if i == d0 {
        return None;
    }
    s[..i].parse().ok()
}

/// C++ `istream >> int` (32 bits).
fn read_int(s: &str) -> Option<i32> {
    read_long(s).and_then(|v| i32::try_from(v).ok())
}
