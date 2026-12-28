//! The entities a document's internal DTD subset declares, as expat (libSBML's XML parser) keeps them: general
//! entities, first declaration wins; character references in a value replaced when it is declared; after a
//! parameter-entity reference the later declarations are ignored (expat does not read parameter entities unless the
//! document is standalone) and a reference to an undeclared entity is skipped. External entities are never
//! fetched: in content their references are skipped, in an attribute value refused. Also expat's billion-laughs
//! accounting ([`Acct`]) and the expanded document the tree is built from ([`Dtd::expand`]).

use std::collections::HashMap;

#[derive(Clone, Debug, PartialEq)]
pub enum Ent {
    /// Replacement text.
    Internal(String),
    External,
    /// An unparsed (NDATA) entity.
    Unparsed,
}

#[derive(Debug, Default)]
pub struct Dtd {
    pub ents: HashMap<String, Ent>,
    /// The subset references a parameter entity (and the document is not standalone): undeclared entities are
    /// skipped, not errors.
    pub skip_undeclared: bool,
    /// The document type declaration's byte span.
    pub span: (usize, usize),
    cost: std::cell::RefCell<HashMap<String, u64>>,
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\n' | b'\r') {
        i += 1;
    }
    i
}

fn name_end(t: &str, i: usize) -> usize {
    t[i..].find(|c: char| c.is_whitespace() || matches!(c, '>' | '"' | '\'' | ';' | '%' | '[' | ']')).map_or(t.len(), |k| i + k)
}

/// A quoted literal at `i`: (its content, the offset after it).
fn literal(t: &str, i: usize) -> Option<(&str, usize)> {
    let q = *t.as_bytes().get(i)?;
    if q != b'"' && q != b'\'' {
        return None;
    }
    let k = t[i + 1..].find(q as char)?;
    Some((&t[i + 1..i + 1 + k], i + 2 + k))
}

/// Character references replaced (expat's `storeEntityValue`); other text as written.
fn store_value(v: &str) -> String {
    let mut out = String::new();
    let mut rest = v;
    while let Some(k) = rest.find("&#") {
        out.push_str(&rest[..k]);
        let r = &rest[k + 2..];
        let Some(e) = r.find(';') else {
            out.push_str(&rest[k..]);
            rest = "";
            break;
        };
        let n = match r[..e].strip_prefix('x') {
            Some(h) => u32::from_str_radix(h, 16).ok(),
            None => r[..e].parse().ok(),
        };
        match n.and_then(char::from_u32) {
            Some(c) => out.push(c),
            None => out.push_str(&rest[k..k + 3 + e]),
        }
        rest = &r[e + 1..];
    }
    out.push_str(rest);
    out
}

/// The internal subset of the document type declaration in the prolog, if it declares or references anything.
pub fn parse(t: &str) -> Option<Dtd> {
    let b = t.as_bytes();
    let start = t.find("<!DOCTYPE")?;
    // only in the prolog: before it nothing but the XML declaration, processing instructions, comments, space
    let mut k = 0;
    while let Some(o) = t[k..start].find('<').map(|o| k + o) {
        let close = if t[o..].starts_with("<?") { "?>" } else if t[o..].starts_with("<!--") { "-->" } else { return None };
        k = t[o..].find(close).map(|e| o + e + close.len())?;
        if k > start {
            return None;
        }
    }
    let mut i = start + 9;
    let mut quote = None;
    while i < b.len() {
        match (quote, b[i]) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), _) => {}
            (None, b'"' | b'\'') => quote = Some(b[i]),
            (None, b'[') => break,
            (None, b'>') => return None,
            _ => {}
        }
        i += 1;
    }
    i += 1;
    let standalone = t[..start].find("standalone").is_some_and(|k| t[k..start].contains("yes"));
    let mut d = Dtd::default();
    let mut keep = true;
    loop {
        i = skip_ws(b, i);
                match b.get(i)? {
            b']' => {
                let e = t[i..].find('>').map(|k| i + k + 1)?;
                d.span = (start, e);
                break;
            }
            b'%' => {
                let e = name_end(t, i + 1);
                i = if b.get(e) == Some(&b';') { e + 1 } else { e.max(i + 1) };
                if !standalone {
                    keep = false;
                    d.skip_undeclared = true;
                }
            }
            _ if t[i..].starts_with("<!--") => {
                i = t[i..].find("-->").map(|k| i + k + 3)?;
            }
            _ if t[i..].starts_with("<?") => {
                i = t[i..].find("?>").map(|k| i + k + 2)?;
            }
            _ if t[i..].starts_with("<!ENTITY") => {
                i = skip_ws(b, i + 8);
                let pe = b.get(i) == Some(&b'%');
                if pe {
                    i = skip_ws(b, i + 1);
                }
                let ne = name_end(t, i);
                let name = &t[i..ne];
                i = skip_ws(b, ne);
                let ent = if let Some((v, e)) = literal(t, i) {
                    i = e;
                    Ent::Internal(store_value(v))
                } else {
                    let ext = if t[i..].starts_with("PUBLIC") { 2 } else { 1 };
                    i = skip_ws(b, i + 6);
                    for _ in 0..ext {
                        i = skip_ws(b, literal(t, i)?.1);
                    }
                    if t[i..].starts_with("NDATA") {
                        i = name_end(t, skip_ws(b, i + 5));
                        Ent::Unparsed
                    } else {
                        Ent::External
                    }
                };
                i = skip_ws(b, i);
                if b.get(i) != Some(&b'>') {
                    return None;
                }
                i += 1;
                if keep && !pe && !name.is_empty() && !d.ents.contains_key(name) {
                    d.ents.insert(name.to_string(), ent);
                }
            }
            _ if t[i..].starts_with("<!") => {
                let mut q = None;
                i += 2;
                while i < b.len() {
                    match (q, b[i]) {
                        (Some(x), c) if c == x => q = None,
                        (Some(_), _) => {}
                        (None, b'"' | b'\'') => q = Some(b[i]),
                        (None, b'>') => break,
                        _ => {}
                    }
                    i += 1;
                }
                i += 1;
            }
            _ => return None,
        }
    }
    Some(d)
}

impl Dtd {
    /// Bytes expat accounts as indirect when it expands entity `name` (every token of its text, one more per
    /// predefined entity, and each entity it references, expanded).
    pub fn cost(&self, name: &str) -> u64 {
        if let Some(c) = self.cost.borrow().get(name) {
            return *c;
        }
        let c = match self.ents.get(name) {
            Some(Ent::Internal(v)) => {
                // (no recursion here: a recursive entity is refused before it is accounted)
                self.cost.borrow_mut().insert(name.to_string(), 0);
                let mut c = v.len() as u64;
                for r in refs(v) {
                    c = c.saturating_add(if is_predefined(r) { 1 } else { self.cost(r) });
                }
                c
            }
            _ => 0,
        };
        self.cost.borrow_mut().insert(name.to_string(), c);
        c
    }
}

pub fn is_predefined(n: &str) -> bool {
    matches!(n, "lt" | "gt" | "amp" | "apos" | "quot")
}

/// The named references (`&name;`) of a text.
pub fn refs(v: &str) -> impl Iterator<Item = &str> {
    v.match_indices('&').filter_map(move |(k, _)| {
        let r = &v[k + 1..];
        let e = r.find(';')?;
        (!r.starts_with('#') && e > 0).then(|| &r[..e])
    })
}

/// expat's billion-laughs protection (defaults of 2.7.4): past 8 MiB of output, at most 100 times the input.
#[derive(Default)]
pub struct Acct {
    pub indirect: u64,
}

impl Acct {
    pub const THRESHOLD: u64 = 8 * 1024 * 1024;
    pub const FACTOR: f32 = 100.0;

    /// Whether the counts after the document's first `direct` bytes are tolerated.
    pub fn tolerated(&self, direct: u64) -> bool {
        let total = direct + self.indirect;
        total < Self::THRESHOLD || direct > 0 && (total as f32 / direct as f32) <= Self::FACTOR
    }
}

/// A document with its entities expanded (the tree is built from it) and where each of its bytes was in the
/// document: text copied from the document maps byte to byte, an expansion to its reference (expat reports what
/// an entity's text holds at the reference).
pub struct Expanded {
    pub text: String,
    /// (offset in `text`, offset in the document, whether it advances with the text)
    pub map: Vec<(usize, usize, bool)>,
}

/// A part of a text: a range copied as it is, or a named entity reference (not a character or predefined one)
/// at an offset, with the quote of the attribute value it is in.
type Part<'s> = (usize, usize, Option<(&'s str, Option<u8>)>);

/// The parts of `src`, read markup-aware.
fn walk(src: &str) -> Vec<Part<'_>> {
    let mut parts: Vec<Part> = vec![];
    let raw = |p: &mut Vec<Part>, s: usize, e: usize| {
        if e > s {
            p.push((s, e, None));
        }
    };
    let b = src.as_bytes();
    let mut i = 0;
    let mut from = 0;
    while i < b.len() {
        if b[i] == b'<' {
            let close = if src[i..].starts_with("<!--") {
                Some("-->")
            } else if src[i..].starts_with("<![CDATA[") {
                Some("]]>")
            } else if src[i..].starts_with("<?") {
                Some("?>")
            } else {
                None
            };
            if let Some(c) = close {
                i = src[i..].find(c).map_or(b.len(), |k| i + k + c.len());
                continue;
            }
            // a tag: references in its quoted values
            i += 1;
            let mut q: Option<u8> = None;
            while i < b.len() {
                match (q, b[i]) {
                    (None, b'>') => break,
                    (None, b'"' | b'\'') => q = Some(b[i]),
                    (Some(x), c) if c == x => q = None,
                    (Some(x), b'&') => {
                        if let Some(e) = src[i..].find(';').map(|k| i + k) {
                            let n = &src[i + 1..e];
                            if !n.starts_with('#') && !is_predefined(n) {
                                raw(&mut parts, from, i);
                                parts.push((i, i, Some((n, Some(x)))));
                                from = e + 1;
                            }
                            i = e;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            i += 1;
        } else if b[i] == b'&' {
            match src[i..].find(';').map(|k| i + k) {
                Some(e) => {
                    let n = &src[i + 1..e];
                    if !n.starts_with('#') && !is_predefined(n) {
                        raw(&mut parts, from, i);
                        parts.push((i, i, Some((n, None))));
                        from = e + 1;
                    }
                    i = e + 1;
                }
                None => i += 1,
            }
        } else {
            i += 1;
        }
    }
    raw(&mut parts, from, b.len());
    parts
}

impl Dtd {
    /// An entity's replacement text, its references expanded, as it stands in content or in a value quoted by `q`.
    fn expand_into(&self, name: &str, q: Option<u8>, out: &mut String) {
        let Some(Ent::Internal(v)) = self.ents.get(name) else { return };
        let raw_q = |s: usize, e: usize, out: &mut String| match q {
            None => out.push_str(&v[s..e]),
            Some(q) => {
                for c in v[s..e].chars() {
                    match c {
                        '"' if q == b'"' => out.push_str("&quot;"),
                        '\'' if q == b'\'' => out.push_str("&apos;"),
                        c => out.push(c),
                    }
                }
            }
        };
        if q.is_some() {
            // an attribute value: every reference expands in it
            let mut from = 0;
            for (k, _) in v.match_indices('&') {
                if k < from {
                    continue;
                }
                let Some(e) = v[k..].find(';').map(|e| k + e) else { continue };
                let n = &v[k + 1..e];
                if !n.starts_with('#') && !is_predefined(n) {
                    raw_q(from, k, out);
                    self.expand_into(n, q, out);
                    from = e + 1;
                }
            }
            raw_q(from, v.len(), out);
            return;
        }
        for (s, e, r) in walk(v) {
            match r {
                None => out.push_str(&v[s..e]),
                Some((n, qq)) => self.expand_into(n, qq, out),
            }
        }
    }

    /// The document with the entities expanded and its document type declaration left out (the document has
    /// passed the well-formedness check with these entities).
    pub fn expand(&self, t: &str) -> Expanded {
        let mut x = Expanded { text: String::with_capacity(t.len()), map: vec![] };
        let (ds, de) = self.span;
        x.map.push((0, 0, true));
        x.text.push_str(&t[..ds]);
        let body = &t[de..];
        for (s, e, r) in walk(body) {
            match r {
                None => {
                    x.map.push((x.text.len(), de + s, true));
                    x.text.push_str(&body[s..e]);
                }
                Some((n, q)) => {
                    x.map.push((x.text.len(), de + s, false));
                    self.expand_into(n, q, &mut x.text);
                }
            }
        }
        x
    }
}
