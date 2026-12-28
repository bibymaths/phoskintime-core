//! XML well-formedness as libSBML's expat front end reports it: the first error in document order, with expat's
//! error translated to libSBML's code (libSBML's `expatErrorTable`) and expat's position (line from 1, column from 0
//! in characters).

use std::collections::HashSet;

use super::schema::{is_name_char, is_name_start};

/// The rules this check reports.
use super::entities::{is_predefined, refs, Acct, Dtd, Ent};

pub const RULES: &[u32] = &[0, 1003, 1004, 1005, 1006, 1007, 1009, 1010, 1011, 1013, 1014, 1023];

const XML_NS: &str = "http://www.w3.org/XML/1998/namespace";
const XMLNS_NS: &str = "http://www.w3.org/2000/xmlns/";

/// An XML error: libSBML's code, the byte offset expat reports it at, and a message.
pub struct XmlError {
    pub id: u32,
    pub at: usize,
    pub message: &'static str,
}

/// expat's (line, column) of a byte offset: lines from 1 (CR LF, CR and LF each end a line), columns from 0 in
/// characters.
pub fn position(text: &str, at: usize) -> (u32, u32) {
    let b = text.as_bytes();
    let (mut line, mut col, mut i) = (1u32, 0u32, 0usize);
    let at = at.min(b.len());
    while i < at {
        match b[i] {
            b'\n' => {
                line += 1;
                col = 0;
            }
            b'\r' => {
                line += 1;
                col = 0;
                if b.get(i + 1) == Some(&b'\n') {
                    i += 1;
                }
            }
            c if c & 0xC0 == 0x80 => {}
            _ => col += 1,
        }
        i += 1;
    }
    (line, col)
}

fn err<T>(id: u32, at: usize, message: &'static str) -> Result<T, XmlError> {
    Err(XmlError { id, at, message })
}

fn xml_char(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r' | '\u{20}'..='\u{D7FF}' | '\u{E000}'..='\u{FFFD}' | '\u{10000}'..='\u{10FFFF}')
}

fn space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\n' | b'\r')
}

struct Attr<'a> {
    name: &'a str,
    at: usize,
}

struct Scanner<'a> {
    t: &'a str,
    b: &'a [u8],
    i: usize,
    /// open elements: raw qualified name
    stack: Vec<&'a str>,
    /// namespace bindings: (prefix, uri, depth)
    ns: Vec<(&'a str, String, usize)>,
    /// the internal subset's entities
    dtd: Option<&'a Dtd>,
    acct: Acct,
    /// a scan of an entity's replacement text: the document bytes read at the outermost reference
    outer: Option<u64>,
    /// entities being expanded
    open: HashSet<String>,
    /// undeclared entities referenced in content and skipped
    skipped: Vec<String>,
}

impl<'a> Scanner<'a> {
    fn ch(&self, i: usize) -> Option<char> {
        self.t.get(i..).and_then(|s| s.chars().next())
    }

    fn starts(&self, s: &str) -> bool {
        self.b[self.i..].starts_with(s.as_bytes())
    }

    /// A name at `i`: its end, or the offset of the first character that cannot start or continue it.
    fn name(&self, i: usize) -> Result<usize, usize> {
        match self.ch(i) {
            Some(c) if is_name_start(c) => {}
            _ => return Err(i),
        }
        let mut j = i + self.ch(i).map_or(1, char::len_utf8);
        while let Some(c) = self.ch(j) {
            if !is_name_char(c) {
                break;
            }
            j += c.len_utf8();
        }
        Ok(j)
    }

    /// Where expat's tokenizer refuses a `<!` at `i` that is not a comment, CDATA section or document type: after
    /// `<!-` if a `-` follows, at the `<` if a name follows, else after the `<!`.
    fn bang(&self, i: usize) -> usize {
        match self.b.get(i + 2) {
            Some(b'-') => i + 3,
            _ if self.ch(i + 2).is_some_and(is_name_start) => i,
            _ => i + 2,
        }
    }

    /// A name without colons at `i` (expat's namespace-aware tokenizer reads entity names so).
    fn ncname(&self, i: usize) -> Result<usize, usize> {
        if self.ch(i) == Some(':') {
            return Err(i);
        }
        let end = self.name(i)?;
        Ok(self.t[i..end].find(':').map_or(end, |k| i + k))
    }

    /// Characters up to `end`, each an XML character, else 1006 at the first that is not.
    fn chars_until(&self, from: usize, end: usize) -> Result<(), XmlError> {
        for (k, c) in self.t[from..end].char_indices() {
            if !xml_char(c) {
                return err(1006, from + k, "a character not allowed in XML");
            }
        }
        Ok(())
    }

    /// A comment at `i` (`<!--`): its end.
    fn comment(&self, i: usize) -> Result<usize, XmlError> {
        let body = i + 4;
        let Some(k) = self.t[body..].find("--") else {
            self.chars_until(body, self.b.len())?;
            return err(1007, i, "an unclosed comment");
        };
        self.chars_until(body, body + k)?;
        if self.b.get(body + k + 2) != Some(&b'>') {
            return err(1006, body + k + 2, "'--' inside a comment");
        }
        Ok(body + k + 3)
    }

    /// A processing instruction at `i` (`<?`): its end. `first` is true at the very start of the document, where
    /// `<?xml` is the XML declaration.
    fn pi(&self, i: usize, first: bool) -> Result<usize, XmlError> {
        let end = self.ncname(i + 2).map_err(|k| XmlError { id: 1006, at: k, message: "a bad processing instruction" })?;
        let target = &self.t[i + 2..end];
        let close = self.t[end..].find("?>").map(|k| end + k);
        if target == "xml" {
            let Some(close) = close else { return err(1007, i, "an unclosed XML declaration") };
            self.chars_until(end, close)?;
            if !first {
                return err(1023, i, "an XML declaration not at the start of the document");
            }
            self.xml_decl(i, end, close)?;
            return Ok(close + 2);
        }
        if target.eq_ignore_ascii_case("xml") {
            return err(1006, end, "a processing instruction named 'xml'");
        }
        match self.b.get(end) {
            Some(b'?') if self.b.get(end + 1) == Some(&b'>') => return Ok(end + 2),
            Some(&c) if space(c) => {}
            None => return err(1007, i, "an unclosed processing instruction"),
            _ => return err(1006, end, "a bad processing instruction"),
        }
        let Some(close) = close else {
            self.chars_until(end, self.b.len())?;
            return err(1007, i, "an unclosed processing instruction");
        };
        self.chars_until(end, close)?;
        Ok(close + 2)
    }

    /// expat's XmlParseXmlDecl over the declaration's pseudo-attributes (`from..close`): version (required, first),
    /// then encoding, then standalone; 1003 at the offending name, value or character.
    fn xml_decl(&self, _i: usize, from: usize, close: usize) -> Result<(), XmlError> {
        let b = self.b;
        let bad = |at: usize| err::<()>(1003, at, "a malformed XML declaration");
        let mut p = from;
        let mut n = 0; // 0: expect version, 1: encoding or standalone, 2: standalone, 3: nothing
        loop {
            if p >= close {
                break;
            }
            if !space(b[p]) {
                return bad(p);
            }
            while p < close && space(b[p]) {
                p += 1;
            }
            if p >= close {
                break;
            }
            let name = p;
            while p < close && b[p] != b'=' && !space(b[p]) {
                p += 1;
            }
            let name_end = p;
            if p >= close {
                return bad(p);
            }
            while p < close && space(b[p]) {
                p += 1;
            }
            if p >= close || b[p] != b'=' {
                return bad(name);
            }
            p += 1;
            while p < close && space(b[p]) {
                p += 1;
            }
            let q = match b.get(p) {
                Some(&q @ (b'"' | b'\'')) if p < close => q,
                _ => return bad(p),
            };
            p += 1;
            let val = p;
            while p < close && b[p] != q {
                if !(b[p].is_ascii_alphanumeric() || matches!(b[p], b'.' | b'-' | b'_')) {
                    return bad(p);
                }
                p += 1;
            }
            if p >= close {
                return bad(p);
            }
            let value = &self.t[val..p];
            p += 1;
            match (&self.t[name..name_end], n) {
                ("version", 0) => n = 1,
                ("encoding", 1) => {
                    if !value.starts_with(|c: char| c.is_ascii_alphabetic()) {
                        return bad(val);
                    }
                    // expat's own encodings (UTF-16 does not match 8-bit text); another needs an unknown-encoding
                    // handler, and libSBML sets none
                    let known = ["UTF-8", "ISO-8859-1", "US-ASCII"];
                    if !known.iter().any(|k| k.eq_ignore_ascii_case(value)) {
                        return bad(val);
                    }
                    n = 2;
                }
                ("standalone", 1 | 2) => {
                    if value != "yes" && value != "no" {
                        return bad(val);
                    }
                    n = 3;
                }
                _ => return bad(name),
            }
        }
        if n == 0 {
            return bad(from);
        }
        Ok(())
    }

    /// The syntax of a reference at `i` (`&`), as expat's tokenizer checks it: its end.
    fn ref_syntax(&self, i: usize) -> Result<usize, XmlError> {
        if self.b.get(i + 1) == Some(&b'#') {
            let (hex, start) = if self.b.get(i + 2) == Some(&b'x') { (true, i + 3) } else { (false, i + 2) };
            let mut j = start;
            while j < self.b.len() && (if hex { self.b[j].is_ascii_hexdigit() } else { self.b[j].is_ascii_digit() }) {
                j += 1;
            }
            if j == start || self.b.get(j) != Some(&b';') {
                return err(1006, j, "a malformed character reference");
            }
            return Ok(j + 1);
        }
        let end = self.ncname(i + 1).map_err(|k| XmlError { id: 1006, at: k, message: "a malformed entity reference" })?;
        if self.b.get(end) != Some(&b';') {
            return err(1006, end, "a malformed entity reference");
        }
        Ok(end + 1)
    }

    /// The character a syntactically good reference `i..end` stands for: a bad character reference is 1005, an
    /// undefined entity 1011 (both at `i`).
    fn ref_value(&self, i: usize, end: usize) -> Result<char, XmlError> {
        let r = &self.t[i + 1..end - 1];
        if let Some(num) = r.strip_prefix('#') {
            let v = match num.strip_prefix('x') {
                Some(h) => u32::from_str_radix(h, 16).ok(),
                None => num.parse::<u32>().ok(),
            };
            return v.and_then(char::from_u32).filter(|c| xml_char(*c)).ok_or(XmlError {
                id: 1005,
                at: i,
                message: "a character reference to a character not allowed in XML",
            });
        }
        match r {
            "lt" => Ok('<'),
            "gt" => Ok('>'),
            "amp" => Ok('&'),
            "apos" => Ok('\''),
            "quot" => Ok('"'),
            _ => err(1011, i, "an undefined entity"),
        }
    }

    /// A qualified name at `i` as expat's namespace-aware tokenizer reads it (at most one colon, between names):
    /// its end, or the offset of the offending character.
    fn qname(&self, i: usize) -> Result<usize, usize> {
        let end = self.ncname(i)?;
        if self.b.get(end) != Some(&b':') {
            return Ok(end);
        }
        let end2 = self.ncname(end + 1)?;
        if self.b.get(end2) == Some(&b':') {
            return Err(end2);
        }
        Ok(end2)
    }

    /// A start tag at `i` (`<` and a name start): its end, and whether it is empty. First the tokenizer's syntax,
    /// then expat's storeAtts.
    fn start_tag(&mut self, i: usize) -> Result<(usize, bool), XmlError> {
        let name_end = self.qname(i + 1).map_err(|k| XmlError { id: 1006, at: k, message: "a bad element name" })?;
        let qname = &self.t[i + 1..name_end];
        // (name, offset, value start, value end)
        let mut raw: Vec<(&'a str, usize, usize, usize)> = vec![];
        let mut j = name_end;
        let (end, empty) = loop {
            let ws = j;
            while j < self.b.len() && space(self.b[j]) {
                j += 1;
            }
            match self.b.get(j) {
                None => return err(1007, i, "an unclosed start tag"),
                Some(b'>') => break (j + 1, false),
                Some(b'/') => match self.b.get(j + 1) {
                    Some(b'>') => break (j + 2, true),
                    None => return err(1007, i, "an unclosed start tag"),
                    _ => return err(1006, j + 1, "a bad start tag"),
                },
                _ => {}
            }
            if j == ws {
                return err(1006, j, "an attribute without white space before it");
            }
            let an = self.qname(j).map_err(|k| XmlError { id: 1006, at: k, message: "a bad attribute name" })?;
            let at = j;
            j = an;
            while j < self.b.len() && space(self.b[j]) {
                j += 1;
            }
            match self.b.get(j) {
                Some(b'=') => j += 1,
                None => return err(1007, i, "an unclosed start tag"),
                _ => return err(1006, j, "an attribute without '='"),
            }
            while j < self.b.len() && space(self.b[j]) {
                j += 1;
            }
            let q = match self.b.get(j) {
                Some(&q @ (b'"' | b'\'')) => q,
                None => return err(1007, i, "an unclosed start tag"),
                _ => return err(1006, j, "an attribute value without quotes"),
            };
            j += 1;
            let vs = j;
            loop {
                match self.b.get(j) {
                    None => return err(1007, i, "an unclosed start tag"),
                    Some(&c) if c == q => break,
                    Some(b'<') => return err(1006, j, "'<' in an attribute value"),
                    Some(b'&') => j = self.ref_syntax(j)?,
                    Some(_) => {
                        let c = self.ch(j).unwrap_or('\u{0}');
                        if !xml_char(c) {
                            return err(1006, j, "a character not allowed in XML");
                        }
                        j += c.len_utf8();
                    }
                }
            }
            raw.push((&self.t[at..an], at, vs, j));
            j += 1;
        };
        // storeAtts: per attribute in order, a repeated name, the normalised value, a namespace declaration's binding
        let depth = self.stack.len() + 1;
        let mut atts: Vec<Attr> = vec![];
        for (k, &(name, at, vs, ve)) in raw.iter().enumerate() {
            if raw[..k].iter().any(|b| b.0 == name) {
                return err(1010, at, "a repeated attribute");
            }
            let mut value = String::new();
            let mut p = vs;
            while p < ve {
                match self.b[p] {
                    b'&' => {
                        let e = self.ref_syntax(p)?;
                        let name = &self.t[p + 1..e - 1];
                        if !name.starts_with('#') && !is_predefined(name) && self.dtd.is_some() {
                            let direct = self.outer.unwrap_or(end as u64);
                            self.attr_ref(name, i, Some(p), &mut value, direct)?;
                        } else {
                            // expat reports an undefined entity in a value at the start tag
                            let c = self.ref_value(p, e).map_err(|e| if e.id == 1011 { XmlError { at: i, ..e } } else { e })?;
                            value.push(c);
                        }
                        p = e;
                    }
                    b'\r' if self.b.get(p + 1) == Some(&b'\n') => {
                        value.push(' ');
                        p += 2;
                    }
                    b'\t' | b'\n' | b'\r' => {
                        value.push(' ');
                        p += 1;
                    }
                    _ => {
                        let c = self.ch(p).unwrap_or('\u{0}');
                        value.push(c);
                        p += c.len_utf8();
                    }
                }
            }
            let prefix = if name == "xmlns" { Some("") } else { name.strip_prefix("xmlns:") };
            if let Some(pf) = prefix {
                // expat's addBinding, in its order
                if !pf.is_empty() && value.is_empty() {
                    return err(1013, i, "a namespace prefix undeclared");
                }
                if pf == "xmlns" {
                    return err(1014, i, "the prefix 'xmlns' declared");
                }
                if value.contains(' ') {
                    return err(1006, i, "a namespace name with white space (expat's namespace separator)");
                }
                if (pf == "xml") != (value == XML_NS) || value == XMLNS_NS {
                    return err(1014, i, "a reserved namespace prefix or name bound wrongly");
                }
                self.ns.push((pf, value.clone(), depth));
            }
            atts.push(Attr { name, at });
        }
        let bound = |s: &Self, p: &str| p == "xml" || s.ns.iter().rev().find(|n| n.0 == p).is_some_and(|n| !n.1.is_empty());
        let uri = |s: &Self, p: &str| -> String {
            if p == "xml" {
                return XML_NS.into();
            }
            s.ns.iter().rev().find(|n| n.0 == p).map_or(String::new(), |n| n.1.clone())
        };
        let mut expanded: Vec<(String, &str)> = vec![];
        for a in &atts {
            if a.name == "xmlns" || a.name.starts_with("xmlns:") {
                continue;
            }
            if let Some((p, local)) = a.name.split_once(':') {
                if !bound(self, p) {
                    return err(1013, i, "an undeclared namespace prefix on an attribute");
                }
                let e = (uri(self, p), local);
                if expanded.contains(&e) {
                    return err(1010, a.at, "a repeated attribute");
                }
                expanded.push(e);
            }
        }
        if let Some((p, _)) = qname.split_once(':') {
            if !bound(self, p) {
                return err(1013, i, "an undeclared namespace prefix on an element");
            }
        }
        if self.outer.is_none() && !self.acct.tolerated(end as u64) {
            return err(0, i, "expat's limit on entity amplification exceeded");
        }
        if empty {
            self.ns.retain(|n| n.2 < depth);
        } else {
            self.stack.push(qname);
        }
        Ok((end, empty))
    }

    /// Accounts the replacement text `v` as expat does (its bytes, one more per predefined entity; the entities it
    /// references are accounted as they are expanded), with `direct` bytes of the document read: the breach is
    /// found as soon as the limit is passed, before anything larger is built.
    fn charge(&mut self, v: &str, direct: u64, at: usize) -> Result<(), XmlError> {
        let n = v.len() + refs(v).filter(|r| is_predefined(r)).count();
        self.acct.indirect = self.acct.indirect.saturating_add(n as u64);
        if !self.acct.tolerated(direct) {
            return err(0, at, "expat's limit on entity amplification exceeded");
        }
        Ok(())
    }

    /// A named entity's replacement text in an attribute value of the start tag at `tag`, appended to `value`
    /// (expat's appendAttributeValue): `at` the reference's offset when it is in the document itself (an error
    /// there is reported at it, in an entity's text at the start tag).
    fn attr_ref(&mut self, name: &str, tag: usize, at: Option<usize>, value: &mut String, direct: u64) -> Result<(), XmlError> {
        let pos = at.unwrap_or(tag);
        match self.dtd.and_then(|d| d.ents.get(name)) {
            None if self.dtd.is_some_and(|d| d.skip_undeclared) => Ok(()),
            None => err(1011, tag, "an undefined entity"),
            Some(Ent::External) => err(1011, pos, "a reference to an external entity in an attribute value"),
            Some(Ent::Unparsed) => err(1005, pos, "a reference to an unparsed entity"),
            Some(Ent::Internal(_)) if self.open.contains(name) => {
                err(1011, tag, "a recursive entity reference")
            }
            Some(Ent::Internal(v)) => {
                self.charge(v, direct, tag)?;
                self.open.insert(name.to_string());
                let b = v.as_bytes();
                let mut p = 0;
                while p < b.len() {
                    match b[p] {
                        b'<' => return err(1006, tag, "'<' in an attribute value (through an entity)"),
                        b'&' => {
                            let Some(e) = v[p..].find(';').map(|k| p + k + 1) else {
                                return err(1006, tag, "a bad reference in an entity");
                            };
                            let r = &v[p + 1..e - 1];
                            if let Some(num) = r.strip_prefix('#') {
                                let n = match num.strip_prefix('x') {
                                    Some(h) => u32::from_str_radix(h, 16).ok(),
                                    None => num.parse::<u32>().ok(),
                                };
                                match n.and_then(char::from_u32).filter(|c| xml_char(*c)) {
                                    Some(c) => value.push(c),
                                    None => return err(1005, tag, "a bad character reference in an entity"),
                                }
                            } else if is_predefined(r) {
                                value.push(match r { "lt" => '<', "gt" => '>', "amp" => '&', "apos" => '\'', _ => '"' });
                            } else {
                                self.attr_ref(r, tag, None, value, direct)?;
                            }
                            p = e;
                        }
                        b'\t' | b'\n' | b'\r' => {
                            value.push(' ');
                            p += 1;
                        }
                        _ => {
                            let c = v[p..].chars().next().unwrap_or(' ');
                            value.push(c);
                            p += c.len_utf8();
                        }
                    }
                }
                self.open.remove(name);
                Ok(())
            }
        }
    }

    /// A reference in content at `i` (an entity's replacement text is read as content where it stands): its end.
    fn content_ref(&mut self, i: usize) -> Result<usize, XmlError> {
        let end = self.ref_syntax(i)?;
        let name = &self.t[i + 1..end - 1];
        let Some(d) = self.dtd.filter(|_| !name.starts_with('#') && !is_predefined(name)) else {
            self.ref_value(i, end)?;
            return Ok(end);
        };
        match d.ents.get(name) {
            None if d.skip_undeclared => {
                if !self.skipped.iter().any(|s| s == name) {
                    self.skipped.push(name.to_string());
                }
            }
            None => return err(1011, i, "an undefined entity"),
            Some(Ent::External) => {}
            Some(Ent::Unparsed) => return err(1005, i, "a reference to an unparsed entity"),
            Some(Ent::Internal(_)) if self.open.contains(name) => return err(1011, i, "a recursive entity reference"),
            Some(Ent::Internal(v)) => {
                // the replacement text as content, in a scan of its own (errors reported at this reference)
                let direct = self.outer.unwrap_or(end as u64);
                self.charge(v, direct, i)?;
                let text = format!("<_>{v}");
                self.open.insert(name.to_string());
                let ns = self.ns.iter().map(|n| (n.0, n.1.clone(), 0)).collect();
                let mut s = Scanner {
                    t: &text,
                    b: text.as_bytes(),
                    i: 0,
                    stack: vec![],
                    ns,
                    dtd: self.dtd,
                    acct: std::mem::take(&mut self.acct),
                    outer: Some(direct),
                    open: std::mem::take(&mut self.open),
                    skipped: std::mem::take(&mut self.skipped),
                };
                let r = s.run();
                let complete = s.stack.len() == 1;
                self.acct = std::mem::take(&mut s.acct);
                self.open = std::mem::take(&mut s.open);
                self.skipped = std::mem::take(&mut s.skipped);
                self.open.remove(name);
                match r {
                    // the replacement text ends inside the wrapper: complete
                    Err(e) if e.at >= text.len() && complete && e.id == 1006 => {}
                    Err(e) => return err(e.id, i, e.message),
                    Ok(()) => {}
                }
            }
        }
        Ok(end)
    }

    fn run(&mut self) -> Result<(), XmlError> {
        if self.t.starts_with('\u{feff}') {
            self.i = 3;
        }
        // prolog
        let mut first = true;
        loop {
            while self.i < self.b.len() && space(self.b[self.i]) {
                self.i += 1;
            }
            if self.i >= self.b.len() {
                return err(1006, self.b.len(), "no root element");
            }
            if self.starts("<?") {
                self.i = self.pi(self.i, first && self.i == if self.t.starts_with('\u{feff}') { 3 } else { 0 })?;
            } else if self.starts("<!--") {
                self.i = self.comment(self.i)?;
            } else if self.starts("<!DOCTYPE") {
                self.i = self.doctype(self.i)?;
            } else if self.starts("<") && self.ch(self.i + 1).is_some_and(is_name_start) {
                break;
            } else if self.starts("<!") {
                return err(1006, self.bang(self.i), "a bad declaration in the prolog");
            } else if self.starts("<") {
                return err(1006, self.i + 1, "a bad token in the prolog");
            } else {
                // expat's prolog tokenizer: a name is a token (then out of place), followed by a character that
                // cannot follow it the token is bad there
                if let Ok(e) = self.name(self.i) {
                    let ok_after = self.b.get(e).is_none_or(|c| b" \t\r\n)|,>[?*+%".contains(c));
                    return err(1006, if ok_after { self.i } else { e }, "text before the root element");
                }
                let c = self.ch(self.i).unwrap_or('\u{0}');
                return err(1006, self.i, if xml_char(c) { "text before the root element" } else { "a character not allowed in XML" });
            }
            first = false;
        }
        // content
        loop {
            if self.i >= self.b.len() {
                return err(1006, self.b.len(), "unclosed elements at the end of the document");
            }
            let i = self.i;
            if self.b[i] == b'<' {
                match self.b.get(i + 1) {
                    Some(b'/') => {
                        let end = self.qname(i + 2).map_err(|k| XmlError { id: 1006, at: k, message: "a bad end tag" })?;
                        let mut j = end;
                        while j < self.b.len() && space(self.b[j]) {
                            j += 1;
                        }
                        match self.b.get(j) {
                            Some(b'>') => {}
                            None => return err(1007, i, "an unclosed end tag"),
                            _ => return err(1006, j, "a bad end tag"),
                        }
                        let open = self.stack.pop().unwrap_or("");
                        if open != &self.t[i + 2..end] {
                            return err(1009, i + 2, "an end tag that does not match the open element");
                        }
                        let depth = self.stack.len() + 1;
                        self.ns.retain(|n| n.2 < depth);
                        self.i = j + 1;
                        if self.stack.is_empty() {
                            break;
                        }
                    }
                    Some(b'!') if self.starts("<!--") => self.i = self.comment(i)?,
                    Some(b'!') if self.starts("<![CDATA[") => {
                        let body = i + 9;
                        let Some(k) = self.t[body..].find("]]>") else {
                            self.chars_until(body, self.b.len())?;
                            return err(1006, self.b.len(), "an unclosed CDATA section");
                        };
                        self.chars_until(body, body + k)?;
                        self.i = body + k + 3;
                    }
                    Some(b'?') => self.i = self.pi(i, false)?,
                    Some(b'!') => return err(1006, self.bang(i), "a bad declaration"),
                    None => return err(1007, i, "an unclosed token"),
                    _ => {
                        if !self.ch(i + 1).is_some_and(is_name_start) {
                            return err(1006, i + 1, "a bad tag");
                        }
                        let (end, empty) = self.start_tag(i)?;
                        self.i = end;
                        if empty && self.stack.is_empty() {
                            break;
                        }
                    }
                }
            } else if self.b[i] == b'&' {
                self.i = self.content_ref(i)?;
            } else {
                // character data up to the next markup
                let end = self.t[i..].find(['<', '&']).map_or(self.b.len(), |k| i + k);
                if let Some(k) = self.t[i..end].find("]]>") {
                    return err(1006, i + k + 2, "']]>' in character data");
                }
                self.chars_until(i, end)?;
                self.i = end;
            }
        }
        // epilog (expat is not asked for more input after the root element: a token left open at the end is not
        // reported)
        match self.epilog() {
            Err(e) if e.id == 1007 => Ok(()),
            r => r,
        }
    }

    fn epilog(&mut self) -> Result<(), XmlError> {
        loop {
            while self.i < self.b.len() && space(self.b[self.i]) {
                self.i += 1;
            }
            if self.i >= self.b.len() {
                return Ok(());
            }
            if self.starts("<?") {
                self.i = self.pi(self.i, false)?;
            } else if self.starts("<!--") {
                self.i = self.comment(self.i)?;
            } else {
                let c = self.ch(self.i).unwrap_or('\u{0}');
                if !xml_char(c) {
                    return err(1006, self.i, "a character not allowed in XML");
                }
                return err(1004, self.i, "content after the root element");
            }
        }
    }

    /// A document type declaration at `i`: its end (the internal subset is skipped over its quoted strings).
    fn doctype(&self, i: usize) -> Result<usize, XmlError> {
        let mut j = i + 9;
        let mut depth = 0;
        let mut quote: Option<u8> = None;
        while j < self.b.len() {
            let c = self.b[j];
            match quote {
                Some(q) if c == q => quote = None,
                Some(_) => {}
                None => match c {
                    b'"' | b'\'' => quote = Some(c),
                    b'[' => depth += 1,
                    b']' => depth -= 1,
                    b'>' if depth <= 0 => return Ok(j + 1),
                    _ => {}
                },
            }
            j += 1;
        }
        err(1007, i, "an unclosed document type declaration")
    }
}

/// The first XML error of the text with the entities of its internal subset, and the undeclared entities
/// referenced in content that expat skips.
pub fn check_with(text: &str, dtd: Option<&Dtd>) -> (Option<XmlError>, Vec<String>) {
    let mut s = Scanner { t: text, b: text.as_bytes(), i: 0, stack: vec![], ns: vec![], dtd, acct: Acct::default(), outer: None, open: HashSet::new(), skipped: vec![] };
    let e = s.run().err();
    (e, s.skipped)
}
