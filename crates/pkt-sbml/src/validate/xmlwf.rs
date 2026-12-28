//! XML well-formedness as libSBML's expat front end reports it: the first error in document order, with expat's
//! error translated to libSBML's code (libSBML's `expatErrorTable`) and expat's position (line from 1, column from 0
//! in characters).

use super::schema::{is_name_char, is_name_start};

/// The rules this check reports.
pub const RULES: &[u32] = &[1003, 1004, 1005, 1006, 1007, 1009, 1010, 1011, 1013, 1014, 1023];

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
    value: String,
}

struct Scanner<'a> {
    t: &'a str,
    b: &'a [u8],
    i: usize,
    /// open elements: raw qualified name
    stack: Vec<&'a str>,
    /// namespace bindings: (prefix, uri, depth)
    ns: Vec<(&'a str, String, usize)>,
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
        let end = self.name(i + 2).map_err(|k| XmlError { id: 1006, at: k, message: "a bad processing instruction" })?;
        let target = &self.t[i + 2..end];
        let close = self.t[end..].find("?>").map(|k| end + k);
        if target == "xml" {
            let Some(close) = close else { return err(1007, i, "an unclosed XML declaration") };
            if !first {
                return err(1023, i, "an XML declaration not at the start of the document");
            }
            self.xml_decl(i, end, close)?;
            return Ok(close + 2);
        }
        if target.eq_ignore_ascii_case("xml") {
            return err(1006, i + 2, "a processing instruction named 'xml'");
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

    /// The XML declaration's pseudo-attributes: version (first, required), encoding, standalone, in that order.
    fn xml_decl(&self, i: usize, from: usize, close: usize) -> Result<(), XmlError> {
        let s = &self.t[from..close];
        let mut rest = s;
        let mut seen = vec![];
        loop {
            let trimmed = rest.trim_start_matches([' ', '\t', '\n', '\r']);
            if trimmed.is_empty() {
                break;
            }
            if trimmed.len() == rest.len() {
                return err(1003, i, "a malformed XML declaration");
            }
            let Some(eq) = trimmed.find('=') else { return err(1003, i, "a malformed XML declaration") };
            let key = trimmed[..eq].trim_end();
            let v = trimmed[eq + 1..].trim_start();
            let q = v.chars().next().filter(|c| *c == '"' || *c == '\'');
            let Some(q) = q else { return err(1003, i, "a malformed XML declaration") };
            let Some(e) = v[1..].find(q) else { return err(1003, i, "a malformed XML declaration") };
            let value = &v[1..1 + e];
            let ok = match key {
                "version" => seen.is_empty() && !value.is_empty() && value.chars().all(|c| c.is_ascii_alphanumeric() || "._:-".contains(c)),
                "encoding" => seen == ["version"] && value.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
                    && value.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c)),
                "standalone" => seen.first() == Some(&"version") && !seen.contains(&"standalone") && (value == "yes" || value == "no"),
                _ => false,
            };
            if !ok {
                return err(1003, i, "a malformed XML declaration");
            }
            seen.push(match key {
                "version" => "version",
                "encoding" => "encoding",
                _ => "standalone",
            });
            rest = &v[1 + e + 1..];
        }
        if seen.first() != Some(&"version") {
            return err(1003, i, "an XML declaration without a version");
        }
        Ok(())
    }

    /// A reference at `i` (`&`): its end. Undefined entities are 1011, bad character references 1005.
    fn reference(&self, i: usize) -> Result<usize, XmlError> {
        if self.b.get(i + 1) == Some(&b'#') {
            let (hex, start) = if self.b.get(i + 2) == Some(&b'x') { (true, i + 3) } else { (false, i + 2) };
            let mut j = start;
            while j < self.b.len() && (if hex { self.b[j].is_ascii_hexdigit() } else { self.b[j].is_ascii_digit() }) {
                j += 1;
            }
            if j == start {
                return err(1006, j, "a malformed character reference");
            }
            if self.b.get(j) != Some(&b';') {
                return err(1006, j, "a malformed character reference");
            }
            let v = u32::from_str_radix(&self.t[start..j], if hex { 16 } else { 10 }).ok();
            if !v.and_then(char::from_u32).is_some_and(xml_char) {
                return err(1005, i, "a character reference to a character not allowed in XML");
            }
            return Ok(j + 1);
        }
        let end = self.ncname(i + 1).map_err(|k| XmlError { id: 1006, at: k, message: "a malformed entity reference" })?;
        if self.b.get(end) != Some(&b';') {
            return err(1006, end, "a malformed entity reference");
        }
        if !matches!(&self.t[i + 1..end], "lt" | "gt" | "amp" | "apos" | "quot") {
            return err(1011, i, "an undefined entity");
        }
        Ok(end + 1)
    }

    /// A start tag at `i` (`<` and a name start): its end, and whether it is empty.
    fn start_tag(&mut self, i: usize) -> Result<(usize, bool), XmlError> {
        let name_end = self.name(i + 1).map_err(|k| XmlError { id: 1006, at: k, message: "a bad element name" })?;
        let qname = &self.t[i + 1..name_end];
        let mut atts: Vec<Attr> = vec![];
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
            let an = self.name(j).map_err(|k| XmlError { id: 1006, at: k, message: "a bad attribute name" })?;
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
            let mut value = String::new();
            loop {
                match self.b.get(j) {
                    None => return err(1007, i, "an unclosed start tag"),
                    Some(&c) if c == q => {
                        j += 1;
                        break;
                    }
                    Some(b'<') => return err(1006, j, "'<' in an attribute value"),
                    Some(b'&') => {
                        // expat reports an undefined entity or a bad character in a value at the start tag
                        let e = self.reference(j).map_err(|e| if e.id == 1006 { e } else { XmlError { at: i, ..e } })?;
                        value.push_str(match &self.t[j..e] {
                            "&lt;" => "<",
                            "&gt;" => ">",
                            "&amp;" => "&",
                            "&apos;" => "'",
                            "&quot;" => "\"",
                            _ => "\u{0}",
                        });
                        j = e;
                    }
                    Some(_) => {
                        let c = self.ch(j).unwrap_or('\u{0}');
                        if !xml_char(c) {
                            return err(1006, j, "a character not allowed in XML");
                        }
                        value.push(c);
                        j += c.len_utf8();
                    }
                }
            }
            atts.push(Attr { name: &self.t[at..an], at, value });
        };
        // expat's storeAtts: per attribute in order, a repeated name, then a namespace declaration's binding
        let depth = self.stack.len() + 1;
        for (k, a) in atts.iter().enumerate() {
            if atts[..k].iter().any(|b| b.name == a.name) {
                return err(1010, a.at, "a repeated attribute");
            }
            let prefix = if a.name == "xmlns" { Some("") } else { a.name.strip_prefix("xmlns:") };
            if let Some(p) = prefix {
                // expat's addBinding: 'xml' only to its namespace, 'xmlns' never, the two namespaces to no other
                if (p == "xml") != (a.value == XML_NS) || p == "xmlns" || a.value == XMLNS_NS {
                    return err(1014, i, "a reserved namespace prefix or name bound wrongly");
                }
                if !p.is_empty() && a.value.is_empty() {
                    return err(1013, i, "a namespace prefix undeclared");
                }
                self.ns.push((p, a.value.clone(), depth));
            }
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
        if empty {
            self.ns.retain(|n| n.2 < depth);
        } else {
            self.stack.push(qname);
        }
        Ok((end, empty))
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
            } else if self.starts("<") {
                return err(1006, self.i + 1, "a bad token in the prolog");
            } else {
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
                        let end = self.name(i + 2).map_err(|k| XmlError { id: 1006, at: k, message: "a bad end tag" })?;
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
                            return err(1006, i, "an unclosed CDATA section");
                        };
                        self.chars_until(body, body + k)?;
                        self.i = body + k + 3;
                    }
                    Some(b'?') => self.i = self.pi(i, false)?,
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
                self.i = self.reference(i)?;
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
        // epilog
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

/// The first XML error of the text, if any.
pub fn check(text: &str) -> Option<XmlError> {
    let mut s = Scanner { t: text, b: text.as_bytes(), i: 0, stack: vec![], ns: vec![] };
    s.run().err()
}
