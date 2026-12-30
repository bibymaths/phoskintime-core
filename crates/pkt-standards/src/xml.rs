//! Small XML helpers: parsing with a depth limit, escaping, and an indenting writer.

use crate::{invalid, unsupported, Error};

/// The deepest element nesting read (the XML parser and the readers recurse over it).
const MAX_DEPTH: usize = 256;

pub(crate) fn parse(text: &str) -> Result<roxmltree::Document<'_>, Error> {
    let (mut depth, mut deepest) = (0_usize, 0_usize);
    let bytes = text.as_bytes();
    let mut i = 0;
    while let Some(k) = bytes[i..].iter().position(|&c| c == b'<') {
        i += k;
        let rest = &text[i..];
        let skip = |end: &str| rest.find(end).map_or(text.len(), |j| i + j + end.len());
        if rest.starts_with("<!--") {
            i = skip("-->");
        } else if rest.starts_with("<![CDATA[") {
            i = skip("]]>");
        } else if rest.starts_with("<?") || rest.starts_with("<!") {
            i = skip(">");
        } else {
            let end = tag_end(text, i);
            if rest.starts_with("</") {
                depth = depth.saturating_sub(1);
            } else if !text[..end].ends_with("/>") {
                depth += 1;
                deepest = deepest.max(depth);
            }
            i = end;
        }
    }
    if deepest > MAX_DEPTH {
        return Err(unsupported(format!("elements nested more than {MAX_DEPTH} deep"), ""));
    }
    let options = roxmltree::ParsingOptions { allow_dtd: false, ..Default::default() };
    roxmltree::Document::parse_with_options(text, options).map_err(|e| invalid(format!("cannot read the XML document: {e}")))
}

/// The position behind the `>` of the tag starting at `start` (quoted values may hold `>`).
pub(crate) fn tag_end(text: &str, start: usize) -> usize {
    let b = text.as_bytes();
    let mut quote = 0;
    let mut j = start + 1;
    while j < b.len() {
        if quote == 0 && b[j] == b'>' {
            return j + 1;
        } else if quote == 0 && (b[j] == b'"' || b[j] == b'\'') {
            quote = b[j];
        } else if b[j] == quote {
            quote = 0;
        }
        j += 1;
    }
    b.len()
}

pub(crate) fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\n' => out.push_str("&#10;"),
            '\r' => out.push_str("&#13;"),
            '\t' => out.push_str("&#9;"),
            c => out.push(c),
        }
    }
    out
}

/// An indenting XML writer.
pub(crate) struct Writer {
    out: String,
    open: Vec<String>,
}

impl Writer {
    pub fn new() -> Writer {
        Writer { out: String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"), open: Vec::new() }
    }

    fn start<K: AsRef<str>>(&mut self, tag: &str, attrs: &[(K, String)]) {
        for _ in &self.open {
            self.out.push_str("  ");
        }
        self.out.push('<');
        self.out.push_str(tag);
        for (k, v) in attrs {
            self.out.push_str(&format!(" {}=\"{}\"", k.as_ref(), escape(v)));
        }
    }

    pub fn open<K: AsRef<str>>(&mut self, tag: &str, attrs: &[(K, String)]) {
        self.start(tag, attrs);
        self.out.push_str(">\n");
        self.open.push(tag.to_string());
    }

    pub fn empty<K: AsRef<str>>(&mut self, tag: &str, attrs: &[(K, String)]) {
        self.start(tag, attrs);
        self.out.push_str("/>\n");
    }

    /// A leaf element with text.
    pub fn leaf<K: AsRef<str>>(&mut self, tag: &str, attrs: &[(K, String)], text: &str) {
        self.start(tag, attrs);
        self.out.push_str(&format!(">{}</{tag}>\n", escape(text)));
    }

    /// An XML fragment as it is.
    pub fn raw(&mut self, fragment: &str) {
        for _ in &self.open {
            self.out.push_str("  ");
        }
        self.out.push_str(fragment);
        self.out.push('\n');
    }

    pub fn close(&mut self) {
        let tag = self.open.pop().expect("an open element");
        for _ in &self.open {
            self.out.push_str("  ");
        }
        self.out.push_str(&format!("</{tag}>\n"));
    }

    pub fn finish(self) -> String {
        self.out
    }
}
