//! An owned, editable XML tree for the converters: read with roxmltree (no DTD), every element with its namespace,
//! the prefix it was written with, the namespaces it declares, its attributes (with their namespaces and prefixes)
//! and its children (elements, text, comments, processing instructions) in document order; written back as XML.
//!
//! Writing keeps the prefixes and declarations of the source; an element or attribute added by a converter in a
//! namespace that no ancestor declares gets a declaration where it is written. Elements whose children are only
//! elements are indented two spaces a level (libSBML's layout); an element with text among its children (XHTML
//! notes, `<ci>`, `<cn>`) is written exactly as its children are.

use roxmltree::{Document, Node as RNode, ParsingOptions};

/// One attribute.
#[derive(Clone, Debug, PartialEq)]
pub struct Attr {
    pub ns: Option<String>,
    pub prefix: Option<String>,
    pub name: String,
    pub value: String,
}

/// A child of an element.
#[derive(Clone, Debug, PartialEq)]
pub enum Node {
    El(Element),
    Text(String),
    Comment(String),
    Pi(String, Option<String>),
}

/// An element.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Element {
    pub ns: Option<String>,
    pub prefix: Option<String>,
    pub name: String,
    /// The namespaces this element declares: (prefix, uri); `None` is the default namespace.
    pub decls: Vec<(Option<String>, String)>,
    pub attrs: Vec<Attr>,
    pub children: Vec<Node>,
    /// Line of the element in the source (0: added by a converter).
    pub line: u32,
}

/// The prefix of a qualified name in the source text (`None`: unprefixed).
fn prefix_of(qname: &str) -> Option<String> {
    qname.split_once(':').map(|(p, _)| p.to_string())
}

fn qname_at(text: &str, start: usize) -> &str {
    let rest = &text[start..];
    let end = rest.find(|c: char| c.is_whitespace() || c == '>' || c == '/').unwrap_or(rest.len());
    &rest[..end]
}

impl Element {
    /// A new element in namespace `ns` (written unprefixed where `ns` is the default namespace, else with a prefix
    /// bound to it).
    pub fn new(ns: &str, name: &str) -> Element {
        Element { ns: Some(ns.to_string()), name: name.to_string(), ..Default::default() }
    }

    /// Whether the element is `name` in namespace `ns`.
    pub fn is(&self, ns: &str, name: &str) -> bool {
        self.name == name && self.ns.as_deref() == Some(ns)
    }

    /// The value of the unqualified attribute `k`.
    pub fn attr(&self, k: &str) -> Option<&str> {
        self.attrs.iter().find(|a| a.ns.is_none() && a.name == k).map(|a| a.value.as_str())
    }

    /// The value of attribute `k` of namespace `ns`.
    pub fn attr_ns(&self, ns: &str, k: &str) -> Option<&str> {
        self.attrs.iter().find(|a| a.ns.as_deref() == Some(ns) && a.name == k).map(|a| a.value.as_str())
    }

    /// Sets the unqualified attribute `k` (appended if new).
    pub fn set_attr(&mut self, k: &str, v: &str) {
        match self.attrs.iter_mut().find(|a| a.ns.is_none() && a.name == k) {
            Some(a) => a.value = v.to_string(),
            None => self.attrs.push(Attr { ns: None, prefix: None, name: k.to_string(), value: v.to_string() }),
        }
    }

    /// Sets attribute `k` of namespace `ns` written with `prefix` (appended if new).
    pub fn set_attr_ns(&mut self, ns: &str, prefix: &str, k: &str, v: &str) {
        match self.attrs.iter_mut().find(|a| a.ns.as_deref() == Some(ns) && a.name == k) {
            Some(a) => a.value = v.to_string(),
            None => self.attrs.push(Attr {
                ns: Some(ns.to_string()),
                prefix: Some(prefix.to_string()),
                name: k.to_string(),
                value: v.to_string(),
            }),
        }
    }

    /// Removes the unqualified attribute `k`; whether it was there.
    pub fn remove_attr(&mut self, k: &str) -> bool {
        let n = self.attrs.len();
        self.attrs.retain(|a| !(a.ns.is_none() && a.name == k));
        self.attrs.len() != n
    }

    /// The child elements.
    pub fn elements(&self) -> impl Iterator<Item = &Element> {
        self.children.iter().filter_map(|c| match c {
            Node::El(e) => Some(e),
            _ => None,
        })
    }

    /// The child elements, mutable.
    pub fn elements_mut(&mut self) -> impl Iterator<Item = &mut Element> {
        self.children.iter_mut().filter_map(|c| match c {
            Node::El(e) => Some(e),
            _ => None,
        })
    }

    /// The first child element `name` in namespace `ns`.
    pub fn child(&self, ns: &str, name: &str) -> Option<&Element> {
        self.elements().find(|e| e.is(ns, name))
    }

    pub fn child_mut(&mut self, ns: &str, name: &str) -> Option<&mut Element> {
        self.elements_mut().find(|e| e.is(ns, name))
    }

    /// The child `name` (namespace `ns`), added at the end if missing.
    pub fn child_or_add(&mut self, ns: &str, name: &str) -> &mut Element {
        if self.child(ns, name).is_none() {
            self.children.push(Node::El(Element::new(ns, name)));
        }
        self.child_mut(ns, name).expect("added")
    }

    /// The child `name` (namespace `ns`), inserted at the place of SBML's order `order` (the names of the children in
    /// their required order) if missing.
    pub fn child_or_insert(&mut self, ns: &str, name: &str, order: &[&str]) -> &mut Element {
        if self.child(ns, name).is_none() {
            let rank = |n: &str| order.iter().position(|o| *o == n);
            let me = rank(name).unwrap_or(usize::MAX);
            let at = self
                .children
                .iter()
                .position(|c| matches!(c, Node::El(e) if e.ns.as_deref() == Some(ns) && rank(&e.name).is_some_and(|r| r > me)))
                .unwrap_or(self.children.len());
            self.children.insert(at, Node::El(Element::new(ns, name)));
        }
        self.child_mut(ns, name).expect("added")
    }

    /// Removes the child elements for which `f` is true; how many.
    pub fn remove_children(&mut self, mut f: impl FnMut(&Element) -> bool) -> usize {
        let n = self.children.len();
        self.children.retain(|c| !matches!(c, Node::El(e) if f(e)));
        n - self.children.len()
    }

    /// The text of the element's text children, concatenated.
    pub fn text(&self) -> String {
        self.children
            .iter()
            .filter_map(|c| match c {
                Node::Text(t) => Some(t.as_str()),
                _ => None,
            })
            .collect()
    }

    /// The element's children replaced by one text.
    pub fn set_text(&mut self, t: &str) {
        self.children = vec![Node::Text(t.to_string())];
    }

    /// Calls `f` on this element and every descendant element, parents first.
    pub fn walk_mut(&mut self, f: &mut impl FnMut(&mut Element)) {
        f(self);
        for c in self.elements_mut() {
            c.walk_mut(f);
        }
    }

    /// Calls `f` on this element and every descendant element, parents first.
    pub fn walk(&self, f: &mut impl FnMut(&Element)) {
        f(self);
        for c in self.elements() {
            c.walk(f);
        }
    }
}

/// A read document: the root element (comments and processing instructions before it are not kept).
#[derive(Clone, Debug, PartialEq)]
pub struct Xml {
    pub root: Element,
}

/// Reads XML text (no DTD; entity declarations refused as libSBML#213 asks).
pub fn parse(text: &str) -> Result<Xml, String> {
    let opts = ParsingOptions { allow_dtd: false, ..Default::default() };
    let doc = Document::parse_with_options(text, opts).map_err(|e| format!("cannot read the XML document: {e}"))?;
    Ok(Xml { root: element(&doc, text, doc.root_element(), None) })
}

fn element(doc: &Document, text: &str, n: RNode, parent: Option<RNode>) -> Element {
    let range = n.range();
    let prefix = prefix_of(qname_at(text, range.start + 1));
    let inherited: Vec<(Option<&str>, &str)> =
        parent.map(|p| p.namespaces().map(|x| (x.name(), x.uri())).collect()).unwrap_or_default();
    let decls = n
        .namespaces()
        .filter(|x| x.name() != Some("xml"))
        .filter(|x| !inherited.contains(&(x.name(), x.uri())))
        .map(|x| (x.name().map(String::from), x.uri().to_string()))
        .collect();
    let attrs = n
        .attributes()
        .map(|a| Attr {
            ns: a.namespace().map(String::from),
            prefix: prefix_of(&text[a.range_qname()]),
            name: a.name().to_string(),
            value: a.value().to_string(),
        })
        .collect();
    let mut children = vec![];
    for c in n.children() {
        if c.is_element() {
            children.push(Node::El(element(doc, text, c, Some(n))));
        } else if c.is_text() {
            children.push(Node::Text(c.text().unwrap_or("").to_string()));
        } else if c.is_comment() {
            children.push(Node::Comment(c.text().unwrap_or("").to_string()));
        } else if let Some(pi) = c.pi() {
            children.push(Node::Pi(pi.target.to_string(), pi.value.map(String::from)));
        }
    }
    Element {
        ns: n.tag_name().namespace().map(String::from),
        prefix,
        name: n.tag_name().name().to_string(),
        decls,
        attrs,
        children,
        line: doc.text_pos_at(range.start).row,
    }
}

fn escape(s: &str, attr: bool, out: &mut String) {
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' if attr => out.push_str("&quot;"),
            '\n' if attr => out.push_str("&#10;"),
            '\t' if attr => out.push_str("&#9;"),
            '\r' => out.push_str("&#13;"),
            c => out.push(c),
        }
    }
}

/// The namespaces in scope while writing: (prefix, uri), innermost last.
type Scope = Vec<(Option<String>, String)>;

fn bound<'a>(scope: &'a Scope, prefix: Option<&str>) -> Option<&'a str> {
    scope.iter().rev().find(|(p, _)| p.as_deref() == prefix).map(|(_, u)| u.as_str())
}

/// A prefix bound to `uri` in scope (`Some(None)`: the default namespace; only if `allow_default`).
fn prefix_for(scope: &Scope, uri: &str, allow_default: bool) -> Option<Option<String>> {
    for (p, u) in scope.iter().rev() {
        if u == uri && (p.is_some() || allow_default) && bound(scope, p.as_deref()) == Some(uri) {
            return Some(p.clone());
        }
    }
    None
}

fn fresh_prefix(scope: &Scope, hint: Option<&str>) -> String {
    let base = hint.unwrap_or("ns").to_string();
    let mut p = base.clone();
    let mut k = 1;
    while bound(scope, Some(&p)).is_some() {
        p = format!("{base}{k}");
        k += 1;
    }
    p
}

impl Xml {
    /// The document as XML text, with libSBML's XML declaration.
    pub fn write(&self) -> String {
        let mut out = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
        let mut scope: Scope = vec![(Some("xml".into()), "http://www.w3.org/XML/1998/namespace".into())];
        write_el(&self.root, &mut scope, 0, true, &mut out);
        out.push('\n');
        out
    }
}

fn write_el(e: &Element, scope: &mut Scope, depth: usize, indent: bool, out: &mut String) {
    let mark = scope.len();
    let mut decls: Vec<(Option<String>, String)> = vec![];
    for d in &e.decls {
        scope.push(d.clone());
        decls.push(d.clone());
    }
    // the element's own name
    let prefix = match &e.ns {
        None => {
            if bound(scope, None).is_some_and(|u| !u.is_empty()) {
                scope.push((None, String::new()));
                decls.push((None, String::new()));
            }
            None
        }
        Some(uri) => {
            let wanted = e.prefix.clone();
            if bound(scope, wanted.as_deref()) == Some(uri.as_str()) {
                wanted
            } else if let Some(p) = prefix_for(scope, uri, true) {
                p
            } else if wanted.is_none() {
                scope.push((None, uri.clone()));
                decls.push((None, uri.clone()));
                None
            } else {
                let p = if bound(scope, wanted.as_deref()).is_none() { wanted.clone().expect("some") } else { fresh_prefix(scope, wanted.as_deref()) };
                scope.push((Some(p.clone()), uri.clone()));
                decls.push((Some(p.clone()), uri.clone()));
                Some(p)
            }
        }
    };
    let mut attrs: Vec<(Option<String>, &str, &str)> = vec![];
    for a in &e.attrs {
        let p = match &a.ns {
            None => None,
            Some(uri) => {
                if a.prefix.is_some() && bound(scope, a.prefix.as_deref()) == Some(uri.as_str()) {
                    a.prefix.clone()
                } else if let Some(p) = prefix_for(scope, uri, false) {
                    p
                } else {
                    let p = match a.prefix.as_deref() {
                        Some(w) if bound(scope, Some(w)).is_none() => w.to_string(),
                        w => fresh_prefix(scope, w),
                    };
                    scope.push((Some(p.clone()), uri.clone()));
                    decls.push((Some(p.clone()), uri.clone()));
                    Some(p)
                }
            }
        };
        attrs.push((p, &a.name, &a.value));
    }
    if indent {
        for _ in 0..depth {
            out.push_str("  ");
        }
    }
    let qn = |p: &Option<String>, n: &str| match p {
        Some(p) => format!("{p}:{n}"),
        None => n.to_string(),
    };
    out.push('<');
    out.push_str(&qn(&prefix, &e.name));
    for (p, u) in &decls {
        match p {
            None => out.push_str(" xmlns=\""),
            Some(p) => {
                out.push_str(" xmlns:");
                out.push_str(p);
                out.push_str("=\"");
            }
        }
        escape(u, true, out);
        out.push('"');
    }
    for (p, n, v) in &attrs {
        out.push(' ');
        out.push_str(&qn(p, n));
        out.push_str("=\"");
        escape(v, true, out);
        out.push('"');
    }
    let has_text = e.children.iter().any(|c| matches!(c, Node::Text(t) if !t.trim().is_empty()));
    let kids: Vec<&Node> = if has_text {
        e.children.iter().collect()
    } else {
        e.children.iter().filter(|c| !matches!(c, Node::Text(_))).collect()
    };
    if kids.is_empty() {
        out.push_str("/>");
    } else {
        out.push('>');
        for c in &kids {
            if !has_text && indent {
                out.push('\n');
            }
            match c {
                Node::El(x) => write_el(x, scope, depth + 1, indent && !has_text, out),
                Node::Text(t) => escape(t, false, out),
                Node::Comment(t) => {
                    if !has_text && indent {
                        for _ in 0..=depth {
                            out.push_str("  ");
                        }
                    }
                    out.push_str("<!--");
                    out.push_str(t);
                    out.push_str("-->");
                }
                Node::Pi(t, v) => {
                    out.push_str("<?");
                    out.push_str(t);
                    if let Some(v) = v {
                        out.push(' ');
                        out.push_str(v);
                    }
                    out.push_str("?>");
                }
            }
        }
        if !has_text && indent {
            out.push('\n');
            for _ in 0..depth {
                out.push_str("  ");
            }
        }
        out.push_str("</");
        out.push_str(&qn(&prefix, &e.name));
        out.push('>');
    }
    scope.truncate(mark);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_keeps_prefixes_text_and_namespaces() {
        let src = r#"<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" xmlns:fbc="http://www.sbml.org/sbml/level3/version1/fbc/version2" level="3" version="2" fbc:required="false">
  <model id="m" fbc:strict="true">
    <notes><body xmlns="http://www.w3.org/1999/xhtml"><p>a &amp; <b>b</b> c</p></body></notes>
    <!-- a comment -->
  </model>
</sbml>"#;
        let x = parse(src).expect("read");
        let w = x.write();
        let y = parse(&w).expect("read back");
        assert_eq!(x.root.normalized(), y.root.normalized());
        assert!(w.contains("fbc:strict=\"true\""), "{w}");
        assert!(w.contains("<p>a &amp; <b>b</b> c</p>"), "{w}");
        assert!(w.contains("<!-- a comment -->"), "{w}");
    }

    #[test]
    fn added_namespace_is_declared() {
        let mut x = parse(r#"<a xmlns="urn:a"><b/></a>"#).expect("read");
        let mut c = Element::new("urn:c", "c");
        c.prefix = Some("c".into());
        c.set_attr_ns("urn:c", "c", "k", "v");
        x.root.children.push(Node::El(c));
        let w = x.write();
        assert!(w.contains(r#"<c:c xmlns:c="urn:c" c:k="v"/>"#), "{w}");
        let y = parse(&w).expect("read back");
        assert_eq!(y.root.elements().nth(1).expect("c").attr_ns("urn:c", "k"), Some("v"));
    }

    impl Element {
        /// The tree without source lines and without whitespace text between elements.
        fn normalized(&self) -> Element {
            let mut e = self.clone();
            e.line = 0;
            let text = e.children.iter().any(|c| matches!(c, Node::Text(t) if !t.trim().is_empty()));
            if !text {
                e.children.retain(|c| !matches!(c, Node::Text(_)));
            }
            for c in e.children.iter_mut() {
                if let Node::El(x) = c {
                    *x = x.normalized();
                }
            }
            e
        }
    }
}
