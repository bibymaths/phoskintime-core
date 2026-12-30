//! The XPath subset of SED-ML targets: `/step/step[...]/@attribute` and `//step`, steps `prefix:name`, `name` or `*`,
//! predicates `[@a='v']` (joined by `and`) and `[n]`. Anything else is refused by name. A prefix the SED-ML document
//! does not declare is an error, except `sbml`, which then stands for any SBML namespace (the SED-ML specification's
//! example files leave it undeclared).

use std::collections::HashMap;

use roxmltree::{Document, Node};

use crate::{invalid, unsupported, Error};

#[derive(Debug)]
struct Step {
    deep: bool,
    prefix: Option<String>,
    name: String,
    attributes: Vec<(String, String)>,
    index: Option<usize>,
}

/// The nodes a target selects, and the attribute when it ends in `/@name`.
pub(crate) struct Selection<'a, 'i> {
    pub nodes: Vec<Node<'a, 'i>>,
    pub attribute: Option<String>,
}

fn refuse(path: &str, what: &str) -> Error {
    unsupported(format!("XPath {what} in '{path}'"), "target")
}

/// Split at `/` outside `[...]` and quotes.
fn split(path: &str) -> Vec<String> {
    let mut parts = vec![String::new()];
    let (mut depth, mut quote) = (0_i32, None);
    for c in path.chars() {
        match (c, quote) {
            (q, Some(x)) if q == x => quote = None,
            ('\'' | '"', None) => quote = Some(c),
            ('[', None) => depth += 1,
            (']', None) => depth -= 1,
            ('/', None) if depth == 0 => {
                parts.push(String::new());
                continue;
            }
            _ => {}
        }
        parts.last_mut().expect("a part").push(c);
    }
    parts
}

fn name_ok(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_alphanumeric() || "_-.".contains(c))
}

/// The position of the `]` closing the predicate `s` starts with.
fn closing(s: &str) -> Option<usize> {
    let mut quote = None;
    for (i, c) in s.char_indices() {
        match (c, quote) {
            (q, Some(x)) if q == x => quote = None,
            ('\'' | '"', None) => quote = Some(c),
            (']', None) => return Some(i),
            _ => {}
        }
    }
    None
}

/// `@a='v'` as `(a, v)`.
fn condition(c: &str) -> Option<(String, String)> {
    let (a, v) = c.trim().strip_prefix('@')?.split_once('=')?;
    let (a, v) = (a.trim(), v.trim());
    let q = v.chars().next().filter(|c| *c == '\'' || *c == '"')?;
    let inner = v.strip_prefix(q)?.strip_suffix(q)?;
    (name_ok(a) && !inner.contains(q)).then(|| (a.to_string(), inner.to_string()))
}

fn parse(path: &str) -> Result<(Vec<Step>, Option<String>), Error> {
    let Some(rest_of_path) = path.trim().strip_prefix('/') else { return Err(refuse(path, "that is not absolute")) };
    let parts = split(rest_of_path);
    let (mut steps, mut attribute, mut deep) = (Vec::new(), None, false);
    for (k, part) in parts.iter().enumerate() {
        let part = part.trim();
        if part.is_empty() {
            deep = true;
            continue;
        }
        if let Some(a) = part.strip_prefix('@') {
            if k + 1 != parts.len() || !name_ok(a) {
                return Err(refuse(path, "attribute step"));
            }
            attribute = Some(a.to_string());
            break;
        }
        let (head, mut rest) = part.split_at(part.find('[').unwrap_or(part.len()));
        let (prefix, name) = match head.split_once(':') {
            Some((p, n)) => (Some(p.to_string()), n),
            None => (None, head),
        };
        if name != "*" && !name_ok(name) {
            return Err(refuse(path, &format!("step '{head}'")));
        }
        let mut step = Step { deep: std::mem::take(&mut deep), prefix, name: name.to_string(), attributes: Vec::new(), index: None };
        while !rest.is_empty() {
            if !rest.starts_with('[') {
                return Err(refuse(path, &format!("step '{part}'")));
            }
            let end = closing(rest).ok_or_else(|| invalid(format!("XPath '{path}': unbalanced '['")))?;
            let body = rest[1..end].trim();
            rest = rest[end + 1..].trim_start();
            if let Ok(n) = body.parse::<usize>() {
                step.index = Some(n);
                continue;
            }
            for c in body.split(" and ") {
                step.attributes.push(condition(c).ok_or_else(|| refuse(path, &format!("predicate '[{body}]'")))?);
            }
        }
        steps.push(step);
    }
    if steps.is_empty() {
        return Err(refuse(path, "without a step"));
    }
    Ok((steps, attribute))
}

/// The elements `path` selects in `doc`, its prefixes bound by `namespaces` (those of the SED-ML document).
pub(crate) fn select<'a, 'i>(doc: &'a Document<'i>, path: &str, namespaces: &HashMap<String, String>) -> Result<Selection<'a, 'i>, Error> {
    let (steps, attribute) = parse(path)?;
    let mut current: Vec<Node> = vec![doc.root()];
    for step in &steps {
        let (uri, any_sbml) = match &step.prefix {
            None => (None, false),
            Some(p) => match namespaces.get(p) {
                Some(u) => (Some(u), false),
                None if p == "sbml" => (None, true),
                None => return Err(invalid(format!("XPath '{path}': the prefix '{p}' is not declared"))),
            },
        };
        let mut next = Vec::new();
        for n in &current {
            let candidates: Vec<Node> = if step.deep { n.descendants().skip(1).collect() } else { n.children().collect() };
            let mut matched: Vec<Node> = candidates
                .into_iter()
                .filter(|c| c.is_element())
                .filter(|c| step.name == "*" || c.tag_name().name() == step.name)
                .filter(|c| uri.is_none_or(|u| c.tag_name().namespace() == Some(u.as_str())))
                .filter(|c| !any_sbml || c.tag_name().namespace().is_some_and(|u| u.starts_with("http://www.sbml.org/sbml/")))
                .filter(|c| step.attributes.iter().all(|(a, v)| c.attribute(a.as_str()) == Some(v.as_str())))
                .collect();
            if let Some(i) = step.index {
                matched = matched.into_iter().nth(i.wrapping_sub(1)).into_iter().collect();
            }
            next.extend(matched);
        }
        next.sort_by_key(|n| n.range().start);
        next.dedup_by_key(|n| n.range().start);
        current = next;
    }
    Ok(Selection { nodes: current, attribute })
}
