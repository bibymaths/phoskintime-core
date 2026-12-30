//! PEtab v1 or v2 -> the `phoskintime-core-problem/1` JSON. v2 is in [`v2`]. v1: the Python exporter's `petab_import.from_petab` line for
//! line (same fields, same order, same numbers): one problem, one SBML file, the tables read as Python's
//! `csv.DictReader` reads them (tab-separated; quoted fields are refused), numbers as Python's `float`.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;

use crate::expr::{substitute, symbols, validate, walk, Functions};
use crate::json::J;
use crate::sbml::{from_sbml, universal_newlines};
use crate::{sha256_hex, unsupported, Error};

mod to_v2;
mod conditions;
mod v2;

/// See [`crate::petab_v1_to_v2`].
pub(crate) fn v1_to_v2(v1: &Path, out_dir: &Path) -> Result<std::path::PathBuf, Error> {
    to_v2::convert(v1, out_dir)
}

/// Python's `str(x)` of a JSON scalar (containers are refused: their `str` is Python's repr).
fn py_str(x: &J) -> Result<String, Error> {
    Ok(match x {
        J::Str(s) => s.clone(),
        J::Int(i) => i.to_string(),
        J::Float(f) if f.is_nan() => "nan".into(),
        J::Float(f) if f.is_infinite() => if *f > 0.0 { "inf" } else { "-inf" }.into(),
        J::Float(f) => crate::json::py_repr(*f),
        J::Bool(b) => if *b { "True" } else { "False" }.into(),
        J::Null => "None".into(),
        _ => return Err(unsupported("prior_correlation.json: a list or object as a parameter id", "")),
    })
}

/// Python's `float(x)` of a JSON value (`float(None)` and containers raise).
fn py_float_of(x: &J) -> Result<f64, Error> {
    match x {
        J::Float(f) => Ok(*f),
        J::Int(i) => Ok(*i as f64),
        J::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
        J::Str(s) => py_float(s),
        _ => Err(Error::Invalid("prior_correlation.json: a correlation that is no number".into())),
    }
}

/// The problem format's name.
pub const PROBLEM_FORMAT: &str = "phoskintime-core-problem/1";
/// The PEtab v1 objective prior types (all of them; pkt-problem's `prior` module).
const PRIORS: &[&str] = &[
    "normal",
    "laplace",
    "logNormal",
    "logLaplace",
    "uniform",
    "parameterScaleNormal",
    "parameterScaleLaplace",
    "parameterScaleUniform",
];
const SCALES: &[&str] = &["lin", "log", "log10"];

fn read(path: &Path) -> Result<Vec<u8>, Error> {
    std::fs::read(path).map_err(|e| Error::Invalid(format!("{}: {e}", path.display())))
}

fn read_text(path: &Path) -> Result<String, Error> {
    String::from_utf8(read(path)?).map_err(|e| Error::Invalid(format!("{}: {e}", path.display())))
}

/// A table row as `csv.DictReader` gives it: every column of the header in order, `None` for the columns a short
/// row lacks (its `restval`); `extra`: the row has more fields than the header (DictReader keeps them under the
/// key `None`, which only the condition table's loop reads).
struct Row {
    cells: Vec<(String, Option<String>)>,
    extra: bool,
}

/// The cell of column `k`: `None` if the header has no such column, `Some(None)` if the row is short.
fn cell<'a>(r: &'a Row, k: &str) -> Option<Option<&'a str>> {
    r.cells.iter().find(|(c, _)| c == k).map(|(_, v)| v.as_deref())
}

/// `r.get(k)` where a missing column and a short row read the same (`None`).
fn get<'a>(r: &'a Row, k: &str) -> Option<&'a str> {
    cell(r, k).flatten()
}

/// `r[k]` where the value must be a string (a missing column raises; so does what Python does with `None`).
fn need<'a>(r: &'a Row, k: &str, what: &str) -> Result<&'a str, Error> {
    match cell(r, k) {
        None => Err(Error::Invalid(format!("{what}: no column '{k}'"))),
        Some(None) => Err(Error::Invalid(format!("{what}: a row without a value in column '{k}'"))),
        Some(Some(v)) => Ok(v),
    }
}

/// `csv.DictReader(fh, delimiter="\t")` for unquoted tables.
fn tsv(path: &Path) -> Result<Vec<Row>, Error> {
    let text = read_text(path)?;
    // a UTF-8 byte order mark (spreadsheet exports) is no part of the first column's name
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("table");
    if text.contains('"') {
        return Err(unsupported("a quoted field in a PEtab table (the native import reads unquoted tables)", name));
    }
    let mut lines = text.split('\n').map(|l| l.strip_suffix('\r').unwrap_or(l));
    let mut header: Option<Vec<String>> = None;
    let mut rows = vec![];
    for line in lines.by_ref() {
        if line.contains('\r') {
            return Err(unsupported("a lone carriage return in a PEtab table", name));
        }
        if line.is_empty() {
            // csv skips empty rows; the last line's split gives one
            continue;
        }
        let fields: Vec<String> = line.split('\t').map(String::from).collect();
        match &header {
            None => {
                let mut seen = HashSet::new();
                if fields.iter().any(|f| !seen.insert(f.clone())) {
                    return Err(unsupported("a repeated column in a PEtab table", name));
                }
                header = Some(fields);
            }
            Some(h) => {
                let extra = fields.len() > h.len();
                let mut it = fields.into_iter();
                let cells = h.iter().map(|c| (c.clone(), it.next())).collect();
                rows.push(Row { cells, extra });
            }
        }
    }
    Ok(rows)
}

/// PEtab's empty cell: absent, blank or `nan`.
fn empty(v: Option<&str>) -> bool {
    match v {
        None => true,
        Some(s) => {
            let t = s.trim();
            t.is_empty() || t.eq_ignore_ascii_case("nan")
        }
    }
}

/// Python's `float(s)` (surrounding whitespace, `inf` / `infinity` / `nan` in any case with a sign); digit
/// grouping with `_` is refused.
pub fn py_float(s: &str) -> Result<f64, Error> {
    let t = s.trim();
    let bad = || Error::Invalid(format!("could not convert string to float: {s:?}"));
    if t.contains('_') {
        return Err(unsupported(&format!("a number with '_' ({s:?})"), ""));
    }
    let (sign, body) = match t.strip_prefix('-') {
        Some(b) => (-1.0, b),
        None => (1.0, t.strip_prefix('+').unwrap_or(t)),
    };
    let l = body.to_ascii_lowercase();
    if l == "inf" || l == "infinity" {
        return Ok(sign * f64::INFINITY);
    }
    if l == "nan" {
        return Ok(f64::NAN);
    }
    if !body.bytes().all(|c| c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E' | b'+' | b'-')) || body.is_empty() {
        return Err(bad());
    }
    t.parse::<f64>().map_err(|_| bad())
}

/// The YAML of `problem.yaml`, the subset PEtab v1 uses: mappings, block and flow lists of plain or quoted
/// scalars, comments. Anchors, tags, multi-line scalars and flow mappings are refused.
#[derive(Clone, Debug, PartialEq)]
enum Y {
    Null,
    Str(String),
    List(Vec<Y>),
    Map(Vec<(String, Y)>),
}

impl Y {
    fn get(&self, k: &str) -> Option<&Y> {
        match self {
            Y::Map(kv) => kv.iter().find(|(a, _)| a == k).map(|(_, v)| v),
            _ => None,
        }
    }
}

struct Yaml {
    lines: Vec<(usize, String)>, // (indent, content without the indent), comments and blanks removed
    i: usize,
}

/// A quote at byte `k` opens a quoted scalar only where a scalar starts: at the line's first non-blank, or after
/// `: `, `- `, `[`, `,` (blanks between); inside a plain scalar (`it's`) it is an ordinary character, as in PyYAML.
fn opens_quote(b: &[u8], k: usize) -> bool {
    let before = b[..k].iter().rev().skip_while(|c| **c == b' ' || **c == b'\t');
    let mut it = before.clone();
    match it.next() {
        None => true,
        Some(b'[' | b',') => true,
        Some(b':' | b'-') => k > 0 && (b[k - 1] == b' ' || b[k - 1] == b'\t'),
        _ => false,
    }
}

fn strip_comment(l: &str) -> &str {
    let b = l.as_bytes();
    let mut q: Option<u8> = None;
    for (k, &c) in b.iter().enumerate() {
        match q {
            Some(x) if c == x => q = None,
            Some(_) => {}
            None if (c == b'\'' || c == b'"') && opens_quote(b, k) => q = Some(c),
            None if c == b'#' && (k == 0 || b[k - 1] == b' ' || b[k - 1] == b'\t') => return &l[..k],
            None => {}
        }
    }
    l
}

fn scalar(s: &str) -> Result<Y, Error> {
    let t = s.trim();
    let bad = |w: &str| unsupported(&format!("YAML {w} ({t:?}) in problem.yaml"), "");
    if t.is_empty() || t == "~" || t == "null" {
        return Ok(Y::Null);
    }
    if let Some(inner) = t.strip_prefix('\'').and_then(|x| x.strip_suffix('\'')) {
        return Ok(Y::Str(inner.replace("''", "'")));
    }
    if let Some(inner) = t.strip_prefix('"').and_then(|x| x.strip_suffix('"')) {
        if inner.contains('\\') {
            return Err(bad("escape"));
        }
        return Ok(Y::Str(inner.to_string()));
    }
    if t == "{}" {
        return Ok(Y::Map(vec![]));
    }
    if t.starts_with(['&', '*', '!', '|', '>', '{', '%', '@', '`']) {
        return Err(bad("construct"));
    }
    if t.starts_with('[') {
        let inner = t.strip_prefix('[').and_then(|x| x.strip_suffix(']')).ok_or_else(|| bad("flow list"))?;
        if inner.contains(['[', '{']) {
            return Err(bad("nested flow"));
        }
        if inner.trim().is_empty() {
            return Ok(Y::List(vec![]));
        }
        return Ok(Y::List(inner.split(',').map(scalar).collect::<Result<_, _>>()?));
    }
    Ok(Y::Str(t.to_string()))
}

impl Yaml {
    fn parse(text: &str) -> Result<Y, Error> {
        let mut lines = vec![];
        for raw in text.lines() {
            let l = strip_comment(raw).trim_end();
            if l.trim().is_empty() {
                continue;
            }
            if l.starts_with('\t') {
                return Err(unsupported("a tab in YAML indentation", ""));
            }
            if l == "---" && lines.is_empty() {
                continue;
            }
            if l.starts_with("---") || l.starts_with("...") {
                return Err(unsupported("several YAML documents in problem.yaml", ""));
            }
            let ind = l.len() - l.trim_start().len();
            lines.push((ind, l.trim_start().to_string()));
        }
        let mut y = Yaml { lines, i: 0 };
        if y.lines.is_empty() {
            return Ok(Y::Null);
        }
        let ind = y.lines[0].0;
        let v = y.block(ind)?;
        if y.i != y.lines.len() {
            return Err(unsupported("YAML indentation the native import does not read", ""));
        }
        Ok(v)
    }

    fn block(&mut self, ind: usize) -> Result<Y, Error> {
        let (_, l) = &self.lines[self.i];
        if l == "-" || l.starts_with("- ") {
            self.list(ind)
        } else {
            self.map(ind)
        }
    }

    fn list(&mut self, ind: usize) -> Result<Y, Error> {
        let mut out = vec![];
        while self.i < self.lines.len() && self.lines[self.i].0 == ind {
            let l = self.lines[self.i].1.clone();
            if !(l == "-" || l.starts_with("- ")) {
                break;
            }
            let rest = l[1..].trim_start();
            if rest.is_empty() {
                self.i += 1;
                out.push(self.nested(ind, false)?);
            } else if is_key(rest) {
                // a mapping that starts on the item's line, its keys at the column of `rest`
                let col = ind + (l.len() - rest.len());
                self.lines[self.i] = (col, rest.to_string());
                out.push(self.map(col)?);
            } else {
                self.i += 1;
                out.push(scalar(rest)?);
            }
        }
        Ok(Y::List(out))
    }

    /// The value of a key or item whose line ended after `:` / `-`: a block more indented (or, after a key, a
    /// list at the same indent), else null.
    fn nested(&mut self, ind: usize, after_key: bool) -> Result<Y, Error> {
        if self.i >= self.lines.len() {
            return Ok(Y::Null);
        }
        let (ni, ref nl) = self.lines[self.i];
        if ni > ind || (after_key && ni == ind && (nl == "-" || nl.starts_with("- "))) {
            return self.block(ni);
        }
        Ok(Y::Null)
    }

    fn map(&mut self, ind: usize) -> Result<Y, Error> {
        let mut kv: Vec<(String, Y)> = vec![];
        while self.i < self.lines.len() && self.lines[self.i].0 == ind {
            let l = self.lines[self.i].1.clone();
            if l == "-" || l.starts_with("- ") {
                break;
            }
            let (k, v) = split_key(&l).ok_or_else(|| unsupported(&format!("YAML line {l:?} in problem.yaml"), ""))?;
            self.i += 1;
            let val = if v.trim().is_empty() { self.nested(ind, true)? } else { scalar(v)? };
            let key = match scalar(k)? {
                Y::Str(s) => s,
                _ => return Err(unsupported("a YAML key that is no string", "")),
            };
            if kv.iter().any(|(a, _)| *a == key) {
                return Err(unsupported(&format!("a repeated YAML key '{key}'"), ""));
            }
            kv.push((key, val));
        }
        Ok(Y::Map(kv))
    }
}

fn split_key(l: &str) -> Option<(&str, &str)> {
    // `key: value` or `key:` (the key plain or quoted)
    let b = l.as_bytes();
    let mut q: Option<u8> = None;
    for (k, &c) in b.iter().enumerate() {
        match q {
            Some(x) if c == x => q = None,
            Some(_) => {}
            None if (c == b'\'' || c == b'"') && opens_quote(b, k) => q = Some(c),
            None if c == b':' && (k + 1 == b.len() || b[k + 1] == b' ') => return Some((&l[..k], &l[k + 1..])),
            None => {}
        }
    }
    None
}

fn is_key(l: &str) -> bool {
    !l.starts_with('[') && split_key(l).is_some()
}

fn ystr<'a>(y: Option<&'a Y>, what: &str) -> Result<&'a str, Error> {
    match y {
        Some(Y::Str(s)) => Ok(s),
        _ => Err(Error::Invalid(format!("problem.yaml: {what} is no string"))),
    }
}

/// Python's `str(d)` of `Path(d)`: repeated and trailing slashes, `.` components removed.
fn path_str(d: &str) -> String {
    if d.is_empty() {
        return ".".into();
    }
    let abs = d.starts_with('/');
    let lead2 = d.starts_with("//") && !d.starts_with("///");
    let parts: Vec<&str> = d.split('/').filter(|p| !p.is_empty() && *p != ".").collect();
    let body = parts.join("/");
    match (abs, lead2) {
        (true, true) => format!("//{body}"),
        (true, false) => format!("/{body}"),
        _ if body.is_empty() => ".".into(),
        _ => body,
    }
}

/// Python equality of placeholder values (floats compare by value, so 0.0 == -0.0; strings by text).
fn py_eq(a: &J, b: &J) -> bool {
    match (a, b) {
        (J::Float(x), J::Float(y)) => x == y,
        _ => a == b,
    }
}

/// Distinct values in first-seen order (a Python set built in that order, as `next(iter(...))` reads it for one
/// value).
fn distinct(vals: impl Iterator<Item = J>) -> Vec<J> {
    let mut out: Vec<J> = vec![];
    for v in vals {
        if !out.iter().any(|o| py_eq(o, &v)) {
            out.push(v);
        }
    }
    out
}

/// `_formula`: a PEtab formula -> expression tree.
fn formula(text: &str, at: &str) -> Result<J, Error> {
    let a = crate::l3::parse(text, at)?;
    walk(&a, at, &HashMap::new(), &Functions::new())
}

fn syms(e: &J) -> BTreeSet<String> {
    let mut s = BTreeSet::new();
    symbols(e, &mut s);
    s
}

/// A placeholder name: (kind, k, observable).
fn placeholder(sym: &str) -> Option<(&'static str, &str, &str)> {
    for kind in ["observable", "noise"] {
        if let Some(rest) = sym.strip_prefix(kind).and_then(|r| r.strip_prefix("Parameter")) {
            let digits = rest.bytes().take_while(|c| c.is_ascii_digit()).count();
            if digits == 0 {
                return None;
            }
            let (k, tail) = rest.split_at(digits);
            let obs = tail.strip_prefix('_')?;
            if obs.is_empty() || obs.contains('\n') {
                return None;
            }
            return Some((kind, k, obs));
        }
    }
    None
}

/// `_placeholders`: PEtab's placeholders of the observable and noise formulas as the core's terms (see the
/// Python exporter's docstring); `observables`, `cond_values` and `model` are changed in place.
fn placeholders(
    observables: &mut [J],
    meas_rows: &[Row],
    cond_values: &mut [(String, Vec<(String, f64)>)],
    model: &mut J,
    param_ids: &HashSet<String>,
) -> Result<(), Error> {
    let mut counts: HashMap<String, (usize, usize)> = HashMap::new();
    for o in observables.iter() {
        let oid = o.get("id").and_then(|v| v.as_str()).expect("id").to_string();
        let (math, noise) = (o.get("math").expect("math"), o.get("noise").expect("noise"));
        let mut found: [BTreeSet<u64>; 2] = [BTreeSet::new(), BTreeSet::new()];
        for sym in syms(math).union(&syms(noise)) {
            let Some((kind, k, obs)) = placeholder(sym) else { continue };
            if obs != oid {
                // a parameter of the table whose name looks like a placeholder is that parameter
                if param_ids.contains(sym) {
                    continue;
                }
                return Err(unsupported(&format!("placeholder {sym:?} of another observable"), &oid));
            }
            let k: u64 = k.parse().map_err(|_| unsupported(&format!("placeholder {sym:?}"), &oid))?;
            found[usize::from(kind == "noise")].insert(k);
        }
        for (kind, ks) in ["observable", "noise"].iter().zip(&found) {
            let want: BTreeSet<u64> = (1..=ks.len() as u64).collect();
            if *ks != want {
                return Err(unsupported(&format!("{kind} placeholders numbered {ks:?} (PEtab: 1..n)"), &oid));
            }
        }
        let msyms = syms(math);
        if found[1].iter().any(|k| msyms.contains(&format!("noiseParameter{k}_{oid}"))) {
            return Err(unsupported("a noise placeholder in the observable formula", &oid));
        }
        counts.insert(oid, (found[0].len(), found[1].len()));
    }
    // (observable, symbol) -> [(condition, value)], in first-seen order
    let mut keys: Vec<(String, String)> = vec![];
    let mut values: HashMap<(String, String), Vec<(String, J)>> = HashMap::new();
    for r in meas_rows {
        let oid = need(r, "observableId", "measurements")?;
        let Some(&(no, nn)) = counts.get(oid) else { continue };
        for (kind, col, want) in [("observable", "observableParameters", no), ("noise", "noiseParameters", nn)] {
            let cell = get(r, col);
            let tokens: Vec<&str> = if empty(cell) { vec![] } else { cell.expect("cell").split(';').map(str::trim).collect() };
            if tokens.len() != want {
                return Err(unsupported(&format!("a measurement with {} {col} for {want} placeholders", tokens.len()), oid));
            }
            for (k, tok) in tokens.iter().enumerate() {
                let v = match py_float(tok) {
                    Ok(x) => {
                        if !x.is_finite() {
                            return Err(unsupported(&format!("{col} value {tok:?} is not finite"), oid));
                        }
                        J::Float(x)
                    }
                    Err(_) => {
                        if !param_ids.contains(*tok) {
                            return Err(unsupported(&format!("{col} value {tok:?} is neither a number nor a parameter of the table"), oid));
                        }
                        J::s(tok)
                    }
                };
                let key = (oid.to_string(), format!("{kind}Parameter{}_{oid}", k + 1));
                let sim = need(r, "simulationConditionId", "measurements")?.to_string();
                match values.get_mut(&key) {
                    Some(v2) => v2.push((sim, v)),
                    None => {
                        keys.push(key.clone());
                        values.insert(key, vec![(sim, v)]);
                    }
                }
            }
        }
    }
    let mut env: HashMap<String, HashMap<String, J>> = HashMap::new();
    for key in &keys {
        let (oid, sym) = key;
        let rows = &values[key];
        let d = distinct(rows.iter().map(|(_, v)| v.clone()));
        if d.len() == 1 {
            env.entry(oid.clone()).or_default().insert(sym.clone(), d[0].clone());
            continue;
        }
        if d.iter().any(|v| matches!(v, J::Str(_))) {
            return Err(unsupported(&format!("{sym}: values that differ between measurements and name parameters (not yet)"), oid));
        }
        let mut per_keys: Vec<String> = vec![];
        let mut per: HashMap<String, Vec<J>> = HashMap::new();
        for (c, v) in rows {
            let e = per.entry(c.clone()).or_insert_with(|| {
                per_keys.push(c.clone());
                vec![]
            });
            if !e.iter().any(|o| py_eq(o, v)) {
                e.push(v.clone());
            }
        }
        if per.values().any(|vs| vs.len() > 1) {
            return Err(unsupported(&format!("{sym}: values that differ between measurements of one condition (not yet)"), oid));
        }
        model
            .get_mut("constants")
            .and_then(|c| c.as_arr_mut())
            .expect("constants")
            .push(J::obj(vec![("id", J::s(sym)), ("value", rows[0].1.clone())]));
        for c in &per_keys {
            if let Some((_, vals)) = cond_values.iter_mut().find(|(id, _)| id == c) {
                let x = per[c][0].as_f64().expect("a number");
                match vals.iter_mut().find(|(k, _)| k == sym) {
                    Some(e) => e.1 = x,
                    None => vals.push((sym.clone(), x)),
                }
            }
        }
    }
    let constants: HashSet<String> = model
        .get("constants")
        .and_then(|c| c.as_arr())
        .expect("constants")
        .iter()
        .filter_map(|c| c.get("id").and_then(|i| i.as_str()).map(String::from))
        .collect();
    for o in observables.iter_mut() {
        let oid = o.get("id").and_then(|v| v.as_str()).expect("id").to_string();
        if let Some(e) = env.get(&oid) {
            let m = substitute(o.get("math").expect("math"), e);
            let n = substitute(o.get("noise").expect("noise"), e);
            o.set("math", m);
            o.set("noise", n);
        }
        let mut left: Vec<String> = syms(o.get("math").expect("math"))
            .union(&syms(o.get("noise").expect("noise")))
            .filter(|s| placeholder(s).is_some() && !constants.contains(*s))
            .cloned()
            .collect();
        left.sort();
        if !left.is_empty() {
            return Err(unsupported(&format!("placeholders without values (no measurement): {left:?}"), &oid));
        }
    }
    Ok(())
}

/// A `constant="false"` symbol that no rule or event changes is held as `discrete` by the reader. One that the PEtab
/// tables name (`named`) is a constant of the problem: moved there, so that a table or a condition may set it.
fn settle_unchanged(model: &mut J, named: &HashSet<&str>) {
    let assigned: HashSet<String> = model
        .get("events")
        .and_then(|e| e.as_arr())
        .into_iter()
        .flatten()
        .flat_map(|ev| ev.get("assignments").and_then(|a| a.as_arr()).into_iter().flatten())
        .filter_map(|a| a.get("target").and_then(|t| t.as_str()).map(String::from))
        .collect();
    let mut moved = vec![];
    if let Some(d) = model.get_mut("discrete").and_then(|d| d.as_arr_mut()) {
        d.retain(|x| {
            let id = x.get("id").and_then(|i| i.as_str()).unwrap_or("");
            let settle = named.contains(id) && !assigned.contains(id);
            if settle {
                moved.push(x.clone());
            }
            !settle
        });
    }
    model.get_mut("constants").and_then(|c| c.as_arr_mut()).expect("constants").extend(moved);
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// The core problem of a PEtab v1 directory (`problem.yaml` with one problem, one SBML file), as the Python
/// exporter's `from_petab(petab_dir)` makes it; `petab_dir` as given (it is recorded, as Python's `str(Path(d))`).
pub fn from_petab(petab_dir: &str) -> Result<J, Error> {
    let d = Path::new(petab_dir);
    let spec = Yaml::parse(&read_text(&d.join("problem.yaml"))?)?;
    match spec.get("format_version") {
        Some(Y::Str(v)) if v == "1" => {}
        Some(Y::Str(v)) if matches!(v.as_str(), "2" | "2.0" | "2.0.0") => return v2::from_petab_v2(petab_dir, &spec),
        other => return Err(unsupported(&format!("PEtab format_version {other:?}"), "")),
    }
    let probs = match spec.get("problems") {
        Some(Y::List(p)) => p,
        _ => return Err(Error::Invalid("problem.yaml: no problems".into())),
    };
    if probs.len() != 1 {
        return Err(unsupported("PEtab file with several problems", ""));
    }
    let pr = &probs[0];
    let mut one = HashMap::new();
    for key in ["sbml_files", "condition_files", "measurement_files", "observable_files"] {
        match pr.get(key) {
            Some(Y::List(v)) if v.len() == 1 => {
                one.insert(key, ystr(v.first(), key)?.to_string());
            }
            _ => return Err(unsupported(&format!("several {key}"), "")),
        }
    }
    let sbml = d.join(&one["sbml_files"]);
    let sb = from_sbml(&universal_newlines(&read_text(&sbml)?))?;
    let mut model = sb.model;
    // compartment sizes are folded into the rates at import (1 / V of concentration species): not settable
    let compartments: HashSet<String> = sb.compartments.into_iter().collect();
    // species whose initial value is derived from a compartment size set by an initial assignment: a value given to
    // one here would be overwritten by that derivation
    let from_size: HashSet<String> = sb.from_size.into_iter().collect();

    // conditions: numbers or parameters of the table, by model quantity
    let cond_file = d.join(&one["condition_files"]);
    let conds = tsv(&cond_file)?;
    if conds.is_empty() {
        return Err(unsupported("an empty condition table", ""));
    }
    let mut written: Vec<(String, Vec<(String, conditions::Val)>)> = vec![];
    for c in &conds {
        let cid = need(c, "conditionId", "conditions")?;
        if written.iter().any(|(id, _)| id == cid) {
            return Err(unsupported(&format!("condition {cid:?} is listed twice"), ""));
        }
        if c.extra {
            // DictReader's key None holds the extra fields as a list, which float() does not take (TypeError)
            return Err(Error::Invalid(format!("conditions: row {cid:?} has more fields than the header")));
        }
        let mut vals = vec![];
        for (k, v) in &c.cells {
            if k == "conditionId" || k == "conditionName" {
                continue;
            }
            let Some(v) = v.as_deref().filter(|v| !empty(Some(v))) else { continue };
            let val = match py_float(v) {
                Ok(f) if f.is_nan() => continue,
                Ok(f) => conditions::Val::Num(f),
                Err(_) => conditions::Val::Par(v.trim().to_string()),
            };
            if compartments.contains(k) {
                return Err(unsupported(&format!("condition {cid:?} sets the size of compartment {k:?} (not yet)"), ""));
            }
            vals.push((k.clone(), val));
        }
        written.push((cid.to_string(), vals));
    }

    // parameters
    let par_file = d.join(ystr(spec.get("parameter_file"), "parameter_file")?);
    let par_rows = tsv(&par_file)?;
    let mut named: HashSet<&str> = par_rows.iter().filter_map(|r| get(r, "parameterId")).collect();
    named.extend(conds.iter().flat_map(|c| c.cells.iter().map(|(k, _)| k.as_str())));
    settle_unchanged(&mut model, &named);
    let ids_of = |list: &str, key: &str, model: &J| -> HashSet<String> {
        model
            .get(list)
            .and_then(|c| c.as_arr())
            .into_iter()
            .flatten()
            .filter_map(|c| c.get(key).and_then(|i| i.as_str()).map(String::from))
            .collect()
    };
    let mut const_ids = ids_of("constants", "id", &model);
    let mut model_ids = const_ids.clone();
    model_ids.extend(ids_of("states", "id", &model));
    model_ids.extend(ids_of("assignments", "target", &model));
    let mut params: Vec<J> = vec![];
    for r in &par_rows {
        let pid = need(r, "parameterId", "parameters")?;
        let scale = match get(r, "parameterScale") {
            Some(s) if !s.is_empty() => s,
            _ => "lin",
        };
        if !SCALES.contains(&scale) {
            return Err(unsupported(&format!("parameterScale {scale:?}"), pid));
        }
        // r.get("estimate", "1"): the default only for a table without the column; a short row's None fails
        let est = py_float(match cell(r, "estimate") {
            None => "1",
            Some(v) => v.ok_or_else(|| Error::Invalid(format!("{pid}: no estimate value (a short row)")))?,
        })?;
        if !est.is_finite() {
            return Err(Error::Invalid(format!("{pid}: estimate {est}")));
        }
        let est = est.trunc() == 1.0;
        let nominal = py_float(need(r, "nominalValue", "parameters")?)?;
        // PEtab v1: the bounds of a parameter which is not estimated may be blank; its value stands for both
        let bound = |k: &str| -> Result<f64, Error> {
            let v = need(r, k, "parameters")?;
            if !est && v.trim().is_empty() { Ok(nominal) } else { py_float(v) }
        };
        let mut p = J::obj(vec![
            ("id", J::s(pid)),
            ("scale", J::s(scale)),
            ("lower", J::Float(bound("lowerBound")?)),
            ("upper", J::Float(bound("upperBound")?)),
            ("nominal", J::Float(nominal)),
            ("estimate", J::Bool(est)),
            ("prior", J::Null),
            ("init_prior", J::Null),
        ]);
        for (col, key) in [("objectivePriorType", "prior"), ("initializationPriorType", "init_prior")] {
            let t = get(r, col);
            if empty(t) {
                continue;
            }
            let t = t.expect("type");
            let pcol = col.replace("Type", "Parameters");
            // no parameters: parameterScaleUniform takes the bounds on the scale (petab's `Prior.from_par_dict`),
            // written as an empty list; every other type needs its two numbers
            let pars: Vec<J> = if t == "parameterScaleUniform" && empty(get(r, &pcol)) {
                vec![]
            } else {
                need(r, &pcol, "parameters")?.split(';').map(|x| py_float(x).map(J::Float)).collect::<Result<_, _>>()?
            };
            if key == "prior" && !PRIORS.contains(&t) {
                return Err(unsupported(&format!("objective prior {t:?}"), pid));
            }
            p.set(key, J::obj(vec![("type", J::s(t)), ("parameters", J::Arr(pars))]));
        }
        if compartments.contains(pid) {
            return Err(unsupported("a compartment size in the parameter table (sizes are folded into the rates)", pid));
        }
        if written.iter().any(|(_, vals)| vals.iter().any(|(k, _)| k == pid)) {
            return Err(unsupported("a parameter of the table that a condition also sets", pid));
        }
        if model_ids.contains(pid) && !const_ids.contains(pid) {
            return Err(unsupported("an estimated or tabled parameter that is not a constant of the model", pid));
        }
        if from_size.contains(pid) {
            return Err(unsupported(
                "a parameter of the table that is a species of a compartment sized by an initial assignment (not yet)",
                pid,
            ));
        }
        if !model_ids.contains(pid) {
            // a parameter of the observables or the noise only: a constant of the problem's model
            model.get_mut("constants").and_then(|c| c.as_arr_mut()).expect("constants").push(J::obj(vec![
                ("id", J::s(pid)),
                ("value", J::Float(nominal)),
            ]));
            const_ids.insert(pid.to_string());
        }
        params.push(p);
    }
    // nominal values in the model: the table's (the last row of an id wins, as Python's dict)
    let mut nominal: HashMap<String, J> = HashMap::new();
    for p in &params {
        nominal.insert(p.get("id").and_then(|i| i.as_str()).expect("id").to_string(), p.get("nominal").expect("nominal").clone());
    }
    for c in model.get_mut("constants").and_then(|c| c.as_arr_mut()).expect("constants") {
        let id = c.get("id").and_then(|i| i.as_str()).expect("id").to_string();
        if let Some(v) = nominal.get(&id) {
            c.set("value", v.clone());
        }
    }

    let param_ids: HashSet<String> = params.iter().filter_map(|p| p.get("id").and_then(|i| i.as_str()).map(String::from)).collect();
    let (mut cond_values, started) = conditions::lower(&mut model, &written, &param_ids, &from_size)?;
    let const_ids = ids_of("constants", "id", &model);
    let state_ids = ids_of("states", "id", &model);
    for (cid, vals) in &cond_values {
        for (k, _) in vals {
            if state_ids.contains(k) {
                return Err(unsupported(&format!("condition {cid:?} sets the initial value of species {k:?} (not yet)"), ""));
            }
            if !const_ids.contains(k) {
                return Err(unsupported(&format!("condition {cid:?} sets {k:?}, which is not a constant of the model"), ""));
            }
            if from_size.contains(k) {
                return Err(unsupported(
                    &format!("condition {cid:?} sets species {k:?} of a compartment sized by an initial assignment (not yet)"),
                    "",
                ));
            }
        }
    }

    // observables
    let obs_file = d.join(&one["observable_files"]);
    let meas_file = d.join(&one["measurement_files"]);
    let obs_rows = tsv(&obs_file)?;
    let mut meas_rows = tsv(&meas_file)?;
    let mut obs_ids: HashSet<String> = HashSet::new();
    for r in &obs_rows {
        obs_ids.insert(need(r, "observableId", "observables")?.to_string());
    }
    let mut observables: Vec<J> = vec![];
    for r in &obs_rows {
        let oid = need(r, "observableId", "observables")?;
        let tr = match get(r, "observableTransformation") {
            Some(t) if !t.is_empty() => t,
            _ => "lin",
        };
        if !SCALES.contains(&tr) {
            return Err(unsupported(&format!("observableTransformation {tr:?}"), oid));
        }
        let dist = match get(r, "noiseDistribution") {
            Some(t) if !t.is_empty() => t,
            _ => "normal",
        };
        if dist != "normal" {
            return Err(unsupported(&format!("noiseDistribution {dist:?} (not yet)"), oid));
        }
        let math = formula(need(r, "observableFormula", "observables")?, &format!("observable {oid}"))?;
        let noise = formula(need(r, "noiseFormula", "observables")?, &format!("noise {oid}"))?;
        if syms(&math).union(&syms(&noise)).any(|s| obs_ids.contains(s)) {
            return Err(unsupported("an observable or noise formula that names an observable (not yet)", oid));
        }
        observables.push(J::obj(vec![
            ("id", J::s(oid)),
            ("math", math),
            ("transformation", J::s(tr)),
            ("noise", noise),
            ("distribution", J::s(dist)),
        ]));
    }
    // placeholders whose values one observable cannot hold (per measurement): one observable per set of values
    observables.retain(|o| {
        let id = o.get("id").and_then(|v| v.as_str());
        let holds = syms(o.get("math").expect("math")).union(&syms(o.get("noise").expect("noise"))).any(|s| placeholder(s).is_some_and(|(_, _, obs)| Some(obs) == id));
        // an observable with placeholders that nothing measures has no values for them and no term in the objective
        !holds || meas_rows.iter().any(|r| get(r, "observableId") == id)
    });
    for id in v2::split_observables(&mut observables, &mut meas_rows, &obs_ids, &model_ids, &param_ids).into_iter().flatten() {
        obs_ids.insert(id);
    }
    placeholders(&mut observables, &meas_rows, &mut cond_values, &mut model, &param_ids)?;
    model.set("observables", J::Arr(observables));
    validate(&model)?;

    // measurements
    let mut meas: Vec<J> = vec![];
    let mut used: Vec<(String, Option<String>)> = vec![];
    for r in &meas_rows {
        let sim = need(r, "simulationConditionId", "measurements")?;
        let pre = get(r, "preequilibrationConditionId");
        let pre = if empty(pre) { None } else { pre };
        let oid = need(r, "observableId", "measurements")?;
        for c in [Some(sim), pre].into_iter().flatten() {
            if !cond_values.iter().any(|(id, _)| id == c) {
                return Err(unsupported(&format!("measurement of unknown condition {c:?}"), oid));
            }
        }
        if pre.is_some() && started.contains(sim) {
            return Err(unsupported(
                &format!("condition {sim:?} sets the start of a species or discrete variable after a pre-equilibration (not yet)"),
                oid,
            ));
        }
        let u = (sim.to_string(), pre.map(String::from));
        if !used.contains(&u) {
            used.push(u);
        }
        if !obs_ids.contains(oid) {
            return Err(unsupported("measurement of an unknown observable", oid));
        }
        let t = py_float(need(r, "time", "measurements")?)?;
        if !t.is_finite() && t != f64::INFINITY {
            return Err(unsupported("a measurement time that is not a number", oid));
        }
        let mut m = J::obj(vec![
            ("observable", J::s(oid)),
            ("time", J::Float(t)),
            ("value", J::Float(py_float(need(r, "measurement", "measurements")?)?)),
        ]);
        m.set("condition", J::s(sim));
        if let Some(p) = pre {
            m.set("preequilibration", J::s(p));
        }
        meas.push(m);
    }
    // one condition without values and no pre-equilibration: the problem without conditions (as before)
    let plain = used.len() <= 1
        && used.iter().all(|(s, p)| p.is_none() && cond_values.iter().find(|(id, _)| id == s).is_some_and(|(_, v)| v.is_empty()));
    if plain {
        for m in &mut meas {
            m.remove("condition");
        }
    }

    let files = [sbml, par_file, cond_file, meas_file, obs_file];
    let mut sha = J::Obj(vec![]);
    for f in &files {
        sha.set(&file_name(f), J::s(&sha256_hex(&read(f)?)));
    }
    let mut out = J::obj(vec![
        ("format", J::s(PROBLEM_FORMAT)),
        ("source", J::obj(vec![("petab_v1", J::s(&path_str(petab_dir))), ("sha256", sha)])),
        ("model", model),
        ("parameters", J::Arr(params)),
        ("measurements", J::Arr(meas)),
        ("t0", J::Float(0.0)),
    ]);
    if !plain {
        out.set(
            "conditions",
            J::Arr(
                cond_values
                    .iter()
                    .map(|(c, v)| {
                        J::obj(vec![("id", J::s(c)), ("constants", J::Obj(v.iter().map(|(k, x)| (k.clone(), J::Float(*x))).collect()))])
                    })
                    .collect(),
            ),
        );
    }
    // correlated priors (PhosKinTime pooling fixed_tau: prior_correlation.json beside problem.yaml)
    let corr = d.join("prior_correlation.json");
    if corr.is_file() {
        let doc = crate::json::parse(&read_text(&corr)?).map_err(Error::Invalid)?;
        let bad = || unsupported("prior_correlation.json: expected {\"prior_correlation\": [[a, b, rho], ...]}", "");
        let pairs = doc.get("prior_correlation").and_then(|p| p.as_arr()).ok_or_else(bad)?;
        let mut outp = vec![];
        for p in pairs {
            let v = p.as_arr().filter(|v| v.len() == 3).ok_or_else(bad)?;
            let (a, b) = (py_str(&v[0])?, py_str(&v[1])?);
            outp.push(J::Arr(vec![J::Str(a), J::Str(b), J::Float(py_float_of(&v[2])?)]));
        }
        out.set("prior_correlation", J::Arr(outp));
        let h = sha256_hex(&read(&corr)?);
        if let Some(s) = out.get_mut("source").and_then(|s| s.get_mut("sha256")) {
            s.set("prior_correlation.json", J::s(&h));
        }
    }
    let reff = d.join("phoskintime_reference.json");
    if reff.is_file() {
        let r = crate::json::parse(&read_text(&reff)?).map_err(Error::Invalid)?;
        let keys = [
            "objective_at_theta_hat",
            "data_term",
            "prior_term",
            "constant_offset",
            "n_measurements",
            "observation_model",
            "noise_variance",
            "data_term_factor",
        ];
        let picked: Vec<(String, J)> = keys.iter().filter_map(|k| r.get(k).map(|v| (k.to_string(), v.clone()))).collect();
        out.set("reference", J::Obj(picked));
    }
    Ok(out)
}
