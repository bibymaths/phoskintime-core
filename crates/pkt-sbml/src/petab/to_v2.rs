//! PEtab v1 problem -> PEtab v2 problem on disk: what `petab.v2.petab1to2` of the `petab` 0.11.0 library (MIT)
//! writes with its default `reparametrize="none"` (the call `sbmlsim` 0.84.0's `convert_v1` makes), reimplemented
//! from reading its Python source. The YAML, the parameter, observable, condition, experiment and measurement
//! tables, and the model file copied byte for byte.
//!
//! The tables are read as pandas reads them: a column is integer, float, boolean or text as a whole, and is written
//! back in that type's form (`3` in a column with decimals becomes `3.0`, `TRUE` becomes `True`, `NA` and `nan`
//! become empty).
//!
//! Not done: the library's v1 and v2 linters. Refused by name (nothing is written then): what the library cannot
//! convert, and what this converter does not read (quoted fields, padded cells, several parameter files or
//! problems, paths that are absolute, URLs or leave the folder, integers beyond 64 bits).

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Component, Path, PathBuf};

use super::{read, read_text, ystr, Yaml, Y};
use crate::{unsupported, Error};

/// One cell as pandas holds it in a data frame.
#[derive(Clone, Debug, PartialEq)]
enum V {
    Na,
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
}

impl V {
    /// `str(x)` / `to_csv`'s text of the value, a missing one empty.
    fn text(&self) -> String {
        match self {
            V::Na => String::new(),
            V::Int(i) => i.to_string(),
            V::Float(f) => float_text(*f),
            V::Bool(b) => if *b { "True" } else { "False" }.into(),
            V::Str(s) => s.clone(),
        }
    }

    fn number(&self) -> Option<f64> {
        match self {
            V::Int(i) => Some(*i as f64),
            V::Float(f) => Some(*f),
            V::Bool(b) => Some(f64::from(u8::from(*b))),
            _ => None,
        }
    }

    /// Python's f-string of a cell, a missing one `nan`.
    fn format(&self) -> String {
        match self {
            V::Na => "nan".into(),
            v => v.text(),
        }
    }
}

/// Python's `repr(float)`; NaN is a missing value (empty).
fn float_text(f: f64) -> String {
    if f.is_nan() {
        String::new()
    } else if f.is_infinite() {
        if f > 0.0 { "inf" } else { "-inf" }.into()
    } else {
        crate::json::py_repr(f)
    }
}

/// pandas' default missing-value strings.
const NA: &[&str] = &[
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA",
    "NULL", "NaN", "None", "n/a", "nan", "null",
];

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Int,
    Float,
    Bool,
    Object,
}

#[derive(Clone, Debug)]
struct Column {
    name: String,
    kind: Kind,
    values: Vec<V>,
}

#[derive(Clone, Debug, Default)]
struct Table {
    columns: Vec<Column>,
    rows: usize,
}

fn parse_int(s: &str) -> Option<Result<i64, ()>> {
    let digits = s.strip_prefix(['+', '-']).unwrap_or(s);
    if digits.is_empty() || !digits.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(s.parse().map_err(|_| ()))
}

fn parse_float(s: &str) -> Option<f64> {
    let body = s.strip_prefix(['+', '-']).unwrap_or(s);
    let infinite = body.eq_ignore_ascii_case("inf") || body.eq_ignore_ascii_case("infinity");
    if !infinite && !body.bytes().all(|c| c.is_ascii_digit() || matches!(c, b'.' | b'e' | b'E' | b'+' | b'-')) {
        return None;
    }
    s.parse().ok()
}

/// A column's values from its cells' texts, typed as `pandas.read_csv` types them.
fn typed(name: String, cells: &[String], at: &str) -> Result<Column, Error> {
    let present: Vec<&str> = cells.iter().map(String::as_str).filter(|c| !NA.contains(c)).collect();
    let missing = present.len() < cells.len();
    let ints: Vec<_> = present.iter().filter_map(|c| parse_int(c)).collect();
    let kind = if present.is_empty() {
        Kind::Float
    } else if ints.len() == present.len() {
        if ints.iter().any(Result::is_err) {
            return Err(unsupported("an integer beyond 64 bits", at));
        }
        if missing {
            Kind::Float
        } else {
            Kind::Int
        }
    } else if present.iter().all(|c| parse_float(c).is_some()) {
        Kind::Float
    } else if present.iter().all(|c| matches!(*c, "True" | "TRUE" | "true" | "False" | "FALSE" | "false")) {
        if missing {
            Kind::Object
        } else {
            Kind::Bool
        }
    } else {
        Kind::Object
    };
    let boolean = present.iter().all(|c| matches!(*c, "True" | "TRUE" | "true" | "False" | "FALSE" | "false"));
    let values = cells
        .iter()
        .map(|c| {
            let c = c.as_str();
            if NA.contains(&c) {
                return V::Na;
            }
            match kind {
                Kind::Int => V::Int(c.parse().expect("an integer")),
                Kind::Float => V::Float(parse_float(c).expect("a number")),
                _ if boolean => V::Bool(c.starts_with(['T', 't'])),
                _ => V::Str(c.to_string()),
            }
        })
        .collect();
    Ok(Column { name, kind, values })
}

impl Table {
    /// The tab-separated file `path`.
    fn read(path: &Path) -> Result<Table, Error> {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("table").to_string();
        let text = read_text(path)?;
        let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
        if text.contains('"') {
            return Err(unsupported("a quoted field in a PEtab table", &name));
        }
        let mut lines = vec![];
        for l in text.split('\n') {
            let l = l.strip_suffix('\r').unwrap_or(l);
            if l.contains('\r') {
                return Err(unsupported("a lone carriage return in a PEtab table", &name));
            }
            // pandas skips blank lines (a line of tabs is a row of missing values)
            if !l.chars().all(|c| c == ' ') {
                lines.push(l.split('\t').map(String::from).collect::<Vec<_>>());
            }
        }
        let mut lines = lines.into_iter();
        let header = lines.next().ok_or_else(|| Error::Invalid(format!("{name}: an empty table")))?;
        let mut seen = HashSet::new();
        if header.iter().any(|h| h.is_empty() || h.trim() != h || !seen.insert(h.as_str())) {
            return Err(unsupported("an empty, repeated or padded column name", &name));
        }
        let mut cells: Vec<Vec<String>> = vec![vec![]; header.len()];
        let mut rows = 0;
        for line in lines {
            if line.len() > header.len() {
                return Err(unsupported("a row with more fields than the header", &name));
            }
            if line.iter().any(|c| c.trim() != c) {
                return Err(unsupported("a cell with leading or trailing blanks", &name));
            }
            let mut line = line.into_iter();
            for column in &mut cells {
                column.push(line.next().unwrap_or_default());
            }
            rows += 1;
        }
        let columns = header.into_iter().zip(cells).map(|(h, c)| typed(h, &c, &name)).collect::<Result<_, _>>()?;
        Ok(Table { columns, rows })
    }

    fn position(&self, name: &str) -> Option<usize> {
        self.columns.iter().position(|c| c.name == name)
    }

    fn column(&self, name: &str) -> Option<&Column> {
        self.columns.iter().find(|c| c.name == name)
    }

    fn need(&self, name: &str, at: &str) -> Result<&Column, Error> {
        self.column(name).ok_or_else(|| Error::Invalid(format!("{at}: no column '{name}'")))
    }

    /// Set column `name`, appending it when the table has none of that name.
    fn set(&mut self, name: &str, values: Vec<V>) {
        let column = Column { name: name.into(), kind: Kind::Object, values };
        match self.position(name) {
            Some(k) => self.columns[k] = column,
            None => self.columns.push(column),
        }
    }

    fn remove(&mut self, name: &str) {
        self.columns.retain(|c| c.name != name);
    }

    /// The column `name` first (the table's index, as `to_csv` writes it).
    fn index_first(&mut self, name: &str, at: &str) -> Result<(), Error> {
        let k = self.position(name).ok_or_else(|| Error::Invalid(format!("{at}: no column '{name}'")))?;
        let column = self.columns.remove(k);
        self.columns.insert(0, column);
        Ok(())
    }

    /// The ids of column `name`: text, present and distinct.
    fn ids(&self, name: &str, at: &str) -> Result<Vec<String>, Error> {
        let mut seen = HashSet::new();
        self.need(name, at)?
            .values
            .iter()
            .map(|v| match v {
                V::Str(s) if seen.insert(s.clone()) => Ok(s.clone()),
                V::Str(s) => Err(Error::Invalid(format!("{at}: {s:?} is listed twice"))),
                _ => Err(Error::Invalid(format!("{at}: a {name} that is missing or a number"))),
            })
            .collect()
    }

    fn tsv(&self) -> String {
        let mut out = self.columns.iter().map(|c| c.name.as_str()).collect::<Vec<_>>().join("\t");
        out.push('\n');
        for r in 0..self.rows {
            let row: Vec<String> = self.columns.iter().map(|c| c.values[r].text()).collect();
            out.push_str(&row.join("\t"));
            out.push('\n');
        }
        out
    }
}

/// A file name of the problem file: relative, inside the folder.
fn relative(name: &str) -> Result<String, Error> {
    let p = Path::new(name);
    if name.contains("://") || p.components().any(|c| !matches!(c, Component::Normal(_) | Component::CurDir)) {
        return Err(unsupported(&format!("a file path that is absolute, a URL or leaves the folder ({name:?})"), ""));
    }
    let clean: PathBuf = p.components().filter(|c| *c != Component::CurDir).collect();
    match clean.to_str() {
        Some(s) if !s.is_empty() => Ok(s.into()),
        _ => Err(Error::Invalid(format!("problem.yaml: {name:?} is no file name"))),
    }
}

fn names(y: Option<&Y>, what: &str) -> Result<Vec<String>, Error> {
    match y {
        None | Some(Y::Null) => Ok(vec![]),
        Some(Y::Str(s)) => Ok(vec![relative(s)?]),
        Some(Y::List(v)) => v.iter().map(|f| relative(ystr(Some(f), what)?)).collect(),
        Some(Y::Map(_)) => Err(Error::Invalid(format!("problem.yaml: {what} is no list"))),
    }
}

/// `v1v2_parameter_df` with `reparametrize="none"`.
fn parameters(mut t: Table) -> Result<Table, Error> {
    const AT: &str = "parameters";
    let ids = t.ids("parameterId", AT)?;
    t.index_first("parameterId", AT)?;
    let estimated: Vec<bool> = t
        .need("estimate", AT)?
        .values
        .iter()
        .map(|v| match v {
            V::Str(s) => s == "1",
            v => v.number() == Some(1.0),
        })
        .collect();
    let scales: Vec<V> = t.need("parameterScale", "parameters (petab1to2 needs the column)")?.values.clone();
    let bounds = |k: &str| t.column(k).map_or_else(|| vec![V::Na; t.rows], |c| c.values.clone());
    let (lower, upper) = (bounds("lowerBound"), bounds("upperBound"));
    let types: Option<Vec<V>> = t.column("objectivePriorType").map(|c| c.values.clone());
    let has_priors = types.as_ref().is_some_and(|c| c.iter().zip(&estimated).any(|(v, &e)| e && *v != V::Na));
    let given: Vec<V> = t.column("objectivePriorParameters").map_or_else(|| vec![V::Na; t.rows], |c| c.values.clone());
    if let Some(types) = &types {
        let mut new_types = vec![V::Na; t.rows];
        let mut new_pars = vec![V::Na; t.rows];
        for i in 0..t.rows {
            let id = &ids[i];
            let kind = match &types[i] {
                V::Na if !has_priors || !estimated[i] => continue,
                V::Na => "uniform".to_string(),
                v => v.text(),
            };
            let pars = given[i].clone();
            let scale = match &scales[i] {
                V::Na => "lin".to_string(),
                v => v.text(),
            };
            let (new_kind, pars) = match kind.as_str() {
                "normal" | "laplace" | "uniform" => (kind.clone(), pars),
                "logNormal" => ("log-normal".into(), pars),
                "logLaplace" => ("log-laplace".into(), pars),
                "parameterScaleUniform" | "parameterScaleNormal" | "parameterScaleLaplace" => {
                    if !matches!(scale.as_str(), "lin" | "log" | "log10") {
                        return Err(unsupported(&format!("parameterScale {scale:?}"), id));
                    }
                    if kind == "parameterScaleUniform" && scale != "lin" {
                        let pars = match &pars {
                            V::Na => V::Na,
                            p => V::Str(log_uniform(p, &lower[i], &upper[i], &scale, id)?),
                        };
                        ("log-uniform".into(), pars)
                    } else {
                        let mut scale = scale.clone();
                        let mut pars = pars;
                        if scale == "log10" {
                            scale = "log".into();
                            let ln10 = std::f64::consts::LN_10;
                            let scaled: Vec<String> =
                                pair_list(&pars, id)?.iter().map(|p| float_text(p * ln10)).collect();
                            pars = V::Str(scaled.join(";"));
                        }
                        let name = kind.trim_start_matches("parameterScale").to_ascii_lowercase();
                        (if scale == "lin" { name } else { format!("{scale}-{name}") }, pars)
                    }
                }
                _ => return Err(unsupported(&format!("objectivePriorType {kind:?}"), id)),
            };
            if !matches!(&pars, V::Na | V::Str(_)) {
                return Err(unsupported("prior parameters that are one number", id));
            }
            new_types[i] = V::Str(new_kind);
            new_pars[i] = pars;
        }
        t.set("objectivePriorType", new_types);
        t.set("objectivePriorParameters", new_pars);
    }
    for (old, new) in [("objectivePriorType", "priorDistribution"), ("objectivePriorParameters", "priorParameters")] {
        if let Some(k) = t.position(old) {
            if t.position(new).is_some() {
                return Err(unsupported(&format!("both {old} and {new} columns"), AT));
            }
            t.columns[k].name = new.into();
        }
    }
    for k in ["initializationPriorType", "initializationPriorParameters", "parameterScale"] {
        t.remove(k);
    }
    // uniform priors state their interval
    let kinds = t.column("priorDistribution").map(|c| c.values.clone());
    let mut pars = t.column("priorParameters").map_or_else(|| vec![V::Na; t.rows], |c| c.values.clone());
    for (i, p) in pars.iter_mut().enumerate() {
        let uniform = matches!(&kinds, Some(k) if matches!(&k[i], V::Str(s) if s == "uniform" || s == "log-uniform"));
        if uniform && *p == V::Na {
            if t.column("lowerBound").is_none() || t.column("upperBound").is_none() {
                return Err(Error::Invalid(format!("{AT}: a uniform prior without bound columns")));
            }
            *p = V::Str(format!("{};{}", lower[i].format(), upper[i].format()));
        }
    }
    t.set("priorParameters", pars);
    let estimate = estimated.iter().map(|&e| V::Str(if e { "true" } else { "false" }.into())).collect();
    t.set("estimate", estimate);
    Ok(t)
}

/// The numbers of a `a;b` cell.
fn pair_list(v: &V, id: &str) -> Result<Vec<f64>, Error> {
    let V::Str(s) = v else {
        return Err(unsupported("parameterScale prior parameters that are missing or one number", id));
    };
    s.split(';').map(super::py_float).collect()
}

/// The `a;b` of the linear value of a `parameterScaleUniform` prior on a log scale, clipped to the bounds as PEtab
/// v1 clips it.
fn log_uniform(pars: &V, lower: &V, upper: &V, scale: &str, id: &str) -> Result<String, Error> {
    let [low, high] = pair_list(pars, id)?[..] else {
        return Err(Error::Invalid(format!("{id}: a uniform prior needs two parameters")));
    };
    let (Some(lb), Some(ub)) = (lower.number(), upper.number()) else {
        return Err(Error::Invalid(format!("{id}: a uniform prior needs numeric bounds")));
    };
    let ten = scale == "log10";
    let forward = |x: f64| if ten { x.log10() } else { x.ln() };
    let back = |x: f64| if ten { 10f64.powf(x) } else { x.exp() };
    let low = if low <= forward(lb) { lb } else { back(low) };
    let high = if high >= forward(ub) { ub } else { back(high) };
    Ok(format!("{};{}", float_text(low), float_text(high)))
}

/// The distinct `{kind}Parameter{i}_{oid}` of `formula`, in the order of `i`, which must be 1..n.
fn placeholders(formula: &V, kind: &str, oid: &str) -> Result<String, Error> {
    let V::Str(f) = formula else { return Ok(String::new()) };
    let prefix = format!("{kind}Parameter");
    let found: BTreeSet<&str> = f
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|w| {
            w.strip_prefix(&prefix).is_some_and(|r| {
                let digits = r.len() - r.trim_start_matches(|c: char| c.is_ascii_digit()).len();
                digits > 0 && r[digits..].strip_prefix('_') == Some(oid)
            })
        })
        .collect();
    let want: Vec<String> = (1..=found.len()).map(|i| format!("{prefix}{i}_{oid}")).collect();
    if want.iter().any(|w| !found.contains(w.as_str())) {
        return Err(Error::Invalid(format!("observable {oid}: {kind} placeholders not numbered 1..n")));
    }
    Ok(want.join(";"))
}

/// `v1v2_observable_df`.
fn observables(mut t: Table) -> Result<Table, Error> {
    const AT: &str = "observables";
    let ids = t.ids("observableId", AT)?;
    t.index_first("observableId", AT)?;
    if let Some(c) = t.column("observableTransformation") {
        let transform: Vec<String> =
            c.values.iter().map(|v| if *v == V::Na { "lin".into() } else { v.text() }).collect();
        let given = t.column("noiseDistribution").map_or_else(|| vec![V::Na; t.rows], |c| c.values.clone());
        let mut formula = t.need("noiseFormula", AT)?.values.clone();
        let mut dists = vec![];
        for i in 0..t.rows {
            let dist = if given[i] == V::Na { "normal".into() } else { given[i].text() };
            let new = match transform[i].as_str() {
                "lin" => dist,
                "log10" => format!("log-{dist}"),
                other => format!("{other}-{dist}"),
            };
            if !matches!(new.as_str(), "normal" | "laplace" | "log-normal" | "log-laplace") {
                return Err(unsupported(&format!("noise distribution {new:?}"), &ids[i]));
            }
            dists.push(V::Str(new));
            if transform[i] == "log10" {
                formula[i] = V::Str(format!("log(10) * ({})", formula[i].format()));
            }
        }
        t.set("noiseDistribution", dists);
        t.set("noiseFormula", formula);
        t.remove("observableTransformation");
    }
    for (column, kind) in [("observableFormula", "observable"), ("noiseFormula", "noise")] {
        let formulas = &t.need(column, AT)?.values;
        let values = formulas
            .iter()
            .zip(&ids)
            .map(|(f, id)| placeholders(f, kind, id).map(V::Str))
            .collect::<Result<Vec<_>, _>>()?;
        t.set(&format!("{kind}Placeholders"), values);
    }
    Ok(t)
}

/// `v1v2_condition_df` (the melted table); also the condition ids and those that change anything.
fn conditions(t: &Table, all: &mut HashSet<String>, changing: &mut HashSet<String>) -> Result<Table, Error> {
    const AT: &str = "conditions";
    let ids = t.ids("conditionId", AT)?;
    for id in &ids {
        if !all.insert(id.clone()) {
            return Err(Error::Invalid(format!("{AT}: {id:?} is listed twice")));
        }
    }
    let values: Vec<&Column> =
        t.columns.iter().filter(|c| c.name != "conditionId" && c.name != "conditionName").collect();
    // the melted value column has one type: integers among decimals become decimals
    let numeric = values.iter().all(|c| matches!(c.kind, Kind::Int | Kind::Float));
    let float = numeric && values.iter().any(|c| c.kind == Kind::Float);
    let (mut id_col, mut target, mut value) = (vec![], vec![], vec![]);
    for (i, id) in ids.iter().enumerate() {
        for c in &values {
            let v = match c.values[i] {
                V::Na => continue,
                V::Int(n) if float => V::Float(n as f64),
                ref v => v.clone(),
            };
            changing.insert(id.clone());
            id_col.push(V::Str(id.clone()));
            target.push(V::Str(c.name.clone()));
            value.push(v);
        }
    }
    let rows = id_col.len();
    let mut out = Table { columns: vec![], rows };
    out.set("conditionId", id_col);
    out.set("targetId", target);
    out.set("targetValue", value);
    Ok(out)
}

/// The experiments of the (simulation, pre-equilibration) condition pairs.
struct Experiments<'a> {
    conditions: &'a HashSet<String>,
    changing: &'a HashSet<String>,
    used: HashSet<String>,
    ids: HashMap<(String, String), String>,
}

impl Experiments<'_> {
    /// The condition id of the v2 tables: empty for a condition that changes nothing.
    fn condition(&self, id: &str) -> Result<String, Error> {
        if !self.conditions.contains(id) {
            return Err(Error::Invalid(format!("measurements: condition {id:?} is not in the condition table")));
        }
        Ok(if self.changing.contains(id) { id.into() } else { String::new() })
    }

    fn id(&mut self, sim: &str, pre: &str) -> Result<String, Error> {
        let key = (sim.to_string(), pre.to_string());
        if let Some(id) = self.ids.get(&key) {
            return Ok(id.clone());
        }
        // both are looked up: an unknown condition is an error
        let nothing = self.condition(sim)?.is_empty() && pre.is_empty();
        let id = if nothing {
            String::new()
        } else {
            let part = if pre.is_empty() { String::new() } else { format!("{pre}_") };
            let base = format!("experiment__{part}__{sim}");
            let mut id = base.clone();
            let mut i = 0;
            while self.used.contains(&id) {
                i += 1;
                id = format!("{base}_{i}");
            }
            self.used.insert(id.clone());
            id
        };
        self.ids.insert(key, id.clone());
        Ok(id)
    }
}

/// The (simulation, pre-equilibration) condition of every row of a measurement table, `""` for no
/// pre-equilibration.
fn pairs(t: &Table) -> Result<Vec<(String, String)>, Error> {
    let sim = t.need("simulationConditionId", "measurements")?;
    let pre = t.column("preequilibrationConditionId");
    let text = |v: &V| match v {
        V::Str(s) => Ok(s.clone()),
        _ => Err(Error::Invalid("measurements: a condition id that is missing or a number".into())),
    };
    (0..t.rows)
        .map(|i| {
            let pre = match pre.map(|c| &c.values[i]) {
                None | Some(V::Na) => String::new(),
                Some(v) => text(v)?,
            };
            Ok((text(&sim.values[i])?, pre))
        })
        .collect()
}

/// A YAML scalar: plain where PyYAML reads it back as the same text, single-quoted otherwise.
fn scalar(s: &str) -> String {
    let plain = s.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && s.chars().all(|c| c.is_ascii_alphanumeric() || "_./-".contains(c))
        && !["true", "false", "yes", "no", "on", "off", "null"].contains(&s.to_ascii_lowercase().as_str());
    if plain {
        s.into()
    } else {
        format!("'{}'", s.replace('\'', "''"))
    }
}

fn list(out: &mut String, key: &str, items: &[String]) {
    if items.is_empty() {
        out.push_str(&format!("{key}: []\n"));
        return;
    }
    out.push_str(&format!("{key}:\n"));
    for i in items {
        out.push_str(&format!("- {}\n", scalar(i)));
    }
}

/// Convert the PEtab v1 problem `v1` (its YAML file, or the folder holding `problem.yaml`) into a PEtab v2 problem
/// in the folder `out_dir`; the path of the written YAML file, which has the name of the v1 one.
pub(super) fn convert(v1: &Path, out_dir: &Path) -> Result<PathBuf, Error> {
    let yaml_path = if v1.is_dir() { v1.join("problem.yaml") } else { v1.to_path_buf() };
    let yaml_name = yaml_path
        .file_name()
        .ok_or_else(|| Error::Invalid(format!("{}: no file name", yaml_path.display())))?
        .to_os_string();
    let d = yaml_path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let spec = Yaml::parse(&read_text(&yaml_path)?)?;
    let version = ystr(spec.get("format_version"), "format_version")?;
    if version != "1" && !version.starts_with("1.") {
        return Err(Error::Invalid(format!("PEtab problem is not version 1 (format_version {version:?})")));
    }
    let Some(Y::List(problems)) = spec.get("problems") else {
        return Err(Error::Invalid("problem.yaml: no problems".into()));
    };
    let [problem] = problems.as_slice() else {
        return Err(unsupported("several problems (or none) in one problem.yaml", ""));
    };
    let parameter_files = names(spec.get("parameter_file"), "parameter_file")?;
    let [parameter_file] = parameter_files.as_slice() else {
        return Err(unsupported("several parameter files (or none)", ""));
    };
    let mut models: Vec<(String, String)> = vec![];
    for f in names(problem.get("sbml_files"), "sbml_files")? {
        let id = f.rsplit('/').next().unwrap_or(&f).split('.').next().unwrap_or("").to_string();
        if models.iter().any(|(m, _)| *m == id) {
            return Err(unsupported("two model files of one name", &id));
        }
        models.push((id, f));
    }
    let condition_files = names(problem.get("condition_files"), "condition_files")?;
    let measurement_files = names(problem.get("measurement_files"), "measurement_files")?;
    let observable_files = names(problem.get("observable_files"), "observable_files")?;

    // everything is converted before anything is written
    let mut written: Vec<(String, Vec<u8>)> = vec![];
    for (_, f) in &models {
        written.push((f.clone(), read(&d.join(f))?));
    }
    let par = Table::read(&d.join(parameter_file))?;
    let parameter_ids = par.ids("parameterId", "parameters")?;
    written.push((parameter_file.clone(), parameters(par)?.tsv().into_bytes()));

    let mut used: HashSet<String> = parameter_ids.into_iter().collect();
    for f in &observable_files {
        let t = Table::read(&d.join(f))?;
        used.extend(t.ids("observableId", "observables")?);
        written.push((f.clone(), observables(t)?.tsv().into_bytes()));
    }

    let (mut all, mut changing) = (HashSet::new(), HashSet::new());
    let mut kept_conditions = vec![];
    for f in &condition_files {
        let t = conditions(&Table::read(&d.join(f))?, &mut all, &mut changing)?;
        if t.rows > 0 {
            written.push((f.clone(), t.tsv().into_bytes()));
            kept_conditions.push(f.clone());
        }
    }
    used.extend(all.iter().cloned());

    let tables: Vec<Table> = measurement_files.iter().map(|f| Table::read(&d.join(f))).collect::<Result<_, _>>()?;
    let of: Vec<Vec<(String, String)>> = tables.iter().map(pairs).collect::<Result<_, _>>()?;
    let mut experiments = Experiments { conditions: &all, changing: &changing, used, ids: HashMap::new() };
    // the experiment table: the measured pairs, sorted
    let measured: BTreeSet<&(String, String)> = of.iter().flatten().collect();
    let (mut exp_id, mut time, mut condition) = (vec![], vec![], vec![]);
    for (sim, pre) in measured {
        let id = experiments.id(sim, pre)?;
        if id.is_empty() {
            continue;
        }
        if !pre.is_empty() {
            exp_id.push(id.clone());
            time.push(f64::NEG_INFINITY);
            condition.push(experiments.condition(pre)?);
        }
        exp_id.push(id);
        time.push(0.0);
        condition.push(experiments.condition(sim)?);
    }
    let mut experiment_files = vec![];
    if !exp_id.is_empty() {
        // one type per column: the times are integers unless a pre-equilibration makes them decimals
        let float = time.iter().any(|t| t.is_infinite());
        let mut t = Table { columns: vec![], rows: exp_id.len() };
        t.set("experimentId", exp_id.into_iter().map(V::Str).collect());
        t.set("time", time.into_iter().map(|x| if float { V::Float(x) } else { V::Int(0) }).collect());
        t.set("conditionId", condition.into_iter().map(V::Str).collect());
        written.push(("experiments.tsv".into(), t.tsv().into_bytes()));
        experiment_files.push("experiments.tsv".to_string());
    }

    // measurements: the condition columns become the experiment id
    let columns: HashSet<String> = tables.iter().flat_map(|t| t.columns.iter().map(|c| c.name.clone())).collect();
    let mut renamed = "experimentId_v1".to_string();
    let mut i = 1;
    while columns.contains(&renamed) {
        i += 1;
        renamed = format!("experimentId_v1_{i}");
    }
    for ((f, mut t), of) in measurement_files.iter().zip(tables).zip(&of) {
        if let Some(k) = t.position("experimentId") {
            t.columns[k].name = renamed.clone();
        }
        let ids = of.iter().map(|(s, p)| experiments.id(s, p).map(V::Str)).collect::<Result<Vec<_>, _>>()?;
        t.remove("simulationConditionId");
        t.remove("preequilibrationConditionId");
        t.columns.insert(0, Column { name: "experimentId".into(), kind: Kind::Object, values: ids });
        written.push((f.clone(), t.tsv().into_bytes()));
    }

    let mut yaml = String::from("format_version: 2.0.0\n");
    if let Some(id) = spec.get("id") {
        yaml.push_str(&format!("id: {}\n", scalar(ystr(Some(id), "id")?)));
    }
    list(&mut yaml, "parameter_files", &parameter_files);
    if models.is_empty() {
        yaml.push_str("model_files: {}\n");
    } else {
        yaml.push_str("model_files:\n");
        for (id, f) in &models {
            yaml.push_str(&format!("  {}:\n    location: {}\n    language: sbml\n", scalar(id), scalar(f)));
        }
    }
    list(&mut yaml, "measurement_files", &measurement_files);
    if !kept_conditions.is_empty() {
        list(&mut yaml, "condition_files", &kept_conditions);
    }
    if !experiment_files.is_empty() {
        list(&mut yaml, "experiment_files", &experiment_files);
    }
    list(&mut yaml, "observable_files", &observable_files);
    let yaml_name_text = yaml_name.to_string_lossy().into_owned();
    written.push((yaml_name_text.clone(), yaml.into_bytes()));

    let fail = |p: &Path, e: std::io::Error| Error::Invalid(format!("{}: {e}", p.display()));
    std::fs::create_dir_all(out_dir).map_err(|e| fail(out_dir, e))?;
    if std::fs::canonicalize(out_dir).map_err(|e| fail(out_dir, e))? == std::fs::canonicalize(d).map_err(|e| fail(d, e))? {
        return Err(Error::Invalid("the v2 problem cannot be written over its v1 source".into()));
    }
    let experiments_path = out_dir.join("experiments.tsv");
    if !experiment_files.is_empty() && experiments_path.exists() {
        return Err(Error::Invalid(format!("experiment table {} already exists", experiments_path.display())));
    }
    let mut seen = HashSet::new();
    for (f, _) in &written {
        if !seen.insert(f.as_str()) {
            return Err(unsupported("two output files of one name", f));
        }
    }
    for (f, bytes) in &written {
        let path = out_dir.join(f);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| fail(parent, e))?;
        }
        std::fs::write(&path, bytes).map_err(|e| fail(&path, e))?;
    }
    Ok(out_dir.join(yaml_name))
}
