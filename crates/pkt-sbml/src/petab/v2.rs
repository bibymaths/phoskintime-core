//! PEtab v2 (`format_version: 2.0.0`) -> the `phoskintime-core-problem/1` JSON. The same document as the v1 route
//! writes, with these readings of v2:
//!
//! - experiments: at most one pre-equilibration period (`time = -inf`) and one simulation period; every
//!   experiment of a problem starts at the same time (the document's `t0`). Changes persist: what the
//!   pre-equilibration sets and the simulation period does not is still set during the simulation. Each distinct
//!   experiment is one condition of the document (named by its experiment id); equal ones are simulated once;
//! - placeholders, by their declared names and order, become the v1 route's placeholder terms; an observable
//!   whose measurements give values one observable cannot hold (varying parameter names, or several values within
//!   one experiment) is split into one per set of values, `{id}__1`, `{id}__2`, ...; one with placeholders and no
//!   measurement (no term in the objective) is left out;
//! - `log(x, b)` is the logarithm to base `b`;
//! - noise: `normal` (on y) and `log-normal` (on ln y);
//! - priors (estimated parameters): `normal` on the parameter, truncated to the bounds; `uniform` cuts the bounds
//!   to the interval given and is the prior on what remains (`-ln p = ln(b' - a')`). Where the table gives any
//!   prior, every other estimated parameter has the uniform prior on its bounds (PEtab v2: they default to it);
//!   where it gives none, there is no term (maximum likelihood).
//!
//! Anything else is refused by name: other noise or prior distributions, several simulation periods, conditions
//! that set species, compartments, or values that are not numbers, several models, mapping-table aliases,
//! required extensions, steady-state measurements, infinite bounds.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use super::{cell, empty, file_name, get, need, placeholders, py_float, read, read_text, syms, tsv, ystr, Row, Y};
use crate::expr::{substitute, validate, walk, Functions};
use crate::json::J;
use crate::sbml::{from_sbml, universal_newlines};
use crate::{sha256_hex, unsupported, Error};

/// The problem document's uniform prior of the linear value on `[a, b]`.
fn uniform(a: f64, b: f64) -> J {
    J::obj(vec![("type", J::s("uniform")), ("parameters", J::Arr(vec![J::Float(a), J::Float(b)]))])
}

/// The files of list `key` of the problem file (absent: none).
fn files(spec: &Y, key: &str) -> Result<Vec<String>, Error> {
    match spec.get(key) {
        None | Some(Y::Null) => Ok(vec![]),
        Some(Y::Str(s)) => Ok(vec![s.clone()]),
        Some(Y::List(v)) => v.iter().map(|f| ystr(Some(f), key).map(String::from)).collect(),
        Some(Y::Map(_)) => Err(Error::Invalid(format!("problem.yaml: {key} is no list"))),
    }
}

/// The rows of every file of list `key`, in order; `read_files` records what was read.
fn table(d: &Path, spec: &Y, key: &str, read_files: &mut Vec<String>) -> Result<Vec<Row>, Error> {
    let mut rows = vec![];
    for f in files(spec, key)? {
        rows.extend(tsv(&d.join(&f))?);
        read_files.push(f);
    }
    Ok(rows)
}

/// A cell that may be absent or blank.
fn opt<'a>(r: &'a Row, k: &str) -> Option<&'a str> {
    cell(r, k).flatten().map(str::trim).filter(|v| !v.is_empty())
}

/// A PEtab v2 formula. The names PEtab v2 reserves are lower-case and it has no named constants, so a name the
/// SBML formula reader would take for one (`pi`, `Time`, `INF`, ...) is refused rather than guessed.
fn formula(text: &str, at: &str) -> Result<J, Error> {
    for word in text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
        if word.starts_with(|c: char| c.is_ascii_digit()) {
            continue;
        }
        let l = word.to_ascii_lowercase();
        let constant = matches!(l.as_str(), "pi" | "exponentiale" | "avogadro" | "infinity" | "notanumber");
        let reserved = matches!(l.as_str(), "time" | "true" | "false" | "inf" | "nan") && word != l;
        if constant || reserved {
            return Err(unsupported(&format!("the name {word:?} in a PEtab v2 formula"), at));
        }
    }
    let a = crate::l3::parse_with(text, at, true)?;
    walk(&a, at, &HashMap::new(), &Functions::new())
}

/// The model's file name, after the checks on `model_files`, `extensions` and the mapping table.
fn model_file(d: &Path, spec: &Y, read_files: &mut Vec<String>) -> Result<(Option<String>, String), Error> {
    if let Some(Y::Map(ext)) = spec.get("extensions") {
        for (name, e) in ext {
            if !matches!(e.get("required"), Some(Y::Str(v)) if v.eq_ignore_ascii_case("false")) {
                return Err(unsupported(&format!("the required PEtab extension {name:?}"), ""));
            }
        }
    }
    for r in table(d, spec, "mapping_files", read_files)? {
        let p = need(&r, "petabEntityId", "mapping")?;
        if let Some(m) = opt(&r, "modelEntityId") {
            if m != p {
                return Err(unsupported(&format!("a mapping table alias ({p:?} for the model entity {m:?})"), ""));
            }
        }
    }
    let Some(Y::Map(models)) = spec.get("model_files") else {
        return Err(Error::Invalid("problem.yaml: no model_files".into()));
    };
    let [(id, m)] = models.as_slice() else {
        return Err(unsupported("several models (or none) in one PEtab problem", ""));
    };
    let language = ystr(m.get("language"), "a model's language")?;
    if language != "sbml" {
        return Err(unsupported(&format!("model language {language:?}"), id));
    }
    Ok((Some(id.clone()), ystr(m.get("location"), "a model's location")?.to_string()))
}

/// An experiment as the document holds it: its start time, the constants of its pre-equilibration (if any) and of
/// its simulation (the former's included).
struct Experiment {
    start: f64,
    pre: Option<Vec<(String, f64)>>,
    sim: Vec<(String, f64)>,
}

/// The changes of the conditions `ids`, which PEtab requires to set different targets.
fn changes<'a>(
    ids: impl Iterator<Item = &'a str>,
    conditions: &HashMap<&'a str, Vec<(&'a str, &'a str)>>,
    exp: &str,
    check: &dyn Fn(&str, &str) -> Result<(), Error>,
) -> Result<Vec<(String, f64)>, Error> {
    let mut out: Vec<(String, f64)> = vec![];
    for id in ids {
        let rows = conditions
            .get(id)
            .ok_or_else(|| Error::Invalid(format!("experiment {exp:?}: condition {id:?} is not in the condition table")))?;
        for &(target, value) in rows {
            check(id, target)?;
            let x = py_float(value).ok().filter(|x| x.is_finite()).ok_or_else(|| {
                unsupported(
                    &format!("condition {id:?}: {target} = {value:?} (an expression or a parameter, or not finite)"),
                    "",
                )
            })?;
            if out.iter().any(|(t, _)| t == target) {
                return Err(unsupported(&format!("experiment {exp:?}: {target:?} set by two changes at one time"), ""));
            }
            out.push((target.to_string(), x));
        }
    }
    Ok(out)
}

/// Experiment `exp` from its rows `(time, conditionId)`.
fn experiment<'a>(
    exp: &str,
    rows: &[(f64, &'a str)],
    conditions: &HashMap<&'a str, Vec<(&'a str, &'a str)>>,
    check: &dyn Fn(&str, &str) -> Result<(), Error>,
) -> Result<Experiment, Error> {
    let at = |t: f64| rows.iter().filter(move |r| r.0 == t).map(|r| r.1).filter(|c| !c.is_empty());
    let mut times: Vec<f64> = rows.iter().map(|r| r.0).filter(|&t| t != f64::NEG_INFINITY).collect();
    times.sort_by(f64::total_cmp);
    times.dedup();
    let Some(&start) = times.first() else {
        return Err(unsupported(&format!("experiment {exp:?} with no simulation period"), ""));
    };
    // later periods that change nothing are no periods
    if times[1..].iter().any(|&t| at(t).next().is_some()) {
        return Err(unsupported(
            &format!("experiment {exp:?} with several periods (conditions that change during the simulation)"),
            "",
        ));
    }
    let pre = if rows.iter().any(|r| r.0 == f64::NEG_INFINITY) {
        Some(changes(at(f64::NEG_INFINITY), conditions, exp, check)?)
    } else {
        None
    };
    let own = changes(at(start), conditions, exp, check)?;
    // changes persist: the pre-equilibration's values, then the simulation period's
    let mut sim = pre.clone().unwrap_or_default();
    for (k, v) in own {
        match sim.iter_mut().find(|(a, _)| *a == k) {
            Some(e) => e.1 = v,
            None => sim.push((k, v)),
        }
    }
    Ok(Experiment { start, pre, sim })
}

/// Placeholders declared as `decl` renamed to the v1 route's `{kind}Parameter{k}_{observable}`.
fn declared(r: &Row, kind: &str, oid: &str, env: &mut HashMap<String, J>) -> Result<(), Error> {
    let col = format!("{kind}Placeholders");
    for (k, name) in opt(r, &col).unwrap_or("").split(';').map(str::trim).filter(|n| !n.is_empty()).enumerate() {
        let new = J::Str(format!("{kind}Parameter{}_{oid}", k + 1));
        if env.insert(name.to_string(), new).is_some() {
            return Err(unsupported(&format!("placeholder {name:?} declared twice"), oid));
        }
    }
    Ok(())
}

fn constants_json(v: &[(String, f64)]) -> J {
    J::Obj(v.iter().map(|(k, x)| (k.clone(), J::Float(*x))).collect())
}

/// The same changes, in any order.
fn same(a: &[(String, f64)], b: &[(String, f64)]) -> bool {
    a.len() == b.len() && a.iter().all(|(k, x)| b.iter().any(|(j, y)| j == k && x.to_bits() == y.to_bits()))
}

/// The placeholder values a measurement gives, position by position (noise ones after the observable ones, the two
/// lists kept apart): the value (numbers by their bits) and whether it names a parameter.
fn values(r: &Row) -> Vec<(String, bool)> {
    let mut out = vec![];
    for col in ["observableParameters", "noiseParameters"] {
        for t in get(r, col).filter(|c| !empty(Some(c))).into_iter().flat_map(|c| c.split(';')).map(str::trim) {
            out.push(py_float(t).map_or_else(|_| (t.to_string(), true), |x| (format!("{:016x}", x.to_bits()), false)));
        }
        out.push((";".into(), false));
    }
    out
}

/// Whether one observable cannot hold the placeholder values of its measurements `rows` (the v1 route's two
/// refusals): a placeholder whose value varies and names a parameter, or varies within one condition.
fn needs_split(rows: &[&Row]) -> bool {
    let all: Vec<Vec<(String, bool)>> = rows.iter().map(|r| values(r)).collect();
    if all.iter().any(|v| v.len() != all[0].len()) {
        return false; // a wrong number of values: placeholders() says so
    }
    (0..all[0].len()).any(|k| {
        let mut of_condition: HashMap<Option<&str>, &str> = HashMap::new();
        let varies = all.iter().any(|v| v[k] != all[0][k]);
        let names = all.iter().any(|v| v[k].1);
        let within = rows.iter().zip(&all).any(|(r, v)| *of_condition.entry(get(r, "simulationConditionId")).or_insert(&v[k].0) != v[k].0);
        varies && (names || within)
    })
}

/// An observable whose measurements give placeholders values that one observable cannot hold becomes one
/// observable per distinct set of values, `{id}__1`, `{id}__2`, ... (the same formula, noise and data, so the same
/// objective). Returns, per measurement, its new observable id where it has one.
pub(super) fn split_observables(
    observables: &mut Vec<J>,
    slots: &mut [Row],
    obs_ids: &HashSet<String>,
    model_ids: &HashSet<String>,
    param_ids: &HashSet<String>,
) -> Vec<Option<String>> {
    let mut renamed: Vec<Option<String>> = vec![None; slots.len()];
    let mut out = vec![];
    for o in observables.drain(..) {
        let oid = o.get("id").and_then(|v| v.as_str()).expect("id").to_string();
        let of: Vec<usize> = (0..slots.len()).filter(|&i| get(&slots[i], "observableId") == Some(&oid)).collect();
        if of.is_empty() || !needs_split(&of.iter().map(|&i| &slots[i]).collect::<Vec<_>>()) {
            out.push(o);
            continue;
        }
        let mut sets: Vec<(Vec<(String, bool)>, String)> = vec![];
        let mut n = 0;
        for i in of {
            let v = values(&slots[i]);
            let id = match sets.iter().find(|(w, _)| *w == v) {
                Some((_, id)) => id.clone(),
                None => {
                    let id = loop {
                        n += 1;
                        let id = format!("{oid}__{n}");
                        if !obs_ids.contains(&id) && !model_ids.contains(&id) && !param_ids.contains(&id) {
                            break id;
                        }
                    };
                    // the placeholders' terms carry the observable's id: renamed with it
                    let (math, noise) = (o.get("math").expect("math"), o.get("noise").expect("noise"));
                    let env: HashMap<String, J> = syms(math)
                        .union(&syms(noise))
                        .filter_map(|s| {
                            let (kind, k, _) = super::placeholder(s).filter(|(_, _, obs)| *obs == oid)?;
                            Some((s.clone(), J::Str(format!("{kind}Parameter{k}_{id}"))))
                        })
                        .collect();
                    let mut new = o.clone();
                    new.set("id", J::s(&id));
                    new.set("math", substitute(math, &env));
                    new.set("noise", substitute(noise, &env));
                    out.push(new);
                    sets.push((v, id.clone()));
                    id
                }
            };
            for (c, value) in &mut slots[i].cells {
                if c == "observableId" {
                    *value = Some(id.clone());
                }
            }
            renamed[i] = Some(id);
        }
    }
    *observables = out;
    renamed
}

/// The core problem of a PEtab v2 directory, `spec` its `problem.yaml`.
pub(super) fn from_petab_v2(petab_dir: &str, spec: &Y) -> Result<J, Error> {
    let d = Path::new(petab_dir);
    let mut read_files: Vec<String> = vec![];
    let (model_id, location) = model_file(d, spec, &mut read_files)?;
    let sbml = d.join(&location);
    let sb = from_sbml(&universal_newlines(&read_text(&sbml)?))?;
    let mut model = sb.model;
    let compartments: HashSet<String> = sb.compartments.into_iter().collect();
    let from_size: HashSet<String> = sb.from_size.into_iter().collect();
    read_files.insert(0, location);

    let ids_of = |list: &str, key: &str, model: &J| -> HashSet<String> {
        model
            .get(list)
            .and_then(|c| c.as_arr())
            .into_iter()
            .flatten()
            .filter_map(|c| c.get(key).and_then(|i| i.as_str()).map(String::from))
            .collect()
    };
    let par_rows = table(d, spec, "parameter_files", &mut read_files)?;
    let cond_rows = table(d, spec, "condition_files", &mut read_files)?;
    let named: HashSet<&str> = par_rows
        .iter()
        .filter_map(|r| get(r, "parameterId"))
        .chain(cond_rows.iter().filter_map(|r| get(r, "targetId")))
        .collect();
    super::settle_unchanged(&mut model, &named);
    let mut const_ids = ids_of("constants", "id", &model);
    let state_ids = ids_of("states", "id", &model);
    let assigned = ids_of("initial_assignments", "target", &model);
    let mut model_ids = const_ids.clone();
    model_ids.extend(state_ids.iter().cloned());
    model_ids.extend(ids_of("assignments", "target", &model));


    let exp_rows = table(d, spec, "experiment_files", &mut read_files)?;
    let meas_rows = table(d, spec, "measurement_files", &mut read_files)?;
    let obs_rows = table(d, spec, "observable_files", &mut read_files)?;

    // parameters (all on their linear scale: v2 has no parameterScale)
    let mut params: Vec<J> = vec![];
    let mut param_ids: HashSet<String> = HashSet::new();
    for r in &par_rows {
        let pid = need(r, "parameterId", "parameters")?;
        if !param_ids.insert(pid.to_string()) {
            return Err(Error::Invalid(format!("parameters: {pid:?} is listed twice")));
        }
        if opt(r, "parameterScale").is_some_and(|s| s != "lin") {
            return Err(unsupported("a parameterScale column (PEtab v1) in a v2 parameter table", pid));
        }
        let estimate = match need(r, "estimate", "parameters")?.trim().to_ascii_lowercase().as_str() {
            "true" => true,
            "false" => false,
            o => return Err(Error::Invalid(format!("{pid}: estimate {o:?} (true or false)"))),
        };
        let number = |k: &str| opt(r, k).filter(|v| !empty(Some(v))).map(py_float).transpose();
        let Some(nominal) = number("nominalValue")? else {
            return Err(unsupported("a parameter without a nominalValue (the problem starts from it)", pid));
        };
        // a fixed parameter needs no bounds: its value stands for both
        let bound = |k: &str| -> Result<f64, Error> {
            match number(k)? {
                Some(v) if v.is_finite() || estimate => Ok(v),
                _ if !estimate => Ok(nominal),
                _ => Err(Error::Invalid(format!("{pid}: an estimated parameter without {k}"))),
            }
        };
        let (mut lower, mut upper) = (bound("lowerBound")?, bound("upperBound")?);
        let mut prior = J::Null;
        if let Some(kind) = opt(r, "priorDistribution").filter(|_| estimate) {
            let pars: Vec<f64> = match opt(r, "priorParameters") {
                Some(p) => p.split(';').map(py_float).collect::<Result<_, _>>()?,
                None => vec![],
            };
            match (kind, pars.as_slice()) {
                ("normal", &[mu, sd]) => {
                    prior = J::obj(vec![("type", J::s("normal")), ("parameters", J::Arr(vec![J::Float(mu), J::Float(sd)]))]);
                }
                ("uniform", &[]) => prior = uniform(lower, upper),
                ("uniform", &[a, b]) => {
                    (lower, upper) = (lower.max(a), upper.min(b));
                    prior = uniform(lower, upper);
                }
                ("normal" | "uniform", _) => {
                    return Err(Error::Invalid(format!("{pid}: priorParameters of a {kind} prior")));
                }
                _ => return Err(unsupported(&format!("priorDistribution {kind:?}"), pid)),
            }
        }
        if ![lower, upper, nominal].iter().all(|v| v.is_finite()) {
            return Err(unsupported("an infinite bound or nominal value (the problem holds finite numbers)", pid));
        }
        if lower > upper {
            return Err(Error::Invalid(format!("{pid}: bounds [{lower}, {upper}] (with its uniform prior) are empty")));
        }
        if compartments.contains(pid) {
            return Err(unsupported("a compartment size in the parameter table (sizes are folded into the rates)", pid));
        }
        if model_ids.contains(pid) && !const_ids.contains(pid) {
            return Err(unsupported("an estimated or tabled parameter that is not a constant of the model", pid));
        }
        if assigned.contains(pid) || from_size.contains(pid) {
            return Err(unsupported("a parameter of the table that an initial assignment sets", pid));
        }
        if !model_ids.contains(pid) {
            model.get_mut("constants").and_then(|c| c.as_arr_mut()).expect("constants").push(J::obj(vec![
                ("id", J::s(pid)),
                ("value", J::Float(nominal)),
            ]));
            const_ids.insert(pid.to_string());
        }
        params.push(J::obj(vec![
            ("id", J::s(pid)),
            ("scale", J::s("lin")),
            ("lower", J::Float(lower)),
            ("upper", J::Float(upper)),
            ("nominal", J::Float(nominal)),
            ("estimate", J::Bool(estimate)),
            ("prior", prior),
            ("init_prior", J::Null),
        ]));
    }
    let estimated = |p: &J| matches!(p.get("estimate"), Some(J::Bool(true)));
    if params.iter().any(|p| estimated(p) && !matches!(p.get("prior"), Some(J::Null))) {
        for p in params.iter_mut().filter(|p| estimated(p) && matches!(p.get("prior"), Some(J::Null))) {
            let bound = |k: &str| match p.get(k) {
                Some(J::Float(v)) => *v,
                _ => unreachable!("written above"),
            };
            let prior = uniform(bound("lower"), bound("upper"));
            p.set("prior", prior);
        }
    }
    let nominal: HashMap<&str, &J> = params
        .iter()
        .map(|p| (p.get("id").and_then(|i| i.as_str()).expect("id"), p.get("nominal").expect("nominal")))
        .collect();
    for c in model.get_mut("constants").and_then(|c| c.as_arr_mut()).expect("constants") {
        let id = c.get("id").and_then(|i| i.as_str()).expect("id").to_string();
        if let Some(v) = nominal.get(id.as_str()) {
            c.set("value", (*v).clone());
        }
    }

    // conditions and experiments
    let mut conditions: HashMap<&str, Vec<(&str, &str)>> = HashMap::new();
    for r in &cond_rows {
        let id = need(r, "conditionId", "conditions")?;
        let target = need(r, "targetId", "conditions")?;
        let value = need(r, "targetValue", "conditions")?;
        conditions.entry(id).or_default().push((target, value));
    }
    let mut periods: HashMap<&str, Vec<(f64, &str)>> = HashMap::new();
    for r in &exp_rows {
        let id = need(r, "experimentId", "experiments")?;
        let t = py_float(need(r, "time", "experiments")?)?;
        if t.is_nan() || t == f64::INFINITY {
            return Err(Error::Invalid(format!("experiment {id:?}: period time {t}")));
        }
        periods.entry(id).or_default().push((t, opt(r, "conditionId").unwrap_or("")));
    }
    // a condition's target: a constant of the model that nothing else sets
    let check = |cid: &str, target: &str| -> Result<(), Error> {
        let what = if compartments.contains(target) {
            "the size of compartment"
        } else if state_ids.contains(target) {
            "the value of species"
        } else if param_ids.contains(target) {
            "the parameter-table entry"
        } else if !const_ids.contains(target) {
            "a non-constant of the model,"
        } else if assigned.contains(target) || from_size.contains(target) {
            "what an initial assignment sets:"
        } else {
            return Ok(());
        };
        Err(unsupported(&format!("condition {cid:?} sets {what} {target:?}"), ""))
    };

    // observables, their declared placeholders renamed to the v1 route's
    let mut obs_ids: HashSet<String> = HashSet::new();
    for r in &obs_rows {
        let oid = need(r, "observableId", "observables")?;
        if !obs_ids.insert(oid.to_string()) {
            return Err(Error::Invalid(format!("observables: {oid:?} is listed twice")));
        }
    }
    let mut observables: Vec<J> = vec![];
    for r in &obs_rows {
        let oid = need(r, "observableId", "observables")?;
        if get(r, "observableTransformation").is_some_and(|t| !empty(Some(t)) && t != "lin") {
            return Err(unsupported("an observableTransformation column (PEtab v1) in a v2 observable table", oid));
        }
        let dist = opt(r, "noiseDistribution").filter(|v| !empty(Some(v))).unwrap_or("normal");
        let transformation = match dist {
            "normal" => "lin",
            "log-normal" => "log",
            _ => return Err(unsupported(&format!("noiseDistribution {dist:?}"), oid)),
        };
        let math = formula(need(r, "observableFormula", "observables")?, &format!("observable {oid}"))?;
        let noise = formula(need(r, "noiseFormula", "observables")?, &format!("noise {oid}"))?;
        let mut env = HashMap::new();
        declared(r, "observable", oid, &mut env)?;
        declared(r, "noise", oid, &mut env)?;
        let used: std::collections::BTreeSet<String> = syms(&math).union(&syms(&noise)).cloned().collect();
        for s in &used {
            if obs_ids.contains(s) {
                return Err(unsupported("an observable or noise formula that names an observable (not yet)", oid));
            }
            if !env.contains_key(s) && super::placeholder(s).is_some() {
                return Err(unsupported(&format!("{s:?}, named like a placeholder but not declared as one"), oid));
            }
        }
        for name in env.keys() {
            if !used.contains(name) || model_ids.contains(name) || param_ids.contains(name) {
                return Err(unsupported(
                    &format!("placeholder {name:?} that no formula reads, or that names a model or table entry"),
                    oid,
                ));
            }
        }
        observables.push(J::obj(vec![
            ("id", J::s(oid)),
            ("math", substitute(&math, &env)),
            ("transformation", J::s(transformation)),
            ("noise", substitute(&noise, &env)),
            ("distribution", J::s("normal")),
        ]));
    }

    // measurements: their experiments, in the order first measured
    let mut used: Vec<(&str, Experiment)> = vec![];
    let mut of_row: Vec<usize> = vec![];
    let mut meas_values: Vec<(String, f64, f64)> = vec![];
    let mut slots: Vec<Row> = vec![];
    for r in &meas_rows {
        let oid = need(r, "observableId", "measurements")?;
        if !obs_ids.contains(oid) {
            return Err(unsupported("measurement of an unknown observable", oid));
        }
        if opt(r, "modelId").is_some_and(|m| Some(m) != model_id.as_deref()) {
            return Err(unsupported("a measurement of another model", oid));
        }
        let t = py_float(need(r, "time", "measurements")?)?;
        if !t.is_finite() {
            return Err(unsupported("measurement at infinite time (steady-state data)", oid));
        }
        let y = py_float(need(r, "measurement", "measurements")?)?;
        let exp = opt(r, "experimentId").unwrap_or("");
        let k = match used.iter().position(|(e, _)| *e == exp) {
            Some(k) => k,
            None => {
                let e = if exp.is_empty() {
                    Experiment { start: 0.0, pre: None, sim: vec![] }
                } else {
                    let rows = periods
                        .get(exp)
                        .ok_or_else(|| Error::Invalid(format!("experiment {exp:?} is not in the experiment table")))?;
                    experiment(exp, rows, &conditions, &check)?
                };
                used.push((exp, e));
                used.len() - 1
            }
        };
        of_row.push(k);
        meas_values.push((oid.to_string(), t, y));
        let name = if exp.is_empty() { NO_EXPERIMENT } else { exp };
        let text = |k: &str| (k.to_string(), Some(get(r, k).unwrap_or("").to_string()));
        slots.push(Row {
            cells: vec![
                ("observableId".into(), Some(oid.to_string())),
                ("simulationConditionId".into(), Some(name.to_string())),
                text("observableParameters"),
                text("noiseParameters"),
            ],
            extra: false,
        });
    }
    let t0 = used.first().map_or(0.0, |(_, e)| e.start);
    if let Some((id, e)) = used.iter().find(|(_, e)| e.start != t0) {
        return Err(unsupported(&format!("experiments with different start times ({id:?} starts at {}, not {t0})", e.start), ""));
    }
    let mut cond_values: Vec<(String, Vec<(String, f64)>)> = used
        .iter()
        .map(|(id, e)| (if id.is_empty() { NO_EXPERIMENT } else { id }.to_string(), e.sim.clone()))
        .collect();
    // an observable with placeholders that nothing measures has no values for them and no term in the objective
    observables.retain(|o| {
        let id = o.get("id").and_then(|v| v.as_str());
        let holds = syms(o.get("math").expect("math")).union(&syms(o.get("noise").expect("noise"))).any(|s| super::placeholder(s).is_some());
        !holds || slots.iter().any(|r| get(r, "observableId") == id)
    });
    let split = split_observables(&mut observables, &mut slots, &obs_ids, &model_ids, &param_ids);
    for (row, m) in split.into_iter().zip(&mut meas_values) {
        if let Some(id) = row {
            m.0 = id;
        }
    }
    placeholders(&mut observables, &slots, &mut cond_values, &mut model, &param_ids)?;
    model.set("observables", J::Arr(observables));
    validate(&model)?;

    // equal experiments (the same constants before and during) are one
    let mut pres: Vec<(String, &[(String, f64)])> = vec![];
    let pre_of: Vec<Option<usize>> = used
        .iter()
        .zip(&cond_values)
        .map(|((_, e), (id, _))| {
            let p = e.pre.as_deref()?;
            Some(pres.iter().position(|(_, q)| same(p, q)).unwrap_or_else(|| {
                pres.push((format!("preequilibration:{id}"), p));
                pres.len() - 1
            }))
        })
        .collect();
    let mut first: Vec<usize> = (0..used.len()).collect();
    for k in 0..used.len() {
        first[k] = (0..k)
            .find(|&j| first[j] == j && pre_of[j] == pre_of[k] && same(&cond_values[j].1, &cond_values[k].1))
            .unwrap_or(k);
    }
    let plain = pres.is_empty() && first.iter().all(|&j| j == 0) && cond_values.first().is_none_or(|c| c.1.is_empty());

    let meas: Vec<J> = meas_values
        .iter()
        .zip(&of_row)
        .map(|((oid, t, y), &k)| {
            let mut m = J::obj(vec![("observable", J::s(oid)), ("time", J::Float(*t)), ("value", J::Float(*y))]);
            if !plain {
                m.set("condition", J::s(&cond_values[first[k]].0));
                if let Some(p) = pre_of[k] {
                    m.set("preequilibration", J::s(&pres[p].0));
                }
            }
            m
        })
        .collect();

    let mut sha = J::Obj(vec![]);
    for f in &read_files {
        let path = d.join(f);
        // by file name; the path as written where two files share one
        let key = if read_files.iter().filter(|g| file_name(&d.join(g)) == file_name(&path)).count() > 1 {
            f.clone()
        } else {
            file_name(&path)
        };
        sha.set(&key, J::s(&sha256_hex(&read(&path)?)));
    }
    let mut out = J::obj(vec![
        ("format", J::s(super::PROBLEM_FORMAT)),
        ("source", J::obj(vec![("petab_v2", J::s(&super::path_str(petab_dir))), ("sha256", sha)])),
        ("model", model),
        ("parameters", J::Arr(params)),
        ("measurements", J::Arr(meas)),
        ("t0", J::Float(t0)),
    ]);
    if !plain {
        let entry = |id: &str, v: &[(String, f64)]| J::obj(vec![("id", J::s(id)), ("constants", constants_json(v))]);
        let mut all: Vec<J> = (0..used.len()).filter(|&k| first[k] == k).map(|k| entry(&cond_values[k].0, &cond_values[k].1)).collect();
        all.extend(pres.iter().map(|(id, v)| entry(id, v)));
        out.set("conditions", J::Arr(all));
    }
    Ok(out)
}

/// The condition of measurements without an experiment (the model as it is); no PEtab id has parentheses.
const NO_EXPERIMENT: &str = "(model)";
