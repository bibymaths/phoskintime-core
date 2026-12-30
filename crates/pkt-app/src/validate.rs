//! The checks: [`declaration`] needs no model, [`bundle`] compiles the documents.

use crate::bundle::Bundle;
use crate::types::{limits::*, App, Dataset, Knob, KnobKind, Panel, Series};
use crate::{invalid, Error};
use pkt_sim::solver::Compiled;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

/// An id usable as a file name and in a URL.
pub(crate) fn ident(what: &str, id: &str) -> Result<(), Error> {
    let ok = !id.is_empty()
        && id.len() <= MAX_ID
        && !id.starts_with('.')
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'));
    if ok {
        Ok(())
    } else {
        invalid(format!("{what} {id:?}: letters, digits, '_', '.', '-' (not first '.'), at most {MAX_ID}"))
    }
}

fn text(what: &str, s: &str) -> Result<(), Error> {
    if s.chars().count() > MAX_TEXT {
        return invalid(format!("{what}: more than {MAX_TEXT} characters"));
    }
    Ok(())
}

fn count(what: &str, n: usize, least: usize, most: usize) -> Result<(), Error> {
    if n < least || n > most {
        return invalid(format!("{what}: {n}, must be {least} to {most}"));
    }
    Ok(())
}

fn finite(what: &str, v: f64) -> Result<(), Error> {
    if v.is_finite() {
        Ok(())
    } else {
        invalid(format!("{what} is not finite"))
    }
}

fn unique<'a>(what: &str, ids: impl Iterator<Item = &'a str>) -> Result<BTreeSet<&'a str>, Error> {
    let mut seen = BTreeSet::new();
    for id in ids {
        if !seen.insert(id) {
            return invalid(format!("{what} {id:?} is declared twice"));
        }
    }
    Ok(seen)
}

pub(crate) fn declaration(app: &App) -> Result<(), Error> {
    text("title", &app.title)?;
    text("subtitle", &app.subtitle)?;
    count("variants", app.variants.len(), 1, MAX_SCENARIOS)?;
    count("scenarios", app.scenarios.len(), 0, MAX_SCENARIOS)?;
    count("pages", app.pages.len(), 1, MAX_PAGES)?;
    count("panels", app.panels.len(), 1, MAX_PANELS)?;
    unique("variant", app.variants.iter().map(|v| v.id.as_str()))?;
    unique("scenario", app.scenarios.iter().map(|v| v.id.as_str()))?;
    unique("page", app.pages.iter().map(|v| v.id.as_str()))?;
    let panels = unique("panel", app.panels.iter().map(|v| v.id.as_str()))?;
    for v in &app.variants {
        ident("variant id", &v.id)?;
        text("variant label", &v.label)?;
    }
    for s in &app.scenarios {
        ident("scenario id", &s.id)?;
        text("scenario label", &s.label)?;
        count("changes of a scenario", s.changes.len(), 0, MAX_CHANGES)?;
        let mut last = 0.0;
        for (t, set) in &s.changes {
            finite("a change time", *t)?;
            if *t < last || *t > MAX_END {
                return invalid(format!("scenario {:?}: change times ascend from 0 to at most {MAX_END}", s.id));
            }
            last = *t;
            for v in set.values() {
                finite("a changed value", *v)?;
            }
        }
        for v in s.constants.values() {
            finite("a scenario constant", *v)?;
        }
    }
    if let Some(d) = &app.draws {
        count("draw names", d.names.len(), 1, MAX_DRAW_NAMES)?;
        count("draw rows", d.rows.len(), 1, MAX_DRAW_ROWS)?;
        unique("draw name", d.names.iter().map(String::as_str))?;
        for row in &d.rows {
            count("values of a draw row", row.len(), d.names.len(), d.names.len())?;
            for v in row {
                finite("a draw", *v)?;
            }
        }
    }
    for (name, data) in &app.datasets {
        ident("dataset name", name)?;
        dataset(name, data)?;
    }
    for p in &app.panels {
        panel(app, p)?;
    }
    for page in &app.pages {
        ident("page id", &page.id)?;
        text("page title", &page.title)?;
        count("panels of a page", page.panels.len(), 1, MAX_PANELS)?;
        unique("panel of a page", page.panels.iter().map(String::as_str))?;
        for id in &page.panels {
            if !panels.contains(id.as_str()) {
                return invalid(format!("page {:?}: no panel {id:?}", page.id));
            }
        }
        if page.figure && app.figure.is_none() {
            return invalid(format!("page {:?} shows a figure and the app has none", page.id));
        }
        if let Some(scan) = &page.scan {
            count("scan values", scan.values.len(), 1, MAX_SCAN_VALUES)?;
            for p in app.panels.iter().filter(|p| page.panels.contains(&p.id)) {
                let Some(knob) = p.knobs.iter().find(|k| k.id == scan.knob) else {
                    return invalid(format!("page {:?}: panel {:?} has no knob {:?}", page.id, p.id, scan.knob));
                };
                for &v in &scan.values {
                    value_of(knob, v)?;
                }
            }
        }
    }
    if let Some(f) = &app.figure {
        text("figure title", &f.title)?;
        count("figure bytes", f.svg.len(), 1, MAX_FIGURE_BYTES)?;
        for (key, ids) in &f.panels {
            text("figure key", key)?;
            if let Some(id) = ids.iter().find(|id| !panels.contains(id.as_str())) {
                return invalid(format!("figure key {key:?}: no panel {id:?}"));
            }
        }
    }
    if let Some(s) = &app.solver {
        for (what, v) in [("rtol", s.rtol), ("atol", s.atol)] {
            if v.is_some_and(|v| !(v.is_finite() && v > 0.0)) {
                return invalid(format!("solver {what} must be positive"));
            }
        }
        if let Some(m) = &s.method {
            if pkt_sim::rk::Method::from_name(m).is_none() {
                return invalid(format!("unknown method {m:?}"));
            }
        }
    }
    Ok(())
}

/// A value a knob can take.
fn value_of(knob: &Knob, v: f64) -> Result<(), Error> {
    finite("a knob value", v)?;
    let ok = match knob.kind {
        KnobKind::Range => knob.min.is_some_and(|lo| v >= lo) && knob.max.is_some_and(|hi| v <= hi),
        KnobKind::Choice => knob.choices.iter().any(|c| c.value == v),
    };
    if ok {
        Ok(())
    } else {
        invalid(format!("knob {:?} cannot take {v}", knob.id))
    }
}

fn knob(k: &Knob) -> Result<(), Error> {
    ident("knob id", &k.id)?;
    text("knob label", &k.label)?;
    match k.kind {
        KnobKind::Range => {
            let (Some(lo), Some(hi)) = (k.min, k.max) else {
                return invalid(format!("range knob {:?} needs min and max", k.id));
            };
            finite("knob min", lo)?;
            finite("knob max", hi)?;
            if lo >= hi || (k.log && lo <= 0.0) || !k.choices.is_empty() {
                return invalid(format!("range knob {:?}: min < max, min > 0 on a log slider, no choices", k.id));
            }
            if let Some(n) = k.steps {
                count("steps of a knob", n, 2, MAX_CHOICES)?;
            }
        }
        KnobKind::Choice => {
            count("choices of a knob", k.choices.len(), 1, MAX_CHOICES)?;
            for c in &k.choices {
                text("choice label", &c.label)?;
                finite("a choice", c.value)?;
            }
            if k.min.is_some() || k.max.is_some() || k.steps.is_some() || k.log {
                return invalid(format!("choice knob {:?} takes no min, max, steps or log", k.id));
            }
        }
    }
    value_of(k, k.default)
}

fn panel(app: &App, p: &Panel) -> Result<(), Error> {
    ident("panel id", &p.id)?;
    for s in [&p.title, &p.subtitle, &p.x_label, &p.y_label] {
        text("panel text", s)?;
    }
    let at = format!("panel {:?}", p.id);
    count(&format!("{at}: curves"), p.curves.len(), 1, MAX_CURVES)?;
    count(&format!("{at}: knobs"), p.knobs.len(), 0, MAX_KNOBS)?;
    count(&format!("{at}: series"), p.data.len(), 0, MAX_SERIES)?;
    let curves = unique("curve", p.curves.iter().map(|c| c.id.as_str()))?;
    unique("knob", p.knobs.iter().map(|k| k.id.as_str()))?;
    unique("series", p.data.iter().map(|d| d.id.as_str()))?;
    for c in &p.curves {
        text("curve label", &c.label)?;
        if let Some(u) = &c.unit {
            text("curve unit", u)?;
        }
        finite("a curve factor", c.factor.unwrap_or(1.0))?;
        finite("a curve offset", c.offset.unwrap_or(0.0))?;
    }
    for k in &p.knobs {
        knob(k)?;
        if p.simulation.derived.contains_key(&k.id) {
            return invalid(format!("{at}: {:?} is both a knob and a derived target", k.id));
        }
    }
    let s = &p.simulation;
    if !(s.start >= 0.0 && s.end > s.start && s.end <= MAX_END) {
        return invalid(format!("{at}: times need 0 <= start < end <= {MAX_END}"));
    }
    count(&format!("{at}: points"), s.points, 2, MAX_POINTS)?;
    if let Some(u) = &s.uncertainty {
        count(&format!("{at}: max_draws"), u.max_draws, 1, MAX_DRAWS)?;
        if !(u.level > 0.0 && u.level < 1.0) {
            return invalid(format!("{at}: level must be between 0 and 1"));
        }
        if app.draws.is_none() {
            return invalid(format!("{at}: a band needs parameter draws"));
        }
    }
    for d in &p.data {
        series(app, d, &curves, &at)?;
    }
    Ok(())
}

fn dataset(name: &str, d: &Dataset) -> Result<(), Error> {
    let at = format!("dataset {name:?}");
    count(&format!("{at}: columns"), d.columns.len(), 1, MAX_COLUMNS)?;
    count(&format!("{at}: rows"), d.rows.len(), 0, MAX_DATA_ROWS)?;
    unique("column", d.columns.iter().map(String::as_str))?;
    for row in &d.rows {
        count(&format!("{at}: cells of a row"), row.len(), d.columns.len(), d.columns.len())?;
        for cell in row {
            match cell {
                Value::Null | Value::Number(_) => {}
                Value::String(s) => text("a cell", s)?,
                _ => return invalid(format!("{at}: a cell is a number, a string or null")),
            }
        }
    }
    Ok(())
}

/// Whether a cell has the text `want`.
fn matches(cell: &Value, want: &str) -> bool {
    match cell {
        Value::String(s) => s == want,
        Value::Number(n) => want.parse::<f64>().ok().is_some_and(|w| n.as_f64() == Some(w)),
        _ => false,
    }
}

fn series(app: &App, s: &Series, curves: &BTreeSet<&str>, at: &str) -> Result<(), Error> {
    ident("series id", &s.id)?;
    text("series label", &s.label)?;
    if !curves.contains(s.curve.as_str()) {
        return invalid(format!("{at}: series {:?}: no curve {:?}", s.id, s.curve));
    }
    let Some(d) = app.datasets.get(&s.dataset) else {
        return invalid(format!("{at}: no dataset {:?}", s.dataset));
    };
    let column = |name: &str| {
        d.columns
            .iter()
            .position(|c| c == name)
            .ok_or_else(|| Error::Invalid(format!("{at}: dataset {:?} has no column {name:?}", s.dataset)))
    };
    let mut numeric = vec![column(&s.x)?, column(&s.y)?];
    if let Some(e) = &s.error {
        numeric.push(column(e)?);
    }
    let sel = s.sel.iter().map(|(c, v)| Ok((column(c)?, v))).collect::<Result<Vec<_>, Error>>()?;
    let mut any = false;
    for row in d.rows.iter().filter(|row| sel.iter().all(|&(c, v)| matches(&row[c], v))) {
        any = true;
        if numeric.iter().any(|&c| !matches!(row[c], Value::Number(_) | Value::Null)) {
            return invalid(format!("{at}: series {:?}: x, y and error are numbers or null", s.id));
        }
    }
    if !any {
        return invalid(format!("{at}: series {:?} selects no row", s.id));
    }
    Ok(())
}

/// The runs of the manifest against the compiled documents.
pub(crate) fn bundle(b: &Bundle) -> Result<(), Error> {
    let app = &b.manifest.app;
    let mut compiled = BTreeMap::new();
    for (key, text) in &b.documents {
        let c = Compiled::from_json(text).map_err(|e| Error::Invalid(format!("model {key:?}: {e}")))?;
        compiled.insert(key.as_str(), c);
    }

    for p in &app.panels {
        for v in &app.variants {
            let at = format!("panel {:?}, variant {:?}", p.id, v.id);
            let Some(key) = b.manifest.runs.get(&p.id).and_then(|r| r.get(&v.id)) else {
                return invalid(format!("{at}: no run"));
            };
            let (Some(model), Some(file)) = (compiled.get(key.as_str()), b.manifest.models.get(key)) else {
                return invalid(format!("{at}: no model {key:?}"));
            };
            let constants: BTreeSet<&str> = model.const_ids.iter().map(String::as_str).collect();
            let constant = |what: &str, name: &str| {
                let own = file.rename.get(name).map_or(name, String::as_str);
                if constants.contains(own) {
                    Ok(())
                } else {
                    invalid(format!("{at}: {what} {name:?} is no constant of the model"))
                }
            };
            for c in &p.curves {
                if model.reg_of(&c.id).is_none() {
                    return invalid(format!("{at}: curve {:?} is no output of the model", c.id));
                }
            }
            for k in &p.knobs {
                if !constants.contains(k.id.as_str()) {
                    return invalid(format!("{at}: knob {:?} is no constant of the model", k.id));
                }
            }
            for t in p.simulation.derived.keys() {
                if !file.rename.contains_key(t) || !model.assign_ids.contains(t) {
                    return invalid(format!("{at}: derived target {t:?} is not applied in model {key:?}"));
                }
            }
            // a scenario applies to every panel
            for s in &app.scenarios {
                for name in s.constants.keys().chain(s.changes.iter().flat_map(|(_, set)| set.keys())) {
                    constant("scenario constant", name)?;
                }
                for name in s.changes.iter().flat_map(|(_, set)| set.keys()) {
                    if file.rename.contains_key(name) {
                        return invalid(format!("{at}: scenario {:?} changes the derived target {name:?} in time", s.id));
                    }
                }
                for k in p.knobs.iter().filter(|k| s.constants.contains_key(&k.id)) {
                    value_of(k, s.constants[&k.id])?;
                }
            }
            if let (Some(_), Some(d)) = (&p.simulation.uncertainty, &app.draws) {
                for name in &d.names {
                    constant("draw name", name)?;
                }
            }
        }
        if !app.pages.iter().any(|page| page.panels.contains(&p.id)) {
            return invalid(format!("panel {:?} is on no page", p.id));
        }
    }
    Ok(())
}
