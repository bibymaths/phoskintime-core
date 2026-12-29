//! A JSON request/response front end (pkt-bif's own code, BSD-3-Clause), shared by the Python binding
//! (`crates/pkt-capi/src/misc.rs`) and the CLI (`pktcore bif`).
//!
//! [`continue_json`]: equilibrium continuation of a core model (core JSON or SBML) in one parameter, with events
//! handled per regime ([`crate::events`]). [`hybrid_json`]: a hybrid cycle through events ([`crate::hybrid`]).
//!
//! Request of [`continue_json`] (every key but `parameter` and `range` optional; defaults in brackets):
//!
//! ```text
//! { "parameter": "k1", "range": [lo, hi],
//!   "direction": 0 (both) | 1 | -1                         [0]
//!   "start": [full state, state_ids order]                 [the model's initial state, Newton-polished]
//!   "constants": {"id": value}                             [{}]
//!   "parameters": ["id", ...]                              [every constant not set by an initial assignment, then the totals]
//!   "conservation": true | false                           [true]
//!   "derivatives": "exact" | "finite_difference"           ["exact"]
//!   "t_hold": number                                       [0]
//!   "switching": true | false                              [false]
//!   "events": {"follow": bool, "max_regimes": n}           [{"follow": true, "max_regimes": 8}]
//!   "continuation": {bifurcata options, camelCase: maxStep, tolResidual, ...}   [bifurcata's defaults]
//!   "spectrum": true | false                               [true]
//!   "curve": {"kind": "fold" | "hopf", "second": "id"}     [none: a codimension-2 curve instead, seeded from the
//!                                                          first such point in "parameter"; no events] }
//! ```
//!
//! Response (`"format": "pkt-bif/1"`): the model's `state_ids`, the `independent` states, the conservation `laws`
//! (total name, species, coefficients), the `parameters`, per regime a bifurcata `run` (`bifurcata/1` JSON:
//! branches, points in reduced states, bifurcations with normal forms), the trigger `crossings`, and
//! `special_points`: every bifurcation and crossing flattened, with the full state by id.

use serde_json::{Map, Value, json};

use crate::continuation::ContinuationOptions;
use crate::core_model::{CoreModel, CoreModelOptions, Derivatives};
use crate::events::{EventLayer, EventOptions, Regime, continue_with_events};
use crate::hybrid::{HybridCycle, HybridOptions};
use crate::newton::{EquilibriumSystem, NewtonOptions, NewtonSolver};
use crate::run::{CurveKind, CurveRun};
use crate::serialise::{SerialiseOptions, apply_options_json, run_to_json};

fn num(v: f64) -> Value {
    serde_json::Number::from_f64(v).map(Value::Number).unwrap_or(Value::Null)
}

/// Load a model from text: SBML when it starts with `<` (after whitespace), else core JSON.
pub fn load_model(text: &str, options: CoreModelOptions) -> Result<CoreModel, String> {
    if text.trim_start().starts_with('<') { CoreModel::from_sbml(text, options) } else { CoreModel::from_json(text, options) }
}

fn model_options(req: &Value) -> Result<CoreModelOptions, String> {
    let mut o = CoreModelOptions::default();
    if let Some(c) = req.get("constants").and_then(Value::as_object) {
        for (k, v) in c {
            o.constants.push((k.clone(), v.as_f64().ok_or_else(|| format!("constants.{k}: not a number"))?));
        }
    }
    if let Some(p) = req.get("parameters").and_then(Value::as_array) {
        o.parameters = Some(p.iter().map(|v| v.as_str().map(str::to_string).ok_or("parameters: strings expected")).collect::<Result<_, _>>()?);
    }
    if let Some(b) = req.get("conservation").and_then(Value::as_bool) {
        o.conservation = b;
    }
    match req.get("derivatives").and_then(Value::as_str) {
        None | Some("exact") => {}
        Some("finite_difference") => o.derivatives = Derivatives::FiniteDifference,
        Some(other) => return Err(format!("derivatives: {other:?} (exact or finite_difference)")),
    }
    if let Some(t) = req.get("t_hold").and_then(Value::as_f64) {
        o.t_hold = t;
    }
    Ok(o)
}

fn by_id(ids: &[String], v: &[f64]) -> Value {
    let mut m = Map::new();
    for (k, x) in ids.iter().zip(v) {
        m.insert(k.clone(), num(*x));
    }
    Value::Object(m)
}

fn regime_json(model: &CoreModel, r: &Regime) -> Value {
    let mut c = Map::new();
    for &(i, v) in &r.constants {
        c.insert(model.compiled().const_ids[i].clone(), num(v));
    }
    json!({ "discrete": by_id(model.discrete_ids(), &r.discrete), "constants": Value::Object(c) })
}

fn model_json(model: &CoreModel) -> Map<String, Value> {
    let ids = &model.compiled().state_ids;
    let mut m = Map::new();
    m.insert("format".into(), json!("pkt-bif/1"));
    m.insert("model".into(), json!(model.model().id));
    m.insert("state_ids".into(), json!(ids));
    m.insert("independent".into(), json!(model.independent().iter().map(|&i| ids[i].clone()).collect::<Vec<_>>()));
    m.insert(
        "laws".into(),
        Value::Array(
            (0..model.laws().len())
                .map(|j| json!({ "total": format!("total:{j}"), "species": model.law_species(j), "coefficients": model.laws()[j].iter().map(|v| num(*v)).collect::<Vec<_>>() }))
                .collect(),
        ),
    );
    m.insert("parameters".into(), json!(model.parameter_ids()));
    m
}

/// Equilibrium continuation from a JSON request; see the module documentation.
pub fn continue_json(model_text: &str, request: &str) -> Result<String, String> {
    let req: Value = serde_json::from_str(request).map_err(|e| format!("request: {e}"))?;
    let model = load_model(model_text, model_options(&req)?)?;
    let param = req.get("parameter").and_then(Value::as_str).ok_or("request: \"parameter\" (an id) is required")?;
    let active = model.parameter_index(param).ok_or_else(|| format!("{param:?} is not a parameter of the model (parameters: {:?})", model.parameter_ids()))?;
    let range = req.get("range").and_then(Value::as_array).filter(|a| a.len() == 2).ok_or("request: \"range\": [lo, hi] is required")?;
    let (lo, hi) = (range[0].as_f64().ok_or("range: numbers")?, range[1].as_f64().ok_or("range: numbers")?);
    let mut options = ContinuationOptions { parameter_min: lo.min(hi), parameter_max: lo.max(hi), ..Default::default() };
    if let Some(c) = req.get("continuation") {
        let unknown = apply_options_json(&c.to_string(), &mut options)?;
        if !unknown.is_empty() {
            return Err(format!("continuation: unknown option(s) {unknown:?}"));
        }
        options.parameter_min = lo.min(hi);
        options.parameter_max = lo.max(hi);
    }
    let direction = req.get("direction").and_then(Value::as_i64).unwrap_or(0) as i32;
    let lambda0 = model.parameter_values();
    // the start: given (full state), else the model's initial state; Newton-polished at the start parameters
    let y0: Vec<f64> = match req.get("start").and_then(Value::as_array) {
        Some(a) => a.iter().map(|v| v.as_f64().ok_or("start: numbers")).collect::<Result<_, _>>()?,
        None => model.initial_full_state().to_vec(),
    };
    if y0.len() != model.full_dim() {
        return Err(format!("start: {} values, the model has {} states", y0.len(), model.full_dim()));
    }
    let mut u0 = model.reduce(&y0);
    NewtonSolver::new(NewtonOptions::default())
        .solve(&EquilibriumSystem::new(&model, &lambda0), &mut u0)
        .map_err(|e| format!("no equilibrium near the start: {}", e.detail))?;
    let layer = EventLayer::new(&model)?;
    if let Some(c) = req.get("curve") {
        return curve_json(&model, &layer, &req, c, param, active, &lambda0, &u0, direction, &options);
    }
    let mut ev = EventOptions { switching: req.get("switching").and_then(Value::as_bool).unwrap_or(false), ..Default::default() };
    if let Some(e) = req.get("events") {
        if let Some(b) = e.get("follow").and_then(Value::as_bool) {
            ev.follow = b;
        }
        if let Some(n) = e.get("max_regimes").and_then(Value::as_u64) {
            ev.max_regimes = n as usize;
        }
    }
    let so = SerialiseOptions { include_spectrum: req.get("spectrum").and_then(Value::as_bool).unwrap_or(true), include_test_functions: false, indent: false };
    let run = continue_with_events(&model, &layer, &lambda0, active, &u0, direction, &options, &ev)?;
    let ids = model.compiled().state_ids.clone();
    let mut out = model_json(&model);
    out.insert("parameter".into(), json!(param));
    let saved = model.regime();
    let mut regimes = Vec::new();
    let mut special = Vec::new();
    for (ri, b) in run.branches.iter().enumerate() {
        model.set_regime(&b.regime.discrete, &b.regime.constants);
        regimes.push(json!({ "regime": regime_json(&model, &b.regime), "run": run_to_json(&b.result.branches, &b.result.meta, &options, &so) }));
        for br in &b.result.branches {
            for x in &br.bifurcations {
                let y = model.full_state(&x.point.u, &x.point.lambda);
                let nf: Map<String, Value> = x.normal_form.iter().map(|(k, v)| (k.to_string(), num(v))).collect();
                special.push(json!({
                    "kind": x.kind.abbreviation(), "regime": ri, "branch": br.id, "parameter_value": num(x.point.lambda[active]),
                    "state": by_id(&ids, &y), "normal_form": Value::Object(nf), "classification": x.classification.as_str(), "detail": x.detail,
                }));
            }
        }
    }
    let mut crossings = Vec::new();
    for c in &run.crossings {
        model.set_regime(&run.branches[c.branch].regime.discrete, &run.branches[c.branch].regime.constants);
        let y = model.full_state(&c.u, &c.lambda);
        let after = match (&c.regime_after, &c.equilibrium_after) {
            (Some(r), Some(u)) => {
                model.set_regime(&r.discrete, &r.constants);
                by_id(&ids, &model.full_state(u, &c.lambda))
            }
            _ => Value::Null,
        };
        let cj = json!({
            "kind": "event", "event": c.event, "regime": c.branch, "becomes_true": c.becomes_true, "parameter_value": num(c.lambda[active]),
            "state": by_id(&ids, &y), "residual": num(c.residual),
            "regime_after": c.regime_after.as_ref().map(|r| regime_json(&model, r)), "jumped": c.jumped.as_ref().map(|j| by_id(&ids, j)),
            "equilibrium_after": after, "note": c.note,
        });
        special.push(cj.clone());
        crossings.push(cj);
    }
    model.set_regime(&saved.0, &saved.1);
    out.insert("regimes".into(), Value::Array(regimes));
    out.insert("crossings".into(), Value::Array(crossings));
    out.insert("special_points".into(), Value::Array(special));
    Ok(Value::Object(out).to_string())
}

/// A codimension-2 curve (`"curve": {"kind": "fold" | "hopf", "second": "id"}`): seeded from the first such point
/// on the equilibrium branch in `parameter`, continued in `parameter` and `second` (the range bounds `parameter`).
/// Models with events are refused here (the curve would need a regime per piece).
#[allow(clippy::too_many_arguments)]
fn curve_json(
    model: &CoreModel,
    layer: &EventLayer,
    req: &Value,
    c: &Value,
    param: &str,
    active: usize,
    lambda0: &[f64],
    u0: &[f64],
    direction: i32,
    options: &ContinuationOptions,
) -> Result<String, String> {
    if !layer.is_empty() {
        return Err("curve: models with events are not supported for codimension-2 curves".into());
    }
    let kind = match c.get("kind").and_then(Value::as_str) {
        Some("fold") => CurveKind::Fold,
        Some("hopf") => CurveKind::Hopf,
        other => return Err(format!("curve.kind: {other:?} (fold or hopf)")),
    };
    let second_id = c.get("second").and_then(Value::as_str).ok_or("curve.second (a parameter id) is required")?;
    let second = model.parameter_index(second_id).ok_or_else(|| format!("{second_id:?} is not a parameter"))?;
    let run = CurveRun {
        problem: model,
        model_name: model.model().id.clone(),
        model_source: "pkt-bif api".into(),
        lambda0: lambda0.to_vec(),
        active,
        second,
        u0: u0.to_vec(),
        direction,
        kind,
        switch: false,
        options: options.clone(),
    };
    let seed = run.find_seed().map_err(|e| e.detail)?;
    let result = run.run_from(&seed).map_err(|e| e.detail)?;
    let so = SerialiseOptions { include_spectrum: req.get("spectrum").and_then(Value::as_bool).unwrap_or(true), include_test_functions: false, indent: false };
    let ids = model.compiled().state_ids.clone();
    let mut out = model_json(model);
    out.insert("parameter".into(), json!(param));
    out.insert("second".into(), json!(second_id));
    out.insert("seed".into(), json!({ "kind": seed.kind.abbreviation(), "parameter_value": num(seed.point.lambda[active]) }));
    let mut special = Vec::new();
    for br in &result.branches {
        for x in &br.bifurcations {
            let y = model.full_state(&x.point.u, &x.point.lambda);
            let nf: Map<String, Value> = x.normal_form.iter().map(|(k, v)| (k.to_string(), num(v))).collect();
            special.push(json!({
                "kind": x.kind.abbreviation(), "branch": br.id, "parameter_value": num(x.point.lambda[active]), "second_value": num(x.point.lambda[second]),
                "state": by_id(&ids, &y), "normal_form": Value::Object(nf), "classification": x.classification.as_str(), "detail": x.detail,
            }));
        }
    }
    out.insert("curve".into(), run_to_json(&result.branches, &result.meta, options, &so));
    out.insert("special_points".into(), Value::Array(special));
    Ok(Value::Object(out).to_string())
}

/// A hybrid cycle through events from a JSON request: `{"start": [full state], "discrete": {"id": value},
/// "constants": {...}, "parameters": [...], "intervals": 20, "degree": 4, "sim_time": 200, "sim_step": 1e-3,
/// "continue": {"parameter": "id", "values": [...]}}` (all optional; the start defaults to the model's initial state
/// and regime). Response: the segments (regime, event, duration, start state), the period, the Floquet
/// multipliers, and per continued value the period.
pub fn hybrid_json(model_text: &str, request: &str) -> Result<String, String> {
    let req: Value = serde_json::from_str(request).map_err(|e| format!("request: {e}"))?;
    let model = load_model(model_text, model_options(&req)?)?;
    let layer = EventLayer::new(&model)?;
    if layer.is_empty() {
        return Err("the model has no events: use the periodic orbits of equilibrium runs instead".into());
    }
    let mut o = HybridOptions::default();
    let getf = |k: &str, d: f64| req.get(k).and_then(Value::as_f64).unwrap_or(d);
    o.intervals = req.get("intervals").and_then(Value::as_u64).map_or(o.intervals, |v| v as usize);
    o.degree = req.get("degree").and_then(Value::as_u64).map_or(o.degree, |v| v as usize);
    o.sim_time = getf("sim_time", o.sim_time);
    o.sim_step = getf("sim_step", o.sim_step);
    let lambda = model.parameter_values();
    let y0: Vec<f64> = match req.get("start").and_then(Value::as_array) {
        Some(a) => a.iter().map(|v| v.as_f64().ok_or("start: numbers")).collect::<Result<_, _>>()?,
        None => model.initial_full_state().to_vec(),
    };
    let (mut disc, _) = model.regime();
    if let Some(d) = req.get("discrete").and_then(Value::as_object) {
        for (k, v) in d {
            let i = model.discrete_ids().iter().position(|x| x == k).ok_or_else(|| format!("no discrete variable {k:?}"))?;
            disc[i] = v.as_f64().ok_or("discrete: numbers")?;
        }
    }
    let start = Regime { discrete: disc, constants: Vec::new() };
    let mut cyc = HybridCycle::from_simulation(&model, &layer, &model.reduce(&y0), &lambda, &start, &o)?;
    let mu = cyc.floquet(&model, &layer, &o)?;
    let ids = model.compiled().state_ids.clone();
    let segs: Vec<Value> = cyc
        .segments
        .iter()
        .map(|s| {
            model.set_regime(&s.regime.discrete, &s.regime.constants);
            json!({ "regime": regime_json(&model, &s.regime), "event": layer.events[s.event].id, "duration": num(s.duration), "start": by_id(&ids, &model.full_state(&s.nodes[0], &lambda)) })
        })
        .collect();
    model.set_regime(&start.discrete, &start.constants);
    let mut out = model_json(&model);
    out.insert("segments".into(), Value::Array(segs));
    out.insert("period".into(), num(cyc.period()));
    out.insert("residual".into(), num(cyc.residual));
    out.insert("multipliers".into(), Value::Array(mu.iter().map(|z| json!({ "re": num(z.re), "im": num(z.im) })).collect()));
    if let Some(c) = req.get("continue") {
        let p = c.get("parameter").and_then(Value::as_str).ok_or("continue.parameter")?;
        let k = model.parameter_index(p).ok_or_else(|| format!("{p:?} is not a parameter"))?;
        let values: Vec<f64> = c.get("values").and_then(Value::as_array).ok_or("continue.values")?.iter().filter_map(Value::as_f64).collect();
        let (cycles, err) = cyc.continue_in(&model, &layer, k, &values, &o);
        out.insert(
            "continued".into(),
            json!({ "parameter": p, "values": values[..cycles.len()].iter().map(|v| num(*v)).collect::<Vec<_>>(), "periods": cycles.iter().map(|c| num(c.period())).collect::<Vec<_>>(), "error": err }),
        );
    }
    Ok(Value::Object(out).to_string())
}
