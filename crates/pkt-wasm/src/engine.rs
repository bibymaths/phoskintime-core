//! Requests and results. A request is the job format of `pktcore-run` (`crates/pkt-cli/src/run_cmd.rs`) without
//! `model`, and the cases are batched into lanes the same way, so that the two can be compared value for value:
//!
//! `{"rtol": f, "atol": f, "lanes": 1|2|4|8|16|32, "method": name, "controller": {"preset":
//! "classic"|"diffrax"|"scipy", "pcoeff", "icoeff", "dcoeff", "safety", "factormin", "factormax", "dtmax",
//! "constant"}, "step_control": "per_lane"|"shared", "cases": [{"name": s, "constants": {id: v}, "changes": [[t, {id: v}], ...], "times": [...],
//! "selections": [id, ...]}]}`
//!
//! `"portable": true|false` (optional) forces the portable tape kernels on or off for this and later requests (the
//! kernels' process-wide switch, `pkt_kernels::lanes::force_portable`; for measuring a SIMD kernel against the
//! portable one at the same width; left out, the switch stays as it is, which by default is the automatic choice).
//!
//! Everything but `cases`, and in a case `times` and `selections`, is optional. `lanes` defaults to 2 (the width of
//! the simd128 kernels), `method`, `rtol` and `atol` to the core's (`SimOptions::default()`). Cases with the same times, change
//! times and selections share a batch of lanes (a batch of constant sets); a lane past the last case of a batch
//! repeats the batch's first case and its result is dropped.

use pkt_sim::rk::{Controller, Method};
use pkt_sim::solver::{Compiled, SimOptions, StepControl};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

/// A compiled model.
pub struct Engine {
    pub(crate) model: Compiled,
}

struct Case {
    name: String,
    constants: Vec<(usize, f64)>,
    changes: Vec<(f64, Vec<(usize, f64)>)>,
    times: Vec<f64>,
    sel: Vec<u32>,
}

impl Engine {
    /// Compile a `phoskintime-core-model/1` document.
    pub fn new(model_json: &str) -> Result<Engine, String> {
        Compiled::from_json(model_json).map(|model| Engine { model }).map_err(|e| e.to_string())
    }

    /// `{"states": [...], "constants": [...], "assignments": [...], "reactions": [...], "discrete": [...]}`: the
    /// ids a selection (all of them) or a constants override (`constants`) can name.
    pub fn ids(&self) -> String {
        let m = &self.model;
        json!({"states": m.state_ids, "constants": m.const_ids, "assignments": m.assign_ids,
               "reactions": m.reaction_ids, "discrete": m.discrete_ids})
        .to_string()
    }

    /// Run the cases of a request (the module's format). The result: `{"isa", "portable", "method", "controller",
    /// "lanes", "rtol", "atol", "core_version", "results": [{"name", "ok", "error", "values": [[per selection] per
    /// time], "steps", "rejected", "steady_max_abs_rate", "steady_rounding_floor"}]}`; a value that is not finite
    /// is null. A case with an unknown id or a failed solve is a result with `ok` false; Err: the request itself is
    /// malformed.
    pub fn simulate(&self, request_json: &str) -> Result<String, String> {
        let req: Value = serde_json::from_str(request_json).map_err(|e| format!("request JSON: {e}"))?;
        let lanes = match req.get("lanes") {
            None | Some(Value::Null) => 2,
            Some(v) => v.as_u64().ok_or("lanes must be 1, 2, 4, 8, 16 or 32")?,
        };
        let run: fn(&Compiled, &[&Case], &SimOptions) -> Vec<Value> = match lanes {
            1 => run_batch::<1>,
            2 => run_batch::<2>,
            4 => run_batch::<4>,
            8 => run_batch::<8>,
            16 => run_batch::<16>,
            32 => run_batch::<32>,
            _ => return Err("lanes must be 1, 2, 4, 8, 16 or 32".into()),
        };
        let lanes = lanes as usize;
        match req.get("portable") {
            None | Some(Value::Null) => {}
            Some(v) => pkt_kernels::lanes::force_portable(v.as_bool().ok_or("portable must be true or false")?),
        }
        let method = match req["method"].as_str() {
            None => SimOptions::default().method,
            Some(n) => Method::from_name(n).ok_or_else(|| format!("unknown method {n:?}"))?,
        };
        let o = SimOptions {
            rtol: req["rtol"].as_f64().unwrap_or(SimOptions::default().rtol),
            atol: req["atol"].as_f64().unwrap_or(SimOptions::default().atol),
            method,
            controller: controller(&req["controller"]),
            step_control: match req["step_control"].as_str() {
                None => SimOptions::default().step_control,
                Some(n) => StepControl::from_name(n).ok_or_else(|| format!("unknown step control {n:?}"))?,
            },
            ..Default::default()
        };
        let cidx: BTreeMap<&str, usize> = self.model.const_ids.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
        let mut cases = Vec::new();
        let mut results = Vec::new();
        for cj in req["cases"].as_array().ok_or("cases must be an array")? {
            let name = cj["name"].as_str().unwrap_or("").to_string();
            match self.case(&cidx, &name, cj)? {
                Ok(c) => cases.push(c),
                Err(e) => results.push(json!({"name": name, "ok": false, "error": e, "values": null})),
            }
        }
        // batches: same times, change schedule (times and ids) and selections
        let key = |c: &Case| {
            let ch: Vec<(u64, Vec<usize>)> =
                c.changes.iter().map(|(t, l)| (t.to_bits(), l.iter().map(|p| p.0).collect())).collect();
            (c.times.iter().map(|t| t.to_bits()).collect::<Vec<_>>(), ch, c.sel.clone())
        };
        let mut groups: BTreeMap<_, Vec<&Case>> = BTreeMap::new();
        for c in &cases {
            groups.entry(key(c)).or_default().push(c);
        }
        for (_, g) in groups {
            for b in g.chunks(lanes) {
                results.extend(run(&self.model, b, &o));
            }
        }
        Ok(json!({"isa": pkt_kernels::lanes::isa_name(lanes), "portable": pkt_kernels::lanes::portable_forced(),
                  "lanes": lanes, "rtol": o.rtol, "atol": o.atol, "method": o.method.name(),
                  "controller": format!("{:?}", o.controller), "core_version": env!("CARGO_PKG_VERSION"),
                  "results": results})
        .to_string())
    }

    /// Outer Err: the case is malformed; inner Err: it names an unknown constant or selection.
    fn case(&self, cidx: &BTreeMap<&str, usize>, name: &str, cj: &Value) -> Result<Result<Case, String>, String> {
        let bad_input = |what: &str| format!("case {name:?}: {what}");
        let mut unknown = None;
        let mut map = |m: &Map<String, Value>| -> Vec<(usize, f64)> {
            let mut v: Vec<(usize, f64)> = m
                .iter()
                .filter_map(|(k, x)| match cidx.get(k.as_str()) {
                    Some(&i) => Some((i, x.as_f64().unwrap_or(f64::NAN))),
                    None => {
                        unknown = Some(format!("unknown constant '{k}'"));
                        None
                    }
                })
                .collect();
            v.sort_by_key(|p| p.0);
            v
        };
        let constants = cj["constants"].as_object().map(&mut map).unwrap_or_default();
        let mut changes = Vec::new();
        for e in cj["changes"].as_array().map(Vec::as_slice).unwrap_or_default() {
            let t = e[0].as_f64().ok_or_else(|| bad_input("a change is [time, {id: value}]"))?;
            let m = e[1].as_object().ok_or_else(|| bad_input("a change is [time, {id: value}]"))?;
            changes.push((t, map(m)));
        }
        let times = cj["times"]
            .as_array()
            .and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<f64>>>())
            .ok_or_else(|| bad_input("times must be an array of numbers"))?;
        let mut sel = Vec::new();
        for s in cj["selections"].as_array().ok_or_else(|| bad_input("selections must be an array of ids"))? {
            let s = s.as_str().ok_or_else(|| bad_input("selections must be an array of ids"))?;
            match self.model.reg_of(s) {
                Some(r) => sel.push(r),
                None => unknown = Some(format!("unknown selection '{s}'")),
            }
        }
        Ok(match unknown {
            Some(e) => Err(e),
            None => Ok(Case { name: name.to_string(), constants, changes, times, sel }),
        })
    }
}

pub(crate) fn controller(v: &Value) -> Controller {
    let mut c = match v["preset"].as_str() {
        Some("diffrax") => Controller::pid(0.0, 1.0, 0.0),
        Some("scipy") => Controller::scipy(),
        _ => Controller::default(),
    };
    let f = |k: &str, d: f64| v[k].as_f64().unwrap_or(d);
    c.pcoeff = f("pcoeff", c.pcoeff);
    c.icoeff = f("icoeff", c.icoeff);
    c.dcoeff = f("dcoeff", c.dcoeff);
    c.safety = f("safety", c.safety);
    c.factormin = f("factormin", c.factormin);
    c.factormax = f("factormax", c.factormax);
    c.dtmax = v["dtmax"].as_f64().or(c.dtmax);
    c.constant = v["constant"].as_f64().or(c.constant);
    c
}

fn run_batch<const W: usize>(c: &Compiled, cases: &[&Case], o: &SimOptions) -> Vec<Value> {
    let n = cases.len();
    let lane = |q: usize| cases[if q < n { q } else { 0 }];
    let mut consts: Vec<[f64; W]> = c.const_default.iter().map(|&v| [v; W]).collect();
    for q in 0..W {
        for &(i, v) in &lane(q).constants {
            consts[i][q] = v;
        }
    }
    let first = cases[0];
    let changes: Vec<(f64, Vec<(usize, [f64; W])>)> = first
        .changes
        .iter()
        .enumerate()
        .map(|(k, (t, list))| {
            let vals = list
                .iter()
                .enumerate()
                .map(|(j, &(i, _))| (i, std::array::from_fn(|q| lane(q).changes[k].1[j].1)))
                .collect();
            (*t, vals)
        })
        .collect();
    match c.simulate_changes::<W>(Some(&consts), &changes, &first.times, &first.sel, o) {
        Ok(r) => (0..n)
            .map(|q| {
                if let Some(e) = &r.lane_errors[q] {
                    return json!({"name": cases[q].name, "ok": false, "error": e, "values": null});
                }
                // JSON has no infinity: "INF" and "-INF"; NaN is null (as `pktcore-run`)
                let number = |v: f64| if v.is_infinite() { json!(if v > 0.0 { "INF" } else { "-INF" }) } else { json!(v) };
                let values: Vec<Vec<Value>> = r.values.iter().map(|row| row.iter().map(|v| number(v[q])).collect()).collect();
                json!({"name": cases[q].name, "ok": true, "error": null, "values": values, "steps": r.steps,
                       "rejected": r.rejected,
                       "steady_max_abs_rate": r.steady.as_ref().map(|s| s.max_abs_rate[q]),
                       "steady_rounding_floor": r.steady.as_ref().map(|s| s.rounding_floor[q])})
            })
            .collect(),
        Err(e) => (0..n)
            .map(|q| json!({"name": cases[q].name, "ok": false, "error": e.to_string(), "values": null}))
            .collect(),
    }
}
