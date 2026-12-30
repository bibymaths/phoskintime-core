//! Run simulation jobs from JSON (the G1 harness's interface until the Python bindings exist).
//!
//! Input (file or stdin): `{"model": <path of a core model>, "rtol": f, "atol": f, "lanes": 1|4|8|16|32,
//! "method": name (Method::from_name; default sdirk4), "controller": {"preset": "classic"|"diffrax"|"scipy",
//! "pcoeff", "icoeff", "dcoeff", "safety", "factormin", "factormax", "dtmax", "constant"} (all optional),
//! "step_control": "per_lane"|"shared" (default shared; StepControl::from_name),
//! "event_seed": an integer (SimOptions::event_seed; default none),
//! "rest_settle": "newton" (the one value and the default; RestSettle::from_name),
//! "cases": [{"name": s, "constants": {id: v}, "changes": [[t, {id: v}], ...], "times": [...],
//! "selections": [id, ...]}]}`. Cases with the same times, change times and selections share a batch of lanes;
//! a lane past the last case of a batch repeats the batch's first case and its result is dropped.
//! Output (stdout): `{"isa": s, "portable": b (portable kernels forced: `PKTCORE_PORTABLE=1`), "jit": b (native one-lane tapes), "method": s, "controller": s, "lanes": n, "rtol": f, "atol": f, "results": [{"name": s,
//! "ok": bool, "error": s|null, "values": [[...per selection] per time], "steps": n, "rejected": n}]}`.
use pktcore::rk::{Controller, Method};
use pktcore::steady::RestSettle;
use pktcore::{Compiled, SimOptions, StepControl};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

fn controller(v: &Value) -> Controller {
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

struct Case {
    name: String,
    constants: Vec<(usize, f64)>,
    changes: Vec<(f64, Vec<(usize, f64)>)>,
    times: Vec<f64>,
    sel: Vec<u32>,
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
            let ids: Vec<usize> = list.iter().map(|&(i, _)| i).collect();
            let vals = ids
                .iter()
                .enumerate()
                .map(|(j, &i)| (i, std::array::from_fn(|q| lane(q).changes[k].1[j].1)))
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
                // JSON has no infinity: "INF" and "-INF"; NaN is null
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

fn number(v: f64) -> Value {
    if v.is_infinite() {
        json!(if v > 0.0 { "INF" } else { "-INF" })
    } else {
        json!(v)
    }
}

/// `args[0]` the program name, `args[1]` the job file (stdin when absent).
pub fn main(args: Vec<String>) {
    let text = match args.get(1) {
        Some(p) => std::fs::read_to_string(p).expect("job file"),
        None => std::io::read_to_string(std::io::stdin()).expect("stdin"),
    };
    let job: Value = serde_json::from_str(&text).expect("job JSON");
    let model_path = job["model"].as_str().expect("model path");
    let model_text = std::fs::read_to_string(model_path).expect("model file");
    let lanes = job["lanes"].as_u64().unwrap_or(4) as usize;
    let method = match job["method"].as_str() {
        None => SimOptions::default().method,
        Some(n) => match Method::from_name(n) {
            Some(m) => m,
            None => {
                println!("{}", json!({"compile_error": format!("unknown method {n:?}")}));
                return;
            }
        },
    };
    let step_control = match job["step_control"].as_str() {
        None => StepControl::default(),
        Some(n) => match StepControl::from_name(n) {
            Some(s) => s,
            None => {
                println!("{}", json!({"compile_error": format!("unknown step_control {n:?}")}));
                return;
            }
        },
    };
    let rest_settle = match job["rest_settle"].as_str() {
        None => RestSettle::default(),
        Some(n) => match RestSettle::from_name(n) {
            Some(s) => s,
            None => {
                println!("{}", json!({"compile_error": format!("unknown rest_settle {n:?}")}));
                return;
            }
        },
    };
    let o = SimOptions {
        step_control,
        rest_settle,
        rtol: job["rtol"].as_f64().unwrap_or(SimOptions::default().rtol),
        atol: job["atol"].as_f64().unwrap_or(SimOptions::default().atol),
        method,
        controller: controller(&job["controller"]),
        event_seed: job["event_seed"].as_u64(),
        // the implicit stages' Newton test on the scaled correction (SimOptions' default when absent)
        newton_tol: job["newton_tol"].as_f64().unwrap_or(SimOptions::default().newton_tol),
        ..Default::default()
    };
    let c = match Compiled::from_json(&model_text) {
        Ok(c) => c,
        Err(e) => {
            println!("{}", json!({"compile_error": e.to_string()}));
            return;
        }
    };
    let cidx: BTreeMap<&str, usize> = c.const_ids.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
    let mut cases = Vec::new();
    let mut input_errors = Vec::new();
    for cj in job["cases"].as_array().expect("cases") {
        let name = cj["name"].as_str().unwrap_or("").to_string();
        let mut bad = None;
        let mut map = |m: &Map<String, Value>| -> Vec<(usize, f64)> {
            let mut v: Vec<(usize, f64)> = m
                .iter()
                .filter_map(|(k, x)| match cidx.get(k.as_str()) {
                    Some(&i) => Some((i, x.as_f64().unwrap_or(f64::NAN))),
                    None => {
                        bad = Some(format!("unknown constant '{k}'"));
                        None
                    }
                })
                .collect();
            v.sort_by_key(|p| p.0);
            v
        };
        let constants = cj["constants"].as_object().map(|m| map(m)).unwrap_or_default();
        let changes: Vec<(f64, Vec<(usize, f64)>)> = cj["changes"]
            .as_array()
            .map(|a| a.iter().map(|e| (e[0].as_f64().unwrap(), map(e[1].as_object().unwrap()))).collect())
            .unwrap_or_default();
        let times: Vec<f64> = cj["times"].as_array().unwrap().iter().map(|t| t.as_f64().unwrap()).collect();
        let mut sel = Vec::new();
        for s in cj["selections"].as_array().unwrap() {
            match c.reg_of(s.as_str().unwrap()) {
                Some(r) => sel.push(r),
                None => bad = Some(format!("unknown selection '{}'", s.as_str().unwrap())),
            }
        }
        match bad {
            Some(e) => input_errors.push(json!({"name": name, "ok": false, "error": e, "values": null})),
            None => cases.push(Case { name, constants, changes, times, sel }),
        }
    }
    // batches: same times, change schedule (times and ids) and selections
    let key = |c: &Case| {
        let ch: Vec<(u64, Vec<usize>)> = c.changes.iter().map(|(t, l)| (t.to_bits(), l.iter().map(|p| p.0).collect())).collect();
        (c.times.iter().map(|t| t.to_bits()).collect::<Vec<_>>(), ch, c.sel.clone())
    };
    let mut groups: BTreeMap<_, Vec<&Case>> = BTreeMap::new();
    for cs in &cases {
        groups.entry(key(cs)).or_default().push(cs);
    }
    let mut results = input_errors;
    for (_, g) in groups {
        for b in g.chunks(lanes) {
            results.extend(match lanes {
                1 => run_batch::<1>(&c, b, &o),
                2 => run_batch::<2>(&c, b, &o),
                4 => run_batch::<4>(&c, b, &o),
                8 => run_batch::<8>(&c, b, &o),
                16 => run_batch::<16>(&c, b, &o),
                32 => run_batch::<32>(&c, b, &o),
                _ => panic!("lanes must be 1, 2, 4, 8, 16 or 32"),
            });
        }
    }
    println!(
        "{}",
        json!({"isa": pktcore::lanes::isa_name(lanes), "portable": pktcore::lanes::portable_forced(), "jit": pktcore::jit::enabled(), "lanes": lanes, "rtol": o.rtol, "atol": o.atol,
               "method": o.method.name(), "controller": format!("{:?}", o.controller), "step_control": o.step_control.name(), "rest_settle": o.rest_settle.name(),
               "core_version": pktcore::VERSION, "results": results})
    );
}
