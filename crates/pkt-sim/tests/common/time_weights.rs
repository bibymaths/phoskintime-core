//! An invented model with time-resolved network weights (issue #12), shared by the pkt-sim and pkt-fit tests:
//! site inflows S_i = Σ_k w_ik(t) c_k u_k(t) and a TF input α(t) β(t), each weight a `piecewise` of
//! τ = ln(1 + t/min) that is linear between its knots and holds the end values.
use serde_json::{json, Value};

pub const WEIGHT_KNOTS: [f64; 6] = [0.0, 1.0, 4.0, 8.0, 15.0, 30.0];
/// drive knots that share only the ends with the weight knots
pub const OTHER_KNOTS: [f64; 6] = [0.0, 2.5, 6.0, 12.0, 20.0, 30.0];

pub const WEIGHTS: [&str; 5] = ["w11", "w12", "w21", "alpha", "beta"];
const VARYING: [[f64; 6]; 5] = [
    [0.7, 0.9, 0.4, 0.2, 0.55, 0.6],
    [0.3, 0.1, 0.6, 0.8, 0.45, 0.4],
    [1.0, 0.8, 0.8, 0.3, 0.2, 0.5],
    [0.5, 0.65, 0.3, 0.7, 0.9, 0.4],
    // β changes sign: an activator that becomes a repressor
    [0.8, 0.4, -0.2, -0.6, 0.1, 0.3],
];
/// the static weights: each one's value at every knot
pub const STATIC: [f64; 5] = [0.7, 0.3, 0.9, 0.55, -0.35];

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Weights {
    /// piecewise in τ with different knot values
    Varying,
    /// piecewise in τ with all knot values equal
    Flat,
    /// model constants
    Constant,
}

pub fn tau(t: f64) -> f64 {
    libm::log(1.0 + t / 1.0)
}

/// `piecewise`: the first value before the first knot, linear between knots (in `x`), the last value after.
fn linear(x: &str, knots: &[f64], v: &[f64]) -> Value {
    let mut a = vec![json!("piecewise"), json!(v[0]), json!(["lt", x, knots[0]])];
    for i in 0..knots.len() - 1 {
        let s = json!(["/", ["-", x, knots[i]], ["-", knots[i + 1], knots[i]]]);
        a.push(json!(["+", v[i], ["*", ["-", v[i + 1], v[i]], s]]));
        a.push(json!(["lt", x, knots[i + 1]]));
    }
    a.push(json!(v[v.len() - 1]));
    Value::Array(a)
}

/// The model; `drive_knots` are those of the two kinase drives (linear in time). `breakpoints` as given.
pub fn model(weights: Weights, drive_knots: &[f64; 6], breakpoints: &[f64]) -> Value {
    let tau_knots: Vec<f64> = WEIGHT_KNOTS.iter().map(|&t| tau(t)).collect();
    let mut constants: Vec<Value> = [("c1", 0.8), ("c2", 1.3), ("kd", 0.5), ("ks", 0.7), ("kdr", 0.4), ("kr", 0.3)]
        .iter()
        .map(|&(id, v)| json!({"id": id, "value": v}))
        .collect();
    let mut assignments = vec![
        json!({"target": "tau", "math": ["ln", ["+", 1.0, ["/", "time", 1.0]]]}),
        json!({"target": "u1", "math": linear("time", drive_knots, &[1.0, 2.2, 1.6, 1.1, 0.9, 1.2])}),
        json!({"target": "u2", "math": linear("time", drive_knots, &[1.0, 0.4, 0.7, 1.5, 1.3, 0.8])}),
    ];
    for (k, name) in WEIGHTS.iter().enumerate() {
        match weights {
            Weights::Varying => assignments.push(json!({"target": name, "math": linear("tau", &tau_knots, &VARYING[k])})),
            Weights::Flat => assignments.push(json!({"target": name, "math": linear("tau", &tau_knots, &[STATIC[k]; 6])})),
            Weights::Constant => constants.push(json!({"id": name, "value": STATIC[k]})),
        }
    }
    assignments.push(json!({"target": "S1", "math": ["+", ["*", "w11", "c1", "u1"], ["*", "w12", "c2", "u2"]]}));
    assignments.push(json!({"target": "S2", "math": ["*", "w21", "c1", "u1"]}));
    let r = |id: &str, rate: Value, st: Value| json!({"id": id, "rate": rate, "stoichiometry": st});
    let observable = |id: &str, state: &str| {
        json!({"id": id, "math": state, "transformation": "lin", "noise": 0.05, "distribution": "normal"})
    };
    json!({"format": "phoskintime-core-model/1", "id": "w", "source": {"sbml_sha256": "0"},
        "constants": constants, "discrete": [],
        "states": [{"id": "PA", "initial": 1.0}, {"id": "PS1", "initial": 0.1}, {"id": "PS2", "initial": 0.2},
                   {"id": "RB", "initial": 0.5}, {"id": "PB", "initial": 0.3}],
        "assignments": assignments,
        "initial_assignments": [],
        "reactions": [
            r("r1", json!(["*", "S1", "PA"]), json!([["PA", -1], ["PS1", 1]])),
            r("r2", json!(["*", "S2", "PA"]), json!([["PA", -1], ["PS2", 1]])),
            r("r3", json!(["*", "kd", "PS1"]), json!([["PS1", -1], ["PA", 1]])),
            r("r4", json!(["*", "kd", "PS2"]), json!([["PS2", -1], ["PA", 1]])),
            r("r5", json!(["*", "ks", ["exp", ["*", "alpha", "beta", "PS1"]]]), json!([["RB", 1]])),
            r("r6", json!(["*", "kdr", "RB"]), json!([["RB", -1]])),
            r("r7", json!(["*", "kr", "RB"]), json!([["PB", 1]])),
            r("r8", json!(["*", "kdr", "PB"]), json!([["PB", -1]]))],
        "rate_rules": [], "events": [],
        "observables": [observable("o1", "PS1"), observable("o2", "PS2"), observable("o3", "RB"), observable("o4", "PB")],
        "breakpoints": breakpoints})
}

/// The knots of both kinds, sorted, each once.
pub fn union_knots(drive_knots: &[f64; 6]) -> Vec<f64> {
    let mut v: Vec<f64> = drive_knots.iter().chain(&WEIGHT_KNOTS).copied().collect();
    v.sort_by(f64::total_cmp);
    v.dedup();
    v
}
