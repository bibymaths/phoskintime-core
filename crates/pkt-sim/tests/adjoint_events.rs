//! Adjoint gradients of models with events (ACCEPTANCE.md, "Adjoint gradients with events"): against Richardson
//! central differences and, where forward sensitivities accept the model, against them. Invented models.
use pkt_sim::adjoint::{Adjoint, Checkpoint};
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

struct Case {
    name: &'static str,
    constants: &'static [(&'static str, f64)],
    discrete: &'static [(&'static str, f64)],
    states: &'static str,
    reactions: &'static str,
    events: Vec<String>,
    selections: &'static [&'static str],
    /// forward sensitivities accept it (time events whose times do not depend on a parameter)
    forward: bool,
}

/// `extra`: more JSON members of the event (priority, delay, flags).
fn event(id: &str, trigger: &str, extra: &str, assignments: &[(&str, &str)]) -> String {
    let a: Vec<String> = assignments.iter().map(|(t, m)| format!(r#"{{"target":"{t}","math":{m}}}"#)).collect();
    let mut s = format!(r#"{{"id":"{id}","trigger":{trigger},"initial_value":true,"assignments":[{}]"#, a.join(","));
    if !extra.contains("\"persistent\"") {
        s.push_str(r#","persistent":true"#);
    }
    if !extra.contains("\"use_values_from_trigger_time\"") {
        s.push_str(r#","use_values_from_trigger_time":true"#);
    }
    if !extra.is_empty() {
        s.push(',');
        s.push_str(extra);
    }
    s.push('}');
    s
}

fn build(case: &Case) -> Compiled {
    let list = |v: &[(&str, f64)]| {
        v.iter().map(|(k, x)| format!(r#"{{"id":"{k}","value":{x}}}"#)).collect::<Vec<_>>().join(",")
    };
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"e","source":{{"sbml_sha256":"0"}},
        "constants":[{}],"discrete":[{}],"states":[{}],"assignments":[],"initial_assignments":[],
        "reactions":[{}],"rate_rules":[],"events":[{}],"observables":[],"breakpoints":[]}}"#,
        list(case.constants),
        list(case.discrete),
        case.states,
        case.reactions,
        case.events.join(",")
    ))
    .unwrap()
}

/// A -> B -> nothing
const AB: &str = r#"{"id":"A","initial":2.0},{"id":"B","initial":0.3}"#;
const CHAIN: &str = r#"{"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]},
    {"id":"r2","rate":["*","k2","B","B"],"stoichiometry":[["B",-1]]}"#;

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "fixed_time_state_jumps",
            constants: &[("k1", 0.7), ("k2", 0.4), ("dose", 1.1), ("frac", 0.6)],
            discrete: &[],
            states: AB,
            reactions: CHAIN,
            events: vec![
                event("d", r#"["geq","time",1.3]"#, "", &[("A", r#"["+","A","dose"]"#)]),
                event("w", r#"["geq","time",3.1]"#, "", &[("B", r#"["+",["*","B","frac"],["*","dose","A",0.2]]"#)]),
                // at t0: acts on the initial state
                event("s", r#"["geq","time",0.0]"#, r#""persistent":true"#, &[("B", r#"["*","B","dose"]"#)])
                    .replace("\"initial_value\":true", "\"initial_value\":false"),
            ],
            selections: &["A", "B"],
            forward: true,
        },
        Case {
            name: "fixed_time_discrete_switch",
            constants: &[("k1", 0.7), ("k2", 0.4), ("amp", 1.4), ("half", 0.5)],
            discrete: &[("u", 0.2)],
            states: AB,
            reactions: r#"{"id":"in","rate":["*","u","k1"],"stoichiometry":[["A",1]]},
                {"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]},
                {"id":"r2","rate":["*","k2","u","B"],"stoichiometry":[["B",-1]]}"#,
            events: vec![
                event("on", r#"["geq","time",1.5]"#, "", &[("u", r#"["*","amp",["+",1,"B"]]"#)]),
                event("dn", r#"["geq","time",3.3]"#, "", &[("u", r#"["*","u","half"]"#)]),
            ],
            selections: &["A", "B", "u"],
            forward: true,
        },
        Case {
            name: "parameter_dependent_times",
            constants: &[("k1", 0.7), ("k2", 0.4), ("T1", 1.3), ("T2", 1.45), ("fr", 0.4), ("q", 1.7)],
            discrete: &[("u", 0.2), ("seen", 0.0)],
            states: AB,
            reactions: r#"{"id":"in","rate":"u","stoichiometry":[["A",1]]},
                {"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]},
                {"id":"r2","rate":["*","k2","B",["+",1,["sin","time"]]],"stoichiometry":[["B",-1]]}"#,
            events: vec![
                // the values read the time and the states, so the jump's time enters them too
                event("cut", r#"["geq","time","T1"]"#, "", &[("A", r#"["*","A","fr","time"]"#), ("seen", r#"["*","time","B"]"#)]),
                event("on", r#"["geq","time",["+","T1","T2"]]"#, "", &[("u", r#"["*","q","seen"]"#)]),
            ],
            selections: &["A", "B", "u", "seen"],
            forward: false,
        },
        Case {
            name: "state_event_repeated",
            constants: &[("k1", 0.9), ("k2", 0.4), ("thr", 0.8), ("slope", 0.05), ("dose", 0.9)],
            discrete: &[("n", 0.0), ("last", 0.0)],
            states: AB,
            reactions: r#"{"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]},
                {"id":"r2","rate":["*","k2","B",["+",0.2,["*",0.1,"last"]]],"stoichiometry":[["B",-1]]}"#,
            // the threshold moves with time and parameters
            events: vec![event(
                "e",
                r#"["lt","A",["+","thr",["*","slope","time"]]]"#,
                "",
                &[("A", r#"["+","A","dose",["*",0.1,"B"]]"#), ("n", r#"["+","n",1]"#), ("last", r#""time""#)],
            )],
            selections: &["A", "B", "n", "last"],
            forward: false,
        },
        Case {
            name: "state_event_hysteresis_switch",
            constants: &[("kp", 2.0), ("kd", 0.8), ("hi", 1.5), ("lo", 0.7), ("gain", 1.0)],
            discrete: &[("on", 1.0)],
            states: r#"{"id":"X","initial":0.2},{"id":"Y","initial":0.1}"#,
            reactions: r#"{"id":"p","rate":["*","kp","on"],"stoichiometry":[["X",1]]},
                {"id":"d","rate":["*","kd","X"],"stoichiometry":[["X",-1]]},
                {"id":"q","rate":["*",0.5,"X","on"],"stoichiometry":[["Y",1]]},
                {"id":"e","rate":["*","kd","Y"],"stoichiometry":[["Y",-1]]}"#,
            events: vec![
                event("off", r#"["gt","X","hi"]"#, "", &[("on", "0.0")]),
                event("on", r#"["lt","X","lo"]"#, "", &[("on", r#""gain""#)]),
            ],
            selections: &["X", "Y", "on"],
            forward: false,
        },
        Case {
            name: "priorities_and_cascade",
            constants: &[("k1", 0.9), ("k2", 0.4), ("half", 1.0), ("dose", 1.2), ("c", 0.3)],
            discrete: &[("z", 0.0), ("y", 0.1)],
            states: AB,
            reactions: r#"{"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]},
                {"id":"r2","rate":["*","k2","B","y"],"stoichiometry":[["B",-1]]}"#,
            events: vec![
                // runs second: reads what `first` wrote
                event(
                    "second",
                    r#"["lt","A","half"]"#,
                    r#""priority":1,"use_values_from_trigger_time":false"#,
                    &[("y", r#"["*","z","A","c"]"#)],
                ),
                event("first", r#"["lt","A","half"]"#, r#""priority":5"#, &[("z", r#"["+","z",1]"#), ("A", r#"["+","A","dose"]"#)]),
                // made true by `first`'s assignment: a cascade at the same instant
                event("third", r#"["gt","z",0.5]"#, "", &[("B", r#"["+","B",["*","c","A"]]"#)]),
            ],
            selections: &["A", "B", "z", "y"],
            forward: false,
        },
    ]
}

fn times() -> Vec<f64> {
    vec![0.0, 0.7, 1.9, 2.4, 3.7, 4.9, 6.0]
}

/// L = sum w (out - d)^2 / 2 with invented data
fn loss<const W: usize>(v: &[Vec<[f64; W]>]) -> ([f64; W], Vec<Vec<[f64; W]>>) {
    let mut l = [0.0; W];
    let mut g = vec![];
    for (i, row) in v.iter().enumerate() {
        let mut gr = vec![];
        for (j, x) in row.iter().enumerate() {
            let d = 0.3 + 0.1 * i as f64 - 0.05 * j as f64;
            let wj = 1.0 + 0.3 * j as f64;
            let mut gq = [0.0; W];
            for q in 0..W {
                l[q] += 0.5 * wj * (x[q] - d) * (x[q] - d);
                gq[q] = wj * (x[q] - d);
            }
            gr.push(gq);
        }
        g.push(gr);
    }
    (l, g)
}

fn options(method: Method, rtol: f64, atol: f64) -> SimOptions {
    SimOptions { method, rtol, atol, ..Default::default() }
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn diff(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

/// The gate's finite-difference reference.
fn richardson(c: &Compiled, p: &[f64], sel: &[u32]) -> Vec<f64> {
    let o = options(Method::KenCarp5, 1e-13, 1e-15);
    let at = |i: usize, x: f64| {
        let mut q: Vec<[f64; 1]> = p.iter().map(|&v| [v]).collect();
        q[i] = [x];
        loss::<1>(&c.simulate::<1>(Some(&q), &times(), sel, &o).unwrap().values).0[0]
    };
    // D(h) of every parameter: one column, halved together
    let d = |h: &[f64]| -> Vec<f64> { (0..p.len()).map(|i| (at(i, p[i] + h[i]) - at(i, p[i] - h[i])) / (2.0 * h[i])).collect() };
    let mut h: Vec<f64> = p.iter().map(|v| 1e-3 * v.abs().max(1e-3)).collect();
    let mut coarse = d(&h);
    let mut last: Option<Vec<f64>> = None;
    let mut best = (f64::INFINITY, vec![]);
    for _ in 0..=20 {
        h.iter_mut().for_each(|x| *x *= 0.5);
        let fine = d(&h);
        let r: Vec<f64> = fine.iter().zip(&coarse).map(|(f, c)| (4.0 * f - c) / 3.0).collect();
        if let Some(l) = &last {
            let change = norm(&diff(&r, l)) / norm(&r).max(1e-12);
            if change < best.0 {
                best = (change, r.clone());
            }
            if change <= 1e-7 {
                return r;
            }
        }
        last = Some(r);
        coarse = fine;
    }
    assert!(best.0 <= 1e-6, "finite differences do not converge: {}", best.0);
    best.1
}

fn forward(c: &Compiled, p: &[f64], sel: &[u32]) -> Vec<f64> {
    let which: Vec<usize> = (0..p.len()).collect();
    let o = options(Method::KenCarp5, 1e-11, 1e-13);
    let (values, d) = c.jacobian_lanes::<4>(p, &which, &times(), sel, &o).unwrap();
    let values: Vec<Vec<[f64; 1]>> = values.iter().map(|r| r.iter().map(|&v| [v]).collect()).collect();
    let seeds = loss::<1>(&values).1;
    (0..p.len())
        .map(|k| seeds.iter().zip(&d).map(|(s, row)| s.iter().zip(row).map(|(s, c)| s[0] * c[k]).sum::<f64>()).sum())
        .collect()
}

const ADJOINTS: [(&str, Adjoint); 5] = [
    ("discrete_all", Adjoint::Discrete(Checkpoint::All)),
    ("discrete_every", Adjoint::Discrete(Checkpoint::Every(7))),
    ("discrete_bisection", Adjoint::Discrete(Checkpoint::Bisection)),
    ("interpolated", Adjoint::Interpolated),
    ("backsolve", Adjoint::Backsolve),
];

fn gradient(c: &Compiled, p: &[f64], sel: &[u32], m: Method, a: Adjoint) -> Result<Vec<f64>, String> {
    let q: Vec<[f64; 1]> = p.iter().map(|&v| [v]).collect();
    c.gradient::<1>(Some(&q), &times(), sel, &options(m, 1e-11, 1e-13), a, &loss::<1>)
        .map(|g| g.grad.iter().map(|v| v[0]).collect())
        .map_err(|e| e.to_string())
}

fn parts(case: &Case) -> (Compiled, Vec<f64>, Vec<u32>) {
    let c = build(case);
    let p = case.constants.iter().map(|&(_, v)| v).collect();
    let sel = case.selections.iter().map(|s| c.reg_of(s).unwrap()).collect();
    (c, p, sel)
}

#[test]
fn gate() {
    let mut rows = vec![];
    let mut pass = true;
    for case in cases() {
        let (c, p, sel) = parts(&case);
        let fd = richardson(&c, &p, &sel);
        assert!(norm(&fd) > 1e-3, "{}: a gradient that says nothing", case.name);
        let fwd = case.forward.then(|| forward(&c, &p, &sel));
        for (name, a) in ADJOINTS {
            let (err_fd, err_fwd, failure) = match gradient(&c, &p, &sel, Method::KenCarp5, a) {
                Ok(g) => {
                    let err = |r: &[f64]| norm(&diff(&g, r)) / norm(r).max(1e-12);
                    (Some(err(&fd)), fwd.as_deref().map(err), None)
                }
                Err(e) => (None, None, Some(e)),
            };
            let ok = failure.is_none() && err_fd.is_some_and(|e| e <= 1e-5) && err_fwd.is_none_or(|e| e <= 1e-5);
            pass &= ok;
            let num = |v: Option<f64>| v.map_or("null".into(), |x| format!("{x:.3e}"));
            let row = format!(
                r#"    {{"case":"{}","adjoint":"{name}","rel_fd":{},"rel_forward":{},"error":{},"pass":{ok}}}"#,
                case.name,
                num(err_fd),
                num(err_fwd),
                failure.as_ref().map_or("null".into(), |e| format!("\"{}\"", e.replace('"', "'")))
            );
            println!("{row}");
            rows.push(row);
        }
    }
    if let Ok(out) = std::env::var("PKT_GATE_OUT") {
        let text = format!(
            "{{\n  \"gate\": \"adjoint_events\",\n  \"bound\": 1e-5,\n  \"pass\": {pass},\n  \"rows\": [\n{}\n  ]\n}}\n",
            rows.join(",\n")
        );
        std::fs::write(out, text).unwrap();
    }
    assert!(pass, "see the rows above");
}

/// The other Runge-Kutta methods, and BDF forward with the interpolated adjoint.
#[test]
fn other_forward_methods() {
    for case in cases() {
        let (c, p, sel) = parts(&case);
        let want = gradient(&c, &p, &sel, Method::KenCarp5, Adjoint::Discrete(Checkpoint::All)).unwrap();
        let mut runs = vec![(Method::Tsit5, Adjoint::Discrete(Checkpoint::All)), (Method::Sdirk4, Adjoint::Discrete(Checkpoint::All))];
        // priorities are refused with BDF
        if case.name != "priorities_and_cascade" {
            runs.push((Method::Bdf, Adjoint::Interpolated));
        }
        for (m, a) in runs {
            let g = gradient(&c, &p, &sel, m, a).unwrap();
            let e = norm(&diff(&g, &want)) / norm(&want);
            assert!(e <= 1e-5, "{} {}: {e:.2e}", case.name, m.name());
        }
    }
}

/// A batch: lanes whose events come at different times, each as its set alone.
#[test]
fn lanes_against_sets_alone() {
    const SCALE: [f64; 4] = [1.0, 0.9, 1.07, 1.15];
    for case in cases() {
        let (c, p, sel) = parts(&case);
        let q: Vec<[f64; 4]> = p.iter().map(|&v| std::array::from_fn(|k| v * SCALE[k])).collect();
        for (name, a) in ADJOINTS {
            let g = c.gradient::<4>(Some(&q), &times(), &sel, &options(Method::KenCarp5, 1e-11, 1e-13), a, &loss::<4>).unwrap();
            for k in 0..4 {
                let one: Vec<f64> = q.iter().map(|v| v[k]).collect();
                let alone = gradient(&c, &one, &sel, Method::KenCarp5, a).unwrap();
                let batch: Vec<f64> = g.grad.iter().map(|v| v[k]).collect();
                let e = norm(&diff(&batch, &alone)) / norm(&alone);
                assert!(e <= 1e-5, "{} {name} lane {k}: {e:.2e}", case.name);
            }
        }
    }
}

#[test]
fn what_is_refused() {
    let refused = |events: Vec<String>, discrete: &'static [(&'static str, f64)], words: &str| {
        let case = Case {
            name: "r",
            constants: &[("k1", 0.7), ("k2", 0.4), ("T1", 1.0), ("T2", 1.0)],
            discrete,
            states: AB,
            reactions: CHAIN,
            events,
            selections: &["A"],
            forward: false,
        };
        let (c, p, sel) = parts(&case);
        let e = gradient(&c, &p, &sel, Method::KenCarp5, Adjoint::Discrete(Checkpoint::All)).unwrap_err();
        assert!(e.contains(words), "{words}: {e}");
    };
    let jump: &[(&str, &str)] = &[("A", r#"["+","A",1]"#)];
    refused(vec![event("e", r#"["lt","A",1.0]"#, r#""delay":0.5"#, jump)], &[], "delay");
    refused(vec![event("e", r#"["and",["lt","A",1.0],["gt","B",0.0]]"#, "", jump)], &[], "not one comparison");
    refused(vec![event("e", r#"["geq","time",1.0]"#, "", &[("k1", "1.0")])], &[], "assigns a constant");
    // two instants that coincide at these values only, moving with different parameters
    refused(
        vec![
            event("a", r#"["geq","time","T1"]"#, "", jump),
            event("b", r#"["geq","time","T2"]"#, "", &[("B", r#"["*","B",2]"#)]),
        ],
        &[],
        "move differently",
    );
}
