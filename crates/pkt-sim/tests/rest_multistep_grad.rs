//! Gradients from rest starts (steady-state, pre-equilibration) and BDF / LSODA forward sensitivities
//! (ACCEPTANCE.md, "Gradients from steady-state starts and multistep forward sensitivities"): against Richardson
//! central differences, adjoint against forward, and a long simulation to rest. Invented models.
use pkt_sim::adjoint::{Adjoint, Checkpoint};
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, PreEquilibration, SimOptions};

const BOUND: f64 = 1e-5;
const DATA: f64 = 0.7;

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    constants: &'static str,
    discrete: &'static str,
    states: &'static str,
    ia: &'static str,
    reactions: &'static str,
    events: &'static str,
    outputs: &'static [&'static str],
    /// pre-equilibration overrides (else the model's own steady-state start)
    pre: &'static [(&'static str, f64)],
    times: &'static [f64],
}

fn model(c: &Case, steady: bool) -> Compiled {
    let st = if steady { r#","steady_state":{"t_hold":0.0,"tol":1e-12}"# } else { "" };
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"r","source":{{"sbml_sha256":"0"}},
        "constants":[{}],"discrete":[{}],"states":[{}],"assignments":[],"initial_assignments":[{}],
        "reactions":[{}],"rate_rules":[],"events":[{}],"observables":[],"breakpoints":[]{st}}}"#,
        c.constants, c.discrete, c.states, c.ia, c.reactions, c.events
    ))
    .unwrap()
}

const T: &[f64] = &[0.0, 0.4, 1.1, 2.5, 6.0];

fn rest_cases() -> Vec<Case> {
    vec![
        Case {
            name: "chain",
            constants: r#"{"id":"kin","value":0.9},{"id":"k1","value":0.8},{"id":"k2","value":0.5},{"id":"kd","value":1.3}"#,
            discrete: "",
            states: r#"{"id":"A","initial":0.2},{"id":"B","initial":1.0},{"id":"C","initial":0.0}"#,
            ia: "",
            reactions: r#"{"id":"r0","rate":"kin","stoichiometry":[["A",1]]},
                {"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]},
                {"id":"r2","rate":["*","k2","B","B"],"stoichiometry":[["B",-1],["C",1]]},
                {"id":"r3","rate":["*","kd","C"],"stoichiometry":[["C",-1]]}"#,
            events: r#"{"id":"d","trigger":["geq","time",1.0],"persistent":true,"initial_value":true,
                "use_values_from_trigger_time":true,"assignments":[{"target":"A","math":["+","A","k2"]}]}"#,
            outputs: &["A", "B", "C"],
            pre: &[],
            times: T,
        },
        Case {
            name: "two_cycles_conserved",
            constants: r#"{"id":"tot","value":2.0},{"id":"tot2","value":1.5},{"id":"s","value":0.7},{"id":"kp","value":1.4},
                {"id":"kq","value":0.9},{"id":"ka","value":1.1},{"id":"kb","value":0.8},{"id":"boost","value":0.6}"#,
            discrete: "",
            states: r#"{"id":"P","initial":null},{"id":"Pp","initial":0.0},{"id":"Q","initial":null},{"id":"Qp","initial":0.2}"#,
            ia: r#"{"target":"P","math":"tot"},{"target":"Q","math":"tot2"}"#,
            reactions: r#"{"id":"f","rate":["/",["*","kp","s","P"],["+",0.5,"P"]],"stoichiometry":[["P",-1],["Pp",1]]},
                {"id":"b","rate":["*","kq","Pp"],"stoichiometry":[["Pp",-1],["P",1]]},
                {"id":"g","rate":["*","ka","Pp","Q"],"stoichiometry":[["Q",-1],["Qp",1]]},
                {"id":"h","rate":["*","kb","Qp"],"stoichiometry":[["Qp",-1],["Q",1]]}"#,
            events: r#"{"id":"d","trigger":["geq","time",0.9],"persistent":true,"initial_value":true,
                "use_values_from_trigger_time":true,"assignments":[{"target":"Pp","math":["+","Pp","boost"]}]}"#,
            outputs: &["P", "Pp", "Q", "Qp"],
            pre: &[],
            times: T,
        },
        Case {
            name: "settle_initial_assignment",
            constants: r#"{"id":"kin","value":1.2},{"id":"kx","value":0.7},{"id":"a","value":0.9},{"id":"x0","value":0.0},
                {"id":"ky","value":1.1},{"id":"kz","value":0.6},{"id":"shift","value":0.4}"#,
            discrete: "",
            states: r#"{"id":"X","initial":0.5},{"id":"Y","initial":0.1}"#,
            ia: r#"{"target":"x0","math":["*","a","X"]}"#,
            reactions: r#"{"id":"in","rate":"kin","stoichiometry":[["X",1]]},
                {"id":"out","rate":["*","kx","X",["+",1.0,["/","x0",["+",1.0,"x0"]]]],"stoichiometry":[["X",-1]]},
                {"id":"yp","rate":["*","ky",["/","X",["+",0.2,"x0"]]],"stoichiometry":[["Y",1]]},
                {"id":"ym","rate":["*","kz","Y"],"stoichiometry":[["Y",-1]]}"#,
            events: r#"{"id":"d","trigger":["geq","time",0.8],"persistent":true,"initial_value":true,
                "use_values_from_trigger_time":true,"assignments":[{"target":"X","math":["+","X","shift"]}]}"#,
            outputs: &["X", "Y"],
            pre: &[],
            times: T,
        },
        Case {
            name: "preequilibrated_drive",
            constants: r#"{"id":"kin","value":0.6},{"id":"k","value":0.8},{"id":"u","value":2.0},{"id":"kb","value":0.9},
                {"id":"g","value":1.3}"#,
            discrete: "",
            states: r#"{"id":"A","initial":0.3},{"id":"B","initial":null},{"id":"C","initial":0.0}"#,
            ia: r#"{"target":"B","math":["*","g","u"]}"#,
            reactions: r#"{"id":"in","rate":["*","kin","u"],"stoichiometry":[["A",1]]},
                {"id":"out","rate":["*","k","A"],"stoichiometry":[["A",-1]]},
                {"id":"bc","rate":["*","kb","B","A"],"stoichiometry":[["B",-1],["C",1]]},
                {"id":"cb","rate":["*","g","C"],"stoichiometry":[["C",-1],["B",1]]}"#,
            events: "",
            outputs: &["A", "B", "C"],
            pre: &[("u", 0.8)],
            times: T,
        },
        Case {
            name: "preequilibrated_conserved",
            constants: r#"{"id":"tot","value":1.8},{"id":"s","value":1.5},{"id":"kp","value":1.6},{"id":"kq","value":0.9},
                {"id":"ky","value":1.1},{"id":"kz","value":0.7}"#,
            discrete: "",
            states: r#"{"id":"P","initial":null},{"id":"Pp","initial":0.0},{"id":"Y","initial":0.4}"#,
            ia: r#"{"target":"P","math":"tot"}"#,
            reactions: r#"{"id":"f","rate":["*","kp","s","P"],"stoichiometry":[["P",-1],["Pp",1]]},
                {"id":"b","rate":["/",["*","kq","Pp"],["+",0.3,"Pp"]],"stoichiometry":[["Pp",-1],["P",1]]},
                {"id":"yp","rate":["*","ky","Pp"],"stoichiometry":[["Y",1]]},
                {"id":"ym","rate":["*","kz","Y","Y"],"stoichiometry":[["Y",-1]]}"#,
            events: "",
            outputs: &["P", "Pp", "Y"],
            pre: &[("s", 0.2)],
            times: T,
        },
        Case {
            name: "preequilibrated_neutral_state",
            constants: r#"{"id":"v","value":1.0},{"id":"ks","value":0.9},{"id":"kn","value":0.5},{"id":"kin","value":0.7},
                {"id":"kd","value":1.2}"#,
            discrete: "",
            states: r#"{"id":"A","initial":0.3},{"id":"N","initial":0.0}"#,
            ia: "",
            reactions: r#"{"id":"in","rate":"kin","stoichiometry":[["A",1]]},
                {"id":"out","rate":["*","kd","A"],"stoichiometry":[["A",-1]]},
                {"id":"np","rate":["*","v","ks","A"],"stoichiometry":[["N",1]]},
                {"id":"nm","rate":["*","v","kn","N"],"stoichiometry":[["N",-1]]}"#,
            events: "",
            outputs: &["A", "N"],
            pre: &[("v", 0.0)],
            times: T,
        },
    ]
}

struct Built {
    c: Compiled,
    plain: Compiled,
    /// `plain` without events (the rest start is taken before any)
    to_rest: Compiled,
    p: Vec<f64>,
    sel: Vec<u32>,
    pre: Option<PreEquilibration>,
}

fn built(case: &Case) -> Built {
    let c = model(case, case.pre.is_empty());
    let plain = model(case, false);
    let to_rest = model(&Case { events: "", ..*case }, false);
    let p: Vec<f64> = c.const_default.clone();
    let sel = case.outputs.iter().map(|o| c.reg_of(o).unwrap()).collect();
    let idx = |n: &str| c.const_ids.iter().position(|x| x == n).unwrap();
    let pre = (!case.pre.is_empty())
        .then(|| PreEquilibration { constants: case.pre.iter().map(|&(n, v)| (idx(n), v)).collect(), tol: 1e-12 });
    Built { c, plain, to_rest, p, sel, pre }
}

fn opts(m: Method, rtol: f64, atol: f64, pre: &Option<PreEquilibration>) -> SimOptions {
    SimOptions { rtol, atol, method: m, max_steps: 2_000_000, preequilibration: pre.clone(), ..Default::default() }
}

fn lanes1(p: &[f64]) -> Vec<[f64; 1]> {
    p.iter().map(|&x| [x]).collect()
}

fn loss_of(v: &[Vec<[f64; 1]>]) -> f64 {
    v.iter().flatten().map(|x| 0.5 * (x[0] - DATA) * (x[0] - DATA)).sum()
}

fn adjoint(b: &Built, times: &[f64], a: Adjoint) -> Vec<f64> {
    let loss = |v: &[Vec<[f64; 1]>]| {
        let seeds: Vec<Vec<[f64; 1]>> = v.iter().map(|r| r.iter().map(|x| [x[0] - DATA]).collect()).collect();
        ([loss_of(v)], seeds)
    };
    let o = opts(Method::KenCarp5, 1e-11, 1e-13, &b.pre);
    let g = b.c.gradient::<1>(Some(&lanes1(&b.p)), times, &b.sel, &o, a, &loss).unwrap();
    g.grad.iter().map(|x| x[0]).collect()
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn rel_to(x: &[f64], r: &[f64]) -> f64 {
    norm(&x.iter().zip(r).map(|(a, b)| a - b).collect::<Vec<_>>()) / norm(r).max(1e-12)
}

/// Richardson-extrapolated central differences of `f` in constant `j` (the protocol of the acceptance text):
/// the column and whether it converged.
fn richardson(p: &[f64], j: usize, f: &dyn Fn(&[f64]) -> Vec<f64>) -> (Vec<f64>, bool) {
    let d = |h: f64| -> Vec<f64> {
        let (mut a, mut b) = (p.to_vec(), p.to_vec());
        a[j] += h;
        b[j] -= h;
        f(&a).iter().zip(f(&b)).map(|(a, b)| (a - b) / (2.0 * h)).collect()
    };
    let mut h = 1e-3 * p[j].abs().max(1e-3);
    let r = |h: f64| -> Vec<f64> { d(h / 2.0).iter().zip(d(h)).map(|(a, b)| (4.0 * a - b) / 3.0).collect() };
    let mut prev = r(h);
    let mut best = (f64::INFINITY, prev.clone());
    for _ in 0..20 {
        h /= 2.0;
        let next = r(h);
        let change = rel_to(&next, &prev);
        if change <= 1e-7 {
            return (next, true);
        }
        if change < best.0 {
            best = (change, next.clone());
        }
        prev = next;
    }
    let ok = best.0 <= 1e-6;
    (best.1, ok)
}

/// d loss / d constants by differences: the gradient (all constants) and whether every column converged.
fn fd_gradient(p: &[f64], f: &dyn Fn(&[f64]) -> f64) -> (Vec<f64>, bool) {
    let mut g = vec![];
    let mut ok = true;
    for j in 0..p.len() {
        let (r, c) = richardson(p, j, &|x| vec![f(x)]);
        g.push(r[0]);
        ok &= c;
    }
    (g, ok)
}

fn rest_loss(b: &Built, times: &[f64], p: &[f64]) -> f64 {
    let o = opts(Method::KenCarp5, 1e-13, 1e-15, &b.pre);
    loss_of(&b.c.simulate::<1>(Some(&lanes1(p)), times, &b.sel, &o).unwrap().values)
}

/// The run started from a long simulation to rest (under the pre-equilibration's constants).
fn long_loss(b: &Built, times: &[f64], p: &[f64]) -> f64 {
    let o = opts(Method::KenCarp5, 1e-13, 1e-15, &None);
    let mut pc = p.to_vec();
    for &(i, v) in b.pre.iter().flat_map(|p| &p.constants) {
        pc[i] = v;
    }
    let all: Vec<u32> = b.plain.state_ids.iter().map(|s| b.plain.reg_of(s).unwrap()).collect();
    let mut y0 = b.to_rest.simulate::<1>(Some(&lanes1(&pc)), &[200.0], &all, &o).unwrap().values.remove(0);
    // a model's own start reads its initial assignments to constants at the rest state: state mode evaluates them
    // again from the states given, so simulate on from the end until nothing changes
    if b.pre.is_none() {
        for _ in 0..60 {
            let next = b.to_rest.simulate_changes_from::<1>(Some(&lanes1(&pc)), &[], Some(&y0), &[200.0], &all, &o).unwrap().values.remove(0);
            let change = next.iter().zip(&y0).fold(0.0f64, |m, (a, b)| m.max((a[0] - b[0]).abs()));
            y0 = next;
            if change < 1e-13 {
                break;
            }
        }
    }
    let r = b.plain.simulate_changes_from::<1>(Some(&lanes1(p)), &[], Some(&y0), times, &b.sel, &o).unwrap();
    loss_of(&r.values)
}

/// J^T (v - data) from forward sensitivities of the constants `which`.
fn forward_gradient(b: &Built, times: &[f64], which: &[usize]) -> Vec<f64> {
    let o = opts(Method::KenCarp5, 1e-11, 1e-13, &b.pre);
    let (v, d) = b.c.jacobian_lanes::<4>(&b.p, which, times, &b.sel, &o).unwrap();
    let mut g = vec![0.0; which.len()];
    for t in 0..times.len() {
        for j in 0..b.sel.len() {
            for (k, g) in g.iter_mut().enumerate() {
                *g += (v[t][j] - DATA) * d[t][j][k];
            }
        }
    }
    g
}

struct Report {
    rows: Vec<String>,
    pass: bool,
}

impl Report {
    fn row(&mut self, gate: &str, case: &str, what: &str, err: f64, converged: bool) {
        let ok = converged && err <= BOUND;
        self.pass &= ok;
        let row = format!(
            "    {{\"gate\": \"{gate}\", \"case\": \"{case}\", \"what\": \"{what}\", \"rel\": {err:.3e}, \
             \"reference_converged\": {converged}, \"pass\": {ok}}}"
        );
        println!("{row}");
        self.rows.push(row);
    }
}

fn rest_gate(rep: &mut Report) {
    for case in rest_cases() {
        let b = built(&case);
        let t = case.times;
        let (fd, fd_ok) = fd_gradient(&b.p, &|p| rest_loss(&b, t, p));
        let overridden: Vec<usize> = b.pre.iter().flat_map(|p| p.constants.iter().map(|c| c.0)).collect();
        let which: Vec<usize> = (0..b.p.len()).filter(|i| !overridden.contains(i)).collect();
        let fwd = forward_gradient(&b, t, &which);
        let pick = |g: &[f64]| -> Vec<f64> { which.iter().map(|&i| g[i]).collect() };
        for (name, a) in [
            ("discrete_all", Adjoint::Discrete(Checkpoint::All)),
            ("discrete_every3", Adjoint::Discrete(Checkpoint::Every(3))),
            ("discrete_bisection", Adjoint::Discrete(Checkpoint::Bisection)),
            ("interpolated", Adjoint::Interpolated),
            ("backsolve", Adjoint::Backsolve),
        ] {
            let g = adjoint(&b, t, a);
            rep.row("S1", case.name, &format!("{name} vs differences"), rel_to(&g, &fd), fd_ok);
            rep.row("S2", case.name, &format!("{name} vs forward"), rel_to(&pick(&g), &fwd), true);
        }
        let (long, long_ok) = fd_gradient(&b.p, &|p| long_loss(&b, t, p));
        let g = adjoint(&b, t, Adjoint::Discrete(Checkpoint::All));
        rep.row("S3", case.name, "discrete adjoint vs long simulation to rest", rel_to(&g, &long), long_ok);
    }
}

struct Multi {
    name: &'static str,
    json: &'static str,
    outputs: &'static [&'static str],
    /// constants differentiated
    which: &'static [&'static str],
    changes: &'static [(f64, &'static str, f64)],
    y0: Option<&'static [f64]>,
}

const STIFF: &str = r#"{"format":"phoskintime-core-model/1","id":"s","source":{"sbml_sha256":"0"},
    "constants":[{"id":"kf","value":40.0},{"id":"kr","value":25.0},{"id":"kc","value":0.3},{"id":"kd","value":0.2},
                 {"id":"ki","value":2.0}],
    "discrete":[],
    "states":[{"id":"A","initial":1.0},{"id":"B","initial":0.0},{"id":"C","initial":0.1}],
    "assignments":[],"initial_assignments":[],
    "reactions":[{"id":"f","rate":["/",["*","kf","A"],["+",1.0,["*","ki","C"]]],"stoichiometry":[["A",-1],["B",1]]},
                 {"id":"r","rate":["*","kr","B","B"],"stoichiometry":[["B",-1],["A",1]]},
                 {"id":"c","rate":["*","kc","B"],"stoichiometry":[["C",1]]},
                 {"id":"d","rate":["*","kd","C"],"stoichiometry":[["C",-1]]}],
    "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#;

const EVENTS: &str = r#"{"format":"phoskintime-core-model/1","id":"t","source":{"sbml_sha256":"0"},
    "constants":[{"id":"k","value":0.7},{"id":"a","value":1.3},{"id":"b","value":0.4}],
    "discrete":[{"id":"g","value":1.0}],
    "states":[{"id":"R","initial":null},{"id":"X","initial":0.5}],
    "assignments":[],
    "initial_assignments":[{"target":"R","math":["*","a","b"]}],
    "reactions":[{"id":"r1","rate":["*","k","R"],"stoichiometry":[["R",-1]]},
                 {"id":"r2","rate":["*","g","b","R"],"stoichiometry":[["X",1]]},
                 {"id":"r3","rate":["*","k","X","X"],"stoichiometry":[["X",-1]]}],
    "rate_rules":[],
    "events":[{"id":"kick","trigger":["geq","time",2.0],"persistent":true,"initial_value":true,
               "use_values_from_trigger_time":true,
               "assignments":[{"target":"X","math":["+","X",["*","a","R"]]},{"target":"g","math":["*","a","a"]}]}],
    "observables":[],"breakpoints":[2.0]}"#;

const REST: &str = r#"{"format":"phoskintime-core-model/1","id":"q","source":{"sbml_sha256":"0"},
    "constants":[{"id":"tot","value":2.0},{"id":"kp","value":3.0},{"id":"kq","value":1.5},{"id":"kin","value":0.8},
                 {"id":"kd","value":0.6},{"id":"boost","value":0.5}],
    "discrete":[],
    "states":[{"id":"P","initial":null},{"id":"Pp","initial":0.0},{"id":"Y","initial":0.2}],
    "assignments":[],"initial_assignments":[{"target":"P","math":"tot"}],
    "reactions":[{"id":"f","rate":["*","kp","P"],"stoichiometry":[["P",-1],["Pp",1]]},
                 {"id":"b","rate":["*","kq","Pp"],"stoichiometry":[["Pp",-1],["P",1]]},
                 {"id":"yp","rate":["*","kin","Pp"],"stoichiometry":[["Y",1]]},
                 {"id":"ym","rate":["*","kd","Y","Y"],"stoichiometry":[["Y",-1]]}],
    "rate_rules":[],
    "events":[{"id":"d","trigger":["geq","time",1.0],"persistent":true,"initial_value":true,
               "use_values_from_trigger_time":true,"assignments":[{"target":"Pp","math":["+","Pp","boost"]}]}],
    "observables":[],"breakpoints":[],"steady_state":{"t_hold":0.0,"tol":1e-12}}"#;

fn multi_cases() -> Vec<Multi> {
    let base = |name, json, outputs, which| Multi { name, json, outputs, which, changes: &[], y0: None };
    vec![
        base("stiff_nonlinear", STIFF, &["A", "B", "C"], &["kf", "kr", "kc", "kd", "ki"]),
        base("events", EVENTS, &["R", "X"], &["k", "a", "b"]),
        Multi {
            changes: &[(0.7, "kf", 8.0), (2.0, "kc", 0.9), (2.0, "ki", 0.5)],
            ..base("timed_changes", STIFF, &["A", "B", "C"], &["kf", "kr", "kc", "kd", "ki"])
        },
        Multi {
            y0: Some(&[0.4, 0.3, 0.8]),
            ..base("start_state", STIFF, &["A", "B", "C"], &["kf", "kr", "kc", "kd", "ki"])
        },
        Multi {
            y0: Some(&[0.9, 0.2]),
            changes: &[(1.5, "k", 1.4)],
            ..base("start_state_changes_events", EVENTS, &["R", "X"], &["k", "a", "b"])
        },
        base("steady_start", REST, &["P", "Pp", "Y"], &["tot", "kp", "kq", "kin", "kd", "boost"]),
    ]
}

fn multistep_gate(rep: &mut Report) {
    const TIMES: [f64; 6] = [0.0, 0.3, 0.9, 1.6, 2.4, 4.0];
    for case in multi_cases() {
        let c = Compiled::from_json(case.json).unwrap();
        let idx = |n: &str| c.const_ids.iter().position(|x| x == n).unwrap();
        let p = c.const_default.clone();
        let which: Vec<usize> = case.which.iter().map(|n| idx(n)).collect();
        let sel: Vec<u32> = case.outputs.iter().map(|o| c.reg_of(o).unwrap()).collect();
        let mut changes: Vec<(f64, Vec<(usize, f64)>)> = vec![];
        for &(t, n, v) in case.changes {
            match changes.last_mut() {
                Some(l) if l.0 == t => l.1.push((idx(n), v)),
                _ => changes.push((t, vec![(idx(n), v)])),
            }
        }
        let ch1: Vec<(f64, Vec<(usize, [f64; 1])>)> =
            changes.iter().map(|(t, l)| (*t, l.iter().map(|&(i, v)| (i, [v])).collect())).collect();
        let y01: Option<Vec<[f64; 1]>> = case.y0.map(lanes1);
        let run = |x: &[f64]| -> Vec<f64> {
            let o = opts(Method::KenCarp5, 1e-13, 1e-15, &None);
            let r = c.simulate_changes_from::<1>(Some(&lanes1(x)), &ch1, y01.as_deref(), &TIMES, &sel, &o).unwrap();
            r.values.iter().flatten().map(|v| v[0]).collect()
        };
        let refs: Vec<(Vec<f64>, bool)> = which.iter().map(|&j| richardson(&p, j, &run)).collect();
        for m in [Method::Bdf, Method::Lsoda] {
            let o = opts(m, 1e-10, 1e-12, &None);
            let j = c.jacobian_flat_changes::<4>(&p, &changes, case.y0, &which, &TIMES, &sel, &o).unwrap();
            for (k, (r, ok)) in refs.iter().enumerate() {
                let col: Vec<f64> = j.d.iter().skip(k).step_by(which.len()).copied().collect();
                rep.row("M", case.name, &format!("{} d/d{} vs differences", m.name(), case.which[k]), rel_to(&col, r), *ok);
            }
        }
    }
}

#[test]
fn gate() {
    let mut rep = Report { rows: vec![], pass: true };
    rest_gate(&mut rep);
    multistep_gate(&mut rep);
    if let Ok(out) = std::env::var("PKT_GATE_OUT") {
        let text = format!(
            "{{\n  \"gate\": \"rest_and_multistep_sens\",\n  \"bound\": 1e-5,\n  \"command\": \
             \"cargo test --release -p pkt-sim --test rest_multistep_grad\",\n  \"pass\": {},\n  \"rows\": [\n{}\n  ]\n}}\n",
            rep.pass,
            rep.rows.join(",\n")
        );
        std::fs::write(out, text).unwrap();
    }
    assert!(rep.pass, "see the rows above");
}

/// Every method with a lane per parameter set gives the one-lane sweep's bits, and the refusals that remain.
#[test]
fn lanes_and_remaining_refusals() {
    let c = Compiled::from_json(REST).unwrap();
    let p = c.const_default.clone();
    let sel: Vec<u32> = ["Pp", "Y"].iter().map(|o| c.reg_of(o).unwrap()).collect();
    let wide: Vec<[f64; 2]> = p.iter().map(|&x| [x, x]).collect();
    for m in [Method::Bdf, Method::Lsoda] {
        let o = opts(m, 1e-9, 1e-11, &None);
        let (_, d) = c.jacobian_lanes::<2>(&p, &[1, 2], &[0.0, 0.5, 2.0], &sel, &o).unwrap();
        let s = c.sensitivities::<2>(Some(&wide), &[0.0, 0.5, 2.0], &sel, &o).unwrap();
        for t in 0..3 {
            for j in 0..2 {
                for (k, i) in [1usize, 2].into_iter().enumerate() {
                    assert_eq!(s.dvalues[t][j][i], [d[t][j][k]; 2], "{m:?}");
                }
            }
        }
    }
    let e = c.jacobian_lanes::<2>(&p, &[1], &[1.0], &sel, &opts(Method::Radau5, 1e-9, 1e-11, &None)).unwrap_err();
    assert!(format!("{e:?}").contains("radau"), "{e:?}");
}
