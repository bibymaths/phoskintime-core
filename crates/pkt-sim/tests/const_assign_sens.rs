//! Forward sensitivities through constant assignments (read only constants: their tangents are computed once per
//! direction in the stage loop) in the cases where the order of the start matters: a constant assignment reading
//! a constant that an initial assignment sets, under the default start and under the settled steady-state start
//! (where that constant is the rest state's own), a time-varying assignment and an event reading it, and lanes
//! with different parameter sets. Checked against central differences.
//!
//! Invented model: constants kin, k, u and x0 (x0 := 1 + 0.1 u at the default start, x0 := 1 + A at the steady
//! start), drive = kin u / x0 (a constant assignment), pulse = drive (1 + 0.5 sin t) (time-varying),
//! A' = pulse − k A, B' = A − B, and an event at t = 2: A := A + drive.
use pkt_sim::integrate::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

fn model(steady: bool) -> Compiled {
    let (st, ia) = if steady {
        (r#","steady_state":{"t_hold":0.0,"tol":1e-12}"#, r#"["+",1.0,"A"]"#)
    } else {
        ("", r#"["+",1.0,["*",0.1,"u"]]"#)
    };
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"cas","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"kin","value":0.6}},{{"id":"k","value":0.4}},{{"id":"u","value":1.5}},{{"id":"x0","value":1.0}}],
        "discrete":[],
        "states":[{{"id":"A","initial":0.3}},{{"id":"B","initial":0.1}}],
        "assignments":[{{"target":"drive","math":["/",["*","kin","u"],"x0"]}},
                       {{"target":"pulse","math":["*","drive",["+",1.0,["*",0.5,["sin","time"]]]]}}],
        "initial_assignments":[{{"target":"x0","math":{ia}}}],
        "reactions":[{{"id":"r_in","rate":"pulse","stoichiometry":[["A",1]]}},
                     {{"id":"r_out","rate":["*","k","A"],"stoichiometry":[["A",-1]]}},
                     {{"id":"r_b","rate":"A","stoichiometry":[["B",1]]}},
                     {{"id":"r_bout","rate":"B","stoichiometry":[["B",-1]]}}],
        "rate_rules":[],
        "events":[{{"id":"e","trigger":["geq","time",2.0],"persistent":true,"initial_value":true,
                   "use_values_from_trigger_time":true,"assignments":[{{"target":"A","math":["+","A","drive"]}}]}}],
        "observables":[],"breakpoints":[]{st}}}"#
    ))
    .unwrap()
}

const TIMES: [f64; 5] = [0.0, 0.5, 1.5, 3.0, 6.0];
const P: [f64; 4] = [0.6, 0.4, 1.5, 1.0];
const WHICH: [usize; 3] = [0, 1, 2];

fn opts(m: Method) -> SimOptions {
    SimOptions { rtol: 1e-10, atol: 1e-12, method: m, ..Default::default() }
}

fn sel(c: &Compiled) -> Vec<u32> {
    ["A", "B", "drive", "pulse"].iter().map(|n| c.reg_of(n).unwrap()).collect()
}

/// Central differences of every output in every constant `WHICH`, step 1e-4 relative.
fn fd(c: &Compiled, p: &[f64], sel: &[u32], o: &SimOptions) -> Vec<Vec<Vec<f64>>> {
    let run = |p: &[f64]| {
        let cs: Vec<[f64; 1]> = p.iter().map(|&v| [v]).collect();
        c.simulate::<1>(Some(&cs), &TIMES, sel, o).unwrap().values
    };
    let mut out = vec![vec![vec![0.0; WHICH.len()]; sel.len()]; TIMES.len()];
    for (j, &i) in WHICH.iter().enumerate() {
        let h = 1e-4 * p[i].abs().max(1e-3);
        let (mut a, mut b) = (p.to_vec(), p.to_vec());
        a[i] += h;
        b[i] -= h;
        let (ya, yb) = (run(&a), run(&b));
        for t in 0..TIMES.len() {
            for s in 0..sel.len() {
                out[t][s][j] = (ya[t][s][0] - yb[t][s][0]) / (2.0 * h);
            }
        }
    }
    out
}

fn assert_close(d: &[Vec<Vec<f64>>], f: &[Vec<Vec<f64>>], rel: f64, what: &str) {
    let scale = f.iter().flatten().flatten().fold(0.0f64, |m, x| m.max(x.abs())).max(1e-12);
    for (t, (a, b)) in d.iter().zip(f).enumerate() {
        for (s, (x, y)) in a.iter().zip(b).enumerate() {
            for (j, (u, v)) in x.iter().zip(y).enumerate() {
                assert!((u - v).abs() <= rel * scale, "{what}: t{t} out {s} dir {j}: {u} vs fd {v} (scale {scale:e})");
            }
        }
    }
}

#[test]
fn constant_assignments_from_initial_assignments_events_and_steady_starts() {
    for steady in [false, true] {
        let c = model(steady);
        let sel = sel(&c);
        for m in [Method::KenCarp5, Method::Sdirk4, Method::Tsit5] {
            let o = opts(m);
            let (_, d) = c.jacobian_lanes::<2>(&P, &WHICH, &TIMES, &sel, &o).unwrap();
            let f = fd(&c, &P, &sel, &o);
            // the derivatives are not trivially zero: drive's in u carries x0's initial assignment
            assert!(d[3][2][2].abs() > 0.1, "steady {steady} {m:?}: d drive / du = {}", d[3][2][2]);
            assert_close(&d, &f, 1e-6, &format!("steady {steady} {m:?}"));
        }
    }
}

#[test]
fn lanes_with_different_parameter_sets() {
    // per-set sensitivities (each lane its own constants, every constant a direction) against each lane's
    // central differences
    let sets: [[f64; 4]; 4] = [[0.6, 0.4, 1.5, 1.0], [0.9, 0.3, 0.7, 1.0], [0.2, 1.1, 2.5, 1.0], [1.4, 0.6, 0.3, 1.0]];
    for steady in [false, true] {
        let c = model(steady);
        let sel = sel(&c);
        for m in [Method::KenCarp5, Method::Tsit5] {
            let o = opts(m);
            let cs: Vec<[f64; 4]> = (0..4).map(|i| std::array::from_fn(|q| sets[q][i])).collect();
            let s = c.sensitivities::<4>(Some(&cs), &TIMES, &sel, &o).unwrap();
            for (q, p) in sets.iter().enumerate() {
                let d: Vec<Vec<Vec<f64>>> =
                    s.dvalues.iter().map(|row| row.iter().map(|dv| WHICH.iter().map(|&b| dv[b][q]).collect()).collect()).collect();
                assert_close(&d, &fd(&c, p, &sel, &o), 1e-6, &format!("steady {steady} {m:?} lane {q}"));
            }
        }
    }
}
