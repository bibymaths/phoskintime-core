//! Forward sensitivities with timed changes of constants and with a start state `y0`
//! ([`Compiled::jacobian_flat_changes`]): against central differences of the forward run with the same changes / start
//! (the changed constants are held at their new values after the change, so their own derivatives there come from
//! before it), lane widths 1 and 4, shared lanes on and off; without changes and `y0` the same bits as
//! [`Compiled::jacobian_flat_from`]. BDF and LSODA against the same differences (of KenCarp5 runs).
//!
//! Invented model (that of `const_assign_sens.rs`): constants kin, k, u and x0 (x0 := 1 + 0.1 u, an initial
//! assignment), drive = kin u / x0 (a constant assignment), pulse = drive (1 + 0.5 sin t), A' = pulse − k A,
//! B' = A − B, an event at t = 2: A := A + drive.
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

const TIMES: [f64; 7] = [0.0, 0.5, 1.5, 2.5, 3.0, 4.5, 6.0];
const P: [f64; 4] = [0.6, 0.4, 1.5, 1.0];
const WHICH: [usize; 3] = [0, 1, 2];

fn opts(m: Method) -> SimOptions {
    SimOptions { rtol: 1e-11, atol: 1e-13, method: m, ..Default::default() }
}

fn sel(c: &Compiled) -> Vec<u32> {
    ["A", "B", "drive", "pulse", "x0", "k"].iter().map(|n| c.reg_of(n).unwrap()).collect()
}

/// Changes: at 1.5 (an output time) k and u (both differentiated; u read by the constant assignment drive), at 2.5
/// x0 (set by an initial assignment), at 4.0 (no output time) kin.
fn changes() -> Vec<(f64, Vec<(usize, f64)>)> {
    vec![(1.5, vec![(1, 0.8), (2, 2.0)]), (2.5, vec![(3, 1.7)]), (4.0, vec![(0, 0.3)])]
}

type Ch1 = Vec<(f64, Vec<(usize, [f64; 1])>)>;

fn run(c: &Compiled, p: &[f64], ch: &Ch1, y0: Option<&[f64]>, sel: &[u32], o: &SimOptions) -> Vec<Vec<f64>> {
    let cs: Vec<[f64; 1]> = p.iter().map(|&v| [v]).collect();
    let r = match y0 {
        None => c.simulate_changes::<1>(Some(&cs), ch, &TIMES, sel, o).unwrap(),
        Some(y) => c.simulate_from(Some(&cs), ch, y, &TIMES, sel, o).unwrap(),
    };
    r.values.iter().map(|row| row.iter().map(|v| v[0]).collect()).collect()
}

/// Central differences (step 1e-5 relative): `[t][s][j]`.
fn fd(c: &Compiled, ch: &Ch1, y0: Option<&[f64]>, sel: &[u32], o: &SimOptions) -> Vec<Vec<Vec<f64>>> {
    let mut out = vec![vec![vec![0.0; WHICH.len()]; sel.len()]; TIMES.len()];
    for (j, &i) in WHICH.iter().enumerate() {
        let h = 1e-5 * P[i].abs();
        let (mut a, mut b) = (P.to_vec(), P.to_vec());
        a[i] += h;
        b[i] -= h;
        let (ya, yb) = (run(c, &a, ch, y0, sel, o), run(c, &b, ch, y0, sel, o));
        for t in 0..TIMES.len() {
            for s in 0..sel.len() {
                out[t][s][j] = (ya[t][s] - yb[t][s]) / (2.0 * h);
            }
        }
    }
    out
}

fn ch1(ch: &[(f64, Vec<(usize, f64)>)]) -> Ch1 {
    ch.iter().map(|(t, l)| (*t, l.iter().map(|&(i, v)| (i, [v])).collect())).collect()
}

fn check<const W: usize>(c: &Compiled, ch: &[(f64, Vec<(usize, f64)>)], y0: Option<&[f64]>, m: Method, what: &str) {
    let o = opts(m);
    let sel = sel(c);
    let j = c.jacobian_flat_changes::<W>(&P, ch, y0, &WHICH, &TIMES, &sel, &o).unwrap();
    // the values are the forward run's, bit for bit
    let fwd = run(c, &P, &ch1(ch), y0, &sel, &o);
    for (t, row) in fwd.iter().enumerate() {
        for (s, v) in row.iter().enumerate() {
            assert_eq!(v.to_bits(), j.values[t][s].to_bits(), "{what}: value t{t} s{s}");
        }
    }
    let f = fd(c, &ch1(ch), y0, &sel, &o);
    for (s, _) in sel.iter().enumerate() {
        for k in 0..WHICH.len() {
            let col: Vec<(f64, f64)> = (0..TIMES.len()).map(|t| (j.row(t, s)[k], f[t][s][k])).collect();
            let scale = col.iter().fold(0.0f64, |a, x| a.max(x.1.abs())).max(1e-9);
            for (t, (u, v)) in col.iter().enumerate() {
                assert!((u - v).abs() <= 1e-6 * scale, "{what} {m:?} W{W}: t{t} out {s} dir {k}: {u} vs fd {v}");
            }
        }
    }
}

#[test]
fn timed_changes_against_central_differences() {
    let c = model(false);
    for m in [Method::KenCarp5, Method::Sdirk4, Method::Tsit5] {
        for share in [true, false] {
            pkt_sim::grad::sens::share_lanes(share);
            check::<1>(&c, &changes(), None, m, "changes");
            check::<4>(&c, &changes(), None, m, "changes");
        }
    }
    pkt_sim::grad::sens::share_lanes(true);
}

#[test]
fn start_state_and_changes_against_central_differences() {
    let c = model(false);
    let y0 = [0.7, 0.25];
    for m in [Method::KenCarp5, Method::Tsit5] {
        check::<1>(&c, &[], Some(&y0), m, "y0");
        check::<4>(&c, &changes(), Some(&y0), m, "y0 + changes");
    }
}

#[test]
fn a_changed_constant_has_no_derivative_after_its_change() {
    let c = model(false);
    let o = opts(Method::KenCarp5);
    let k = [c.reg_of("k").unwrap()];
    let j = c.jacobian_flat_changes::<4>(&P, &changes(), None, &[1], &TIMES, &k, &o).unwrap();
    for (t, &tt) in TIMES.iter().enumerate() {
        let want = if tt < 1.5 { 1.0 } else { 0.0 };
        assert_eq!(j.row(t, 0)[0], want, "dk/dk at t = {tt}");
    }
}

#[test]
fn without_changes_the_same_bits_as_before() {
    let c = model(false);
    let sel = sel(&c);
    for m in [Method::KenCarp5, Method::Tsit5] {
        let o = opts(m);
        let a = c.jacobian_flat_from::<4>(&P, &WHICH, &TIMES, &sel, &o, None).unwrap();
        let b = c.jacobian_flat_changes::<4>(&P, &[], None, &WHICH, &TIMES, &sel, &o).unwrap();
        assert!(a.d.iter().zip(&b.d).all(|(x, y)| x.to_bits() == y.to_bits()) && a.d.len() == b.d.len());
        assert_eq!(a.values, b.values);
    }
}

#[test]
fn multistep_changes_and_start_state_against_differences() {
    // BDF's and LSODA's tangents (discrete, step decisions held) against differences of KenCarp5 runs
    let c = model(false);
    let sel = sel(&c);
    let y0 = [0.7, 0.25];
    for (y0, what) in [(None, "changes"), (Some(&y0[..]), "y0 + changes")] {
        let f = fd(&c, &ch1(&changes()), y0, &sel, &opts(Method::KenCarp5));
        for m in [Method::Bdf, Method::Lsoda] {
            let j = c.jacobian_flat_changes::<4>(&P, &changes(), y0, &WHICH, &TIMES, &sel, &opts(m)).unwrap();
            for s in 0..sel.len() {
                for k in 0..WHICH.len() {
                    let scale = (0..TIMES.len()).fold(0.0f64, |a, t| a.max(f[t][s][k].abs())).max(1e-9);
                    for t in 0..TIMES.len() {
                        let (u, v) = (j.row(t, s)[k], f[t][s][k]);
                        assert!((u - v).abs() <= 1e-6 * scale, "{what} {m:?}: t{t} out {s} dir {k}: {u} vs fd {v}");
                    }
                }
            }
        }
    }
}
