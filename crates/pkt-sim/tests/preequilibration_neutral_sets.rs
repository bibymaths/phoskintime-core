//! Pre-equilibration with neutral states inside a larger block (SOLVER_GAPS G-09, `SimOptions::neutral_sets`).
//! Invented model: A <-> B (kf, kr), A -> Ap (kp A), Ap -> A (kdp Ap), one conservation law A + B + Ap = 1. The
//! pre-equilibration sets kp = kdp = 0: Ap starts at 0 and stays there, no rate depends on it (a zero column of the
//! Jacobian, an exact zero eigenvalue that is no conservation law), so the plain check rejects the rest state; with
//! the option Ap is set aside and the rest of the block (A, B with A + B = 1) is judged: A = kr / (kf + kr).
use pkt_sim::integrate::rk::Method;
use pkt_sim::solver::{Compiled, PreEquilibration, SimOptions};

const KF: f64 = 2.0;
const KR: f64 = 0.5;
const KP: f64 = 0.3;
const KDP: f64 = 0.2;
const TIMES: [f64; 4] = [0.0, 0.5, 2.0, 6.0];

fn model(a0: f64, b0: f64) -> Compiled {
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"ns","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"kf","value":{KF}}},{{"id":"kr","value":{KR}}},{{"id":"kp","value":{KP}}},{{"id":"kdp","value":{KDP}}}],
        "discrete":[],"states":[{{"id":"A","initial":{a0:?}}},{{"id":"B","initial":{b0:?}}},{{"id":"Ap","initial":0.0}}],
        "assignments":[],"initial_assignments":[],
        "reactions":[{{"id":"r1","rate":["*","kf","A"],"stoichiometry":[["A",-1],["B",1]]}},
                     {{"id":"r2","rate":["*","kr","B"],"stoichiometry":[["B",-1],["A",1]]}},
                     {{"id":"r3","rate":["*","kp","A"],"stoichiometry":[["A",-1],["Ap",1]]}},
                     {{"id":"r4","rate":["*","kdp","Ap"],"stoichiometry":[["Ap",-1],["A",1]]}}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}}"#
    ))
    .unwrap()
}

fn opts(m: Method, sets: bool) -> SimOptions {
    SimOptions {
        rtol: 1e-11,
        atol: 1e-13,
        method: m,
        preequilibration: Some(PreEquilibration { constants: vec![(2, 0.0), (3, 0.0)], tol: 1e-12 }),
        neutral_sets: sets,
        ..Default::default()
    }
}

#[test]
fn rejected_without_the_option() {
    let c = model(1.0, 0.0);
    let sel: Vec<u32> = ["A", "B", "Ap"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    let r = c.simulate::<1>(None, &TIMES, &sel, &opts(Method::KenCarp5, false));
    let msg = format!("{:?}", r.err().expect("the plain check rejects the rest state"));
    assert!(msg.contains("largest real eigenvalue"), "{msg}");
}

#[test]
fn accepted_with_neutral_sets_and_the_run_from_the_closed_form_rest() {
    let c = model(1.0, 0.0);
    let sel: Vec<u32> = ["A", "B", "Ap"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    // the reference: no pre-equilibration, the closed-form rest state as the start
    let (a, b) = (KR / (KF + KR), KF / (KF + KR));
    let refm = model(a, b);
    let ro = SimOptions { rtol: 1e-11, atol: 1e-13, method: Method::KenCarp5, ..Default::default() };
    let want = refm.simulate::<1>(None, &TIMES, &sel, &ro).unwrap();
    for m in [Method::KenCarp5, Method::Sdirk4, Method::Tsit5] {
        let r = c.simulate::<1>(None, &TIMES, &sel, &opts(m, true)).unwrap();
        assert!(r.steady.as_ref().is_some_and(|s| s.accepted[0]), "{m:?}");
        for (i, &t) in TIMES.iter().enumerate() {
            for j in 0..3 {
                let (got, w) = (r.values[i][j][0], want.values[i][j][0]);
                assert!((got - w).abs() <= 1e-8 * w.abs().max(1e-3), "{m:?} t={t} state {j}: {got} {w}");
            }
        }
    }
}

#[test]
fn sensitivities_with_neutral_sets_match_central_differences() {
    let c = model(1.0, 0.0);
    let sel: Vec<u32> = ["A", "B", "Ap"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    let base = [KF, KR, KP, KDP];
    let o = opts(Method::KenCarp5, true);
    let (_, d) = c.jacobian_lanes::<2>(&base, &[0, 1], &TIMES, &sel, &o).unwrap();
    let run = |k: usize, h: f64| {
        let mut v = base;
        v[k] += h;
        let lanes: Vec<[f64; 1]> = v.iter().map(|&x| [x]).collect();
        c.simulate::<1>(Some(&lanes), &TIMES, &sel, &o).unwrap()
    };
    let mut worst = 0.0f64;
    for (jk, k) in [0usize, 1].into_iter().enumerate() {
        let h = 1e-5 * base[k];
        let (p, m) = (run(k, h), run(k, -h));
        for i in 0..TIMES.len() {
            for j in 0..3 {
                let fd = (p.values[i][j][0] - m.values[i][j][0]) / (2.0 * h);
                let e = (d[i][j][jk] - fd).abs() / (fd.abs() + 1e-6);
                worst = worst.max(e);
            }
        }
    }
    assert!(worst < 1e-6, "worst relative difference to central differences {worst:e}");
    eprintln!("worst relative difference to central differences {worst:.2e}");
}
