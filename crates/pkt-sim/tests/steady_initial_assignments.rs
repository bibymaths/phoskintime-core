//! Initial assignments to constants and the steady-state start (PhosKinTime's initial_condition_policy
//! "steady_state_all" with initial assignments, `SbmlModel._simulate_solve`): the rest state is solved, the initial
//! assignments are evaluated again from it, and the rest state is solved again, until it settles. The accepted rest
//! state is the model's at the constants of its own initial assignments.
//!
//! Invented models with closed forms:
//! - `ia_default`: c := 2 kin (an initial assignment to a constant from a constant), A' = c − k A, A(0) = a0:
//!   A(t) = (2 kin / k)(1 − e^{−k t}) + a0 e^{−k t}.
//! - `ia_rest`: x0 := A (the initial amount of A), A' = kin − k A² / x0, steady start from A = a0. At the
//!   self-consistent rest x0 = A*, so A* = kin / k (one solve at x0 = a0 gives sqrt(kin a0 / k) instead);
//!   dA*/dkin = 1/k, dA*/dk = −kin/k². B' = A − B (B* = A*) carries it to a second block.
use pkt_sim::integrate::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

fn ia_default() -> Compiled {
    Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"iad","source":{"sbml_sha256":"0"},
        "constants":[{"id":"kin","value":0.6},{"id":"k","value":0.4},{"id":"c","value":0.0}],"discrete":[],
        "states":[{"id":"A","initial":0.3}],"assignments":[],
        "initial_assignments":[{"target":"c","math":["*",2.0,"kin"]}],
        "reactions":[{"id":"r","rate":["-","c",["*","k","A"]],"stoichiometry":[["A",1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#,
    )
    .unwrap()
}

fn ia_rest(a0: f64) -> Compiled {
    ia_rest_p(a0, 1.0)
}

/// r_out = k A (A / x0)^p: the iteration contracts by p / (p + 1) (A_{n+1}^{p+1} = (kin / k) A_n^p)
fn ia_rest_p(a0: f64, p: f64) -> Compiled {
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"iar","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"kin","value":0.6}},{{"id":"k","value":0.4}},{{"id":"x0","value":0.0}}],"discrete":[],
        "states":[{{"id":"A","initial":{a0}}},{{"id":"B","initial":0.1}}],"assignments":[],
        "initial_assignments":[{{"target":"x0","math":"A"}}],
        "reactions":[{{"id":"r_in","rate":"kin","stoichiometry":[["A",1]]}},
                     {{"id":"r_out","rate":["*","k",["*","A",["pow",["/","A","x0"],{p}]]],"stoichiometry":[["A",-1]]}},
                     {{"id":"r_b","rate":["-","A","B"],"stoichiometry":[["B",1]]}}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[],
        "steady_state":{{"t_hold":0.0,"tol":1e-8}}}}"#
    ))
    .unwrap()
}

const TIMES: [f64; 4] = [0.0, 0.5, 2.0, 6.0];

fn opts(m: Method) -> SimOptions {
    SimOptions { rtol: 1e-10, atol: 1e-12, method: m, ..Default::default() }
}

#[test]
fn sensitivities_through_an_initial_assignment_to_a_constant() {
    let c = ia_default();
    let a = c.reg_of("A").unwrap();
    let (kin, k, a0) = (0.6, 0.4, 0.3);
    for m in [Method::KenCarp5, Method::Tsit5] {
        let (out, d) = c.jacobian_lanes::<2>(&[kin, k, 0.0], &[0, 1], &TIMES, &[a], &opts(m)).unwrap();
        let mut worst = 0.0f64;
        for (i, &t) in TIMES.iter().enumerate() {
            let e = (-k * t).exp();
            assert!((out[i][0] - ((2.0 * kin / k) * (1.0 - e) + a0 * e)).abs() < 1e-8);
            let dkin = 2.0 / k * (1.0 - e);
            let dk = -2.0 * kin / (k * k) * (1.0 - e) + (2.0 * kin / k) * t * e - a0 * t * e;
            worst = worst.max((d[i][0][0] - dkin).abs()).max((d[i][0][1] - dk).abs());
        }
        eprintln!("{m:?}: worst {worst:.1e}");
        assert!(worst < 1e-7, "{m:?}: {worst:e}");
    }
}

#[test]
fn adjoint_gradient_through_an_initial_assignment_to_a_constant() {
    use pkt_sim::grad::adjoint::{Adjoint, Checkpoint};
    let c = ia_default();
    let a = c.reg_of("A").unwrap();
    let (kin, k, a0) = (0.6, 0.4, 0.3);
    // L = sum over the times of A(t)
    let loss = |v: &[Vec<[f64; 1]>]| ([v.iter().map(|r| r[0][0]).sum::<f64>()], v.iter().map(|_| vec![[1.0]]).collect());
    let mut want = [0.0f64; 2];
    for &t in &TIMES {
        let e = (-k * t).exp();
        want[0] += 2.0 / k * (1.0 - e);
        want[1] += -2.0 * kin / (k * k) * (1.0 - e) + (2.0 * kin / k) * t * e - a0 * t * e;
    }
    for m in [Method::KenCarp5, Method::Tsit5] {
        for adj in [Adjoint::Discrete(Checkpoint::All), Adjoint::Interpolated, Adjoint::Backsolve] {
            let g = c.gradient::<1>(None, &TIMES, &[a], &opts(m), adj, &loss).unwrap();
            let got = [g.grad[0][0], g.grad[1][0]];
            // the continuous adjoints carry their interpolation error (as in tests/adjoints.rs: 1e-5 of the scale)
            let tol = if matches!(adj, Adjoint::Discrete(_)) { 1e-6 } else { 1e-5 } * want[0].abs().max(want[1].abs());
            assert!((got[0] - want[0]).abs() < tol && (got[1] - want[1]).abs() < tol, "{m:?} {adj:?}: {got:?} vs {want:?}");
            // c is set by its initial assignment: its given value does not matter
            assert_eq!(g.grad[2][0], 0.0);
        }
    }
}

#[test]
fn the_rest_state_of_its_own_initial_assignments() {
    // A* = kin / k, B* = A*, for every guess; the run stays there (x0 = A* from then on)
    let (kin, k) = ([0.6, 0.9, 1.3, 0.2], [0.4, 0.7, 0.25, 1.1]);
    let cs: Vec<[f64; 4]> = vec![kin, k, [0.0; 4]];
    for a0 in [0.05, 1.0, 20.0] {
        let c = ia_rest(a0);
        let (a, b, x0) = (c.reg_of("A").unwrap(), c.reg_of("B").unwrap(), c.reg_of("x0").unwrap());
        for m in [Method::KenCarp5, Method::Tsit5, Method::Radau5, Method::Bdf, Method::Lsoda] {
            let r = c.simulate::<4>(Some(&cs), &TIMES, &[a, b, x0], &opts(m)).unwrap();
            for (i, _) in TIMES.iter().enumerate() {
                for q in 0..4 {
                    let want = kin[q] / k[q];
                    for j in 0..3 {
                        let got = r.values[i][j][q];
                        assert!((got - want).abs() <= 1e-9 * want, "a0 {a0} {m:?} lane {q} out {j}: {got} vs {want}");
                    }
                }
            }
            assert!(r.steady.as_ref().is_some_and(|s| s.accepted.iter().all(|&x| x)));
        }
        // the rest state alone
        let (y, info) = c.rest_state_at::<4>(Some(&cs), 0.0).unwrap();
        assert!(info.accepted.iter().all(|&x| x));
        for q in 0..4 {
            assert!((y[0][q] - kin[q] / k[q]).abs() <= 1e-10 * kin[q] / k[q], "{:?}", y[0]);
        }
    }
}

#[test]
fn lanes_are_independent() {
    // each lane as if alone, bit for bit (lanes settle at different rounds)
    let c = ia_rest(5.0);
    let a = c.reg_of("A").unwrap();
    let (kin, k) = ([0.6, 0.9, 1.3, 0.2], [0.4, 0.7, 0.25, 1.1]);
    let cs: Vec<[f64; 4]> = vec![kin, k, [0.0; 4]];
    let r4 = c.simulate::<4>(Some(&cs), &TIMES, &[a], &opts(Method::KenCarp5)).unwrap();
    for q in 0..4 {
        let c1: Vec<[f64; 1]> = vec![[kin[q]], [k[q]], [0.0]];
        let r1 = c.simulate::<1>(Some(&c1), &TIMES, &[a], &opts(Method::KenCarp5)).unwrap();
        for i in 0..TIMES.len() {
            assert_eq!(r4.values[i][0][q].to_bits(), r1.values[i][0][0].to_bits(), "lane {q} time {i}");
        }
    }
}

#[test]
fn sensitivities_of_the_settled_rest_state() {
    // dA/dkin = 1/k, dA/dk = -kin/k^2 at every time (the run stays at the rest state); B the same
    let c = ia_rest(3.0);
    let (a, b) = (c.reg_of("A").unwrap(), c.reg_of("B").unwrap());
    let (kin, k) = (0.6, 0.4);
    for m in [Method::KenCarp5, Method::Sdirk4, Method::Tsit5] {
        let (out, d) = c.jacobian_lanes::<2>(&[kin, k, 0.0], &[0, 1], &TIMES, &[a, b], &opts(m)).unwrap();
        for i in 0..TIMES.len() {
            for j in 0..2 {
                assert!((out[i][j] - kin / k).abs() < 1e-9);
                let (dkin, dk) = (d[i][j][0], d[i][j][1]);
                assert!((dkin - 1.0 / k).abs() < 1e-7 && (dk + kin / (k * k)).abs() < 1e-7, "{m:?} t{i} out {j}: {dkin} {dk}");
            }
        }
    }
}

#[test]
fn a_rest_state_that_does_not_settle_is_refused() {
    // p = 200: the iteration contracts by 200/201 per solve; from A = 20 toward kin/k = 1.5 it is still far after 50
    let c = ia_rest_p(20.0, 200.0);
    let a = c.reg_of("A").unwrap();
    let e = c.simulate::<1>(None, &TIMES, &[a], &opts(Method::KenCarp5)).unwrap_err();
    assert!(format!("{e:?}").contains("did not settle in 50 solves"), "{e:?}");
    // p = 1 settles
    assert!(ia_rest_p(20.0, 1.0).simulate::<1>(None, &TIMES, &[a], &opts(Method::KenCarp5)).is_ok());
}
