//! Pre-equilibration (`SimOptions::preequilibration`, PEtab's `preequilibrationConditionId`) on an invented model
//! with a closed form: A' = drive − k A with the constant assignment drive = kin u, and B with B(t0) = u (an initial
//! assignment) and no rate. Pre-equilibrated at u = 1, run at u = 2:
//! A* = kin / k, A(t) = (kin / k)(2 − e^{−k t}), B = 1 throughout (its initial assignment under the override).
//! Checks: every method against the closed form, lanes with different constants, the reaction rate, forward
//! sensitivities against the analytic derivatives, the same bits as the model's own steady-state start when the
//! overrides change nothing, and the refusals.
use pkt_sim::grad::adjoint::{Adjoint, Checkpoint};
use pkt_sim::integrate::rk::Method;
use pkt_sim::solver::{Compiled, PreEquilibration, SimOptions};

fn model(steady: bool) -> Compiled {
    let st = if steady { r#","steady_state":{"t_hold":0.0,"tol":1e-12}"# } else { "" };
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"pe","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"kin","value":0.6}},{{"id":"k","value":0.4}},{{"id":"u","value":2.0}}],"discrete":[],
        "states":[{{"id":"A","initial":0.3}},{{"id":"B","initial":null}}],
        "assignments":[{{"target":"drive","math":["*","kin","u"]}}],
        "initial_assignments":[{{"target":"B","math":"u"}}],
        "reactions":[{{"id":"r_in","rate":"drive","stoichiometry":[["A",1]]}},
                     {{"id":"r_out","rate":["*","k","A"],"stoichiometry":[["A",-1]]}}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]{st}}}"#
    ))
    .unwrap()
}

const TIMES: [f64; 5] = [0.0, 0.5, 1.0, 3.0, 8.0];

fn pre() -> Option<PreEquilibration> {
    Some(PreEquilibration { constants: vec![(2, 1.0)], tol: 1e-12 })
}

fn opts(m: Method) -> SimOptions {
    SimOptions { rtol: 1e-10, atol: 1e-12, method: m, preequilibration: pre(), ..Default::default() }
}

fn exact(kin: f64, k: f64, t: f64) -> f64 {
    kin / k * (2.0 - (-k * t).exp())
}

#[test]
fn closed_form_every_method_lanes_and_rates() {
    let c = model(false);
    let (a, b, rin, rout) = (c.reg_of("A").unwrap(), c.reg_of("B").unwrap(), c.reg_of("r_in").unwrap(), c.reg_of("r_out").unwrap());
    let kin = [0.6, 0.9, 1.3, 0.2];
    let kk = [0.4, 0.7, 0.25, 1.1];
    let cs: Vec<[f64; 4]> = vec![kin, kk, [2.0; 4]];
    for m in [Method::KenCarp5, Method::Sdirk4, Method::Tsit5, Method::Radau5, Method::Bdf, Method::Lsoda] {
        let r = c.simulate::<4>(Some(&cs), &TIMES, &[a, b, rin, rout], &opts(m)).unwrap();
        let mut worst = 0.0f64;
        for (i, &t) in TIMES.iter().enumerate() {
            for q in 0..4 {
                let want = exact(kin[q], kk[q], t);
                worst = worst.max((r.values[i][0][q] - want).abs() / want);
                assert_eq!(r.values[i][1][q], 1.0, "{m:?}: B keeps its initial assignment under the override");
                // the rates under the run's constants: drive = 2 kin, k A
                assert_eq!(r.values[i][2][q], 2.0 * kin[q]);
                assert_eq!(r.values[i][3][q], kk[q] * r.values[i][0][q]);
            }
        }
        eprintln!("{m:?}: worst {worst:.1e}");
        assert!(worst < 1e-7, "{m:?} {worst:e}");
        assert!(r.steady.as_ref().is_some_and(|s| s.accepted.iter().all(|&x| x)));
    }
}

#[test]
fn sensitivities_against_the_analytic_derivatives() {
    let c = model(false);
    let a = c.reg_of("A").unwrap();
    let (kin, k) = (0.6, 0.4);
    for m in [Method::KenCarp5, Method::Sdirk4, Method::Tsit5] {
        let (out, d) = c.jacobian_lanes::<2>(&[kin, k, 2.0], &[0, 1], &TIMES, &[a], &opts(m)).unwrap();
        let mut worst = 0.0f64;
        for (i, &t) in TIMES.iter().enumerate() {
            assert!((out[i][0] - exact(kin, k, t)).abs() < 1e-8);
            let e = (-k * t).exp();
            let dkin = (2.0 - e) / k;
            let dk = -kin / (k * k) * (2.0 - e) + kin / k * t * e;
            worst = worst.max((d[i][0][0] - dkin).abs() / dkin.abs()).max((d[i][0][1] - dk).abs() / dk.abs());
        }
        eprintln!("{m:?}: sensitivities worst {worst:.1e}");
        assert!(worst < 1e-7, "{m:?} {worst:e}");
    }
}

#[test]
fn no_op_overrides_are_the_steady_start_bit_for_bit() {
    // overriding u with its own value: the model's steady-state start, the same registers
    let (pe, st) = (model(false), model(true));
    let a = pe.reg_of("A").unwrap();
    for m in [Method::KenCarp5, Method::Tsit5, Method::Bdf] {
        let o = SimOptions { preequilibration: Some(PreEquilibration { constants: vec![(2, 2.0)], tol: 1e-12 }), ..opts(m) };
        let r1 = pe.simulate::<1>(None, &TIMES, &[a], &o).unwrap();
        let r2 = st.simulate::<1>(None, &TIMES, &[a], &SimOptions { preequilibration: None, ..opts(m) }).unwrap();
        let bits = |r: &pkt_sim::solver::SimResult<1>| r.values.iter().map(|v| v[0][0].to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&r1), bits(&r2), "{m:?}");
        // and the sensitivities
        if m.has_forward_sensitivities() {
            let (_, d1) = pe.jacobian_lanes::<2>(&[0.6, 0.4, 2.0], &[0, 1], &TIMES, &[a], &o).unwrap();
            let (_, d2) = st.jacobian_lanes::<2>(&[0.6, 0.4, 2.0], &[0, 1], &TIMES, &[a], &SimOptions { preequilibration: None, ..opts(m) }).unwrap();
            assert_eq!(d1, d2, "{m:?}");
        }
    }
}

#[test]
fn refusals() {
    let c = model(false);
    let a = c.reg_of("A").unwrap();
    let o = opts(Method::KenCarp5);
    // the overridden constant differentiated
    assert!(c.jacobian_lanes::<2>(&[0.6, 0.4, 2.0], &[2], &TIMES, &[a], &o).is_err());
    // a model with its own steady start
    assert!(model(true).simulate::<1>(None, &TIMES, &[a], &o).is_err());
    // bad overrides and tolerance
    for p in [
        PreEquilibration { constants: vec![(9, 1.0)], tol: 1e-12 },
        PreEquilibration { constants: vec![(2, f64::NAN)], tol: 1e-12 },
        PreEquilibration { constants: vec![(2, 1.0)], tol: 0.0 },
    ] {
        assert!(c.simulate::<1>(None, &TIMES, &[a], &SimOptions { preequilibration: Some(p), ..o.clone() }).is_err());
    }
    // adjoints
    let loss = |v: &[Vec<[f64; 1]>]| ([v.iter().map(|r| r[0][0]).sum::<f64>()], v.iter().map(|_| vec![[1.0]]).collect());
    assert!(c.gradient::<1>(None, &TIMES, &[a], &o, Adjoint::Discrete(Checkpoint::All), &loss).is_err());
}

#[test]
fn sensitivities_with_outputs_at_t0_only() {
    // no output after t0: no step is taken; the tangents are those of the (pre-equilibrated) start
    let c = model(false);
    let a = c.reg_of("A").unwrap();
    for pre in [None, pre()] {
        for m in [Method::KenCarp5, Method::Tsit5] {
            let o = SimOptions { preequilibration: pre.clone(), ..opts(m) };
            let (out, d) = c.jacobian_lanes::<2>(&[0.6, 0.4, 2.0], &[0, 1], &[0.0], &[a], &o).unwrap();
            if pre.is_some() {
                // A(0) = A* = kin/k: d/dkin = 1/k, d/dk = −kin/k²
                assert!((out[0][0] - 1.5).abs() < 1e-10);
                assert!((d[0][0][0] - 2.5).abs() < 1e-8 && (d[0][0][1] + 3.75).abs() < 1e-8, "{:?}", d[0][0]);
            } else {
                assert_eq!((out[0][0], d[0][0][0], d[0][0][1]), (0.3, 0.0, 0.0));
            }
        }
    }
}

#[test]
fn initial_assignments_to_constants_with_preequilibration_are_refused() {
    // v := u (an initial assignment to a constant): overriding u in the pre phase would leave v at its pre value
    let m = r#"{"format":"phoskintime-core-model/1","id":"ia","source":{"sbml_sha256":"0"},
        "constants":[{"id":"u","value":1.0},{"id":"v","value":0.0},{"id":"k","value":0.5}],"discrete":[],
        "states":[{"id":"A","initial":0.0}],"assignments":[],
        "initial_assignments":[{"target":"v","math":"u"}],
        "reactions":[{"id":"r","rate":["-","v",["*","k","A"]],"stoichiometry":[["A",1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#;
    let c = Compiled::from_json(m).unwrap();
    let ci = |n: &str| c.const_ids.iter().position(|x| x == n).unwrap();
    let (u, v) = (ci("u"), ci("v"));
    assert_eq!(c.initial_assignment_constants(), &[(v, vec![u, v])]);
    for i in [u, v] {
        let o = SimOptions {
            preequilibration: Some(PreEquilibration { constants: vec![(i, 3.0)], tol: 1e-10 }),
            ..opts(Method::KenCarp5)
        };
        let e = c.simulate::<1>(None, &[0.0, 1.0], &[], &o).unwrap_err();
        assert!(format!("{e:?}").contains("initial assignment"), "{e:?}");
    }
    // a constant the initial assignment does not read is fine
    let k = ci("k");
    let o = SimOptions { preequilibration: Some(PreEquilibration { constants: vec![(k, 0.25)], tol: 1e-10 }), ..opts(Method::KenCarp5) };
    let a = c.reg_of("A").unwrap();
    let r = c.simulate::<1>(None, &[0.0, 1.0], &[a], &o).unwrap();
    // pre: A* = v / 0.25 = 4; run: A(t) = 2 + 2 e^{−t/2}
    assert!((r.values[0][0][0] - 4.0).abs() < 1e-8 && (r.values[1][0][0] - (2.0 + 2.0 * (-0.5f64).exp())).abs() < 1e-7);
}
