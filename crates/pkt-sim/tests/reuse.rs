//! `SimOptions::reuse` (G-13): the default keeps the core's rule (golden bits elsewhere); CVODE's rule reuses
//! Jacobians across factorisations without moving the result beyond the tolerance (invented stiff model).
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, FactorReuse, SimOptions, StepControl};

fn robertson() -> Compiled {
    let m = r#"{"format":"phoskintime-core-model/1","id":"rob","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k1","value":0.04},{"id":"k2","value":3e7},{"id":"k3","value":1e4}],"discrete":[],
        "states":[{"id":"A","initial":1.0},{"id":"B","initial":0.0},{"id":"C","initial":0.0}],"assignments":[],
        "initial_assignments":[],
        "reactions":[{"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]},
                     {"id":"r2","rate":["*","k2","B","B"],"stoichiometry":[["B",-1],["C",1]]},
                     {"id":"r3","rate":["*","k3","B","C"],"stoichiometry":[["B",-1],["C",-1],["A",1],["C",1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#;
    Compiled::from_json(m).unwrap()
}

#[test]
fn cvode_rule_reuses_jacobians_within_the_tolerance() {
    let c = robertson();
    let sel = [c.reg_of("A").unwrap(), c.reg_of("C").unwrap()];
    let times = [0.0, 0.4, 4.0, 40.0];
    for m in [Method::KenCarp5, Method::Sdirk4, Method::Kvaerno5] {
        let base = SimOptions { method: m, rtol: 1e-8, atol: 1e-12, ..Default::default() };
        let a = c.simulate::<1>(None, &times, &sel, &base).unwrap();
        let explicit_default = SimOptions { reuse: FactorReuse::default(), ..base.clone() };
        let d = c.simulate::<1>(None, &times, &sel, &explicit_default).unwrap();
        assert_eq!(a.values, d.values, "{m:?}: the default rule changed bits");
        let cv = c.simulate::<1>(None, &times, &sel, &SimOptions { reuse: FactorReuse::cvode(), ..base.clone() }).unwrap();
        eprintln!("{m:?}: jac_evals {} -> {}, steps {} -> {}", a.jac_evals, cv.jac_evals, a.steps, cv.steps);
        assert!(cv.jac_evals < a.jac_evals, "{m:?}: no Jacobian reused ({} vs {})", cv.jac_evals, a.jac_evals);
        for i in 0..times.len() {
            for k in 0..2 {
                let (x, y) = (a.values[i][k][0], cv.values[i][k][0]);
                assert!((x - y).abs() <= 1e-6 * x.abs().max(1e-3), "{m:?} t={} {k}: {x} vs {y}", times[i]);
            }
        }
    }
}

#[test]
fn non_default_reuse_is_refused_with_per_lane_control() {
    let c = robertson();
    let sel = [c.reg_of("A").unwrap()];
    let o = SimOptions { reuse: FactorReuse::cvode(), step_control: StepControl::PerLane, method: Method::KenCarp5, ..Default::default() };
    assert!(c.simulate::<4>(None, &[0.0, 1.0], &sel, &o).is_err());
}
