//! Single-precision block factors (`SimOptions::factor_precision`, G-18) on Robertson's stiff problem and an
//! invented chain: the path is taken (other bits than double factors), the outputs stay within the tolerance of a
//! tight reference, a run repeats bit for bit, and the refusals.
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, FactorPrecision, SimOptions};

fn robertson() -> Compiled {
    Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"rob","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k1","value":0.04},{"id":"k2","value":3e7},{"id":"k3","value":1e4}],"discrete":[],
        "states":[{"id":"A","initial":1.0},{"id":"B","initial":0.0},{"id":"C","initial":0.0}],"assignments":[],
        "initial_assignments":[],
        "reactions":[{"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]},
                     {"id":"r2","rate":["*","k2","B","B"],"stoichiometry":[["B",-1],["C",1]]},
                     {"id":"r3","rate":["*","k3","B","C"],"stoichiometry":[["B",-1],["C",-1],["A",1],["C",1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#,
    )
    .unwrap()
}

#[test]
fn single_factors_meet_the_tolerance() {
    let c = robertson();
    let sel: Vec<u32> = ["A", "B", "C"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    let times = [0.0, 0.4, 4.0, 40.0, 400.0, 4e4];
    let rf = c.simulate::<1>(None, &times, &sel, &SimOptions { method: Method::KenCarp5, rtol: 1e-12, atol: 1e-16, ..Default::default() }).unwrap();
    for m in [Method::Sdirk4, Method::KenCarp5, Method::Kvaerno5, Method::KenCarp4] {
        for rtol in [1e-6, 1e-9] {
            let d = SimOptions { method: m, rtol, atol: rtol * 1e-6, ..Default::default() };
            let s = SimOptions { factor_precision: FactorPrecision::Single, ..d.clone() };
            let (a, b) = (c.simulate::<1>(None, &times, &sel, &d).unwrap(), c.simulate::<1>(None, &times, &sel, &s).unwrap());
            let b2 = c.simulate::<1>(None, &times, &sel, &s).unwrap();
            let rel = |x: &pkt_sim::solver::SimResult<1>| {
                x.values
                    .iter()
                    .zip(&rf.values)
                    .flat_map(|(p, q)| p.iter().zip(q).map(|(u, v)| (u[0] - v[0]).abs() / (v[0].abs() + 1e-6 * rtol.sqrt())))
                    .fold(0.0, f64::max)
            };
            let (ea, eb) = (rel(&a), rel(&b));
            let differs = a.values.iter().flatten().zip(b.values.iter().flatten()).any(|(p, q)| p[0].to_bits() != q[0].to_bits());
            eprintln!("{} rtol {rtol:e}: double err {ea:.2e}, single err {eb:.2e}, bits differ {differs}", m.name());
            assert!(differs, "{}: the single path was not taken", m.name());
            assert!(eb <= 10.0 * ea.max(rtol), "{} rtol {rtol}: single {eb} vs double {ea}", m.name());
            for (p, q) in b.values.iter().flatten().zip(b2.values.iter().flatten()) {
                assert_eq!(p[0].to_bits(), q[0].to_bits());
            }
        }
    }
}

#[test]
fn single_factors_are_refused_where_they_do_not_apply() {
    let c = robertson();
    let sel = [c.reg_of("A").unwrap()];
    for m in [Method::Tsit5, Method::Bdf, Method::Rodas5P] {
        let o = SimOptions { method: m, factor_precision: FactorPrecision::Single, ..Default::default() };
        assert!(c.simulate::<1>(None, &[0.0, 1.0], &sel, &o).is_err(), "{}", m.name());
    }
    let o = SimOptions { method: Method::KenCarp5, factor_precision: FactorPrecision::Single, ..Default::default() };
    assert!(c.sensitivities::<1>(None, &[0.0, 1.0], &sel, &o).is_err());
}
