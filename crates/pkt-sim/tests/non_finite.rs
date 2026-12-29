//! SBML's non-finite numbers, written by the SBML reader as Python's JSON tokens: in constants and expressions.
use pkt_sim::solver::{Compiled, SimOptions};

#[test]
fn non_finite_constants_and_literals() {
    let c = Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"nf","source":{"sbml_sha256":"0"},
        "constants":[{"id":"p","value":Infinity},{"id":"q","value":-Infinity},{"id":"r","value":NaN}],"discrete":[],
        "states":[],"assignments":[{"target":"a","math":["*",2,Infinity]},{"target":"b","math":["+","r",1]},
                                   {"target":"d","math":["abs",NaN]}],
        "initial_assignments":[],"reactions":[],"rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#,
    )
    .unwrap();
    let sel: Vec<u32> = ["p", "q", "r", "a", "b", "d"].iter().map(|n| c.reg_of(n).unwrap()).collect();
    let r = c.simulate::<1>(None, &[0.0, 1.0], &sel, &SimOptions::default()).unwrap();
    for row in &r.values {
        let v: Vec<f64> = row.iter().map(|x| x[0]).collect();
        assert_eq!((v[0], v[1], v[3]), (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY));
        assert!(v[2].is_nan() && v[4].is_nan() && v[5].is_nan(), "{v:?}");
    }
}
