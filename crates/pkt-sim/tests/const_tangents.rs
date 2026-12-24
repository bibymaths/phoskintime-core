//! Forward sensitivities of a model with a constant assignment whose tangent is structurally zero (a comparison):
//! the stage loop computes the constant assignments' tangents once per direction and the time-varying ones per
//! stage, and must leave the zero one out exactly as the combined tape does. Here it multiplies `1 / time`, which
//! is infinite at t = 0: a seeded zero tangent would give 0 * inf = NaN.
//! Invented model: A' = −k A g, g = 1 / (1 + h), h = flag / time, flag = (u > 0) = 1, so g = t / (1 + t) and
//! ln A = −k (t − ln(1 + t)): dA/dk = −(t − ln(1 + t)) A, dA/du = 0.
use pkt_sim::integrate::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

fn model() -> Compiled {
    Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"cz","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k","value":0.4},{"id":"u","value":2.0}],"discrete":[],
        "states":[{"id":"A","initial":1.0}],
        "assignments":[{"target":"flag","math":["gt","u",0.0]},
                       {"target":"h","math":["*","flag",["/",1.0,"time"]]},
                       {"target":"g","math":["/",1.0,["+",1.0,"h"]]}],
        "initial_assignments":[],
        "reactions":[{"id":"r","rate":["*","k","A","g"],"stoichiometry":[["A",-1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#,
    )
    .unwrap()
}

#[test]
fn structurally_zero_constant_tangent_is_left_out() {
    let c = model();
    let a = c.reg_of("A").unwrap();
    let k = 0.4;
    let times = [0.5, 1.0, 3.0];
    for m in [Method::KenCarp5, Method::Sdirk4, Method::Tsit5] {
        let o = SimOptions { rtol: 1e-10, atol: 1e-12, method: m, ..Default::default() };
        let (out, d) = c.jacobian_lanes::<2>(&[k, 2.0], &[0, 1], &times, &[a], &o).unwrap();
        for (i, &t) in times.iter().enumerate() {
            let x = (-k * (t - (1.0 + t).ln())).exp();
            let dk = -(t - (1.0 + t).ln()) * x;
            assert!((out[i][0] - x).abs() < 1e-8, "{m:?} t={t}: A {} vs {x}", out[i][0]);
            assert!((d[i][0][0] - dk).abs() < 1e-6 * dk.abs(), "{m:?} t={t}: dA/dk {} vs {dk}", d[i][0][0]);
            assert_eq!(d[i][0][1], 0.0, "{m:?} t={t}: dA/du");
        }
    }
}
