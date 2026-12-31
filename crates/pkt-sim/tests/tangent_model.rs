//! Second-order sensitivities by the tangent model (`pkt_model::tangent::tangent_model`, G-10): on an invented
//! model with powers, a Michaelis-Menten law, an exponential and an assignment, the tangent states equal the
//! forward sensitivities along v, and their own forward sensitivities equal central differences of those along v
//! (the Hessian of every state times v).
use pkt_model::tangent::tangent_model;
use pkt_model::Model;
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

const M: &str = r#"{"format":"phoskintime-core-model/1","id":"t","source":{"sbml_sha256":"0"},
    "constants":[{"id":"k1","value":0.8},{"id":"vm","value":1.3},{"id":"km","value":0.4}],"discrete":[],
    "states":[{"id":"A","initial":1.0},{"id":"B","initial":0.2},{"id":"C","initial":0.0}],
    "assignments":[{"target":"tot","math":["+","A","B"]}],"initial_assignments":[],
    "reactions":[{"id":"r1","rate":["*","k1",["pow","A",1.5]],"stoichiometry":[["A",-1],["B",1]]},
                 {"id":"r2","rate":["/",["*","vm","B"],["+","km","B"]],"stoichiometry":[["B",-1],["C",1]]},
                 {"id":"r3","rate":["*",0.1,["exp",["neg",["*","km","C"]]],"tot"],"stoichiometry":[["C",-1],["A",1]]}],
    "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#;

const P: [f64; 3] = [0.8, 1.3, 0.4];
const V: [f64; 3] = [0.3, -0.7, 1.1];

fn opts(m: Method) -> SimOptions {
    SimOptions { method: m, rtol: 1e-12, atol: 1e-14, ..Default::default() }
}

/// S(p) v at the output times, one row per time, one entry per selection
fn sv(c: &Compiled, p: &[f64], times: &[f64], names: &[&str], m: Method) -> Vec<Vec<f64>> {
    let sel: Vec<u32> = names.iter().map(|s| c.reg_of(s).unwrap()).collect();
    let pl: Vec<[f64; 1]> = p.iter().map(|&v| [v]).collect();
    let s = c.sensitivities::<1>(Some(&pl), times, &sel, &opts(m)).unwrap();
    s.dvalues.iter().map(|row| row.iter().map(|d| (0..3).map(|j| d[j][0] * V[j]).sum()).collect()).collect()
}

#[test]
fn tangent_model_gives_hessian_vector_products() {
    let model = Model::from_json(M).unwrap();
    let c = Compiled::new(&model).unwrap();
    let tm = tangent_model(&model, "tan__").unwrap();
    let ct = Compiled::new(&tm).unwrap();
    let times = [0.0, 0.5, 1.5, 4.0];
    let names = ["A", "B", "C", "tot"];
    let tnames: Vec<String> = names.iter().map(|n| format!("tan__{n}")).collect();
    let tsel: Vec<u32> = tnames.iter().map(|s| ct.reg_of(s).unwrap()).collect();
    for m in [Method::Tsit5, Method::KenCarp5] {
        let mut pt: Vec<[f64; 1]> = P.iter().map(|&v| [v]).collect();
        pt.extend(V.iter().map(|&v| [v]));
        // first order: the tangent states are S v
        let run = ct.simulate::<1>(Some(&pt), &times, &tsel, &opts(m)).unwrap();
        let want = sv(&c, &P, &times, &names, m);
        let mut e1 = 0.0f64;
        for (row, w) in run.values.iter().zip(&want) {
            for (a, b) in row.iter().zip(w) {
                e1 = e1.max((a[0] - b).abs());
            }
        }
        // second order: d(tangent)/d p_j against central differences of S v
        let h2 = ct.sensitivities::<1>(Some(&pt), &times, &tsel, &opts(m)).unwrap();
        let mut e2 = 0.0f64;
        let mut scale = 0.0f64;
        for j in 0..3 {
            let h = 1e-4;
            let (mut pp, mut pm) = (P, P);
            pp[j] += h;
            pm[j] -= h;
            let (a, b) = (sv(&c, &pp, &times, &names, m), sv(&c, &pm, &times, &names, m));
            for t in 0..times.len() {
                for k in 0..names.len() {
                    let fd = (a[t][k] - b[t][k]) / (2.0 * h);
                    scale = scale.max(fd.abs());
                    e2 = e2.max((h2.dvalues[t][k][j][0] - fd).abs());
                }
            }
        }
        eprintln!("{}: |s - S v| {e1:.2e}, |H v - fd| {e2:.2e} (scale {scale:.2e})", m.name());
        assert!(e1 < 1e-9, "{}: {e1}", m.name());
        assert!(e2 < 1e-6 * scale.max(1.0), "{}: {e2}", m.name());
    }
}

#[test]
fn tangent_model_refusals() {
    let with_event = M.replace(r#""events":[]"#, r#""events":[{"id":"e","trigger":["gt","A",2],"persistent":true,"initial_value":false,"use_values_from_trigger_time":true,"assignments":[]}]"#);
    assert!(tangent_model(&Model::from_json(&with_event).unwrap(), "tan__").is_err());
    assert!(tangent_model(&Model::from_json(M).unwrap(), "k").is_err(), "prefix that starts an id");
}
