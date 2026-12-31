//! The GPU ensemble path (G-18): the generated WGSL parses and validates (naga, no device needed); on a device
//! (ignored by default: `cargo test -p pkt-gpu --release -- --ignored`, e.g. on Mesa's llvmpipe with
//! `WGPU_BACKEND=gl`), 512 sets of an invented phosphorylation cascade against the CPU core at tight tolerance.
use pkt_gpu::{wgsl, GpuEnsemble, GpuOptions, SetStatus};
use pkt_model::model::Model;
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

fn model() -> Model {
    Model::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"g","source":{"sbml_sha256":"0"},
    "constants":[{"id":"k1","value":2.0},{"id":"km","value":0.3},{"id":"k2","value":1.1},{"id":"kd","value":0.4},
                 {"id":"s0","value":1.0},{"id":"n","value":2.0}],
    "discrete":[],"states":[{"id":"S","initial":null},{"id":"P","initial":0.0},{"id":"PP","initial":0.0},{"id":"R","initial":0.1}],
    "assignments":[{"target":"drive","math":["piecewise",["*",1.5,"k1"],["and",["gt","time",1.0],["lt","time",3.0]],"k1"]},
                   {"target":"tot","math":["+","S","P","PP"]}],
    "initial_assignments":[{"target":"S","math":"s0"}],
    "reactions":[{"id":"r1","rate":["/",["*","drive","S"],["+","km","S"]],"stoichiometry":[["S",-1],["P",1]]},
                 {"id":"r2","rate":["*","k2",["pow","P","n"]],"stoichiometry":[["P",-1],["PP",1]]},
                 {"id":"r3","rate":["*","kd","PP"],"stoichiometry":[["PP",-1],["S",1]]}],
    "rate_rules":[{"target":"R","math":["-",["*",0.5,["exp",["neg","PP"]]],["*",0.2,"R"]]}],
    "events":[],"observables":[],"breakpoints":[1.0,3.0]}"#,
    )
    .unwrap()
}

const SEL: [&str; 5] = ["S", "P", "PP", "R", "tot"];

#[test]
fn generated_shader_validates() {
    let src = wgsl(&model(), &SEL).unwrap();
    let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}\n{src}", e.emit_to_string(&src)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}\n{src}"));
}

#[test]
fn refuses_what_it_cannot_run() {
    let mut m = model();
    m.rate_rules[0].math = pkt_model::expr::Expr::Op(pkt_model::expr::Op::Factorial, vec![pkt_model::expr::Expr::Num(3.0)]);
    assert!(wgsl(&m, &SEL).is_err());
    assert!(wgsl(&model(), &["nope"]).is_err());
}

#[test]
#[ignore = "needs a GPU adapter (any wgpu backend; Mesa llvmpipe with WGPU_BACKEND=gl works)"]
fn ensemble_matches_the_cpu_core() {
    let m = model();
    let g = GpuEnsemble::new(&m, &SEL).unwrap();
    eprintln!("adapter: {}", g.adapter());
    let times: Vec<f64> = (1..=20).map(|i| 0.25 * i as f64).collect();
    let sets: Vec<Vec<f64>> = (0..512)
        .map(|k| {
            let f = |a: f64, i: f64| a * (1.0 + 0.4 * libm_sin(i * k as f64));
            vec![f(2.0, 0.37), f(0.3, 0.71), f(1.1, 1.13), f(0.4, 0.29), f(1.0, 0.53), 2.0]
        })
        .collect();
    let o = GpuOptions { rtol: 1e-5, atol: 1e-8, ..Default::default() };
    let r = g.simulate(&sets, &times, &o).unwrap();
    let c = Compiled::new(&m).unwrap();
    let sel: Vec<u32> = SEL.iter().map(|s| c.reg_of(s).unwrap()).collect();
    let co = SimOptions { method: Method::Tsit5, rtol: 1e-11, atol: 1e-13, ..Default::default() };
    let mut worst = 0.0f64;
    let mut where_ = (0, 0, 0, 0.0, 0.0);
    for (k, set) in sets.iter().enumerate() {
        assert_eq!(r.status[k], SetStatus::Ok, "set {k}");
        let lanes: Vec<[f64; 1]> = set.iter().map(|&v| [v]).collect();
        let cpu = c.simulate::<1>(Some(&lanes), &times, &sel, &co).unwrap();
        for (ti, row) in cpu.values.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                let e = (r.values[k][ti][j] - v[0]).abs() / (v[0].abs() + 1e-3);
                if e > worst {
                    where_ = (k, ti, j, r.values[k][ti][j], v[0]);
                }
                worst = worst.max(e);
            }
        }
    }
    eprintln!("512 sets x 20 times x 5 outputs: worst relative difference to the CPU core {worst:.2e} (set, time, output, gpu, cpu) {where_:?} {:?}", sets[where_.0]);
    assert!(worst < 1e-3, "{worst}");
}

fn libm_sin(x: f64) -> f64 {
    // a small invented spread of the sets (no platform math needed for exactness here)
    let mut x = x % std::f64::consts::TAU;
    if x > std::f64::consts::PI {
        x -= std::f64::consts::TAU;
    }
    x - x * x * x / 6.0 + x.powi(5) / 120.0 - x.powi(7) / 5040.0
}
