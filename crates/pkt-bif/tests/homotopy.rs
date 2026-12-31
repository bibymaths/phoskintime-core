//! All steady states by homotopy continuation (`pkt_bif::homotopy`, G-17) on invented polynomial models: the
//! Schlögl-type cubic with three positive roots (stable, unstable, stable, checked against long simulations), a
//! conserved pair with one nonnegative root among two, a product system whose Bezout bound of 8 is reached, a Hill
//! self-activation with three roots, and a root of a vanishing denominator dropped.
use pkt_bif::homotopy::{all_steady_states, HomotopyOptions};
use pkt_model::Model;
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

fn model(constants: &str, states: &str, reactions: &str, rate_rules: &str) -> Model {
    Model::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"h","source":{{"sbml_sha256":"0"}},
        "constants":[{constants}],"discrete":[],"states":[{states}],"assignments":[],"initial_assignments":[],
        "reactions":[{reactions}],"rate_rules":[{rate_rules}],"events":[],"observables":[],"breakpoints":[]}}"#
    ))
    .unwrap()
}

/// dx/dt = a x² - b x³ - c x + d with roots 1, 2, 3 (a = 6, b = 1, c = 11, d = 6)
fn schloegl() -> Model {
    model(
        r#"{"id":"a","value":6.0},{"id":"b","value":1.0},{"id":"c","value":11.0},{"id":"d","value":6.0}"#,
        r#"{"id":"X","initial":0.5}"#,
        r#"{"id":"r1","rate":["*","a",["pow","X",2]],"stoichiometry":[["X",1]]},
           {"id":"r2","rate":["*","b","X","X","X"],"stoichiometry":[["X",-1]]},
           {"id":"r3","rate":["*","c","X"],"stoichiometry":[["X",-1]]},
           {"id":"r4","rate":"d","stoichiometry":[["X",1]]}"#,
        "",
    )
}

#[test]
fn schloegl_has_three_steady_states() {
    let m = schloegl();
    let r = all_steady_states(&m, &HomotopyOptions::default()).unwrap();
    eprintln!("paths {} finite {} diverged {} failed {}", r.paths, r.finite, r.diverged, r.failed);
    assert_eq!((r.paths, r.finite, r.failed), (3, 3, 0));
    let ys: Vec<f64> = r.real.iter().map(|s| s.y[0]).collect();
    for (y, want) in ys.iter().zip([1.0, 2.0, 3.0]) {
        assert!((y - want).abs() < 1e-12, "{ys:?}");
    }
    let stable: Vec<bool> = r.real.iter().map(|s| s.max_real_eigenvalue.unwrap() < 0.0).collect();
    assert_eq!(stable, [true, false, true]);
    // long simulations from either side of the unstable root end at the stable ones
    let c = Compiled::new(&m).unwrap();
    let sel = [c.reg_of("X").unwrap()];
    for (x0, want) in [(0.5, 1.0), (1.9, 1.0), (2.1, 3.0), (4.0, 3.0)] {
        let o = SimOptions { method: Method::KenCarp5, rtol: 1e-10, atol: 1e-12, ..Default::default() };
        let run = c.simulate_from(None, &[], &[x0], &[0.0, 200.0], &sel, &o).unwrap();
        assert!((run.values[1][0][0] - want).abs() < 1e-6, "{x0}: {}", run.values[1][0][0]);
    }
    // a constant given another value: d = 0 leaves 0 and the roots of x² - 6x + 11 (complex)
    let r0 = all_steady_states(&m, &HomotopyOptions { constants: vec![("d".into(), 0.0)], ..Default::default() }).unwrap();
    assert_eq!((r0.finite, r0.real.len()), (3, 1));
    assert!(r0.real[0].y[0].abs() < 1e-12);
}

#[test]
fn conserved_pair_uses_the_total() {
    // A -> B (k1 A), 2B -> 2A (k2 B²): A + B = 1 conserved; k1 A = 2 k2 B², B = (-1 + sqrt(1 + 8 k2/k1))/(4 k2/k1)
    let m = model(
        r#"{"id":"k1","value":1.0},{"id":"k2","value":0.5}"#,
        r#"{"id":"A","initial":0.7},{"id":"B","initial":0.3}"#,
        r#"{"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]},
           {"id":"r2","rate":["*","k2","B","B"],"stoichiometry":[["B",-2],["A",2]]}"#,
        "",
    );
    let r = all_steady_states(&m, &HomotopyOptions::default()).unwrap();
    assert_eq!(r.conservation.len(), 1);
    assert!((r.totals[0] / r.conservation[0][0] - 1.0).abs() < 1e-14, "{:?} {:?}", r.conservation, r.totals);
    assert_eq!((r.paths, r.finite, r.failed), (2, 2, 0));
    let nn = r.nonnegative(1e-12);
    assert_eq!(nn.len(), 1);
    // k1 A = 2 k2 B², A = 1 - B: B² + B - 1 = 0
    let b = (-1.0 + 5f64.sqrt()) / 2.0;
    assert!((nn[0].y[1] - b).abs() < 1e-13 && (nn[0].y[0] - (1.0 - b)).abs() < 1e-13, "{:?}", nn[0].y);
    assert!(nn[0].max_real_eigenvalue.unwrap() < 0.0);
}

#[test]
fn product_system_reaches_its_bezout_bound() {
    // dx_i/dt = -(x_i - 1)(x_i - 2 i) for three states: 8 real roots
    let rr: Vec<String> = (1..=3)
        .map(|i| format!(r#"{{"target":"x{i}","math":["neg",["*",["-","x{i}",1],["-","x{i}",{}]]]}}"#, 2 * i))
        .collect();
    let m = model("", r#"{"id":"x1","initial":0},{"id":"x2","initial":0},{"id":"x3","initial":0}"#, "", &rr.join(","));
    let r = all_steady_states(&m, &HomotopyOptions::default()).unwrap();
    assert_eq!((r.paths, r.finite, r.failed, r.real.len()), (8, 8, 0, 8));
    // exactly one stable: every x_i at its upper root
    let stable: Vec<&Vec<f64>> = r.real.iter().filter(|s| s.max_real_eigenvalue.unwrap() < 0.0).map(|s| &s.y).collect();
    assert_eq!(stable.len(), 1);
    for (i, v) in stable[0].iter().enumerate() {
        assert!((v - 2.0 * (i + 1) as f64).abs() < 1e-12);
    }
}

#[test]
fn refuses_what_is_not_rational() {
    let m = model(
        r#"{"id":"k","value":1.0}"#,
        r#"{"id":"X","initial":1}"#,
        r#"{"id":"r","rate":["*","k",["exp","X"]],"stoichiometry":[["X",-1]]}"#,
        "",
    );
    assert!(all_steady_states(&m, &HomotopyOptions::default()).is_err());
}

#[test]
fn hill_self_activation_has_three_steady_states() {
    // dX/dt = s + v X² / (K² + X²) - X, s = 6/11, v = 60/11, K² = 11: cleared, -(X - 1)(X - 2)(X - 3)
    let m = model(
        r#"{"id":"s","value":0.5454545454545454},{"id":"v","value":5.454545454545454},{"id":"K2","value":11.0}"#,
        r#"{"id":"X","initial":0.1}"#,
        r#"{"id":"r0","rate":"s","stoichiometry":[["X",1]]},
           {"id":"r1","rate":["/",["*","v",["pow","X",2]],["+","K2",["pow","X",2]]],"stoichiometry":[["X",1]]},
           {"id":"r2","rate":"X","stoichiometry":[["X",-1]]}"#,
        "",
    );
    let r = all_steady_states(&m, &HomotopyOptions::default()).unwrap();
    eprintln!("hill: paths {} finite {} spurious {} diverged {} failed {}", r.paths, r.finite, r.spurious, r.diverged, r.failed);
    assert_eq!((r.paths, r.finite, r.spurious, r.failed), (3, 3, 0, 0));
    let ys: Vec<f64> = r.real.iter().map(|s| s.y[0]).collect();
    for (y, want) in ys.iter().zip([1.0, 2.0, 3.0]) {
        assert!((y - want).abs() < 1e-10, "{ys:?}");
    }
    let stable: Vec<bool> = r.real.iter().map(|s| s.max_real_eigenvalue.unwrap() < 0.0).collect();
    assert_eq!(stable, [true, false, true]);
    assert!(r.real.iter().all(|s| s.residual < 1e-12));
}

#[test]
fn roots_of_a_vanishing_denominator_are_dropped() {
    // dX/dt = (X² - 1)/(X - 1) - 3 = X - 2: cleared (X - 1)(X - 2), the root 1 is the clearing's
    let m = model(
        "",
        r#"{"id":"X","initial":0}"#,
        "",
        r#"{"target":"X","math":["-",["/",["-",["pow","X",2],1],["-","X",1]],3]}"#,
    );
    let r = all_steady_states(&m, &HomotopyOptions::default()).unwrap();
    assert_eq!((r.paths, r.finite, r.spurious, r.real.len()), (2, 1, 1, 1));
    assert!((r.real[0].y[0] - 2.0).abs() < 1e-12);
}

#[test]
fn paths_to_infinity_are_counted() {
    // x y - 1 = 0, x y + x - 2 = 0: Bezout 4, one finite root (1, 1); the other three paths go to infinity
    let m = model(
        "",
        r#"{"id":"x","initial":0},{"id":"y","initial":0}"#,
        "",
        r#"{"target":"x","math":["-",["*","x","y"],1]},{"target":"y","math":["-",["+",["*","x","y"],"x"],2]}"#,
    );
    let r = all_steady_states(&m, &HomotopyOptions::default()).unwrap();
    eprintln!("paths {} finite {} diverged {} failed {}", r.paths, r.finite, r.diverged, r.failed);
    assert_eq!((r.paths, r.finite, r.real.len()), (4, 1, 1));
    assert_eq!((r.diverged, r.failed), (3, 0));
    assert!((r.real[0].y[0] - 1.0).abs() < 1e-12 && (r.real[0].y[1] - 1.0).abs() < 1e-12);
}
