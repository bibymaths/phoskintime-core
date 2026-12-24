//! Point evaluations (`solver/eval.rs`) on an invented model: rates by hand, the state Jacobian against central
//! differences of the rates (also through assignment chains inside and across blocks, a constant assignment, a
//! discrete variable and a rate rule), assignment values, the initial assignment, the start time of initial
//! assignments, exact zeros where a factor of a derivative is not finite, and the rest state against its closed form.
use pkt_sim::solver::Compiled;

/// Kinase K activates by u(t) = 1 + time (assignment); cycle A <-> Ap (conserved A + Ap = A0) driven by K
/// (Michaelis-Menten, so nonlinear); X produced from Ap (another block) and degraded; total = A + Ap (assignment).
const MODEL: &str = r#"{"format":"phoskintime-core-model/1","id":"ev","source":{"sbml_sha256":"0"},
    "constants":[{"id":"k1","value":0.8},{"id":"km","value":0.4},{"id":"k2","value":0.5},{"id":"s","value":1.2},
                 {"id":"d","value":0.3},{"id":"A0","value":2.0},{"id":"kk","value":0.7}],
    "discrete":[],
    "states":[{"id":"K","initial":0.5},{"id":"A","initial":null},{"id":"Ap","initial":0.1},{"id":"X","initial":1.0}],
    "assignments":[{"target":"u","math":["+",1.0,"time"]},{"target":"total","math":["+","A","Ap"]}],
    "initial_assignments":[{"target":"A","math":["-","A0",0.1]}],
    "reactions":[{"id":"rk","rate":["*","kk",["-","u","K"]],"stoichiometry":[["K",1]]},
                 {"id":"r1","rate":["/",["*","k1",["*","K","A"]],["+","km","A"]],"stoichiometry":[["A",-1],["Ap",1]]},
                 {"id":"r2","rate":["*","k2","Ap"],"stoichiometry":[["Ap",-1],["A",1]]},
                 {"id":"r3","rate":["*","s","Ap"],"stoichiometry":[["X",1]]},
                 {"id":"r4","rate":["*","d","X"],"stoichiometry":[["X",-1]]}],
    "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#;

fn consts() -> Vec<[f64; 2]> {
    vec![[0.8, 0.6], [0.4, 0.9], [0.5, 0.7], [1.2, 0.9], [0.3, 0.4], [2.0, 1.5], [0.7, 1.1]]
}

fn rates_by_hand(p: &[f64], t: f64, y: &[f64]) -> Vec<f64> {
    let (k1, km, k2, s, d, _a0, kk) = (p[0], p[1], p[2], p[3], p[4], p[5], p[6]);
    let (k, a, ap, x) = (y[0], y[1], y[2], y[3]);
    let r1 = k1 * k * a / (km + a);
    vec![kk * (1.0 + t - k), -r1 + k2 * ap, r1 - k2 * ap, s * ap - d * x]
}

#[test]
fn rates_values_jacobian_initial() {
    let c = Compiled::from_json(MODEL).unwrap();
    let p = consts();
    let t = 0.7;
    let y: Vec<[f64; 2]> = vec![[0.9, 1.3], [1.4, 0.8], [0.6, 0.7], [2.1, 1.7]];
    let f = c.rhs::<2>(Some(&p), 0.0, t, &y).unwrap();
    for q in 0..2 {
        let pq: Vec<f64> = p.iter().map(|v| v[q]).collect();
        let yq: Vec<f64> = y.iter().map(|v| v[q]).collect();
        let h = rates_by_hand(&pq, t, &yq);
        for i in 0..4 {
            assert!((f[i][q] - h[i]).abs() <= 1e-14 * h[i].abs().max(1.0), "f[{i}] lane {q}: {} vs {}", f[i][q], h[i]);
        }
    }
    // values: an assignment of time, an assignment of states, a state and a constant
    let regs: Vec<u32> = ["u", "total", "X", "k2"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    let v = c.values_at::<2>(Some(&p), 0.0, t, &y, &regs).unwrap();
    for q in 0..2 {
        assert_eq!(v[0][q], 1.0 + t);
        assert_eq!(v[1][q], y[1][q] + y[2][q]);
        assert_eq!(v[2][q], y[3][q]);
        assert_eq!(v[3][q], p[2][q]);
    }
    // the Jacobian against central differences of the rates
    let jac = c.state_jacobian::<2>(Some(&p), 0.0, t, &y).unwrap();
    let mut worst = 0.0f64;
    for j in 0..4 {
        let h = 1e-6;
        let (mut ya, mut yb) = (y.clone(), y.clone());
        for q in 0..2 {
            ya[j][q] += h;
            yb[j][q] -= h;
        }
        let fa = c.rhs::<2>(Some(&p), 0.0, t, &ya).unwrap();
        let fb = c.rhs::<2>(Some(&p), 0.0, t, &yb).unwrap();
        for i in 0..4 {
            for q in 0..2 {
                let fd = (fa[i][q] - fb[i][q]) / (2.0 * h);
                worst = worst.max((jac[i][j][q] - fd).abs());
            }
        }
    }
    eprintln!("state Jacobian vs central differences: worst abs {worst:.1e}");
    assert!(worst < 1e-8, "{worst:e}");
    // structural zeros stay exact zeros: K reads no other state; X does not feed back
    for q in 0..2 {
        for j in 1..4 {
            assert_eq!(jac[0][j][q], 0.0);
        }
        assert_eq!(jac[1][3][q], 0.0);
        assert_eq!(jac[2][3][q], 0.0);
    }
    // initial state: A from its initial assignment
    let y0 = c.initial_state::<2>(Some(&p), 0.0).unwrap();
    for q in 0..2 {
        assert_eq!(y0[0][q], 0.5);
        assert_eq!(y0[1][q], p[5][q] - 0.1);
        assert_eq!(y0[2][q], 0.1);
    }
    // wrong sizes are input errors
    assert!(c.rhs::<2>(Some(&p), 0.0, t, &y[..3]).is_err());
    assert!(c.values_at::<2>(Some(&p), 0.0, t, &y, &[u32::MAX]).is_err());
    assert!(c.rest_state_at::<2>(Some(&p), 0.0).is_err());
    assert!(c.rhs::<2>(Some(&p[..6]), 0.0, t, &y).is_err());
}

#[test]
fn rest_state_closed_form() {
    // the cycle and X without the time drive: K at rest at u = 1 when time is held at 0
    let m = MODEL.replace(r#""breakpoints":[]}"#, r#""breakpoints":[],"steady_state":{"t_hold":0.0,"tol":1e-12}}"#);
    let c = Compiled::from_json(&m).unwrap();
    let p = consts();
    let (y, info) = c.rest_state_at::<2>(Some(&p), 0.0).unwrap();
    for q in 0..2 {
        assert!(info.accepted[q]);
        let (k1, km, k2, s, d, a0) = (p[0][q], p[1][q], p[2][q], p[3][q], p[4][q], p[5][q]);
        let k = 1.0;
        // k1 K A / (km + A) = k2 (a0 - A): quadratic in A
        let (qa, qb, qc) = (k2, k1 * k + k2 * km - k2 * a0, -k2 * a0 * km);
        let a = (-qb + (qb * qb - 4.0 * qa * qc).sqrt()) / (2.0 * qa);
        let ap = a0 - a;
        for (i, exact) in [k, a, ap, s * ap / d].iter().enumerate() {
            assert!((y[i][q] - exact).abs() <= 1e-10 * exact.abs().max(1.0), "state {i} lane {q}: {} vs {exact}", y[i][q]);
        }
        // the rest state's rates are below the tolerance
        let f = c.rhs::<2>(Some(&p), 0.0, 0.0, &y).unwrap();
        assert!(f.iter().all(|v| v[q].abs() <= 1e-12), "{f:?}");
    }
}

fn model(consts: &str, discrete: &str, states: &str, assignments: &str, inits: &str, reactions: &str, rules: &str) -> Compiled {
    let m = format!(
        r#"{{"format":"phoskintime-core-model/1","id":"m","source":{{"sbml_sha256":"0"}},"constants":[{consts}],
        "discrete":[{discrete}],"states":[{states}],"assignments":[{assignments}],"initial_assignments":[{inits}],
        "reactions":[{reactions}],"rate_rules":[{rules}],"events":[],"observables":[],"breakpoints":[]}}"#
    );
    Compiled::from_json(&m).unwrap()
}

/// worst |J - central differences of rhs| (one lane, model constants)
fn jac_vs_fd(c: &Compiled, t: f64, y: &[f64]) -> f64 {
    let y1: Vec<[f64; 1]> = y.iter().map(|&v| [v]).collect();
    let jac = c.state_jacobian::<1>(None, 0.0, t, &y1).unwrap();
    let n = y.len();
    let mut worst = 0.0f64;
    for j in 0..n {
        let h = 1e-6 * y[j].abs().max(1.0);
        let (mut ya, mut yb) = (y1.clone(), y1.clone());
        ya[j][0] += h;
        yb[j][0] -= h;
        let fa = c.rhs::<1>(None, 0.0, t, &ya).unwrap();
        let fb = c.rhs::<1>(None, 0.0, t, &yb).unwrap();
        for i in 0..n {
            worst = worst.max((jac[i][j][0] - (fa[i][0] - fb[i][0]) / (2.0 * h)).abs());
        }
    }
    worst
}

#[test]
fn jacobian_through_assignment_chains() {
    // c2: constant assignment; e: assignment homed in the block {P, Q} and read by its rate; g = (1 + time) e²
    // carries e to Z's block, h = g Z to the rate rule of W; sw: a discrete variable in a rate
    let c = model(
        r#"{"id":"k","value":0.7}"#,
        r#"{"id":"sw","value":1.5}"#,
        r#"{"id":"P","initial":1},{"id":"Q","initial":0.5},{"id":"Z","initial":1},{"id":"W","initial":1}"#,
        r#"{"target":"c2","math":["*","k","k"]},{"target":"e","math":["*","c2",["*","P","Q"]]},
           {"target":"g","math":["*",["+",1,"time"],["*","e","e"]]},{"target":"h","math":["*","g","Z"]}"#,
        "",
        r#"{"id":"a","rate":["*","e","sw"],"stoichiometry":[["P",-1],["Q",1]]},
           {"id":"b","rate":["*","k","Q"],"stoichiometry":[["Q",-1],["P",1]]},
           {"id":"z","rate":["-","g",["*","c2","Z"]],"stoichiometry":[["Z",1]]}"#,
        r#"{"target":"W","math":["-",["+","h",["*","e","time"]],"W"]}"#,
    );
    let w = jac_vs_fd(&c, 0.4, &[1.1, 0.6, 0.9, 1.3]);
    eprintln!("chains: worst abs {w:.1e}");
    assert!(w < 1e-8, "{w:e}");
    // W reads Z only through h: dW'/dZ = g, and the chain P -> e -> g -> Z' is there
    let y: Vec<[f64; 1]> = vec![[1.1], [0.6], [0.9], [1.3]];
    let j = c.state_jacobian::<1>(None, 0.0, 0.4, &y).unwrap();
    let e = 0.49 * 1.1 * 0.6;
    assert!((j[3][2][0] - 1.4 * e * e).abs() < 1e-14);
    assert!(j[2][0][0] != 0.0 && j[3][0][0] != 0.0);
}

#[test]
fn jacobian_of_a_sparse_block() {
    // a ring of 20 states (one block above the dense limit) with an assignment homed in it
    let n = 20;
    let st: Vec<String> = (0..n).map(|i| format!(r#"{{"id":"S{i}","initial":1}}"#)).collect();
    let rx: Vec<String> = (0..n)
        .map(|i| {
            format!(r#"{{"id":"r{i}","rate":["*","k",["*","S{i}",["+",1,"m"]]],"stoichiometry":[["S{i}",-1],["S{}",1]]}}"#, (i + 1) % n)
        })
        .collect();
    let c = model(
        r#"{"id":"k","value":0.7}"#,
        "",
        &format!(r#"{},{{"id":"O","initial":0}}"#, st.join(",")),
        r#"{"target":"m","math":["*","S0","S7"]},{"target":"tot","math":["+","m","S3"]}"#,
        "",
        &format!(r#"{},{{"id":"o","rate":["*","tot","m"],"stoichiometry":[["O",1]]}}"#, rx.join(",")),
        "",
    );
    let (_, largest, _) = c.structure_summary();
    assert!(largest >= 20);
    let y: Vec<f64> = (0..=n).map(|i| 0.3 + 0.05 * i as f64).collect();
    let w = jac_vs_fd(&c, 0.0, &y);
    eprintln!("sparse block: worst abs {w:.1e}");
    assert!(w < 1e-8, "{w:e}");
}

#[test]
fn zero_directions_stay_zero_where_a_factor_is_not_finite() {
    // Z' = V f(X) - Z: at X = 0, ln X (pow with a constant exponent) and 1/sqrt X are not finite; the columns of V
    // and Z must still be exact, and the X column of pow(X, 2) too
    for (rate, x, dzdx) in [
        (r#"["pow","X","n"]"#, 0.0, Some(0.0)),
        (r#"["pow","X","n"]"#, -0.1, Some(-0.2)),
        (r#"["sqrt","X"]"#, 0.0, None),
        (r#"["ln",["+","X",1]]"#, 0.0, Some(1.0)),
    ] {
        let c = model(
            r#"{"id":"n","value":2.0},{"id":"d","value":1}"#,
            "",
            r#"{"id":"X","initial":0},{"id":"V","initial":1},{"id":"Z","initial":0}"#,
            "",
            "",
            &format!(
                r#"{{"id":"x","rate":["*","d","X"],"stoichiometry":[["X",-1]]}},{{"id":"v","rate":["*","d","V"],"stoichiometry":[["V",-1]]}},
                   {{"id":"z","rate":["-",["*","V",{rate}],"Z"],"stoichiometry":[["Z",1]]}}"#
            ),
            "",
        );
        let y = [[x], [1.0], [0.0]];
        let j = c.state_jacobian::<1>(None, 0.0, 0.0, &y).unwrap();
        let fv = c.rhs::<1>(None, 0.0, 0.0, &[[x], [1.0], [0.0]]).unwrap()[2][0];
        assert_eq!(j[2][1][0], fv, "{rate} at {x}: dZ'/dV");
        assert_eq!(j[2][2][0], -1.0, "{rate} at {x}: dZ'/dZ");
        match dzdx {
            Some(v) => assert!((j[2][0][0] - v).abs() < 1e-15, "{rate} at {x}: dZ'/dX {}", j[2][0][0]),
            None => assert!(j[2][0][0].is_infinite()),
        }
    }
}

#[test]
fn initial_assignments_at_the_start_time() {
    // k = 1 + time at the start; the rate stays k: simulate gives X(5) = 5 from t0 = 0, and rhs at t = 5 gives 1
    let c = model(r#"{"id":"k","value":null}"#, "", r#"{"id":"X","initial":0}"#, "", r#"{"target":"k","math":["+",1,"time"]}"#,
        r#"{"id":"r","rate":"k","stoichiometry":[["X",1]]}"#, "");
    let r = c.reg_of("X").unwrap();
    let s = c.simulate::<1>(None, &[5.0], &[r], &pkt_sim::solver::SimOptions::default()).unwrap();
    assert!((s.values[0][0][0] - 5.0).abs() < 1e-9);
    assert_eq!(c.rhs::<1>(None, 0.0, 5.0, &[[0.0]]).unwrap()[0][0], 1.0);
    assert_eq!(c.rhs::<1>(None, 2.0, 5.0, &[[0.0]]).unwrap()[0][0], 3.0);
    // the rates' registers are named and readable; tangent registers are not
    let d = c.reg_of("__d_X").unwrap();
    assert_eq!(c.values_at::<1>(None, 0.0, 5.0, &[[0.0]], &[d]).unwrap()[0][0], 1.0);
    let tan = c.regs.names.iter().find(|(n, _)| n.starts_with("__tan")).map(|(_, &q)| q).expect("a tangent register");
    assert!(c.values_at::<1>(None, 0.0, 5.0, &[[0.0]], &[tan]).is_err());
}
