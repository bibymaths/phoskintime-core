//! Point evaluations (`solver/eval.rs`) on an invented model: rates by hand, the state Jacobian against central
//! differences of the rates (also through assignment chains inside and across blocks, a constant assignment, a
//! discrete variable and a rate rule), assignment values, the initial assignment, the start time of initial
//! assignments, exact zeros where a factor of a derivative is not finite, and the rest state against its closed form.
use pkt_sim::solver::{Compiled, SimOptions, Y0Mode};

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

#[test]
fn reaction_rate_outputs() {
    use pkt_sim::integrate::rk::Method;
    use pkt_sim::solver::SimOptions;
    // r1 = k sw A (k changed at t = 1, sw set by an event at t = 2), r2 = g with g = (1 + time) B (homed in B's block)
    let c = Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"fx","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k","value":0.6}],"discrete":[{"id":"sw","value":1.0}],
        "states":[{"id":"A","initial":2.0},{"id":"B","initial":0.0}],
        "assignments":[{"target":"g","math":["*",["+",1,"time"],"B"]}],"initial_assignments":[],
        "reactions":[{"id":"r1","rate":["*","k",["*","sw","A"]],"stoichiometry":[["A",-1],["B",1]]},
                     {"id":"r2","rate":"g","stoichiometry":[["B",-1]]}],
        "rate_rules":[],
        "events":[{"id":"e","trigger":["geq","time",2.0],"persistent":true,"initial_value":true,
                   "use_values_from_trigger_time":true,"assignments":[{"target":"sw","math":0.5}]}],
        "observables":[],"breakpoints":[]}"#,
    )
    .unwrap();
    assert_eq!(c.reaction_ids, vec!["r1", "r2"]);
    let (r1, r2) = (c.reg_of("r1").unwrap(), c.reg_of("r2").unwrap());
    let (a, b) = (c.reg_of("A").unwrap(), c.reg_of("B").unwrap());
    let times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 4.0];
    let changes: Vec<(f64, Vec<(usize, [f64; 2])>)> = vec![(1.0, vec![(0, [0.9, 0.3])])];
    let consts = [[0.6, 0.8]];
    for m in [Method::Sdirk4, Method::KenCarp5, Method::Tsit5, Method::Radau5, Method::Bdf, Method::Lsoda] {
        let o = SimOptions { method: m, ..Default::default() };
        // the selections around the rates come back in their places, and equal a run without rates, bit for bit
        let with = c.simulate_changes::<2>(Some(&consts), &changes, &times, &[a, r1, b, r2], &o).unwrap();
        let plain = c.simulate_changes::<2>(Some(&consts), &changes, &times, &[a, b], &o).unwrap();
        for (k, &t) in times.iter().enumerate() {
            for q in 0..2 {
                let (av, bv) = (with.values[k][0][q], with.values[k][2][q]);
                assert_eq!(av.to_bits(), plain.values[k][0][q].to_bits());
                assert_eq!(bv.to_bits(), plain.values[k][1][q].to_bits());
                let kk = if t >= 1.0 { changes[0].1[0].1[q] } else { consts[0][q] };
                let sw = if t >= 2.0 { 0.5 } else { 1.0 };
                assert_eq!(with.values[k][1][q], kk * (sw * av), "{} r1 at t = {t} lane {q}", m.name());
                assert_eq!(with.values[k][3][q], (1.0 + t) * bv, "{} r2 at t = {t} lane {q}", m.name());
            }
        }
    }
    // the point API gives the same rates
    let v = c.values_at::<1>(None, 0.0, 0.5, &[[1.5], [0.3]], &[r1, r2]).unwrap();
    assert_eq!(v[0][0], 0.6 * (1.0 * 1.5));
    assert_eq!(v[1][0], 1.5 * 0.3);
    // derivatives of rates are refused, not returned as zeros
    let o = SimOptions { method: Method::KenCarp5, ..Default::default() };
    assert!(c.sensitivities::<1>(None, &times, &[r1], &o).is_err());
    assert!(c.sensitivities::<1>(None, &times, &[a], &o).is_ok());
}


#[test]
fn reaction_rate_outputs_refusals_and_failed_lanes() {
    use pkt_sim::integrate::rk::Method;
    use pkt_sim::solver::SimOptions;
    let m = |reactions: &str, consts: &str| {
        format!(
            r#"{{"format":"phoskintime-core-model/1","id":"fx","source":{{"sbml_sha256":"0"}},
            "constants":[{consts}],"discrete":[],"states":[{{"id":"A","initial":1.0}}],"assignments":[],
            "initial_assignments":[],"reactions":[{reactions}],"rate_rules":[],"events":[],"observables":[],
            "breakpoints":[]}}"#
        )
    };
    // duplicate ids, an id that is another symbol, a reaction id read in math
    let dup = m(r#"{"id":"r","rate":1.0,"stoichiometry":[["A",1]]},{"id":"r","rate":7.0,"stoichiometry":[["A",1]]}"#, r#"{"id":"k","value":1}"#);
    assert!(format!("{}", Compiled::from_json(&dup).unwrap_err()).contains("used twice"));
    let clash = m(r#"{"id":"k","rate":1.0,"stoichiometry":[["A",1]]}"#, r#"{"id":"k","value":1}"#);
    assert!(format!("{}", Compiled::from_json(&clash).unwrap_err()).contains("another symbol"));
    let inmath = m(r#"{"id":"r1","rate":1.0,"stoichiometry":[["A",1]]},{"id":"r2","rate":"r1","stoichiometry":[["A",1]]}"#, r#"{"id":"k","value":1}"#);
    assert!(format!("{}", Compiled::from_json(&inmath).unwrap_err()).contains("reaction id in math"));
    // lane 1 blows up (A' = k A², k = 50 from A = 1: blow-up at t = 0.02); the constant rate z and the time-only
    // rate tm of that lane are NaN like its other values, lane 0 is unaffected
    let c = Compiled::from_json(&m(
        r#"{"id":"blow","rate":["*","k",["*","A","A"]],"stoichiometry":[["A",1]]},
           {"id":"z","rate":2.5,"stoichiometry":[]},{"id":"tm","rate":"time","stoichiometry":[]}"#,
        r#"{"id":"k","value":0.1}"#,
    ))
    .unwrap();
    let sel = [c.reg_of("A").unwrap(), c.reg_of("z").unwrap(), c.reg_of("tm").unwrap()];
    // (RK methods: the multistep methods report a failure without its lane, so the whole batch fails there)
    for meth in [Method::KenCarp5, Method::Tsit5] {
        let o = SimOptions { method: meth, ..Default::default() };
        let r = c.simulate::<2>(Some(&[[0.1, 50.0]]), &[0.0, 0.5, 1.0], &sel, &o).unwrap();
        assert!(r.lane_errors[1].is_some() && r.lane_errors[0].is_none(), "{}", meth.name());
        for row in &r.values {
            assert!(row.iter().all(|v| v[1].is_nan()), "{}: {row:?}", meth.name());
            assert_eq!(row[1][0], 2.5);
        }
        assert_eq!(r.values[2][2][0], 1.0);
    }
    // every derivative path refuses a rate selection
    let o = SimOptions { method: Method::KenCarp5, ..Default::default() };
    let z = [c.reg_of("z").unwrap()];
    assert!(c.jacobian_lanes::<1>(&[0.1], &[0], &[1.0], &z, &o).is_err());
    assert!(c.sensitivities::<1>(None, &[1.0], &z, &o).is_err());
}


#[test]
fn an_event_at_t0_that_assigns_a_state() {
    use pkt_sim::integrate::rk::Method;
    use pkt_sim::solver::SimOptions;
    // A' = -A; at t0 (trigger time >= 0, initial value false) A := 5: A(t) = 5 e^-t for every method
    let c = Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"e0","source":{"sbml_sha256":"0"},"constants":[],"discrete":[],
        "states":[{"id":"A","initial":1.0}],"assignments":[],"initial_assignments":[],
        "reactions":[{"id":"d","rate":"A","stoichiometry":[["A",-1]]}],"rate_rules":[],
        "events":[{"id":"e","trigger":["geq","time",0.0],"persistent":true,"initial_value":false,
                   "use_values_from_trigger_time":true,"assignments":[{"target":"A","math":5.0}]}],
        "observables":[],"breakpoints":[]}"#,
    )
    .unwrap();
    let a = c.reg_of("A").unwrap();
    for m in [Method::Sdirk4, Method::KenCarp5, Method::Tsit5, Method::Radau5, Method::Bdf, Method::Lsoda] {
        let o = SimOptions { method: m, rtol: 1e-10, atol: 1e-12, ..Default::default() };
        let r = c.simulate::<1>(None, &[0.0, 1.0, 2.0], &[a], &o).unwrap();
        for (k, t) in [0.0f64, 1.0, 2.0].iter().enumerate() {
            let exact = 5.0 * (-t).exp();
            assert!((r.values[k][0][0] - exact).abs() < 1e-8, "{}: A({t}) = {} vs {exact}", m.name(), r.values[k][0][0]);
        }
    }
}

#[test]
fn point_evaluations_from_a_start_state() {
    // c reads a state (A0 = 2 A), B's assignment reads c (a constant of the run, not of the point)
    let m = r#"{"format":"phoskintime-core-model/1","id":"y0","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k","value":0.5},{"id":"A0","value":2.0}],"discrete":[],
        "states":[{"id":"A","initial":1.0},{"id":"B","initial":null}],
        "assignments":[{"target":"frac","math":["/","A","A0"]}],
        "initial_assignments":[{"target":"A0","math":["*",2.0,"A"]},{"target":"B","math":["*","A0",0.5]}],
        "reactions":[{"id":"r","rate":["/",["*","k","A"],"A0"],"stoichiometry":[["A",-1],["B",1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#;
    let c = Compiled::from_json(m).unwrap();
    let regs: Vec<u32> = ["A0", "frac"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    let rates: Vec<u32> = ["__d_A", "__d_B"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    let y0 = [[4.0], [99.0]];
    let y = [[3.0], [1.0]];
    // the model's own start: A0 = 2
    assert_eq!(c.rhs::<1>(None, 0.0, 0.0, &y).unwrap(), [[-0.75], [0.75]]);
    assert_eq!(c.rhs_from::<1>(None, 0.0, 0.0, &y, None).unwrap(), [[-0.75], [0.75]]);
    for mode in [Y0Mode::Initial, Y0Mode::State] {
        // A0 = 8 from the start state A = 4
        let start = Some((&y0[..], mode));
        assert_eq!(c.rhs_from::<1>(None, 0.0, 0.0, &y, start).unwrap(), [[-0.1875], [0.1875]]);
        assert_eq!(c.values_from::<1>(None, 0.0, 0.0, &y, &regs, start).unwrap(), [[8.0], [0.375]]);
        // the rates of simulate's own start are the point evaluation at the state it starts at
        let o = SimOptions { y0_mode: mode, ..SimOptions::default() };
        let states: Vec<u32> = ["A", "B"].iter().map(|s| c.reg_of(s).unwrap()).collect();
        let sel: Vec<u32> = states.iter().chain(&rates).copied().collect();
        let run = c.simulate_changes_from::<1>(None, &[], Some(&y0), &[0.0], &sel, &o).unwrap();
        let at: [[f64; 1]; 2] = [run.values[0][0], run.values[0][1]];
        let b = if mode == Y0Mode::Initial { 4.0 } else { 99.0 };
        assert_eq!(at, [[4.0], [b]]);
        assert_eq!(c.rhs_from::<1>(None, 0.0, 0.0, &at, start).unwrap(), run.values[0][2..]);
        // the rest report there reads the run's start too
        let f = c.rhs_from::<1>(None, 0.0, 0.0, &y, start).unwrap();
        let r = c.rest_report_from::<1>(None, 0.0, 0.0, &y, start).unwrap();
        assert_eq!(r.max_abs_rate[0], f[0][0].abs().max(f[1][0].abs()));
    }
    assert!(c.rhs_from::<1>(None, 0.0, 0.0, &y, Some((&y0[..1], Y0Mode::Initial))).is_err());
    assert!(c.values_from::<1>(None, 0.0, 0.0, &y, &regs, Some((&[[f64::NAN], [0.0]], Y0Mode::Initial))).is_err());
}
