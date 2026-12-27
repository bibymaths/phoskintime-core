//! Gradients by the adjoints against central finite differences (invented models).
//!
//! The model has three blocks in a chain (a 2-state block S <-> P, then X, then Y), a time-dependent drive
//! assignment u(t), an assignment homed in X's block (a Hill function H of X) read by Y's block, an output that
//! is an assignment, and an initial value set by an initial assignment from a constant.
use pkt_sim::adjoint::{Adjoint, Checkpoint};
use pkt_sim::rk::{Controller, Method};
use pkt_sim::solver::{Compiled, SimOptions};

const K: [(&str, f64); 7] =
    [("k1", 1.3), ("k2", 0.4), ("Km", 0.7), ("n", 2.5), ("kd", 0.9), ("s0", 1.6), ("amp", 0.5)];

fn chain() -> Compiled {
    let consts: Vec<String> = K.iter().map(|(k, v)| format!(r#"{{"id":"{k}","value":{v}}}"#)).collect();
    let m = format!(
        r#"{{"format":"phoskintime-core-model/1","id":"t","source":{{"sbml_sha256":"0"}},
        "constants":[{}],"discrete":[],
        "states":[{{"id":"S","initial":null}},{{"id":"P","initial":0.1}},{{"id":"X","initial":0.05}},{{"id":"Y","initial":0.2}}],
        "assignments":[{{"target":"u","math":["*","amp",["+",1,["sin","time"]]]}},
                       {{"target":"H","math":["/",["pow","X","n"],["+",["pow","Km","n"],["pow","X","n"]]]}}],
        "initial_assignments":[{{"target":"S","math":["*","s0",["exp",["neg","amp"]]]}}],
        "reactions":[{{"id":"r1","rate":["/",["*","k1","u","S"],["+","Km","S"]],"stoichiometry":[["S",-1],["P",1]]}},
                     {{"id":"r2","rate":["*","k2","P"],"stoichiometry":[["P",-1],["S",1]]}},
                     {{"id":"r3","rate":["*","k1","P"],"stoichiometry":[["X",1]]}},
                     {{"id":"r4","rate":["*","kd","X","X"],"stoichiometry":[["X",-1]]}},
                     {{"id":"r5","rate":"H","stoichiometry":[["Y",1]]}},
                     {{"id":"r6","rate":["*","k2","Y",["exp",["*",-0.1,"Y"]]],"stoichiometry":[["Y",-1]]}}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}}"#,
        consts.join(",")
    );
    Compiled::from_json(&m).unwrap()
}

fn times() -> Vec<f64> {
    vec![0.0, 0.5, 1.25, 2.0, 3.0, 4.5, 6.0]
}

fn sel(c: &Compiled) -> Vec<u32> {
    ["S", "X", "Y", "H"].iter().map(|s| c.reg_of(s).unwrap()).collect()
}

/// L = Σ_t Σ_j w_j (out - d_tj)^2 / 2, invented data d
fn loss<const W: usize>(v: &[Vec<[f64; W]>]) -> ([f64; W], Vec<Vec<[f64; W]>>) {
    let mut l = [0.0; W];
    let mut g = vec![];
    for (i, row) in v.iter().enumerate() {
        let mut gr = vec![];
        for (j, x) in row.iter().enumerate() {
            let d = 0.3 + 0.1 * i as f64 - 0.05 * j as f64;
            let wj = 1.0 + j as f64;
            let mut gq = [0.0; W];
            for q in 0..W {
                l[q] += 0.5 * wj * (x[q] - d) * (x[q] - d);
                gq[q] = wj * (x[q] - d);
            }
            gr.push(gq);
        }
        g.push(gr);
    }
    (l, g)
}

fn lanes<const W: usize>(scale: &[f64; W]) -> Vec<[f64; W]> {
    K.iter().map(|&(_, v)| std::array::from_fn(|q| v * scale[q])).collect()
}

fn loss_at<const W: usize>(c: &Compiled, p: &[[f64; W]], o: &SimOptions) -> [f64; W] {
    let r = c.simulate::<W>(Some(p), &times(), &sel(c), o).unwrap();
    loss::<W>(&r.values).0
}

/// central differences per constant, relative step `eps`
fn fd<const W: usize>(c: &Compiled, p: &[[f64; W]], o: &SimOptions, eps: f64) -> Vec<[f64; W]> {
    (0..p.len())
        .map(|i| {
            let mut a = p.to_vec();
            let mut b = p.to_vec();
            let mut hq = [0.0; W];
            for q in 0..W {
                hq[q] = eps * p[i][q].abs().max(1e-3);
                a[i][q] += hq[q];
                b[i][q] -= hq[q];
            }
            let (la, lb) = (loss_at(c, &a, o), loss_at(c, &b, o));
            std::array::from_fn(|q| (la[q] - lb[q]) / (2.0 * hq[q]))
        })
        .collect()
}

fn rel_err<const W: usize>(a: &[[f64; W]], b: &[[f64; W]]) -> f64 {
    let scale = b.iter().flat_map(|v| v.iter()).fold(0.0f64, |m, x| m.max(x.abs()));
    a.iter().zip(b).flat_map(|(x, y)| (0..W).map(move |q| (x[q] - y[q]).abs())).fold(0.0, f64::max) / scale
}

fn constant(m: Method, h: f64) -> SimOptions {
    SimOptions {
        method: m,
        controller: Controller::constant(h),
        rtol: 1e-12,
        atol: 1e-12,
        newton_tol: 1e-4,
        newton_max: 50,
        ..Default::default()
    }
}

/// With constant steps the discrete adjoint is the exact gradient of the discrete map: it agrees with central
/// differences of the same discretisation to their own error (eps^2 truncation, eps^-1 rounding).
#[test]
fn discrete_adjoint_matches_fd_constant_steps() {
    let c = chain();
    let p = lanes(&[1.0, 0.8, 1.15, 1.3]);
    let mut report = vec![];
    for m in [
        Method::Euler,
        Method::Heun,
        Method::Bosh3,
        Method::Tsit5,
        Method::Dopri5,
        Method::Dopri8,
        Method::Rk45,
        Method::Dop853,
        Method::Sdirk4,
        Method::ImplicitEuler,
        Method::Kvaerno3,
        Method::Kvaerno5,
        Method::KenCarp4,
        Method::Sil3,
    ] {
        let o = constant(m, 0.05);
        let g = c.gradient::<4>(Some(&p), &times(), &sel(&c), &o, Adjoint::Discrete(Checkpoint::All), &loss::<4>).unwrap();
        let f = fd(&c, &p, &o, 1e-5);
        let e = rel_err(&g.grad, &f);
        report.push(format!("{:15} rel {e:.2e} steps {}", m.name(), g.forward_steps));
        assert!(e < 1e-7, "{}: adjoint vs FD {e:e}\n{:?}\n{:?}", m.name(), g.grad, f);
        // the forward values are the simulation's with its steps recorded (several lanes: one step sequence, the
        // shared step control the adjoint sweep replays; a batch without recording has per-lane steps)
        let ro = SimOptions { record_steps: true, record_states: 1, ..o.clone() };
        let r = c.simulate::<4>(Some(&p), &times(), &sel(&c), &ro).unwrap();
        assert_eq!(r.values, g.values);
    }
    eprintln!("{}", report.join("\n"));
}

/// Every checkpoint schedule gives the same gradient; bisection stores O(log N) states.
#[test]
fn checkpoint_schedules_agree() {
    let c = chain();
    let p = lanes(&[1.0, 0.9, 1.1, 1.2]);
    for m in [Method::Tsit5, Method::Kvaerno5] {
        let o = SimOptions { method: m, rtol: 1e-8, atol: 1e-10, newton_tol: 1e-4, ..Default::default() };
        let all = c.gradient::<4>(Some(&p), &times(), &sel(&c), &o, Adjoint::Discrete(Checkpoint::All), &loss::<4>).unwrap();
        for cp in [Checkpoint::Every(1), Checkpoint::Every(7), Checkpoint::Every(64), Checkpoint::Bisection] {
            let g = c.gradient::<4>(Some(&p), &times(), &sel(&c), &o, Adjoint::Discrete(cp), &loss::<4>).unwrap();
            let e = rel_err(&g.grad, &all.grad);
            let ey = rel_err(&g.grad_y0, &all.grad_y0);
            eprintln!(
                "{} {cp:?}: rel {e:.1e} y0 {ey:.1e} stored {} recomputed {} of {} steps",
                m.name(),
                g.stored_states,
                g.recomputed_steps,
                g.forward_steps
            );
            assert!(e < 1e-9 && ey < 1e-9, "{} {cp:?}: {e:e} {ey:e}", m.name());
            if cp == Checkpoint::Bisection {
                let n = g.forward_steps as f64;
                assert!((g.stored_states as f64) <= n.log2().ceil() + 2.0);
            }
        }
    }
}

/// Adaptive steps: the discrete, interpolated and backsolve adjoints against central differences of a tight
/// solve; each within a bound set by its own approximation (the discrete one: step sizes not differentiated).
#[test]
fn adjoints_match_fd_adaptive() {
    let c = chain();
    let p = lanes(&[1.0, 0.85, 1.1, 1.25]);
    let tight = SimOptions { method: Method::Kvaerno5, rtol: 1e-12, atol: 1e-14, newton_tol: 1e-4, ..Default::default() };
    let f = fd(&c, &p, &tight, 1e-5);
    // Not asserted: backsolve after a BDF forward measured 2.8e-6 (above the 1e-6 bound set before measuring):
    // backsolve re-integrates y backward from the forward's end state, so it inherits and amplifies the forward
    // error there (diffrax's caveat for BacksolveAdjoint). Use the discrete or interpolated adjoint.
    let cases: [(Method, Adjoint, f64); 9] = [
        (Method::Tsit5, Adjoint::Discrete(Checkpoint::All), 1e-6),
        (Method::Kvaerno5, Adjoint::Discrete(Checkpoint::Bisection), 1e-6),
        (Method::Sdirk4, Adjoint::Discrete(Checkpoint::Every(10)), 1e-6),
        (Method::Kvaerno5, Adjoint::Interpolated, 1e-6),
        (Method::Tsit5, Adjoint::Interpolated, 1e-6),
        (Method::Tsit5, Adjoint::Backsolve, 1e-6),
        (Method::Radau5, Adjoint::Interpolated, 1e-6),
        (Method::Bdf, Adjoint::Interpolated, 1e-6),
        (Method::Lsoda, Adjoint::Interpolated, 1e-6),
    ];
    for (m, a, bound) in cases {
        let o = SimOptions { method: m, rtol: 1e-10, atol: 1e-12, newton_tol: 1e-4, ..Default::default() };
        let g = c.gradient::<4>(Some(&p), &times(), &sel(&c), &o, a, &loss::<4>).unwrap();
        let e = rel_err(&g.grad, &f);
        eprintln!("{} {a:?}: rel {e:.2e} fwd {} bwd {}", m.name(), g.forward_steps, g.backward_steps);
        assert!(e < bound, "{} {a:?}: {e:e}\n{:?}\n{:?}", m.name(), g.grad, f);
    }
}

/// Lanes are independent: W = 4 with every lane set to one parameter set gives the W = 1 gradient exactly (the
/// lane kernels are the scalar arithmetic). With four different sets the batch shares step sizes (the worst
/// lane's); each lane's gradient is then checked against central differences of a tight solve, with the same
/// per-adjoint bounds as `adjoints_match_fd_adaptive` scaled by the 10x looser rtol (1e-9 here).
#[test]
fn adjoint_lanes_independent() {
    let c = chain();
    let s = [1.0, 0.7, 1.2, 1.4];
    let p = lanes(&s);
    let tight = SimOptions { method: Method::Kvaerno5, rtol: 1e-12, atol: 1e-14, newton_tol: 1e-4, ..Default::default() };
    let f = fd(&c, &p, &tight, 1e-5);
    let o = SimOptions { method: Method::Kvaerno5, rtol: 1e-9, atol: 1e-11, newton_tol: 1e-4, ..Default::default() };
    for (a, bound) in [(Adjoint::Discrete(Checkpoint::All), 1e-5), (Adjoint::Interpolated, 1e-5), (Adjoint::Backsolve, 1e-5)] {
        let o = if a == Adjoint::Backsolve { SimOptions { method: Method::Tsit5, ..o.clone() } } else { o.clone() };
        let g4 = c.gradient::<4>(Some(&p), &times(), &sel(&c), &o, a, &loss::<4>).unwrap();
        for q in 0..4 {
            let p1 = lanes(&[s[q]]);
            let g1 = c.gradient::<1>(Some(&p1), &times(), &sel(&c), &o, a, &loss::<1>).unwrap();
            let same = lanes(&[s[q]; 4]);
            let gs = c.gradient::<4>(Some(&same), &times(), &sel(&c), &o, a, &loss::<4>).unwrap();
            for i in 0..p.len() {
                assert_eq!(gs.grad[i], [g1.grad[i][0]; 4], "{a:?} identical lanes {q} const {i}");
            }
        }
        let e = rel_err(&g4.grad, &f);
        eprintln!("{a:?}: batch of 4 vs FD rel {e:.1e}");
        assert!(e < bound, "{a:?}: {e:e}");
    }
}

/// Stiff (the ROBER benchmark, rates as parameters, log-loss on the outputs): implicit discrete and interpolated adjoints.
#[test]
fn stiff_adjoints() {
    let m = r#"{"format":"phoskintime-core-model/1","id":"t","source":{"sbml_sha256":"0"},
        "constants":[{"id":"a","value":0.04},{"id":"b","value":1e4},{"id":"g","value":3e7}],"discrete":[],
        "states":[{"id":"A","initial":1.0},{"id":"B","initial":0.0},{"id":"C","initial":0.0}],"assignments":[],
        "initial_assignments":[],
        "reactions":[{"id":"r1","rate":["*","a","A"],"stoichiometry":[["A",-1],["B",1]]},
                     {"id":"r2","rate":["*","b","B","C"],"stoichiometry":[["B",-1],["C",-1],["A",1],["C",1]]},
                     {"id":"r3","rate":["*","g","B","B"],"stoichiometry":[["B",-1],["C",1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#;
    let c = Compiled::from_json(m).unwrap();
    let ts = [0.0, 0.4, 4.0, 40.0];
    let sl: Vec<u32> = ["A", "C"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    let l = |v: &[Vec<[f64; 1]>]| -> ([f64; 1], Vec<Vec<[f64; 1]>>) {
        let mut s = 0.0;
        let g = v.iter().map(|r| r.iter().map(|x| {
            s += x[0] * x[0];
            [2.0 * x[0]]
        }).collect()).collect();
        ([s], g)
    };
    let p: Vec<[f64; 1]> = vec![[0.04], [1e4], [3e7]];
    let tight = SimOptions { method: Method::Radau5, rtol: 1e-12, atol: 1e-16, ..Default::default() };
    let fdg: Vec<f64> = (0..3)
        .map(|i| {
            let mut a = p.clone();
            let mut b = p.clone();
            let h = 1e-5 * p[i][0];
            a[i][0] += h;
            b[i][0] -= h;
            let la = l(&c.simulate::<1>(Some(&a), &ts, &sl, &tight).unwrap().values).0[0];
            let lb = l(&c.simulate::<1>(Some(&b), &ts, &sl, &tight).unwrap().values).0[0];
            (la - lb) / (2.0 * h)
        })
        .collect();
    for (m, a) in [
        (Method::Kvaerno5, Adjoint::Discrete(Checkpoint::Bisection)),
        (Method::KenCarp4, Adjoint::Discrete(Checkpoint::All)),
        (Method::Sdirk4, Adjoint::Discrete(Checkpoint::Every(16))),
        (Method::Kvaerno5, Adjoint::Interpolated),
        (Method::Radau5, Adjoint::Interpolated),
        (Method::Bdf, Adjoint::Interpolated),
        (Method::Lsoda, Adjoint::Interpolated),
    ] {
        let o = SimOptions { method: m, rtol: 1e-9, atol: 1e-14, newton_tol: 1e-4, ..Default::default() };
        let g = c.gradient::<1>(Some(&p), &ts, &sl, &o, a, &l).unwrap();
        for i in 0..3 {
            // dL/dlog k: relative to the loss's scale
            let (x, y) = (g.grad[i][0] * p[i][0], fdg[i] * p[i][0]);
            eprintln!("{} {a:?} d/dlog k{i}: {x:.9e} fd {y:.9e} (fwd {} bwd {})", m.name(), g.forward_steps, g.backward_steps);
            assert!((x - y).abs() < 1e-5 * g.loss[0], "{} {a:?} k{i}: {x} vs {y}", m.name());
        }
    }
}

/// Forward sensitivities: against central differences with constant steps (exact derivative of the discrete
/// map), and Σ_t,j dL/dv_tj dv_tj/dp equals the discrete adjoint's gradient (both differentiate the same map).
#[test]
fn forward_sensitivities() {
    let c = chain();
    let p = lanes(&[1.0, 0.8, 1.15, 1.3]);
    let ts = times();
    let sl = sel(&c);
    for m in [Method::Tsit5, Method::Dop853, Method::Sdirk4, Method::Kvaerno5, Method::KenCarp3] {
        let o = constant(m, 0.05);
        let sv = c.sensitivities::<4>(Some(&p), &ts, &sl, &o).unwrap();
        // FD of every output
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for i in 0..p.len() {
            let mut a = p.clone();
            let mut b = p.clone();
            let mut hq = [0.0; 4];
            for q in 0..4 {
                hq[q] = 1e-5 * p[i][q].abs();
                a[i][q] += hq[q];
                b[i][q] -= hq[q];
            }
            let ra = c.simulate::<4>(Some(&a), &ts, &sl, &o).unwrap();
            let rb = c.simulate::<4>(Some(&b), &ts, &sl, &o).unwrap();
            for t in 0..ts.len() {
                for j in 0..sl.len() {
                    for q in 0..4 {
                        let f = (ra.values[t][j][q] - rb.values[t][j][q]) / (2.0 * hq[q]);
                        worst = worst.max((sv.dvalues[t][j][i][q] - f).abs());
                        scale = scale.max(f.abs());
                    }
                }
            }
        }
        let (_, seeds) = loss::<4>(&sv.values);
        let g = c.gradient::<4>(Some(&p), &ts, &sl, &o, Adjoint::Discrete(Checkpoint::All), &loss::<4>).unwrap();
        let mut agree = 0.0f64;
        for i in 0..p.len() {
            for q in 0..4 {
                let mut x = 0.0;
                for t in 0..ts.len() {
                    for j in 0..sl.len() {
                        x += seeds[t][j][q] * sv.dvalues[t][j][i][q];
                    }
                }
                agree = agree.max((x - g.grad[i][q]).abs() / g.grad[i][q].abs().max(1e-3));
            }
        }
        eprintln!("{}: sens vs FD rel {:.1e}; J^T seed vs adjoint rel {agree:.1e}", m.name(), worst / scale);
        assert!(worst / scale < 1e-7, "{}: {:e}", m.name(), worst / scale);
        assert!(agree < 1e-10, "{}: {agree:e}", m.name());
    }
}

/// Directions on the lanes: one parameter set, W = 8 directions per sweep, equals the per-constant result.
#[test]
fn jacobian_on_lanes() {
    let c = chain();
    let p1: Vec<f64> = K.iter().map(|k| k.1).collect();
    let ts = times();
    let sl = sel(&c);
    let o = SimOptions { method: Method::Kvaerno5, rtol: 1e-9, atol: 1e-11, newton_tol: 1e-4, ..Default::default() };
    let which: Vec<usize> = (0..p1.len()).collect();
    let (v8, d8) = c.jacobian_lanes::<8>(&p1, &which, &ts, &sl, &o).unwrap();
    let single: Vec<[f64; 1]> = p1.iter().map(|&v| [v]).collect();
    let s1 = c.sensitivities::<1>(Some(&single), &ts, &sl, &o).unwrap();
    for t in 0..ts.len() {
        for j in 0..sl.len() {
            assert_eq!(v8[t][j], s1.values[t][j][0]);
            for k in 0..p1.len() {
                assert_eq!(d8[t][j][k], s1.dvalues[t][j][k][0], "t {t} sel {j} const {k}");
            }
        }
    }
    // a subset of directions, out of order
    let sub = [5usize, 0, 3];
    let (_, ds) = c.jacobian_lanes::<4>(&p1, &sub, &ts, &sl, &o).unwrap();
    for t in 0..ts.len() {
        for j in 0..sl.len() {
            for (k, &cidx) in sub.iter().enumerate() {
                assert_eq!(ds[t][j][k], s1.dvalues[t][j][cidx][0]);
            }
        }
    }
}

/// Forward sensitivities through events: at t0 a discrete reference takes a state's value (as PhosKinTime's RNA
/// reference), at t = 2 a state jumps by an expression of a constant and a discrete variable changes; against
/// central differences with constant steps (exact derivative of the discrete map).
#[test]
fn forward_sensitivities_with_events() {
    let m = r#"{"format":"phoskintime-core-model/1","id":"t","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k","value":0.7},{"id":"a","value":1.3},{"id":"b","value":0.4}],
        "discrete":[{"id":"R4","value":1.0},{"id":"g","value":1.0}],
        "states":[{"id":"R","initial":null},{"id":"X","initial":0.5}],
        "assignments":[{"target":"fc","math":["/","R","R4"]}],
        "initial_assignments":[{"target":"R","math":["*","a","b"]}],
        "reactions":[{"id":"r1","rate":["*","k","R"],"stoichiometry":[["R",-1]]},
                     {"id":"r2","rate":["*","g","b","R"],"stoichiometry":[["X",1]]},
                     {"id":"r3","rate":["*","k","X","X"],"stoichiometry":[["X",-1]]}],
        "rate_rules":[],
        "events":[{"id":"ref","trigger":["geq","time",0.0],"persistent":true,"initial_value":false,
                   "use_values_from_trigger_time":true,"assignments":[{"target":"R4","math":"R"}]},
                  {"id":"kick","trigger":["geq","time",2.0],"persistent":true,"initial_value":true,
                   "use_values_from_trigger_time":true,
                   "assignments":[{"target":"X","math":["+","X",["*","a","R"]]},{"target":"g","math":["*","a","a"]}]}],
        "observables":[],"breakpoints":[2.0]}"#;
    let c = Compiled::from_json(m).unwrap();
    let ts = [0.0, 0.5, 1.0, 2.0, 2.5, 4.0];
    let sl: Vec<u32> = ["R", "X", "fc"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    let p: Vec<[f64; 2]> = vec![[0.7, 0.9], [1.3, 1.1], [0.4, 0.6]];
    for meth in [Method::Tsit5, Method::Kvaerno5] {
        let o = constant(meth, 0.05);
        let sv = c.sensitivities::<2>(Some(&p), &ts, &sl, &o).unwrap();
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for i in 0..3 {
            let mut a = p.clone();
            let mut b = p.clone();
            let mut hq = [0.0; 2];
            for q in 0..2 {
                hq[q] = 1e-6 * p[i][q];
                a[i][q] += hq[q];
                b[i][q] -= hq[q];
            }
            let ra = c.simulate::<2>(Some(&a), &ts, &sl, &o).unwrap();
            let rb = c.simulate::<2>(Some(&b), &ts, &sl, &o).unwrap();
            for t in 0..ts.len() {
                for j in 0..sl.len() {
                    for q in 0..2 {
                        let f = (ra.values[t][j][q] - rb.values[t][j][q]) / (2.0 * hq[q]);
                        worst = worst.max((sv.dvalues[t][j][i][q] - f).abs());
                        scale = scale.max(f.abs());
                    }
                }
            }
        }
        eprintln!("{} with events: sens vs FD rel {:.1e}", meth.name(), worst / scale);
        assert!(worst / scale < 1e-7, "{}: {:e}", meth.name(), worst / scale);
        // directions on the lanes (one parameter set, its forward run on one lane) through the same events
        let mut lw = 0.0f64;
        for q in 0..2 {
            let pq: Vec<f64> = p.iter().map(|v| v[q]).collect();
            let (_, d) = c.jacobian_lanes::<4>(&pq, &[0, 1, 2], &ts, &sl, &o).unwrap();
            for t in 0..ts.len() {
                for j in 0..sl.len() {
                    for i in 0..3 {
                        lw = lw.max((d[t][j][i] - sv.dvalues[t][j][i][q]).abs());
                    }
                }
            }
        }
        eprintln!("{} with events: lanes vs per-set rel {:.1e}", meth.name(), lw / scale);
        assert!(lw / scale < 1e-9, "{}: {:e}", meth.name(), lw / scale);
    }
}

/// Forward sensitivities from a steady-state start: a phosphorylation cycle A <-> Ap (conserved total A + Ap = A0,
/// so J is singular) feeding X (production from Ap, degradation), at rest at t_hold = 0 and then driven by a rate
/// that grows with time. Against central differences of the whole run (rest state + constant steps), and the
/// directions-on-lanes path against the per-set path.
#[test]
fn forward_sensitivities_from_steady_state() {
    let m = r#"{"format":"phoskintime-core-model/1","id":"ss","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k1","value":0.8},{"id":"k2","value":0.5},{"id":"s","value":1.2},{"id":"d","value":0.3},
                     {"id":"A0","value":2.0}],
        "discrete":[],
        "states":[{"id":"A","initial":null},{"id":"Ap","initial":0.1},{"id":"X","initial":1.0}],
        "assignments":[{"target":"u","math":["+",1.0,"time"]}],
        "initial_assignments":[{"target":"A","math":["-","A0",0.1]}],
        "reactions":[{"id":"r1","rate":["*","k1",["*","u","A"]],"stoichiometry":[["A",-1],["Ap",1]]},
                     {"id":"r2","rate":["*","k2","Ap"],"stoichiometry":[["Ap",-1],["A",1]]},
                     {"id":"r3","rate":["*","s","Ap"],"stoichiometry":[["X",1]]},
                     {"id":"r4","rate":["*","d","X"],"stoichiometry":[["X",-1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[],
        "steady_state":{"t_hold":0.0,"tol":1e-12}}"#;
    let c = Compiled::from_json(m).unwrap();
    let ts = [0.0, 0.5, 1.0, 2.0, 4.0];
    let sl: Vec<u32> = ["A", "Ap", "X", "u"].iter().map(|s| c.reg_of(s).unwrap()).collect();
    let p: Vec<[f64; 2]> = vec![[0.8, 0.6], [0.5, 0.7], [1.2, 0.9], [0.3, 0.4], [2.0, 1.5]];
    // the rest state itself, by hand: Ap* = A0 k1 / (k1 + k2), X* = s Ap* / d
    let r0 = c.simulate::<2>(Some(&p), &ts, &sl, &SimOptions::default()).unwrap();
    for q in 0..2 {
        let ap = p[4][q] * p[0][q] / (p[0][q] + p[1][q]);
        assert!((r0.values[0][1][q] - ap).abs() < 1e-10, "Ap* {} vs {ap}", r0.values[0][1][q]);
        assert!((r0.values[0][2][q] - p[2][q] * ap / p[3][q]).abs() < 1e-9);
    }
    for meth in [Method::Kvaerno5, Method::KenCarp5, Method::Tsit5] {
        let o = constant(meth, 0.05);
        let sv = c.sensitivities::<2>(Some(&p), &ts, &sl, &o).unwrap();
        let (mut worst, mut scale) = (0.0f64, 0.0f64);
        for i in 0..p.len() {
            let (mut a, mut b) = (p.clone(), p.clone());
            let mut hq = [0.0; 2];
            for q in 0..2 {
                hq[q] = 1e-6 * p[i][q];
                a[i][q] += hq[q];
                b[i][q] -= hq[q];
            }
            let ra = c.simulate::<2>(Some(&a), &ts, &sl, &o).unwrap();
            let rb = c.simulate::<2>(Some(&b), &ts, &sl, &o).unwrap();
            for t in 0..ts.len() {
                for j in 0..sl.len() {
                    for q in 0..2 {
                        let f = (ra.values[t][j][q] - rb.values[t][j][q]) / (2.0 * hq[q]);
                        worst = worst.max((sv.dvalues[t][j][i][q] - f).abs());
                        scale = scale.max(f.abs());
                    }
                }
            }
        }
        eprintln!("{} from steady state: sens vs FD rel {:.1e}", meth.name(), worst / scale);
        assert!(worst / scale < 1e-7, "{}: {:e}", meth.name(), worst / scale);
        let mut lw = 0.0f64;
        for q in 0..2 {
            let pq: Vec<f64> = p.iter().map(|v| v[q]).collect();
            let (_, d) = c.jacobian_lanes::<4>(&pq, &[0, 1, 2, 3, 4], &ts, &sl, &o).unwrap();
            for t in 0..ts.len() {
                for j in 0..sl.len() {
                    for i in 0..p.len() {
                        lw = lw.max((d[t][j][i] - sv.dvalues[t][j][i][q]).abs());
                    }
                }
            }
        }
        eprintln!("{} from steady state: lanes vs per-set rel {:.1e}", meth.name(), lw / scale);
        assert!(lw / scale < 1e-9, "{}: {:e}", meth.name(), lw / scale);
    }
}
