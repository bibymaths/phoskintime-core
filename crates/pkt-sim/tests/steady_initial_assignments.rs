//! Initial assignments to constants and the steady-state start (PhosKinTime's initial_condition_policy
//! "steady_state_all" with initial assignments, `SbmlModel._simulate_solve`): the rest state is solved, the initial
//! assignments are evaluated again from it, and the rest state is solved again, until it settles. The accepted rest
//! state is the model's at the constants of its own initial assignments.
//!
//! Invented models with closed forms:
//! - `ia_default`: c := 2 kin (an initial assignment to a constant from a constant), A' = c − k A, A(0) = a0:
//!   A(t) = (2 kin / k)(1 − e^{−k t}) + a0 e^{−k t}.
//! - `ia_rest`: x0 := A (the initial amount of A), A' = kin − k A² / x0, steady start from A = a0. At the
//!   self-consistent rest x0 = A*, so A* = kin / k (one solve at x0 = a0 gives sqrt(kin a0 / k) instead);
//!   dA*/dkin = 1/k, dA*/dk = −kin/k². B' = A − B (B* = A*) carries it to a second block.
use pkt_sim::integrate::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

fn ia_default() -> Compiled {
    Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"iad","source":{"sbml_sha256":"0"},
        "constants":[{"id":"kin","value":0.6},{"id":"k","value":0.4},{"id":"c","value":0.0}],"discrete":[],
        "states":[{"id":"A","initial":0.3}],"assignments":[],
        "initial_assignments":[{"target":"c","math":["*",2.0,"kin"]}],
        "reactions":[{"id":"r","rate":["-","c",["*","k","A"]],"stoichiometry":[["A",1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#,
    )
    .unwrap()
}

fn ia_rest(a0: f64) -> Compiled {
    ia_rest_p(a0, 1.0)
}

/// r_out = k A (A / x0)^p: the iteration contracts by p / (p + 1) (A_{n+1}^{p+1} = (kin / k) A_n^p)
fn ia_rest_p(a0: f64, p: f64) -> Compiled {
    Compiled::from_json(&format!(
        r#"{{"format":"phoskintime-core-model/1","id":"iar","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"kin","value":0.6}},{{"id":"k","value":0.4}},{{"id":"x0","value":0.0}}],"discrete":[],
        "states":[{{"id":"A","initial":{a0}}},{{"id":"B","initial":0.1}}],"assignments":[],
        "initial_assignments":[{{"target":"x0","math":"A"}}],
        "reactions":[{{"id":"r_in","rate":"kin","stoichiometry":[["A",1]]}},
                     {{"id":"r_out","rate":["*","k",["*","A",["pow",["/","A","x0"],{p}]]],"stoichiometry":[["A",-1]]}},
                     {{"id":"r_b","rate":["-","A","B"],"stoichiometry":[["B",1]]}}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[],
        "steady_state":{{"t_hold":0.0,"tol":1e-8}}}}"#
    ))
    .unwrap()
}

const TIMES: [f64; 4] = [0.0, 0.5, 2.0, 6.0];

fn opts(m: Method) -> SimOptions {
    SimOptions { rtol: 1e-10, atol: 1e-12, method: m, ..Default::default() }
}

#[test]
fn sensitivities_through_an_initial_assignment_to_a_constant() {
    let c = ia_default();
    let a = c.reg_of("A").unwrap();
    let (kin, k, a0) = (0.6, 0.4, 0.3);
    for m in [Method::KenCarp5, Method::Tsit5] {
        let (out, d) = c.jacobian_lanes::<2>(&[kin, k, 0.0], &[0, 1], &TIMES, &[a], &opts(m)).unwrap();
        let mut worst = 0.0f64;
        for (i, &t) in TIMES.iter().enumerate() {
            let e = (-k * t).exp();
            assert!((out[i][0] - ((2.0 * kin / k) * (1.0 - e) + a0 * e)).abs() < 1e-8);
            let dkin = 2.0 / k * (1.0 - e);
            let dk = -2.0 * kin / (k * k) * (1.0 - e) + (2.0 * kin / k) * t * e - a0 * t * e;
            worst = worst.max((d[i][0][0] - dkin).abs()).max((d[i][0][1] - dk).abs());
        }
        eprintln!("{m:?}: worst {worst:.1e}");
        assert!(worst < 1e-7, "{m:?}: {worst:e}");
    }
}

#[test]
fn adjoint_gradient_through_an_initial_assignment_to_a_constant() {
    use pkt_sim::grad::adjoint::{Adjoint, Checkpoint};
    let c = ia_default();
    let a = c.reg_of("A").unwrap();
    let (kin, k, a0) = (0.6, 0.4, 0.3);
    // L = sum over the times of A(t)
    let loss = |v: &[Vec<[f64; 1]>]| ([v.iter().map(|r| r[0][0]).sum::<f64>()], v.iter().map(|_| vec![[1.0]]).collect());
    let mut want = [0.0f64; 2];
    for &t in &TIMES {
        let e = (-k * t).exp();
        want[0] += 2.0 / k * (1.0 - e);
        want[1] += -2.0 * kin / (k * k) * (1.0 - e) + (2.0 * kin / k) * t * e - a0 * t * e;
    }
    for m in [Method::KenCarp5, Method::Tsit5] {
        for adj in [Adjoint::Discrete(Checkpoint::All), Adjoint::Interpolated, Adjoint::Backsolve] {
            let g = c.gradient::<1>(None, &TIMES, &[a], &opts(m), adj, &loss).unwrap();
            let got = [g.grad[0][0], g.grad[1][0]];
            // the continuous adjoints carry their interpolation error (as in tests/adjoints.rs: 1e-5 of the scale)
            let tol = if matches!(adj, Adjoint::Discrete(_)) { 1e-6 } else { 1e-5 } * want[0].abs().max(want[1].abs());
            assert!((got[0] - want[0]).abs() < tol && (got[1] - want[1]).abs() < tol, "{m:?} {adj:?}: {got:?} vs {want:?}");
            // c is set by its initial assignment: its given value does not matter
            assert_eq!(g.grad[2][0], 0.0);
        }
    }
}

#[test]
fn the_rest_state_of_its_own_initial_assignments() {
    // A* = kin / k, B* = A*, for every guess; the run stays there (x0 = A* from then on)
    let (kin, k) = ([0.6, 0.9, 1.3, 0.2], [0.4, 0.7, 0.25, 1.1]);
    let cs: Vec<[f64; 4]> = vec![kin, k, [0.0; 4]];
    for a0 in [0.05, 1.0, 20.0] {
        let c = ia_rest(a0);
        let (a, b, x0) = (c.reg_of("A").unwrap(), c.reg_of("B").unwrap(), c.reg_of("x0").unwrap());
        for m in [Method::KenCarp5, Method::Tsit5, Method::Radau5, Method::Bdf, Method::Lsoda] {
            let r = c.simulate::<4>(Some(&cs), &TIMES, &[a, b, x0], &opts(m)).unwrap();
            for (i, _) in TIMES.iter().enumerate() {
                for q in 0..4 {
                    let want = kin[q] / k[q];
                    for j in 0..3 {
                        let got = r.values[i][j][q];
                        assert!((got - want).abs() <= 1e-9 * want, "a0 {a0} {m:?} lane {q} out {j}: {got} vs {want}");
                    }
                }
            }
            assert!(r.steady.as_ref().is_some_and(|s| s.accepted.iter().all(|&x| x)));
        }
        // the rest state alone
        let (y, info) = c.rest_state_at::<4>(Some(&cs), 0.0).unwrap();
        assert!(info.accepted.iter().all(|&x| x));
        for q in 0..4 {
            assert!((y[0][q] - kin[q] / k[q]).abs() <= 1e-10 * kin[q] / k[q], "{:?}", y[0]);
        }
    }
}

#[test]
fn lanes_are_independent() {
    // the rest state of each lane as if alone, bit for bit (lanes settle at different rounds); the trajectories
    // from it within the G1 tolerance (the integrator's step sizes are shared by the lanes: ACCEPTANCE G5, batch
    // composition)
    let c = ia_rest(5.0);
    let a = c.reg_of("A").unwrap();
    let (kin, k) = ([0.6, 0.9, 1.3, 0.2], [0.4, 0.7, 0.25, 1.1]);
    let cs: Vec<[f64; 4]> = vec![kin, k, [0.0; 4]];
    let (y4, _) = c.rest_state_at::<4>(Some(&cs), 0.0).unwrap();
    let r4 = c.simulate::<4>(Some(&cs), &TIMES, &[a], &opts(Method::KenCarp5)).unwrap();
    for q in 0..4 {
        let c1: Vec<[f64; 1]> = vec![[kin[q]], [k[q]], [0.0]];
        let (y1, _) = c.rest_state_at::<1>(Some(&c1), 0.0).unwrap();
        for (i, (u, v)) in y4.iter().zip(&y1).enumerate() {
            assert_eq!(u[q].to_bits(), v[0].to_bits(), "lane {q} state {i}");
        }
        let r1 = c.simulate::<1>(Some(&c1), &TIMES, &[a], &opts(Method::KenCarp5)).unwrap();
        let scale = r1.values.iter().fold(0.0f64, |m, v| m.max(v[0][0].abs()));
        for i in 0..TIMES.len() {
            assert!((r4.values[i][0][q] - r1.values[i][0][0]).abs() <= 1e-6 * scale, "lane {q} time {i}");
        }
    }
}

#[test]
fn sensitivities_of_the_settled_rest_state() {
    // dA/dkin = 1/k, dA/dk = -kin/k^2 at every time (the run stays at the rest state); B the same
    let c = ia_rest(3.0);
    let (a, b) = (c.reg_of("A").unwrap(), c.reg_of("B").unwrap());
    let (kin, k) = (0.6, 0.4);
    for m in [Method::KenCarp5, Method::Sdirk4, Method::Tsit5] {
        let (out, d) = c.jacobian_lanes::<2>(&[kin, k, 0.0], &[0, 1], &TIMES, &[a, b], &opts(m)).unwrap();
        for i in 0..TIMES.len() {
            for j in 0..2 {
                assert!((out[i][j] - kin / k).abs() < 1e-9);
                let (dkin, dk) = (d[i][j][0], d[i][j][1]);
                assert!((dkin - 1.0 / k).abs() < 1e-7 && (dk + kin / (k * k)).abs() < 1e-7, "{m:?} t{i} out {j}: {dkin} {dk}");
            }
        }
    }
}

#[test]
fn a_rest_state_that_does_not_settle_is_refused() {
    // x0 := A, A' = x0 + 1 - A: every solve rests at A = x0 + 1, one above the last, so no rest state is that of its
    // own initial assignments (and the combined system's matrix is singular)
    let c = Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"ian","source":{"sbml_sha256":"0"},
        "constants":[{"id":"x0","value":0.0}],"discrete":[],"states":[{"id":"A","initial":20.0}],"assignments":[],
        "initial_assignments":[{"target":"x0","math":"A"}],
        "reactions":[{"id":"r","rate":["-",["+","x0",1.0],"A"],"stoichiometry":[["A",1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[],
        "steady_state":{"t_hold":0.0,"tol":1e-8}}"#,
    )
    .unwrap();
    let a = c.reg_of("A").unwrap();
    let e = c.simulate::<1>(None, &TIMES, &[a], &opts(Method::KenCarp5)).unwrap_err();
    assert!(format!("{e:?}").contains("did not settle in 50 solves"), "{e:?}");
    // a contraction of 200/201 per solve, far from settled after 50 plain solves: rests at kin / k
    for p in [1.0, 200.0] {
        let c = ia_rest_p(20.0, p);
        let a = c.reg_of("A").unwrap();
        let r = c.simulate::<1>(None, &TIMES, &[a], &opts(Method::KenCarp5)).unwrap();
        assert!(r.values.iter().all(|v| (v[0][0] - 1.5).abs() <= 1e-9), "p {p}: {:?}", r.values);
    }
}

// ---- review cases (706ceaf): stiff blocks, t0 events, acceptance, discrete targets, decaying tangents ----

/// Central differences of every output in every constant `which`, step 1e-4 relative (a rest state is resolved to
/// about 1e-12: smaller steps see that, not the derivative).
fn fd(c: &Compiled, p: &[f64], which: &[usize], sel: &[u32], o: &SimOptions) -> Vec<Vec<Vec<f64>>> {
    let run = |p: &[f64]| {
        let cs: Vec<[f64; 1]> = p.iter().map(|&v| [v]).collect();
        c.simulate::<1>(Some(&cs), &TIMES, sel, o).unwrap().values
    };
    let mut out = vec![vec![vec![0.0; which.len()]; sel.len()]; TIMES.len()];
    for (j, &i) in which.iter().enumerate() {
        let h = 1e-4 * p[i].abs().max(1e-3);
        let (mut a, mut b) = (p.to_vec(), p.to_vec());
        a[i] += h;
        b[i] -= h;
        let (ya, yb) = (run(&a), run(&b));
        for t in 0..TIMES.len() {
            for s in 0..sel.len() {
                out[t][s][j] = (ya[t][s][0] - yb[t][s][0]) / (2.0 * h);
            }
        }
    }
    out
}

fn assert_close(d: &[Vec<Vec<f64>>], f: &[Vec<Vec<f64>>], rel: f64, what: &str) {
    let scale = f.iter().flatten().flatten().fold(0.0f64, |m, x| m.max(x.abs())).max(1e-12);
    for (t, (a, b)) in d.iter().zip(f).enumerate() {
        for (s, (x, y)) in a.iter().zip(b).enumerate() {
            for (j, (u, v)) in x.iter().zip(y).enumerate() {
                assert!((u - v).abs() <= rel * scale, "{what}: t{t} out {s} dir {j}: {u} vs fd {v} (scale {scale:e})");
            }
        }
    }
}

/// A reversible 8-state cycle S0 <-> S1 <-> ... <-> S7 <-> S0 (a conserved total) whose rates k_i span 10^±span,
/// with x0 := S0 read by the first forward rate: k0 S0 (S0 / x0).
fn cycle(span: f64, seed: u64) -> (Compiled, Vec<f64>) {
    cycle_ia(span, seed, true)
}

/// `ia` false: the same model with x0 a plain constant (for `rhs` at given x0)
fn cycle_ia(span: f64, seed: u64, ia: bool) -> (Compiled, Vec<f64>) {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut rnd = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f64 / (1u64 << 53) as f64
    };
    let n = 8;
    let mut consts = vec![];
    let mut vals = vec![];
    let mut reactions = vec![];
    for i in 0..n {
        let (kf, kb) = (10f64.powf(span * (2.0 * rnd() - 1.0)), 10f64.powf(span * (2.0 * rnd() - 1.0)));
        consts.push(format!(r#"{{"id":"kf{i}","value":{kf}}},{{"id":"kb{i}","value":{kb}}}"#));
        vals.extend([kf, kb]);
        let j = (i + 1) % n;
        let fwd = if i == 0 { format!(r#"["*","kf0",["*","S0",["/","S0","x0"]]]"#) } else { format!(r#"["*","kf{i}","S{i}"]"#) };
        reactions.push(format!(r#"{{"id":"f{i}","rate":{fwd},"stoichiometry":[["S{i}",-1],["S{j}",1]]}}"#));
        reactions.push(format!(r#"{{"id":"b{i}","rate":["*","kb{i}","S{j}"],"stoichiometry":[["S{j}",-1],["S{i}",1]]}}"#));
    }
    consts.push(r#"{"id":"x0","value":0.0}"#.into());
    vals.push(0.0);
    let states: Vec<String> = (0..n).map(|i| format!(r#"{{"id":"S{i}","initial":{}}}"#, 0.5 + i as f64 * 0.1)).collect();
    let m = format!(
        r#"{{"format":"phoskintime-core-model/1","id":"cyc","source":{{"sbml_sha256":"0"}},
        "constants":[{}],"discrete":[],"states":[{}],"assignments":[],
        "initial_assignments":[{}],"reactions":[{}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[],"steady_state":{{"t_hold":0.0,"tol":1e-8}}}}"#,
        consts.join(","),
        states.join(","),
        if ia { r#"{"target":"x0","math":"S0"}"# } else { "" },
        reactions.join(",")
    );
    (Compiled::from_json(&m).unwrap(), vals)
}

#[test]
fn stiff_cycles_sensitivities_and_lane_width() {
    // every model whose rest state is accepted has sensitivities, equal to central differences, the same bits at
    // W = 1 and W = 4
    let o = SimOptions { rtol: 1e-11, atol: 1e-14, method: Method::KenCarp5, ..Default::default() };
    let (mut checked, mut meaningful, mut directions) = (0, 0, 0);
    for span in [1.0, 3.0, 4.0, 5.0] {
        for seed in 0..15u64 {
            let (c, p) = cycle(span, seed + 100 * span as u64);
            let sel: Vec<u32> = (0..8).map(|i| c.reg_of(&format!("S{i}")).unwrap()).collect();
            let cs: Vec<[f64; 1]> = p.iter().map(|&v| [v]).collect();
            if c.simulate::<1>(Some(&cs), &TIMES, &sel, &o).is_err() {
                continue;
            }
            let which: Vec<usize> = (0..16).collect();
            let (_, d1) = c.jacobian_lanes::<1>(&p, &which, &TIMES, &sel, &o).unwrap_or_else(|e| panic!("span {span} seed {seed}: {e:?}"));
            let (_, d4) = c.jacobian_lanes::<4>(&p, &which, &TIMES, &sel, &o).unwrap();
            assert_eq!(d1, d4, "span {span} seed {seed}: lane width");
            if span <= 1.0 {
                assert_close(&d1, &fd(&c, &p, &which, &sel, &o), 1e-5, &format!("span {span} seed {seed}"));
            }
            // the implicit function theorem itself (finite differences of a stiff rest state see its resolution,
            // about |f| / |lambda_slow|): f(y* + h y', x0 = S0(y* + h y'), theta + h e_j) is O(h^2)
            let (plain, _) = cycle_ia(span, seed + 100 * span as u64, false);
            let (ys, _) = c.rest_state_at::<1>(Some(&cs), 0.0).unwrap();
            let fmax = |v: &[[f64; 1]]| v.iter().fold(0.0f64, |m, x| m.max(x[0].abs()));
            // the rest state's own residual: the floor
            let r0 = {
                let mut q: Vec<[f64; 1]> = p.iter().map(|&v| [v]).collect();
                q[16] = [ys[0][0]];
                let kmax = p.iter().fold(0.0f64, |m, &x| m.max(x));
                let ymax = ys.iter().fold(0.0f64, |m, x| m.max(x[0]));
                // and the rounding of rates of size kmax ymax that cancel
                4.0 * fmax(&plain.rhs::<1>(Some(&q), 0.0, 0.0, &ys).unwrap()) + 8.0 * f64::EPSILON * kmax * ymax
            };
            for j in 0..16 {
                let h = 1e-4 * p[j];
                let shifted: Vec<[f64; 1]> = ys.iter().enumerate().map(|(i, v)| [v[0] + h * d1[0][i][j]]).collect();
                let at = |y: &[[f64; 1]], dj: f64| {
                    let mut q: Vec<[f64; 1]> = p.iter().map(|&v| [v]).collect();
                    q[j][0] += dj;
                    q[16] = [y[0][0]];
                    plain.rhs::<1>(Some(&q), 0.0, 0.0, y).unwrap()
                };
                let both = fmax(&at(&shifted, h));
                let scale = fmax(&at(&ys, h)).max(fmax(&at(&shifted, 0.0)));
                assert!(both <= 1e-2 * scale + r0, "span {span} seed {seed} dir {j}: |f| {both:e} vs {scale:e} (floor {r0:e})");
                if scale > 1e3 * r0 {
                    meaningful += 1;
                }
                directions += 1;
            }
            checked += 1;
        }
    }
    assert!(checked >= 40, "{checked}");
    // most directions are checked well above the floor
    eprintln!("{checked} models, {meaningful} of {directions} directions above 1e3 x the floor");
    assert!(meaningful * 2 >= directions, "{meaningful} of {directions}");
}

#[test]
fn an_event_at_t0_after_the_settled_rest_state() {
    // x0 := A, the rest state A* = kin/k, then A := A + 1 at t0 (trigger true at t0, initial value false)
    let c = Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"ev0","source":{"sbml_sha256":"0"},
        "constants":[{"id":"kin","value":0.6},{"id":"k","value":0.4},{"id":"x0","value":0.0}],"discrete":[],
        "states":[{"id":"A","initial":2.0}],"assignments":[],
        "initial_assignments":[{"target":"x0","math":"A"}],
        "reactions":[{"id":"r_in","rate":"kin","stoichiometry":[["A",1]]},
                     {"id":"r_out","rate":["/",["*","k",["*","A","A"]],"x0"],"stoichiometry":[["A",-1]]}],
        "rate_rules":[],
        "events":[{"id":"bump","trigger":["geq","time",0.0],"persistent":true,"initial_value":false,
                   "use_values_from_trigger_time":true,"assignments":[{"target":"A","math":["+","A",1.0]}]}],
        "observables":[],"breakpoints":[],"steady_state":{"t_hold":0.0,"tol":1e-10}}"#,
    )
    .unwrap();
    let (a, x0) = (c.reg_of("A").unwrap(), c.reg_of("x0").unwrap());
    let o = SimOptions { rtol: 1e-11, atol: 1e-14, method: Method::KenCarp5, ..Default::default() };
    let p = [0.6, 0.4, 0.0];
    let r = c.simulate::<1>(Some(&[[0.6], [0.4], [0.0]]), &TIMES, &[a, x0], &o).unwrap();
    assert!((r.values[0][0][0] - 2.5).abs() < 1e-9 && (r.values[0][1][0] - 1.5).abs() < 1e-9, "{:?}", r.values[0]);
    let (_, d) = c.jacobian_lanes::<1>(&p, &[0, 1], &TIMES, &[a, x0], &o).unwrap();
    assert_close(&d, &fd(&c, &p, &[0, 1], &[a, x0], &o), 1e-6, "t0 event");
    // x0 = kin/k: dx0/dk = -kin/k^2
    assert!((d[0][1][1] + 3.75).abs() < 1e-7, "{}", d[0][1][1]);
}

#[test]
fn acceptance_at_the_accepted_states_own_initial_assignments() {
    // p = 20 from A = 1.500002 (kin/k = 1.5): every accepted lane has max |dy/dt| <= tol at x0 := A, as reported
    let c = ia_rest_p(1.500002, 20.0);
    let (a, x0) = (c.reg_of("A").unwrap(), c.reg_of("x0").unwrap());
    let o = opts(Method::KenCarp5);
    let (y, info) = c.rest_state_at::<1>(None, 0.0).unwrap();
    let rate = |av: f64| 0.6 - 0.4 * av; // x0 = A
    if info.accepted[0] {
        assert!(rate(y[0][0]).abs() <= 1e-8, "accepted with residual {:e}", rate(y[0][0]));
        assert!((info.max_abs_rate[0] - rate(y[0][0]).abs()).abs() <= 1e-12 + 1e-6 * info.max_abs_rate[0], "{:?}", info.max_abs_rate);
    }
    if let Ok(r) = c.simulate::<1>(None, &TIMES, &[a, x0], &o) {
        assert_eq!(r.values[0][0][0], r.values[0][1][0], "x0 is A at the rest state");
    }
}

#[test]
fn initial_assignments_to_discrete_variables() {
    // d := 2 kin (a discrete variable), A' = d - k A: as c := 2 kin above
    let c = Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"iadd","source":{"sbml_sha256":"0"},
        "constants":[{"id":"kin","value":0.6},{"id":"k","value":0.4}],"discrete":[{"id":"d","value":0.0}],
        "states":[{"id":"A","initial":0.3}],"assignments":[],
        "initial_assignments":[{"target":"d","math":["*",2.0,"kin"]}],
        "reactions":[{"id":"r","rate":["-","d",["*","k","A"]],"stoichiometry":[["A",1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#,
    )
    .unwrap();
    let a = c.reg_of("A").unwrap();
    let (kin, k, a0) = (0.6, 0.4, 0.3);
    let (_, d) = c.jacobian_lanes::<1>(&[kin, k], &[0, 1], &TIMES, &[a], &opts(Method::KenCarp5)).unwrap();
    for (i, &t) in TIMES.iter().enumerate() {
        let e = (-k * t).exp();
        let dkin = 2.0 / k * (1.0 - e);
        let dk = -2.0 * kin / (k * k) * (1.0 - e) + (2.0 * kin / k) * t * e - a0 * t * e;
        assert!((d[i][0][0] - dkin).abs() < 1e-7 && (d[i][0][1] - dk).abs() < 1e-7, "t {t}: {:?}", d[i][0]);
    }
    // the adjoint refuses by name (a discrete variable has no adjoint)
    use pkt_sim::grad::adjoint::{Adjoint, Checkpoint};
    let loss = |v: &[Vec<[f64; 1]>]| ([v.iter().map(|r| r[0][0]).sum::<f64>()], v.iter().map(|_| vec![[1.0]]).collect());
    match c.gradient::<1>(None, &TIMES, &[a], &opts(Method::KenCarp5), Adjoint::Discrete(Checkpoint::All), &loss) {
        Err(e) => assert!(format!("{e:?}").contains("discrete"), "{e:?}"),
        Ok(_) => panic!("the adjoint must refuse an initial assignment to a discrete variable"),
    }
    // a steady start: d := A evaluated again from the rest state, A' = kin - k A^2 / d: A* = kin/k
    let c = Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"iads","source":{"sbml_sha256":"0"},
        "constants":[{"id":"kin","value":0.6},{"id":"k","value":0.4}],"discrete":[{"id":"d","value":0.0}],
        "states":[{"id":"A","initial":3.0}],"assignments":[],
        "initial_assignments":[{"target":"d","math":"A"}],
        "reactions":[{"id":"r_in","rate":"kin","stoichiometry":[["A",1]]},
                     {"id":"r_out","rate":["/",["*","k",["*","A","A"]],"d"],"stoichiometry":[["A",-1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[],"steady_state":{"t_hold":0.0,"tol":1e-8}}"#,
    )
    .unwrap();
    let a = c.reg_of("A").unwrap();
    let r = c.simulate::<1>(None, &TIMES, &[a], &opts(Method::KenCarp5)).unwrap();
    assert!((r.values[0][0][0] - 1.5).abs() < 1e-9, "{:?}", r.values[0]);
    let (_, d) = c.jacobian_lanes::<1>(&[kin, k], &[0, 1], &TIMES, &[a], &opts(Method::KenCarp5)).unwrap();
    assert!((d[0][0][0] - 1.0 / k).abs() < 1e-7 && (d[0][0][1] + kin / (k * k)).abs() < 1e-7, "{:?}", d[0][0]);
}

#[test]
fn tangents_that_vanish() {
    // A := g (a constant guess), x0 := A, r_out = k A (A/x0)^p: the rest state kin/k does not depend on g, its
    // tangent in g is 0 (an exact solve, no relative stop test); every constant differentiated. g = 1.51 settles in
    // 50 solves for p <= 3 (contraction p/(p+1))
    for p in [1.0, 2.0, 3.0] {
        let c = Compiled::from_json(&format!(
            r#"{{"format":"phoskintime-core-model/1","id":"van","source":{{"sbml_sha256":"0"}},
            "constants":[{{"id":"kin","value":0.6}},{{"id":"k","value":0.4}},{{"id":"x0","value":0.0}},{{"id":"g","value":1.51}}],
            "discrete":[],"states":[{{"id":"A","initial":null}}],"assignments":[],
            "initial_assignments":[{{"target":"A","math":"g"}},{{"target":"x0","math":"A"}}],
            "reactions":[{{"id":"r_in","rate":"kin","stoichiometry":[["A",1]]}},
                         {{"id":"r_out","rate":["*","k",["*","A",["pow",["/","A","x0"],{p}]]],"stoichiometry":[["A",-1]]}}],
            "rate_rules":[],"events":[],"observables":[],"breakpoints":[],"steady_state":{{"t_hold":0.0,"tol":1e-8}}}}"#
        ))
        .unwrap();
        let a = c.reg_of("A").unwrap();
        let (_, d) = c.jacobian_lanes::<1>(&[0.6, 0.4, 0.0, 1.51], &[0, 1, 2, 3], &TIMES, &[a], &opts(Method::KenCarp5))
            .unwrap_or_else(|e| panic!("p {p}: {e:?}"));
        for row in &d {
            let g = &row[0];
            assert!((g[0] - 2.5).abs() < 1e-7 && (g[1] + 3.75).abs() < 1e-7 && g[2] == 0.0 && g[3].abs() < 1e-9, "p {p}: {g:?}");
        }
    }
}




#[test]
fn a_state_that_only_decays_rests_at_zero() {
    // I' = -k I (no input), k from 1e-4 to 1: the rest state is 0. A residual test alone stops at I = stop_tol / k
    // (up to 1e-8 here); the G1 rule for a reference that is identically 0 asks <= 1e-12
    for k in [1e-4, 1e-3, 0.0123, 0.689, 1.0] {
        let c = Compiled::from_json(&format!(
            r#"{{"format":"phoskintime-core-model/1","id":"dec","source":{{"sbml_sha256":"0"}},
            "constants":[{{"id":"k","value":{k}}},{{"id":"kin","value":0.5}},{{"id":"d","value":0.3}}],"discrete":[],
            "states":[{{"id":"I","initial":1.0}},{{"id":"P","initial":0.7}}],"assignments":[],"initial_assignments":[],
            "reactions":[{{"id":"clear","rate":["*","k","I"],"stoichiometry":[["I",-1]]}},
                         {{"id":"syn","rate":"kin","stoichiometry":[["P",1]]}},
                         {{"id":"tox","rate":["*","d",["*",["+",1.0,"I"],"P"]],"stoichiometry":[["P",-1]]}}],
            "rate_rules":[],"events":[],"observables":[],"breakpoints":[],"steady_state":{{"t_hold":0.0,"tol":1e-8}}}}"#
        ))
        .unwrap();
        let (i, p) = (c.reg_of("I").unwrap(), c.reg_of("P").unwrap());
        let r = c.simulate::<1>(None, &TIMES, &[i, p], &opts(Method::KenCarp5)).unwrap();
        for v in &r.values {
            assert!(v[0][0].abs() <= 1e-12, "k {k}: I {:e}", v[0][0]);
            assert!((v[1][0] - 0.5 / 0.3).abs() <= 1e-10, "k {k}: P {}", v[1][0]);
        }
    }
}
