//! The discrete adjoint across timed changes of constants (`Compiled::gradient_changes`, G-11) against central
//! differences of the same run with the same changes (the chain model of `tests/adjoints.rs`; invented changes:
//! k1 at t = 1.6, kd and amp at t = 3.2, k1 again at 4.0). A changed constant's gradient is that of its value
//! before its first change.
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

fn changes(c: &Compiled) -> Vec<(f64, Vec<(usize, [f64; 2])>)> {
    let ix = |id: &str| c.const_ids.iter().position(|k| k == id).unwrap();
    vec![
        (1.6, vec![(ix("k1"), [2.0, 1.7])]),
        (3.2, vec![(ix("kd"), [0.5, 0.6]), (ix("amp"), [0.8, 0.7])]),
        (4.0, vec![(ix("k1"), [0.9, 1.1])]),
    ]
}

fn loss_at(c: &Compiled, p: &[[f64; 2]], o: &SimOptions) -> [f64; 2] {
    let r = c.simulate_changes::<2>(Some(p), &changes(c), &times(), &sel(c), o).unwrap();
    loss::<2>(&r.values).0
}

#[test]
fn discrete_adjoint_across_timed_changes_matches_fd() {
    let c = chain();
    let p: Vec<[f64; 2]> = K.iter().map(|&(_, v)| [v, v * 1.1]).collect();
    for m in [Method::Tsit5, Method::Kvaerno5, Method::KenCarp5] {
        let o = SimOptions { method: m, controller: Controller::constant(0.05), rtol: 1e-12, atol: 1e-12, newton_tol: 1e-4, newton_max: 50, ..Default::default() };
        let fd: Vec<[f64; 2]> = (0..p.len())
            .map(|i| {
                let (mut a, mut b) = (p.clone(), p.clone());
                let hq: [f64; 2] = std::array::from_fn(|q| 1e-5 * p[i][q].abs().max(1e-3));
                for q in 0..2 {
                    a[i][q] += hq[q];
                    b[i][q] -= hq[q];
                }
                let (la, lb) = (loss_at(&c, &a, &o), loss_at(&c, &b, &o));
                std::array::from_fn(|q| (la[q] - lb[q]) / (2.0 * hq[q]))
            })
            .collect();
        let scale = fd.iter().flat_map(|v| v.iter()).fold(0.0f64, |a, x| a.max(x.abs()));
        for cp in [Checkpoint::All, Checkpoint::Every(7), Checkpoint::Bisection] {
            let g = c.gradient_changes::<2>(Some(&p), &changes(&c), &times(), &sel(&c), &o, Adjoint::Discrete(cp), &loss::<2>).unwrap();
            let err = g.grad.iter().zip(&fd).flat_map(|(x, y)| (0..2).map(move |q| (x[q] - y[q]).abs())).fold(0.0, f64::max) / scale;
            eprintln!("{} {cp:?}: max rel err {err:.2e}", m.name());
            assert!(err < 1e-6, "{} {cp:?}: {err:e}\n{:?}\n{:?}", m.name(), g.grad, fd);
        }
    }
    // without changes: the plain gradient, bit for bit
    let o = SimOptions { method: Method::Tsit5, ..Default::default() };
    let a = c.gradient::<2>(Some(&p), &times(), &sel(&c), &o, Adjoint::Discrete(Checkpoint::All), &loss::<2>).unwrap();
    let b = c.gradient_changes::<2>(Some(&p), &[], &times(), &sel(&c), &o, Adjoint::Discrete(Checkpoint::All), &loss::<2>).unwrap();
    assert_eq!(a.grad.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(), b.grad.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>());
    // refused with the continuous adjoints
    assert!(c.gradient_changes::<2>(Some(&p), &changes(&c), &times(), &sel(&c), &o, Adjoint::Interpolated, &loss::<2>).is_err());
}

/// The binomial schedule (G-14) gives the gradient of bisection bit for bit (every recomputed step is the same
/// function of its start: an implicit step recomputed with fresh factors is not the forward run's stored one, so
/// against every-step storage the bits agree only for an explicit method), holds at most its states and recomputes
/// fewer steps than bisection when it may hold as many.
#[test]
fn binomial_checkpoints_keep_the_bits() {
    let c = chain();
    let p: Vec<[f64; 2]> = K.iter().map(|&(_, v)| [v, v * 1.1]).collect();
    let bits = |g: &pkt_sim::adjoint::Gradient<2>| g.grad.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>();
    for m in [Method::Tsit5, Method::KenCarp5] {
        let o = SimOptions { method: m, controller: Controller::constant(0.05), newton_tol: 1e-4, newton_max: 50, ..Default::default() };
        let run = |cp| c.gradient_changes::<2>(Some(&p), &changes(&c), &times(), &sel(&c), &o, Adjoint::Discrete(cp), &loss::<2>).unwrap();
        let reference = if m.implicit() { run(Checkpoint::Bisection) } else { run(Checkpoint::All) };
        let bis = run(Checkpoint::Bisection);
        for k in [0usize, 1, 3, 10, 40] {
            let g = run(Checkpoint::Binomial(k));
            eprintln!("{} binomial {k}: stored {} recomputed {} (bisection {} / {})", m.name(), g.stored_states, g.recomputed_steps, bis.stored_states, bis.recomputed_steps);
            assert_eq!(bits(&g), bits(&reference), "{} binomial {k}", m.name());
            assert!(g.stored_states <= k + 1, "binomial {k}: {}", g.stored_states);
            if k + 1 >= bis.stored_states {
                assert!(g.recomputed_steps <= bis.recomputed_steps, "binomial {k}");
            }
        }
    }
}
