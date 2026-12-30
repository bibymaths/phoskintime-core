//! Time-resolved network weights (issue #12): lanes against the scalar arithmetic, breakpoints at the weight
//! knots, sensitivities and adjoints against central differences, static weights written as `piecewise` against
//! constants.
#[path = "common/time_weights.rs"]
mod tw;

use pkt_sim::adjoint::{Adjoint, Checkpoint};
use pkt_sim::rk::{Controller, Method};
use pkt_sim::solver::{Compiled, SimOptions, StepControl};
use tw::*;

const TIMES: [f64; 10] = [0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 15.0, 30.0, 45.0];
const OUT: [&str; 9] = ["PA", "PS1", "PS2", "RB", "PB", "w11", "beta", "S1", "S2"];
const METHODS: [Method; 7] =
    [Method::KenCarp5, Method::Tsit5, Method::Kvaerno5, Method::Sdirk4, Method::Radau5, Method::Bdf, Method::Lsoda];

fn compiled(w: Weights, drives: &[f64; 6], knots: &[f64]) -> Compiled {
    Compiled::from_json(&model(w, drives, knots).to_string()).unwrap()
}

fn sel(c: &Compiled) -> Vec<u32> {
    OUT.iter().map(|s| c.reg_of(s).unwrap()).collect()
}

fn options(m: Method) -> SimOptions {
    SimOptions { method: m, rtol: 1e-10, atol: 1e-12, newton_tol: 1e-4, ..Default::default() }
}

fn values(c: &Compiled, o: &SimOptions) -> Vec<Vec<f64>> {
    let r = c.simulate::<1>(None, &TIMES, &sel(c), o).unwrap_or_else(|e| panic!("{:?}: {e:?}", o.method));
    r.values.iter().map(|row| row.iter().map(|x| x[0]).collect()).collect()
}

fn bits(v: &[Vec<f64>]) -> Vec<u64> {
    v.iter().flatten().map(|x| x.to_bits()).collect()
}

fn worst(a: &[Vec<f64>], b: &[Vec<f64>]) -> f64 {
    a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs() / y.abs().max(1e-3)).fold(0.0, f64::max)
}

/// The weight written out in scalar arithmetic, as the tape evaluates it.
fn by_hand(v: &[f64; 6], t: f64) -> f64 {
    let x = tau(t);
    let k: Vec<f64> = WEIGHT_KNOTS.iter().map(|&t| tau(t)).collect();
    if x < k[0] {
        return v[0];
    }
    for i in 0..5 {
        if x < k[i + 1] {
            return v[i] + (v[i + 1] - v[i]) * ((x - k[i]) / (k[i + 1] - k[i]));
        }
    }
    v[5]
}

#[test]
fn weights_in_lanes_are_the_scalar_bits() {
    let c = compiled(Weights::Varying, &OTHER_KNOTS, &union_knots(&OTHER_KNOTS));
    let v11 = [0.7, 0.9, 0.4, 0.2, 0.55, 0.6];
    let s = sel(&c);
    let y = [1.0, 0.1, 0.2, 0.5, 0.3];
    let mut ts = vec![0.0, 0.3, 3.0, 7.999, 29.0, 100.0];
    for &k in &WEIGHT_KNOTS[1..] {
        ts.extend([k.next_down(), k, k.next_up()]);
    }
    for &t in &ts {
        let one = c.values_at::<1>(None, 0.0, t, &y.map(|v| [v]), &s).unwrap();
        assert_eq!(one[5][0].to_bits(), by_hand(&v11, t).to_bits(), "w11 at t = {t}");
        let four = c.values_at::<4>(None, 0.0, t, &y.map(|v| [v; 4]), &s).unwrap();
        let eight = c.values_at::<8>(None, 0.0, t, &y.map(|v| [v; 8]), &s).unwrap();
        for j in 0..s.len() {
            assert_eq!(four[j].map(f64::to_bits), [one[j][0].to_bits(); 4], "{} at {t}", OUT[j]);
            assert_eq!(eight[j].map(f64::to_bits), [one[j][0].to_bits(); 8], "{} at {t}", OUT[j]);
        }
    }
}

/// Lanes with different constants step on their own times, so one tape evaluation reads different pieces in
/// different lanes: each lane is the one-lane run of its constants, to the bit.
#[test]
fn batched_runs_are_the_single_runs() {
    fn check<const W: usize>(c: &Compiled, m: Method) {
        let base: Vec<f64> = vec![0.8, 1.3, 0.5, 0.7, 0.4, 0.3];
        let scale: [f64; W] = std::array::from_fn(|q| [1.0, 30.0, 0.05, 4.0, 0.5, 2.0, 8.0, 0.2][q]);
        let p: Vec<[f64; W]> = base.iter().map(|&v| std::array::from_fn(|q| v * scale[q])).collect();
        let s = sel(c);
        let o = SimOptions { step_control: StepControl::PerLane, ..options(m) };
        let batch = c.simulate::<W>(Some(&p), &TIMES, &s, &o).unwrap();
        for q in 0..W {
            let p1: Vec<[f64; 1]> = p.iter().map(|v| [v[q]]).collect();
            let one = c.simulate::<1>(Some(&p1), &TIMES, &s, &o).unwrap();
            for t in 0..TIMES.len() {
                for j in 0..s.len() {
                    let (a, b) = (batch.values[t][j][q], one.values[t][j][0]);
                    assert_eq!(a.to_bits(), b.to_bits(), "{m:?} W={W} lane {q} t {} {}: {a} {b}", TIMES[t], OUT[j]);
                }
            }
        }
    }
    let c = compiled(Weights::Varying, &OTHER_KNOTS, &union_knots(&OTHER_KNOTS));
    for m in [Method::KenCarp5, Method::Tsit5, Method::Kvaerno5, Method::Sdirk4] {
        check::<4>(&c, m);
        check::<8>(&c, m);
    }
}

#[test]
fn breakpoints_with_coinciding_and_distinct_knots() {
    for drives in [WEIGHT_KNOTS, OTHER_KNOTS] {
        let union = union_knots(&drives);
        // as a caller concatenates them: unsorted, the shared knots twice
        let twice: Vec<f64> = drives.iter().chain(&WEIGHT_KNOTS).copied().collect();
        // the weight knots recomputed from τ: up to an ulp off the drive knots
        // and knots a rounding error above t0, a denormal one among them: they are t0
        let mut near: Vec<f64> = union.iter().filter(|&&t| t > 0.0).flat_map(|&t| [t, t.next_up(), libm::expm1(tau(t))]).collect();
        near.push(1e-15);
        near.push(0f64.next_up());
        let reference = values(&compiled(Weights::Varying, &drives, &union), &SimOptions {
            method: Method::Radau5, rtol: 1e-13, atol: 1e-15, ..Default::default() });
        for m in METHODS {
            let o = options(m);
            let a = values(&compiled(Weights::Varying, &drives, &union), &o);
            let b = values(&compiled(Weights::Varying, &drives, &twice), &o);
            assert_eq!(bits(&a), bits(&b), "{m:?} {drives:?}: a knot given twice");
            let n = values(&compiled(Weights::Varying, &drives, &near), &o);
            let (ea, en) = (worst(&a, &reference), worst(&n, &reference));
            eprintln!("{m:?} shared={} union {ea:.1e} near-coinciding {en:.1e}", drives == WEIGHT_KNOTS);
            assert!(ea < 1e-6 && en < 1e-6, "{m:?} {drives:?}: {ea:e} {en:e}");
        }
    }
}

/// A breakpoint within the smallest step after t0 is t0, for simulations and for both gradient sweeps.
#[test]
fn a_knot_a_rounding_error_above_t0_is_t0() {
    let base = union_knots(&OTHER_KNOTS);
    for extra in [0f64.next_up(), 1e-300, 1e-15] {
        let mut knots = base.clone();
        knots.push(extra);
        let (a, b) = (compiled(Weights::Varying, &OTHER_KNOTS, &base), compiled(Weights::Varying, &OTHER_KNOTS, &knots));
        let s = states(&b);
        for m in METHODS {
            let o = options(m);
            assert_eq!(bits(&values(&a, &o)), bits(&values(&b, &o)), "{m:?} {extra:e}");
        }
        for (m, adj) in [(Method::Kvaerno5, Adjoint::Interpolated), (Method::KenCarp5, Adjoint::Discrete(Checkpoint::All))] {
            let g = |c: &Compiled| c.gradient::<1>(Some(&P), &TIMES, &s, &options(m), adj, &loss).unwrap().grad;
            assert_eq!(g(&a), g(&b), "{m:?} {adj:?} {extra:e}");
        }
        for m in [Method::KenCarp5, Method::Sdirk4, Method::Bdf] {
            let d = |c: &Compiled| c.sensitivities::<1>(Some(&P), &TIMES, &s, &options(m));
            match (d(&a), d(&b)) {
                (Ok(x), Ok(y)) => assert_eq!(x.dvalues, y.dvalues, "{m:?} {extra:e}"),
                (x, y) => assert_eq!(x.is_err(), y.is_err(), "{m:?} {extra:e}"),
            }
        }
    }
}

#[test]
fn static_weights_as_piecewise_are_the_constants_bits() {
    for drives in [WEIGHT_KNOTS, OTHER_KNOTS] {
        let union = union_knots(&drives);
        let flat = compiled(Weights::Flat, &drives, &union);
        let constant = compiled(Weights::Constant, &drives, &union);
        for m in METHODS {
            let o = options(m);
            assert_eq!(bits(&values(&flat, &o)), bits(&values(&constant, &o)), "{m:?}");
        }
    }
}

/// L = Σ (out - d)^2 / 2 over the five states, invented data d
fn loss(v: &[Vec<[f64; 1]>]) -> ([f64; 1], Vec<Vec<[f64; 1]>>) {
    let mut l = 0.0;
    let g = v
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .enumerate()
                .map(|(j, x)| {
                    let r = x[0] - (0.3 + 0.02 * i as f64 + 0.1 * j as f64);
                    l += 0.5 * r * r;
                    [r]
                })
                .collect()
        })
        .collect();
    ([l], g)
}

const P: [[f64; 1]; 6] = [[0.8], [1.3], [0.5], [0.7], [0.4], [0.3]];

/// central differences of the loss per constant, relative step 1e-5
fn fd_loss(c: &Compiled, o: &SimOptions, s: &[u32]) -> Vec<f64> {
    (0..P.len())
        .map(|i| {
            let (mut a, mut b) = (P, P);
            let h = 1e-5 * P[i][0];
            a[i][0] += h;
            b[i][0] -= h;
            let at = |p: &[[f64; 1]]| loss(&c.simulate::<1>(Some(p), &TIMES, s, o).unwrap().values).0[0];
            (at(&a) - at(&b)) / (2.0 * h)
        })
        .collect()
}

fn states(c: &Compiled) -> Vec<u32> {
    OUT[..5].iter().map(|s| c.reg_of(s).unwrap()).collect()
}

fn rel(a: &[[f64; 1]], b: &[f64]) -> f64 {
    let scale = b.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    a.iter().zip(b).map(|(x, y)| (x[0] - y).abs()).fold(0.0, f64::max) / scale
}

/// The bounds of `adjoints.rs`: 1e-6 for adaptive adjoints against a tight solve's differences. No backsolve:
/// re-integrating this model's decaying states backwards over 45 time units diverges, with static weights too.
#[test]
fn adjoints_with_time_varying_weights() {
    let c = compiled(Weights::Varying, &OTHER_KNOTS, &union_knots(&OTHER_KNOTS));
    let s = states(&c);
    let tight = SimOptions { method: Method::Kvaerno5, rtol: 1e-12, atol: 1e-14, newton_tol: 1e-4, ..Default::default() };
    let f = fd_loss(&c, &tight, &s);
    for (m, a) in [
        (Method::Tsit5, Adjoint::Discrete(Checkpoint::All)),
        (Method::Kvaerno5, Adjoint::Discrete(Checkpoint::Bisection)),
        (Method::KenCarp5, Adjoint::Discrete(Checkpoint::All)),
        (Method::Sdirk4, Adjoint::Discrete(Checkpoint::Every(10))),
        (Method::Kvaerno5, Adjoint::Interpolated),
        (Method::Tsit5, Adjoint::Interpolated),
        (Method::Radau5, Adjoint::Interpolated),
        (Method::Bdf, Adjoint::Interpolated),
        (Method::Lsoda, Adjoint::Interpolated),
    ] {
        let g = c.gradient::<1>(Some(&P), &TIMES, &s, &options(m), a, &loss).unwrap();
        let e = rel(&g.grad, &f);
        eprintln!("{} {a:?}: rel {e:.2e}", m.name());
        assert!(e < 1e-6, "{} {a:?}: {e:e}\n{:?}\n{f:?}", m.name(), g.grad);
    }
}

/// With constant steps the forward sensitivities are the derivative of the discrete map (`adjoints.rs`: 1e-7).
#[test]
fn forward_sensitivities_with_time_varying_weights() {
    let c = compiled(Weights::Varying, &OTHER_KNOTS, &union_knots(&OTHER_KNOTS));
    let s = states(&c);
    for m in [Method::Tsit5, Method::Sdirk4, Method::Kvaerno5, Method::KenCarp5] {
        let o = SimOptions { controller: Controller::constant(0.05), newton_max: 50, ..options(m) };
        let sv = c.sensitivities::<1>(Some(&P), &TIMES, &s, &o).unwrap();
        let (_, seeds) = loss(&sv.values);
        let g: Vec<[f64; 1]> = (0..P.len())
            .map(|i| {
                let mut x = 0.0;
                for t in 0..TIMES.len() {
                    for j in 0..s.len() {
                        x += seeds[t][j][0] * sv.dvalues[t][j][i][0];
                    }
                }
                [x]
            })
            .collect();
        let e = rel(&g, &fd_loss(&c, &o, &s));
        eprintln!("{} forward: rel {e:.2e}", m.name());
        assert!(e < 1e-7, "{}: {e:e}", m.name());
    }
}
