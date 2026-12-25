//! Reused work buffers (`Compiled::take_work`): a run starts from what the last run left in its buffers, which is
//! safe only if no computation reads a buffer entry before writing it. With `poison_work` every buffer of a new or
//! reused `Work` is NaN (the literals aside); the random invented models of `shared_lanes.rs` (blocks, assignments,
//! events, initial assignments, steady starts) are simulated (RK, Rosenbrock-free implicit, BDF, Radau5, LSODA; 1 and
//! 4 lanes), differentiated (forward sensitivities, the broadcast Jacobian, the adjoints) twice each, and every bit
//! must be the same with and without the poison. Its own test binary: the switch is process-wide.
use pkt_sim::adjoint::{Adjoint, Checkpoint};
use pkt_sim::integrate::rk::Method;
use pkt_sim::solver::{poison_work, Compiled, SimOptions};

mod common;
use common::*;

fn hash(h: &mut u64, x: f64) {
    let b = if x.is_nan() { f64::NAN.to_bits() } else { x.to_bits() };
    for byte in b.to_le_bytes() {
        *h = (*h ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn loss<const W: usize>(v: &[Vec<[f64; W]>]) -> ([f64; W], Vec<Vec<[f64; W]>>) {
    let mut l = [0.0; W];
    let g = v
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .enumerate()
                .map(|(j, x)| {
                    let d = 0.3 + 0.1 * i as f64 - 0.05 * j as f64;
                    let mut gq = [0.0; W];
                    for q in 0..W {
                        let e = x[q] - d;
                        l[q] += 0.5 * e * e;
                        gq[q] = e;
                    }
                    gq
                })
                .collect()
        })
        .collect();
    (l, g)
}

/// Every run of one model, as one line each: what it computed (a hash of every bit and count) or its error.
fn runs(c: &Compiled, sel: &[u32]) -> Vec<String> {
    let cv: Vec<f64> = (0..c.const_ids.len()).map(|i| 0.3 + 0.07 * (i % 13) as f64).collect();
    let c4: Vec<[f64; 4]> = cv.iter().map(|&v| [v, v * 1.1, v * 0.8, v * 1.3]).collect();
    let c1: Vec<[f64; 1]> = cv.iter().map(|&v| [v]).collect();
    let mut out = vec![];
    for rep in 0..2 {
        for m in [Method::KenCarp5, Method::Tsit5, Method::Kvaerno5, Method::Sdirk4, Method::Bdf, Method::Radau5, Method::Lsoda] {
            let o = SimOptions { rtol: 1e-6, atol: 1e-8, method: m, max_steps: 3000, ..Default::default() };
            let mut sim = |w: &str, r: Result<(Vec<f64>, [usize; 5]), String>| match r {
                Ok((v, k)) => {
                    let mut h = 0xcbf2_9ce4_8422_2325u64;
                    v.iter().for_each(|&x| hash(&mut h, x));
                    k.iter().for_each(|&n| hash(&mut h, n as f64));
                    out.push(format!("{rep} {m:?} {w} {h:x}"));
                }
                Err(e) => out.push(format!("{rep} {m:?} {w} {e}")),
            };
            let flat = |vals: Vec<Vec<f64>>| vals.into_iter().flatten().collect::<Vec<f64>>();
            sim(
                "sim1",
                c.simulate::<1>(Some(&c1), &TIMES, sel, &o)
                    .map(|r| {
                        (flat(r.values.iter().map(|t| t.iter().map(|x| x[0]).collect()).collect()), [r.steps, r.rejected, r.newton_failures, r.jac_evals, r.newton_iters])
                    })
                    .map_err(|e| format!("{e}")),
            );
            sim(
                "sim4",
                c.simulate::<4>(Some(&c4), &TIMES, sel, &o)
                    .map(|r| {
                        (flat(r.values.iter().map(|t| t.iter().flatten().copied().collect()).collect()), [r.steps, r.rejected, r.newton_failures, r.jac_evals, r.newton_iters])
                    })
                    .map_err(|e| format!("{e}")),
            );
            if matches!(m, Method::KenCarp5 | Method::Tsit5 | Method::Kvaerno5) {
                sim(
                    "sens4",
                    c.sensitivities::<4>(Some(&c4), &TIMES, sel, &o)
                        .map(|s| {
                            let mut v: Vec<f64> = s.values.iter().flatten().flatten().copied().collect();
                            v.extend(s.dvalues.iter().flatten().flatten().flatten().copied());
                            (v, [s.forward_steps, 0, 0, 0, 0])
                        })
                        .map_err(|e| format!("{e}")),
                );
                let which: Vec<usize> = (0..cv.len()).collect();
                sim(
                    "jac8",
                    c.jacobian_lanes::<8>(&cv, &which, &TIMES, sel, &o)
                        .map(|(v, d)| {
                            let mut f: Vec<f64> = v.into_iter().flatten().collect();
                            f.extend(d.into_iter().flatten().flatten());
                            (f, [0; 5])
                        })
                        .map_err(|e| format!("{e}")),
                );
            }
            let adj = match m {
                Method::Kvaerno5 => Some(Adjoint::Discrete(Checkpoint::All)),
                Method::Tsit5 => Some(Adjoint::Interpolated),
                Method::Sdirk4 => Some(Adjoint::Backsolve),
                _ => None,
            };
            if let Some(a) = adj {
                sim(
                    "adj4",
                    c.gradient::<4>(Some(&c4), &TIMES, sel, &o, a, &loss::<4>)
                        .map(|g| {
                            let mut v: Vec<f64> = g.values.iter().flatten().flatten().copied().collect();
                            v.extend(g.loss);
                            v.extend(g.grad.iter().flatten());
                            v.extend(g.grad_y0.iter().flatten());
                            (v, [0; 5])
                        })
                        .map_err(|e| format!("{e}")),
                );
            }
        }
    }
    out
}

#[test]
fn reused_work_reads_nothing_it_did_not_write() {
    let (mut compared, mut solved) = (0, 0);
    for seed in 0..40u64 {
        let (json, p) = model(seed, seed % 4 == 3);
        let Ok(c) = Compiled::from_json(&json) else { continue };
        let sel: Vec<u32> = p.outs.iter().filter_map(|id| c.reg_of(id)).collect();
        poison_work(false);
        let clean = runs(&c, &sel);
        poison_work(true);
        let poisoned = runs(&c, &sel);
        poison_work(false);
        for (a, b) in clean.iter().zip(&poisoned) {
            assert_eq!(a, b, "seed {seed}");
        }
        assert_eq!(clean.len(), poisoned.len());
        compared += clean.len();
        solved += clean.iter().filter(|r| r.split(' ').nth(3).is_some_and(|h| u64::from_str_radix(h, 16).is_ok())).count();
    }
    eprintln!("{compared} runs compared, {solved} solved");
    assert!(solved > compared / 2, "too few solved runs to be a test: {solved} of {compared}");
}
