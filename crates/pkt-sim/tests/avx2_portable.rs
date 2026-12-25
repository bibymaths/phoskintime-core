//! The lane Jacobians with the AVX2 code (the tape kernels and the sensitivities compiled for AVX2,
//! `Compiled::seeded_impl`) against the portable code (`lanes::force_portable(true)`): the same bits (±0 equal,
//! NaN equal to NaN) on the random invented models of `shared_lanes.rs`, W = 4, 8 and 16, KenCarp5 and Tsit5,
//! with and without a recorded forward run and a pre-equilibration; and the sensitivities of W different parameter
//! sets on the lanes (`Compiled::sensitivities`, every lane its own primal run), compared bit for bit (NaN equal to
//! NaN). Its own test binary: the switch is global.
use pkt_kernels::lanes;
use pkt_sim::integrate::rk::Method;
use pkt_sim::solver::{Compiled, PreEquilibration, SimOptions};

mod common;
use common::*;

fn both<T>(f: impl Fn() -> T) -> (T, T) {
    lanes::force_portable(false);
    let simd = f();
    lanes::force_portable(true);
    let portable = f();
    lanes::force_portable(false);
    (simd, portable)
}

/// Every value and derivative of [`Compiled::sensitivities`] at W parameter sets (lane q: `cv` scaled by
/// 1 + 0.05 q), as bits (every NaN one value), or the error.
fn sens_bits<const W: usize>(c: &Compiled, cv: &[f64], sel: &[u32], o: &SimOptions) -> Result<(Vec<u64>, usize), String> {
    let consts: Vec<[f64; W]> = cv.iter().map(|&v| std::array::from_fn(|q| v * (1.0 + 0.05 * q as f64))).collect();
    let r = c.sensitivities::<W>(Some(&consts), &TIMES, sel, o).map_err(|e| format!("{e}"))?;
    let bits = |x: &f64| if x.is_nan() { f64::NAN.to_bits() } else { x.to_bits() };
    let mut out: Vec<u64> = r.values.iter().flatten().flatten().map(bits).collect();
    out.extend(r.dvalues.iter().flatten().flatten().flatten().map(bits));
    Ok((out, r.forward_steps))
}

#[test]
fn avx2_and_portable_give_the_same_bits() {
    lanes::force_portable(false);
    if !lanes::has_avx2() {
        eprintln!("no AVX2 on this machine: the AVX2 code is not run, nothing to compare");
        return;
    }
    let (mut solved, mut preeq, mut recorded, mut per_lane) = (0, 0, 0, 0);
    for seed in 0..60u64 {
        let rest = seed % 4 == 3;
        let (json, p) = model(seed, rest);
        let c = Compiled::from_json(&json).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
        let which: Vec<usize> =
            p.cids.iter().map(|id| c.const_ids.iter().position(|x| x == id).expect("a constant")).rev().collect();
        let cv: Vec<f64> = (0..c.const_ids.len()).map(|i| 0.3 + 0.07 * (i % 13) as f64).collect();
        let sel: Vec<u32> = p.outs.iter().filter_map(|id| c.reg_of(id)).collect();
        for meth in [Method::KenCarp5, Method::Tsit5] {
            let o = SimOptions { rtol: 1e-6, atol: 1e-8, method: meth, max_steps: 3000, ..Default::default() };
            let ctx = |what: &str| format!("seed {seed} {meth:?} {what}");
            for (what, (a, b)) in [
                ("W=4", both(|| jac::<4>(&c, &cv, &which, &sel, &o))),
                ("W=8", both(|| jac::<8>(&c, &cv, &which, &sel, &o))),
                ("W=16", both(|| jac::<16>(&c, &cv, &which, &sel, &o))),
            ] {
                assert!(same(&a, &b), "{}: AVX2 and portable differ", ctx(what));
                solved += usize::from(a.is_ok());
            }
            for (what, (a, b)) in [
                ("per-lane sets W=4", both(|| sens_bits::<4>(&c, &cv, &sel, &o))),
                ("per-lane sets W=8", both(|| sens_bits::<8>(&c, &cv, &sel, &o))),
            ] {
                assert!(a == b, "{}: AVX2 and portable differ", ctx(what));
                per_lane += usize::from(a.is_ok());
            }
            let (a, b) = both(|| {
                let rec = c.forward_recorded(&cv, &TIMES, &sel, &o).map_err(|e| format!("{e}"))?;
                c.jacobian_lanes_from::<8>(&cv, &which, &TIMES, &sel, &o, Some(rec)).map_err(|e| format!("{e}"))
            });
            assert!(same(&a, &b), "{}: AVX2 and portable differ", ctx("recorded"));
            recorded += usize::from(a.is_ok());
            if rest {
                let Some(id) = p.cids.iter().find(|id| !p.ia.iter().any(|a| a.contains(&format!("\"{id}\"")))) else {
                    continue;
                };
                let i = c.const_ids.iter().position(|x| x == id).unwrap();
                let which: Vec<usize> = which.iter().copied().filter(|&k| k != i).collect();
                let pre = PreEquilibration { constants: vec![(i, cv[i] * 1.5)], tol: 1e-10 };
                let o = SimOptions { preequilibration: Some(pre), ..o.clone() };
                let (a, b) = both(|| jac::<8>(&c, &cv, &which, &sel, &o));
                assert!(same(&a, &b), "{}: AVX2 and portable differ", ctx("pre-equilibration"));
                preeq += usize::from(a.is_ok());
            }
        }
    }
    eprintln!("{solved} solved lane runs, {recorded} recorded, {preeq} pre-equilibrations, {per_lane} per-lane sets");
    assert!(solved >= 200, "only {solved} solved lane runs");
    assert!(recorded >= 60, "only {recorded} recorded runs");
    assert!(preeq >= 5, "only {preeq} solved pre-equilibrations");
    assert!(per_lane >= 120, "only {per_lane} solved per-lane runs");
}
