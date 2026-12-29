//! The JIT's native one-lane tapes against the interpreter (`jit::set_enabled(false)`), on the random invented
//! models of `shared_lanes.rs` (blocks, assignments, events, initial assignments, steady starts): every output, every
//! derivative and the solver's counters, bit for bit (NaN payloads, signs of zero included). Simulations at W = 1
//! with every integrator family and at W = 8 with both step controls; the broadcast Jacobians at W = 8 and W = 1 (the primal work on one lane), with and
//! without a recorded forward run and a pre-equilibration; the per-lane sensitivities and the discrete adjoint at
//! W = 1; the point evaluations. Its own test binary: the switch is global. Only with the `jit` feature on x86-64.
#![cfg(all(feature = "jit", target_arch = "x86_64"))]
use pkt_kernels::jit;
use pkt_sim::adjoint::{Adjoint, Checkpoint};
use pkt_sim::integrate::rk::Method;
use pkt_sim::solver::{Compiled, PreEquilibration, SimOptions, SimResult, StepControl};

mod common;
use common::*;

fn both<T>(f: impl Fn() -> T) -> (T, T) {
    jit::set_enabled(true);
    let native = f();
    jit::set_enabled(false);
    let interp = f();
    jit::set_enabled(true);
    (native, interp)
}

fn bits<'a>(v: impl IntoIterator<Item = &'a f64>) -> Vec<u64> {
    v.into_iter().map(|x| x.to_bits()).collect()
}

/// A simulation's outputs as bits and its counters, or the error.
fn sim_bits<const W: usize>(r: Result<SimResult<W>, pkt_model::error::CoreError>) -> Result<(Vec<u64>, [usize; 5], String), String> {
    let r = r.map_err(|e| format!("{e}"))?;
    let v = bits(r.values.iter().flatten().flatten());
    Ok((v, [r.steps, r.rejected, r.newton_failures, r.jac_evals, r.newton_iters], format!("{:?}", r.lane_errors)))
}

/// Values and derivatives of a lane Jacobian as bits, or the error.
fn jac_bits(r: Lanes) -> Result<(Vec<u64>, Vec<u64>), String> {
    let (v, d) = r?;
    Ok((bits(v.iter().flatten()), bits(d.iter().flatten().flatten())))
}

#[test]
fn jit_and_interpreter_give_the_same_bits() {
    // one test: the switch is global (a second test running alongside would flip it)
    switched_off_at_compile_time_no_code();
    jit::set_enabled(true);
    let (mut sims, mut jacs, mut recorded, mut preeq, mut per_lane, mut grads, mut points) = (0, 0, 0, 0, 0, 0, 0);
    let (mut tapes, mut instructions, mut wide_sims) = (0, 0, 0);
    for seed in 0..60u64 {
        let rest = seed % 4 == 3;
        let (json, p) = model(seed, rest);
        let c = Compiled::from_json(&json).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
        let st = c.jit_stats().expect("compiled with the JIT on").as_ref().expect("the JIT compiles every model");
        assert!(st.tapes > 0 && st.functions >= st.tapes);
        tapes += st.tapes;
        instructions += st.instructions;
        let which: Vec<usize> =
            p.cids.iter().map(|id| c.const_ids.iter().position(|x| x == id).expect("a constant")).rev().collect();
        let cv: Vec<f64> = (0..c.const_ids.len()).map(|i| 0.3 + 0.07 * (i % 13) as f64).collect();
        let c1: Vec<[f64; 1]> = cv.iter().map(|&v| [v]).collect();
        let sel: Vec<u32> = p.outs.iter().filter_map(|id| c.reg_of(id)).collect();
        let ctx = |m: Method, what: &str| format!("seed {seed} {m:?} {what}");
        // simulations on one lane: every family of integrators
        for meth in [Method::Sdirk4, Method::KenCarp5, Method::Kvaerno5, Method::Tsit5, Method::Radau5, Method::Bdf, Method::Lsoda] {
            let o = SimOptions { rtol: 1e-6, atol: 1e-8, method: meth, max_steps: 3000, ..Default::default() };
            let (a, b) = both(|| sim_bits(c.simulate::<1>(Some(&c1), &TIMES, &sel, &o)));
            assert!(a == b, "{}: JIT and interpreter differ", ctx(meth, "simulate W=1"));
            sims += usize::from(a.is_ok());
        }
        // eight lanes with their own constants (the wide code: unstored temporaries, the per-lane restore)
        let c8: Vec<[f64; 8]> = cv.iter().map(|&v| std::array::from_fn(|q| v * (1.0 + 0.09 * q as f64))).collect();
        for meth in [Method::Sdirk4, Method::KenCarp5] {
            for step_control in StepControl::ALL {
                let o = SimOptions { rtol: 1e-6, atol: 1e-8, method: meth, max_steps: 3000, step_control, ..Default::default() };
                let (a, b) = both(|| sim_bits(c.simulate::<8>(Some(&c8), &TIMES, &sel, &o)));
                assert!(a == b, "{}: JIT and interpreter differ", ctx(meth, step_control.name()));
                wide_sims += usize::from(a.is_ok());
            }
        }
        for meth in [Method::KenCarp5, Method::Tsit5] {
            let o = SimOptions { rtol: 1e-6, atol: 1e-8, method: meth, max_steps: 3000, ..Default::default() };
            for (what, (a, b)) in [
                ("jacobian W=8", both(|| jac_bits(jac::<8>(&c, &cv, &which, &sel, &o)))),
                ("jacobian W=1", both(|| jac_bits(jac::<1>(&c, &cv, &which, &sel, &o)))),
            ] {
                assert!(a == b, "{}: JIT and interpreter differ", ctx(meth, what));
                jacs += usize::from(a.is_ok());
            }
            let (a, b) = both(|| {
                let rec = c.forward_recorded(&cv, &TIMES, &sel, &o).map_err(|e| format!("{e}"))?;
                jac_bits(c.jacobian_lanes_from::<8>(&cv, &which, &TIMES, &sel, &o, Some(rec)).map_err(|e| format!("{e}")))
            });
            assert!(a == b, "{}: JIT and interpreter differ", ctx(meth, "recorded"));
            recorded += usize::from(a.is_ok());
            let (a, b) = both(|| {
                let r = c.sensitivities::<1>(Some(&c1), &TIMES, &sel, &o).map_err(|e| format!("{e}"))?;
                Ok::<_, String>((bits(r.values.iter().flatten().flatten()), bits(r.dvalues.iter().flatten().flatten().flatten()), r.forward_steps))
            });
            assert!(a == b, "{}: JIT and interpreter differ", ctx(meth, "per-lane sensitivities W=1"));
            per_lane += usize::from(a.is_ok());
            let loss = |v: &[Vec<[f64; 1]>]| -> ([f64; 1], Vec<Vec<[f64; 1]>>) {
                let l: f64 = v.iter().flatten().map(|x| 0.5 * x[0] * x[0]).sum();
                ([l], v.iter().map(|row| row.iter().map(|x| [x[0]]).collect()).collect())
            };
            let (a, b) = both(|| {
                let g = c
                    .gradient::<1>(Some(&c1), &TIMES, &sel, &o, Adjoint::Discrete(Checkpoint::All), &loss)
                    .map_err(|e| format!("{e}"))?;
                Ok::<_, String>((bits(g.values.iter().flatten().flatten()), bits(&g.loss), bits(g.grad.iter().flatten()), bits(g.grad_y0.iter().flatten())))
            });
            assert!(a == b, "{}: JIT and interpreter differ", ctx(meth, "discrete adjoint W=1"));
            grads += usize::from(a.is_ok());
            if rest {
                let Some(id) = p.cids.iter().find(|id| !p.ia.iter().any(|a| a.contains(&format!("\"{id}\"")))) else {
                    continue;
                };
                let i = c.const_ids.iter().position(|x| x == id).unwrap();
                let which: Vec<usize> = which.iter().copied().filter(|&k| k != i).collect();
                let pre = PreEquilibration { constants: vec![(i, cv[i] * 1.5)], tol: 1e-10 };
                let o = SimOptions { preequilibration: Some(pre), ..o.clone() };
                let (a, b) = both(|| jac_bits(jac::<8>(&c, &cv, &which, &sel, &o)));
                assert!(a == b, "{}: JIT and interpreter differ", ctx(meth, "pre-equilibration"));
                preeq += usize::from(a.is_ok());
            }
        }
        // the model at a point
        let (a, b) = both(|| {
            let y = c.initial_state::<1>(Some(&c1), 0.0).map_err(|e| format!("{e}"))?;
            let f = c.rhs::<1>(Some(&c1), 0.0, 0.5, &y).map_err(|e| format!("{e}"))?;
            let v = c.values_at::<1>(Some(&c1), 0.0, 0.5, &y, &sel).map_err(|e| format!("{e}"))?;
            let j = c.state_jacobian::<1>(Some(&c1), 0.0, 0.5, &y).map_err(|e| format!("{e}"))?;
            Ok::<_, String>((bits(y.iter().flatten()), bits(f.iter().flatten()), bits(v.iter().flatten()), bits(j.iter().flatten().flatten())))
        });
        assert!(a == b, "seed {seed}: JIT and interpreter differ at a point");
        points += usize::from(a.is_ok());
    }
    eprintln!(
        "{sims} simulations, {jacs} lane Jacobians, {recorded} recorded, {preeq} pre-equilibrations, {per_lane} per-lane \
         sensitivities, {grads} adjoint gradients, {points} point evaluations; {tapes} tapes, {instructions} instructions compiled"
    );
    assert!(sims >= 300, "only {sims} solved simulations");
    assert!(wide_sims >= 100, "only {wide_sims} solved eight-lane simulations");
    assert!(jacs >= 200, "only {jacs} solved lane Jacobians");
    assert!(recorded >= 100, "only {recorded} recorded runs");
    assert!(preeq >= 5, "only {preeq} solved pre-equilibrations");
    assert!(per_lane >= 100, "only {per_lane} per-lane runs");
    assert!(grads >= 20, "only {grads} adjoint gradients");
    assert!(points >= 50, "only {points} point evaluations");
}

fn switched_off_at_compile_time_no_code() {
    // a separate model compiled while the JIT is off has no code; switching it on again uses the interpreter for it
    let (json, p) = model(5, false);
    jit::set_enabled(false);
    let c = Compiled::from_json(&json).unwrap();
    jit::set_enabled(true);
    assert!(c.jit_stats().is_none());
    let mut c2 = c.clone();
    let st = c2.jit_compile().unwrap();
    assert!(st.tapes > 0 && c2.jit_stats().is_some());
    let sel: Vec<u32> = p.outs.iter().filter_map(|id| c.reg_of(id)).collect();
    let o = SimOptions { rtol: 1e-6, atol: 1e-8, max_steps: 3000, ..Default::default() };
    let a = sim_bits(c.simulate::<1>(None, &TIMES, &sel, &o));
    let b = sim_bits(c2.simulate::<1>(None, &TIMES, &sel, &o));
    assert!(a.is_ok() && a == b);
}
