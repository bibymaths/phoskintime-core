//! Guard for the forward sensitivities' stage analyses (`stage_tan_zero` / `stage_const_tan` in `compile.rs`,
//! `tangent_reads_stage` in `sens.rs`): a stage zeroes and restores only the tangent registers its tapes read before
//! writing them, and the broadcast sweep's per-stage copy leaves out only registers the stage writes before reading
//! them or does not read. With `poison_stage_tangents` every tangent register and every such register is NaN before
//! that, so any register an analysis misses would change the results; they must be the same bits as without. Random
//! invented models: several blocks, constant, time-varying and block-homed assignments, events on states and
//! discrete variables, initial assignments to constants and states, some steady starts; `jacobian_lanes` (W = 1, 4,
//! 8) and per-set `sensitivities::<4>`, KenCarp5 and Tsit5.
use pkt_sim::integrate::rk::Method;
use pkt_sim::sens::poison_stage_tangents;
use pkt_sim::solver::{Compiled, SimOptions};

struct R(u64);
impl R {
    fn n(&mut self, m: usize) -> usize { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; (self.0 % m as u64) as usize }
    fn f(&mut self, a: f64, b: f64) -> f64 { a + (b - a) * (self.n(1000) as f64 / 1000.0) }
}
fn pick(r: &mut R, v: &[String]) -> String { v[r.n(v.len())].clone() }
fn expr(r: &mut R, syms: &[String], depth: usize) -> String {
    if depth == 0 || r.n(3) == 0 {
        return if r.n(6) == 0 { format!("{:.3}", r.f(0.1, 2.0)) } else { pick(r, syms) };
    }
    let a = expr(r, syms, depth - 1);
    let b = expr(r, syms, depth - 1);
    match r.n(14) {
        0 => format!(r#"["+",{a},{b}]"#),
        1 => format!(r#"["*",{a},{b}]"#),
        2 => format!(r#"["-",{a},{b}]"#),
        3 => format!(r#"["/",{a},["+",1.0,["abs",{b}]]]"#),
        4 => format!(r#"["neg",{a}]"#),
        5 => format!(r#"["exp",["neg",["abs",{a}]]]"#),
        6 => format!(r#"["ln",["+",1.0,["abs",{a}]]]"#),
        7 => format!(r#"["min",{a},{b}]"#),
        8 => format!(r#"["max",{a},{b}]"#),
        9 => format!(r#"["piecewise",{a},["gt",{b},0.5],{b}]"#),
        10 => format!(r#"["sqrt",["+",0.1,["abs",{a}]]]"#),
        11 => format!(r#"["pow",["+",1.0,["abs",{a}]],{}]"#, pick(r, syms)),
        12 => format!(r#"["sin",{a}]"#),
        _ => format!(r#"["gt",{a},{b}]"#),
    }
}
fn q(s: &str) -> String { format!("\"{s}\"") }

fn model(seed: u64) -> String {
    let mut r = R(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    for _ in 0..8 { r.n(2); }
    let nc = 3 + r.n(5);
    let ns = 2 + r.n(6);
    let nd = r.n(3);
    let consts: Vec<String> = (0..nc).map(|i| q(&format!("c{i}"))).collect();
    let cj: Vec<String> = (0..nc).map(|i| format!(r#"{{"id":"c{i}","value":{:.3}}}"#, r.f(0.2, 1.5))).collect();
    let disc: Vec<String> = (0..nd).map(|i| q(&format!("d{i}"))).collect();
    let dj: Vec<String> = (0..nd).map(|i| format!(r#"{{"id":"d{i}","value":{:.3}}}"#, r.f(0.2, 1.5))).collect();
    let states: Vec<String> = (0..ns).map(|i| q(&format!("S{i}"))).collect();
    let sj: Vec<String> = (0..ns).map(|i| format!(r#"{{"id":"S{i}","initial":{:.3}}}"#, r.f(0.1, 1.0))).collect();
    let mut asg = vec![];
    let mut anames: Vec<String> = vec![];
    // constant assignments
    let mut cs = consts.clone();
    for i in 0..r.n(4) {
        let e = expr(&mut r, &cs, 2);
        asg.push(format!(r#"{{"target":"k{i}","math":["+",0.0,{e}]}}"#));
        cs.push(q(&format!("k{i}"))); anames.push(q(&format!("k{i}")));
    }
    let mut ts = cs.clone(); ts.extend(disc.clone()); ts.push(q("time"));
    for i in 0..r.n(4) {
        let e = expr(&mut r, &ts, 2);
        asg.push(format!(r#"{{"target":"u{i}","math":["+",0.0,{e}]}}"#));
        ts.push(q(&format!("u{i}"))); anames.push(q(&format!("u{i}")));
    }
    // state-reading assignments (homed in blocks)
    let mut all = ts.clone(); all.extend(states.clone());
    for i in 0..r.n(6) {
        let st = pick(&mut r, &states);
        let e = expr(&mut r, &all, 2);
        asg.push(format!(r#"{{"target":"h{i}","math":["*",{st},{e}]}}"#));
        all.push(q(&format!("h{i}"))); anames.push(q(&format!("h{i}")));
    }
    let mut rx = vec![];
    for i in 0..ns {
        // production, possibly from upstream states / assignments; decay
        let e = expr(&mut r, &all, 3);
        rx.push(format!(r#"{{"id":"p{i}","rate":["/",{e},["+",1.0,["abs",{e}]]],"stoichiometry":[["S{i}",1]]}}"#));
        rx.push(format!(r#"{{"id":"q{i}","rate":["*","c{}","S{i}"],"stoichiometry":[["S{i}",-1]]}}"#, r.n(nc)));
        if i > 0 && r.n(3) == 0 {
            let j = r.n(i);
            rx.push(format!(r#"{{"id":"x{i}","rate":["*","c{}",["-","S{j}","S{i}"]],"stoichiometry":[["S{j}",-1],["S{i}",1]]}}"#, r.n(nc)));
        }
    }
    let mut ia = vec![];
    if r.n(2) == 0 {
        let c = r.n(nc - 1) + 1;
        ia.push(format!(r#"{{"target":"c{c}","math":["+",0.5,["*",0.1,"c0"]]}}"#));
    }
    if r.n(3) == 0 { ia.push(r#"{"target":"S0","math":["*",0.5,"c0"]}"#.to_string()); }
    let mut ev = vec![];
    for i in 0..r.n(4) {
        let te = [0.0, 0.7, 1.3, 2.5][r.n(4)];
        let mut tg: Vec<String> = vec![format!("S{}", r.n(ns))];
        if nd > 0 { tg.push(format!("d{}", r.n(nd))); }
        let a: Vec<String> = tg.iter().map(|t| format!(r#"{{"target":"{t}","math":["+",0.2,["abs",{}]]}}"#, expr(&mut r, &all, 2))).collect();
        ev.push(format!(r#"{{"id":"e{i}","trigger":["geq","time",{te}],"persistent":true,"initial_value":{},"use_values_from_trigger_time":true,"assignments":[{}]}}"#, te != 0.0, a.join(",")));
    }
    let steady = if r.n(5) == 0 { r#","steady_state":{"t_hold":0.0,"tol":1e-10}"# } else { "" };
    format!(r#"{{"format":"phoskintime-core-model/1","id":"f","source":{{"sbml_sha256":"0"}},"constants":[{}],"discrete":[{}],"states":[{}],"assignments":[{}],"initial_assignments":[{}],"reactions":[{}],"rate_rules":[],"events":[{}],"observables":[],"breakpoints":[]{steady}}}"#,
        cj.join(","), dj.join(","), sj.join(","), asg.join(","), ia.join(","), rx.join(","), ev.join(","))
}

fn hash(h: &mut u64, x: f64) {
    *h = (*h ^ x.to_bits()).wrapping_mul(0x100000001b3);
}

/// Per model and method: a hash of every value and derivative bit, or the error, for each kind of run.
fn runs(c: &Compiled) -> Vec<String> {
    let times = [0.0, 0.3, 0.7, 1.3, 2.0, 4.0];
    let nc = (0..).take_while(|i| c.reg_of(&format!("c{i}")).is_some()).count();
    let cv: Vec<f64> = (0..nc).map(|i| 0.3 + 0.17 * i as f64).collect();
    let sel: Vec<u32> = (0..)
        .map_while(|i| c.reg_of(&format!("S{i}")))
        .chain((0..6).filter_map(|i| c.reg_of(&format!("h{i}"))))
        .chain((0..4).filter_map(|i| c.reg_of(&format!("u{i}"))))
        .collect();
    let mut out = vec![];
    for m in [Method::KenCarp5, Method::Tsit5] {
        let o = SimOptions { rtol: 1e-6, atol: 1e-8, method: m, max_steps: 3000, ..Default::default() };
        let which: Vec<usize> = (0..nc).rev().collect();
        let mut h = 0u64;
        match c.jacobian_lanes::<1>(&cv, &which, &times, &sel, &o) {
            Ok((v, d)) => {
                v.iter().flatten().for_each(|&x| hash(&mut h, x));
                d.iter().flatten().flatten().for_each(|&x| hash(&mut h, x));
                out.push(format!("{m:?} j1 {h:x}"));
            }
            Err(e) => out.push(format!("{m:?} j1 {e}")),
        }
        let mut h = 0u64;
        match c.jacobian_lanes::<4>(&cv, &which, &times, &sel, &o) {
            Ok((v, d)) => {
                v.iter().flatten().for_each(|&x| hash(&mut h, x));
                d.iter().flatten().flatten().for_each(|&x| hash(&mut h, x));
                out.push(format!("{m:?} j4 {h:x}"));
            }
            Err(e) => out.push(format!("{m:?} j4 {e}")),
        }
        // W = 8: the width of the fits' Jacobians (the AVX2 instance where available)
        let mut h = 0u64;
        match c.jacobian_lanes::<8>(&cv, &which, &times, &sel, &o) {
            Ok((v, d)) => {
                v.iter().flatten().for_each(|&x| hash(&mut h, x));
                d.iter().flatten().flatten().for_each(|&x| hash(&mut h, x));
                out.push(format!("{m:?} j8 {h:x}"));
            }
            Err(e) => out.push(format!("{m:?} j8 {e}")),
        }
        let cs: Vec<[f64; 4]> = cv.iter().map(|&v| [v, v * 1.1, v * 0.8, v * 1.3]).collect();
        let mut h = 0u64;
        match c.sensitivities::<4>(Some(&cs), &times, &sel, &o) {
            Ok(s) => {
                s.values.iter().flatten().flatten().for_each(|&x| hash(&mut h, x));
                s.dvalues.iter().flatten().flatten().flatten().for_each(|&x| hash(&mut h, x));
                out.push(format!("{m:?} s4 {h:x}"));
            }
            Err(e) => out.push(format!("{m:?} s4 {e}")),
        }
    }
    out
}

#[test]
fn stage_reads_only_what_it_zeroes_or_restores() {
    let (mut compared, mut solved) = (0, 0);
    for seed in 1..=150u64 {
        let Ok(c) = Compiled::from_json(&model(seed)) else { continue };
        poison_stage_tangents(false);
        let clean = runs(&c);
        poison_stage_tangents(true);
        let poisoned = runs(&c);
        poison_stage_tangents(false);
        assert_eq!(clean, poisoned, "seed {seed}");
        compared += clean.len();
        solved += clean.iter().filter(|r| r.split(' ').nth(2).is_some_and(|h| u64::from_str_radix(h, 16).is_ok())).count();
    }
    eprintln!("{compared} runs compared, {solved} solved");
    assert!(solved > compared / 2, "too few solved runs to be a test: {solved} of {compared}");
}

/// A recorded forward run (`forward_recorded`) has `simulate`'s outputs, and the Jacobian from it is the one
/// computed afresh, and it is used; a record made at other constants, or by another compiled model, is not (the
/// same bits again). With and without pre-equilibration.
#[test]
fn recorded_forward_runs_give_the_same_bits() {
    let times = [0.0, 0.3, 0.7, 1.3, 2.0, 4.0];
    let (mut compared, mut reused) = (0, 0);
    for seed in 1..=60u64 {
        let Ok(c) = Compiled::from_json(&model(seed)) else { continue };
        let twin = Compiled::from_json(&model(seed)).unwrap();
        let nc = (0..).take_while(|i| c.reg_of(&format!("c{i}")).is_some()).count();
        let cv: Vec<f64> = (0..nc).map(|i| 0.3 + 0.17 * i as f64).collect();
        let other: Vec<f64> = cv.iter().map(|v| v * 1.01).collect();
        let sel: Vec<u32> = (0..).map_while(|i| c.reg_of(&format!("S{i}"))).collect();
        let which: Vec<usize> = (0..nc).collect();
        let pre = [None, Some(pkt_sim::solver::PreEquilibration { constants: vec![(0, cv[0] * 0.8)], tol: 1e-10 })];
        for (m, pre) in [Method::KenCarp5, Method::Tsit5].into_iter().flat_map(|m| pre.clone().map(|p| (m, p))) {
            let o = SimOptions { rtol: 1e-6, atol: 1e-8, method: m, max_steps: 3000, preequilibration: pre, ..Default::default() };
            let c1: Vec<[f64; 1]> = cv.iter().map(|&v| [v]).collect();
            let plain = c.simulate::<1>(Some(&c1), &times, &sel, &o).map(|r| (r.values, r.lane_errors));
            let rec = c.forward_recorded(&cv, &times, &sel, &o);
            let rec_out = rec.as_ref().map(|f| (f.result().values.clone(), f.result().lane_errors.clone()));
            match (&plain, &rec_out) {
                (Ok(a), Ok(b)) => {
                    let bits = |v: &Vec<Vec<[f64; 1]>>| v.iter().flatten().map(|x| x[0].to_bits()).collect::<Vec<_>>();
                    assert_eq!((bits(&a.0), &a.1), (bits(&b.0), &b.1), "seed {seed} {m:?}: outputs");
                }
                (Err(a), Err(b)) => assert_eq!(a.to_string(), b.to_string(), "seed {seed} {m:?}"),
                _ => panic!("seed {seed} {m:?}: one run failed, the other not"),
            }
            let show = |r: Result<(Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>), pkt_model::error::CoreError>| match r {
                Ok((v, d)) => format!(
                    "{:?}",
                    (v.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>(), d.iter().flatten().flatten().map(|x| x.to_bits()).collect::<Vec<_>>())
                ),
                Err(e) => e.to_string(),
            };
            let fresh = show(c.jacobian_lanes::<4>(&cv, &which, &times, &sel, &o));
            let twin_rec = twin.forward_recorded(&cv, &times, &sel, &o).ok();
            let used = pkt_sim::sens::forward_records_used();
            let ok = rec.is_ok();
            let from = show(c.jacobian_lanes_from::<4>(&cv, &which, &times, &sel, &o, rec.ok()));
            assert_eq!(fresh, from, "seed {seed} {m:?}: Jacobian from the record");
            if ok {
                assert_eq!(pkt_sim::sens::forward_records_used(), used + 1, "seed {seed} {m:?}: the record was not used");
                reused += 1;
            }
            let stale = c.forward_recorded(&other, &times, &sel, &o).ok();
            let used = pkt_sim::sens::forward_records_used();
            let from_stale = show(c.jacobian_lanes_from::<4>(&cv, &which, &times, &sel, &o, stale));
            assert_eq!(fresh, from_stale, "seed {seed} {m:?}: a record at other constants");
            let from_twin = show(c.jacobian_lanes_from::<4>(&cv, &which, &times, &sel, &o, twin_rec));
            assert_eq!(fresh, from_twin, "seed {seed} {m:?}: a record of another compiled model");
            assert_eq!(pkt_sim::sens::forward_records_used(), used, "seed {seed} {m:?}: a foreign record was used");
            // a record past its limit is dropped: simulate's outputs still, and not used
            if let Ok(short) = c.forward_recorded(&cv, &times, &sel, &SimOptions { record_limit: 8, ..o.clone() }) {
                assert!(short.result().record_truncated && short.result().step_stages.is_empty(), "seed {seed} {m:?}");
                if let Ok(a) = &plain {
                    let bits = |v: &Vec<Vec<[f64; 1]>>| v.iter().flatten().map(|x| x[0].to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&a.0), bits(&short.result().values), "seed {seed} {m:?}: truncated outputs");
                }
                let from_short = show(c.jacobian_lanes_from::<4>(&cv, &which, &times, &sel, &o, Some(short)));
                assert_eq!(fresh, from_short, "seed {seed} {m:?}: a truncated record");
                assert_eq!(pkt_sim::sens::forward_records_used(), used, "seed {seed} {m:?}: a truncated record was used");
            }
            compared += 1;
        }
    }
    eprintln!("{compared} compared, {reused} records reused");
    assert!(compared > 120 && reused > compared / 2, "{compared} {reused}");
}
