//! The plain-Rust part of the bindings (settings, simulation, fits) on an invented problem: option defaults and refusals,
//! selections, simulations against the residuals they produce, multistart and held fits against the core's own
//! calls (bit for bit), the document's linear table. The Python side is tested in `python/tests`.
use crate::common::{check_x, SimArgs};
use crate::fit::{fit_multistart, fit_one, thread_count, FitArgs};
use crate::problem::{linear_table, scale_name, selection_registers, simulate};
use pktcore::fit::{fit_start, fit_start_held, FitOptions};
use pktcore::problem::Problem;
use pktcore::CoreError;
use serde_json::{json, Value};

fn document() -> Value {
    let model = json!({"format":"phoskintime-core-model/1","id":"t","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k1","value":1.0},{"id":"k2","value":1.0},{"id":"s0","value":2.0}],
        "discrete":[],
        "states":[{"id":"A","initial":null},{"id":"B","initial":0.1}],
        "assignments":[{"target":"Btot","math":["+","A","B"]}],
        "initial_assignments":[{"target":"A","math":"s0"}],
        "reactions":[{"id":"r1","rate":["/",["*","k1","A"],["+",1,"A"]],"stoichiometry":[["A",-1],["B",1]]},
                     {"id":"r2","rate":["*","k2","B"],"stoichiometry":[["B",-1]]}],
        "rate_rules":[],"events":[],
        "observables":[{"id":"oa","math":["/","A","s0"],"transformation":"lin","noise":0.05,"distribution":"normal"},
                       {"id":"ob","math":"B","transformation":"log","noise":0.1,"distribution":"normal"}],
        "breakpoints":[]});
    // invented values, near the model's at k1 = 0.8, k2 = 0.3
    let mut meas = vec![];
    for (i, &t) in [0.5, 1.0, 2.0, 3.0, 5.0, 8.0].iter().enumerate() {
        let e = 0.01 * (i as f64 * 1.7).sin();
        meas.push(json!({"observable":"oa","time":t,"value":(-0.4f64 * t).exp() + e}));
        meas.push(json!({"observable":"ob","time":t,"value":0.6 * (1.0 - (-0.3f64 * t).exp()) + 0.1 + e}));
    }
    json!({"format":"phoskintime-core-problem/1","source":{},"model":model,
        "parameters":[
            {"id":"k1","scale":"log","lower":1e-3,"upper":1e2,"nominal":0.5,"estimate":true,
             "prior":{"type":"parameterScaleNormal","parameters":[-0.2, 2.0]},"init_prior":null},
            {"id":"k2","scale":"lin","lower":0.01,"upper":5.0,"nominal":0.5,"estimate":true,
             "prior":{"type":"normal","parameters":[0.25, 1.0]},"init_prior":null},
            {"id":"s0","scale":"log10","lower":0.1,"upper":10.0,"nominal":2.0,"estimate":true,"prior":null,"init_prior":null}],
        "measurements":meas,"t0":0.0})
}

fn problem() -> (Problem, String) {
    let text = document().to_string();
    (Problem::from_json(&text).unwrap(), text)
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn defaults_are_the_fit_defaults() {
    let d = FitOptions::default();
    assert_eq!(SimArgs::default().options().unwrap(), d.sim);
    let o = FitArgs::default().options().unwrap();
    assert_eq!((o.optimizer, o.ptrf_structure, o.ftol, o.xtol, o.gtol), (d.optimizer, d.ptrf_structure, d.ftol, d.xtol, d.gtol));
    assert_eq!((o.max_nfev, o.max_iter, &o.sim), (d.max_nfev, d.max_iter, &d.sim));
    assert_eq!(o.optimizer.name(), "ptrf");
    // the fit defaults of 2026-12-27 (ACCEPTANCE.md): Newton tolerance 1e-3, secant updates off
    assert_eq!((o.ptrf_secant, o.sim.newton_tol), (0, 1e-3));
    let s = SimArgs { rtol: Some(1e-6), atol: Some(1e-9), method: Some("Tsit5".into()), max_steps: Some(10), newton_tol: Some(1e-3) }
        .options()
        .unwrap();
    assert_eq!((s.rtol, s.atol, s.method.name(), s.max_steps, s.newton_tol), (1e-6, 1e-9, "tsit5", 10, 1e-3));
    let f = FitArgs {
        optimizer: Some("trf".into()),
        ptrf_structure: Some("dense".into()),
        ptrf_secant: Some(0),
        ftol: Some(0.0),
        ..Default::default()
    }
    .options()
    .unwrap();
    assert_eq!((f.optimizer.name(), f.ptrf_structure.name(), f.ptrf_secant, f.ftol), ("trf", "dense", 0, 0.0));
    // the opt-in options of the solver gaps: geodesic acceleration (G-05), scatter search (G-06)
    let g = FitArgs { ptrf_geodesic: Some(true), ..Default::default() }.options().unwrap();
    assert!(g.ptrf_geodesic);
    let e = FitArgs { optimizer: Some("ess".into()), ess_seed: Some(4), ess_refset: Some(6), ..Default::default() }.options().unwrap();
    assert_eq!((e.optimizer.name(), e.ess.seed, e.ess.refset), ("ess", 4, 6));
    assert!(FitArgs { ess_seed: Some(1), ..Default::default() }.options().is_err());
}

#[test]
fn unknown_names_and_bad_tolerances_are_input_errors() {
    let input = |e: CoreError, has: &str| match e {
        CoreError::Input(m) => assert!(m.contains(has), "{m}"),
        other => panic!("{other:?}"),
    };
    input(SimArgs { method: Some("rk99".into()), ..Default::default() }.options().unwrap_err(), "rk99");
    input(SimArgs { newton_tol: Some(0.0), ..Default::default() }.options().unwrap_err(), "newton_tol");
    input(SimArgs { newton_tol: Some(f64::NAN), ..Default::default() }.options().unwrap_err(), "newton_tol");
    input(FitArgs { optimizer: Some("newton".into()), ..Default::default() }.options().unwrap_err(), "newton");
    input(FitArgs { ptrf_structure: Some("banded".into()), ..Default::default() }.options().unwrap_err(), "banded");
    input(FitArgs { gtol: Some(-1.0), ..Default::default() }.options().unwrap_err(), "gtol");
    input(FitArgs { xtol: Some(f64::NAN), ..Default::default() }.options().unwrap_err(), "xtol");
    let (p, _) = problem();
    input(check_x(&p, &[0.0, 0.1], "x").unwrap_err(), "2 values");
    input(check_x(&p, &[0.0, f64::INFINITY, 0.1], "x").unwrap_err(), "x[1]");
    input(selection_registers(&p, &["nope".to_string()]).unwrap_err(), "nope");
    let x = p.x_nominal();
    input(simulate(&p, &x, &["A".into()], None, Some(&[1]), &SimArgs::default().options().unwrap()).unwrap_err(), "experiment 1");
    input(fit_multistart(&p, &[], &FitOptions::default(), 1).unwrap_err(), "no starts");
    input(fit_one(&p, &x, &[3], &FitOptions::default()).unwrap_err(), "held index 3");
    input(fit_one(&p, &x, &[1, 1], &FitOptions::default()).unwrap_err(), "twice");
}

#[test]
fn linear_table_is_the_document() {
    let (p, text) = problem();
    let t = linear_table(&p, &text).unwrap();
    assert_eq!(t, vec![[1e-3, 1e2, 0.5], [0.01, 5.0, 0.5], [0.1, 10.0, 2.0]]);
    // the scales' functions give the problem's bounds and nominal values bit for bit
    let (lo, hi) = p.bounds();
    for (k, &i) in p.est.iter().enumerate() {
        let s = p.params[i].scale;
        assert_eq!(s.apply(t[k][0]).to_bits(), lo[k].to_bits());
        assert_eq!(s.apply(t[k][1]).to_bits(), hi[k].to_bits());
        assert_eq!(s.apply(t[k][2]).to_bits(), p.x_nominal()[k].to_bits());
    }
    assert_eq!(scale_name(p.params[2].scale), "log10");
}

#[test]
fn simulated_observables_are_the_residuals_predictions() {
    // the observable `oa` (lin) simulated at the experiment's times gives evaluate's residuals of `oa`, bit for bit
    let (p, text) = problem();
    let o = SimArgs::default().options().unwrap();
    let x = vec![(0.7f64).ln(), 0.35, (1.8f64).log10()];
    let tr = simulate(&p, &x, &["oa".into(), "ob".into(), "A".into(), "Btot".into()], None, None, &o).unwrap();
    assert_eq!(tr.len(), 1);
    let t = &tr[0];
    assert_eq!(t.times, p.experiments[0].times);
    let e = p.evaluate(&x, &o).unwrap();
    let doc: Value = serde_json::from_str(&text).unwrap();
    let k = 4;
    for (row, m) in doc["measurements"].as_array().unwrap().iter().enumerate() {
        let ti = t.times.iter().position(|&s| s == m["time"].as_f64().unwrap()).unwrap();
        let y = m["value"].as_f64().unwrap();
        let r = if m["observable"] == "oa" {
            (y - t.values[ti * k]) / 0.05
        } else {
            (libm::log(y) - libm::log(t.values[ti * k + 1])) / 0.1
        };
        assert_eq!(r.to_bits(), e.residuals[row].to_bits(), "row {row}");
    }
    // the assignment Btot = A + B and the observable oa = A / s0
    let s0 = libm::pow(10.0, x[2]);
    for ti in 0..t.times.len() {
        let a = t.values[ti * k + 2];
        assert_eq!(t.values[ti * k], a / s0);
        assert!((t.values[ti * k + 3] - (a + t.values[ti * k + 1])).abs() <= 1e-15 * t.values[ti * k + 3]);
    }
    // other output times
    let tt = [0.0, 0.25, 7.5];
    let tr2 = simulate(&p, &x, &["A".into()], Some(&tt), Some(&[0]), &o).unwrap();
    assert_eq!(tr2[0].times, tt);
    assert_eq!(tr2[0].values[0], s0);
}

#[test]
fn fits_are_the_cores_bit_for_bit() {
    let (p, _) = problem();
    let o = FitArgs { ftol: Some(1e-10), xtol: Some(1e-10), gtol: Some(1e-10), ..Default::default() }.options().unwrap();
    let starts = vec![p.x_nominal(), vec![(1.5f64).ln(), 0.2, (2.5f64).log10()]];
    let mf = fit_multistart(&p, &starts, &o, 2).unwrap();
    assert_eq!(mf.threads, 2);
    for (s, r) in starts.iter().zip(&mf.results) {
        let one = fit_start(&p, s, &o);
        assert_eq!(bits(&r.x), bits(&one.x));
        assert_eq!((r.cost.to_bits(), r.iterations, r.residual_evals, r.status), (one.cost.to_bits(), one.iterations, one.residual_evals, one.status));
        assert!(r.converged, "{}", r.termination);
    }
    // both starts reach one optimum
    assert_eq!(mf.optima.optima.len(), 1, "{:?}", mf.optima);
    assert!(mf.optima.unconverged.is_empty());
    // a held fit is fit_start_held's
    let h = fit_one(&p, &starts[1], &[2], &o).unwrap();
    let r = fit_start_held(&p, &starts[1], &[2], &o);
    assert_eq!(bits(&h.x), bits(&r.x));
    assert_eq!(h.x[2], starts[1][2]);
}

#[test]
fn thread_counts() {
    assert_eq!(thread_count(4, 2), 2);
    assert_eq!(thread_count(1, 10), 1);
    assert!(thread_count(0, 1000) >= 1);
    assert_eq!(thread_count(0, 1), 1);
}
