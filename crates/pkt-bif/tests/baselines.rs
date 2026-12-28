//! Runs checked against the Delphi version's baselines, read in place from the
//! Delphi project (nothing there is changed). Skipped when that project is not
//! on this machine; set `BIFURCATA_DELPHI_DIR` to point elsewhere.
//!
//! Compared: branch and bifurcation counts, kinds, and locations to six
//! significant figures (plan §8's exit criterion), the termination reasons,
//! and the curves themselves (point counts, and every 5th point and the last
//! to 1e-6).
//! Not compared: confidence, classification and normal-form coefficients,
//! which are milestone M3.

use std::path::PathBuf;

use pkt_bif::continuation::ContinuationOptions;
use pkt_bif::models::{builtin_start_point, create_builtin};
use pkt_bif::run::EquilibriumRun;
use pkt_bif::serialise::*;

fn baselines_dir() -> Option<PathBuf> {
    let dir = std::env::var("BIFURCATA_DELPHI_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(r"D:\Documents\Embarcadero\Studio\Projects\Bifurcation_Delphi"))
        .join("baselines");
    if dir.is_dir() {
        Some(dir)
    } else {
        eprintln!("skipped: the Delphi baselines are not at {}", dir.display());
        None
    }
}

/// Run a built-in model as the baseline's `run` section describes, and return
/// our run reloaded from its JSON (so both sides carry active parameters only).
fn rerun_builtin(baseline: &LoadedRun, baseline_text: &str) -> LoadedRun {
    let name = &baseline.meta.model_name;
    let (problem, lambda0) = create_builtin(name).unwrap_or_else(|| panic!("{name} is not a built-in model"));
    let param = &baseline.meta.active_parameter_names[0];
    let active = (0..problem.parameter_count()).find(|&k| &problem.parameter_name(k) == param).unwrap();
    let mut options = ContinuationOptions::default();
    let unknown = apply_options_json(baseline_text, &mut options).unwrap();
    assert!(unknown.is_empty(), "{name}: unrecognised options {unknown:?}");
    let u0 = builtin_start_point(name, &lambda0).unwrap();
    let run = EquilibriumRun {
        problem: problem.as_ref(),
        model_name: name.clone(),
        model_source: format!("builtin:{name}"),
        lambda0,
        active,
        u0,
        direction: baseline.meta.direction,
        options: options.clone(),
    }
    .run()
    .unwrap_or_else(|e| panic!("{name}: {e}"));
    load_run(&run_to_json_string(&run.branches, &run.meta, &options, &SerialiseOptions::default())).unwrap()
}

fn summary(run: &LoadedRun) -> String {
    run.branches
        .iter()
        .map(|b| {
            let bifs: Vec<String> = b.bifurcations.iter().map(|i| format!("{} {:.9}", i.kind.abbreviation(), i.point.lambda[0])).collect();
            format!("branch {}: {} points, {}, [{}]", b.id, b.points.len(), b.termination.as_str(), bifs.join(", "))
        })
        .collect::<Vec<_>>()
        .join("\n    ")
}

#[test]
fn builtin_models_match_the_delphi_baselines() {
    let Some(dir) = baselines_dir() else { return };
    let locations = CompareOptions { compare_points: false, ..Default::default() };
    let mut failures = Vec::new();
    for name in ["brusselator", "selkov", "saddlenode", "transcritical"] {
        let text = std::fs::read_to_string(dir.join(format!("{name}.json"))).unwrap();
        let baseline = load_run(&text).unwrap();
        let ours = rerun_builtin(&baseline, &text);
        if let Err(why) = compare_runs(&ours, &baseline, &locations) {
            failures.push(format!("{name}: {why}\n    ours:     {}\n    baseline: {}", summary(&ours), summary(&baseline)));
        }
    }
    assert!(failures.is_empty(), "mismatches against the Delphi baselines:\n{}", failures.join("\n"));
}

/// The curve as well: every 5th point and the last, to the same tolerance.
/// Finite-difference details could in principle change the step sequence; on
/// these closed-form models they should not.
#[test]
fn builtin_model_points_match_the_delphi_baselines() {
    let Some(dir) = baselines_dir() else { return };
    let with_points = CompareOptions::default();
    let mut failures = Vec::new();
    for name in ["brusselator", "selkov", "saddlenode", "transcritical"] {
        let text = std::fs::read_to_string(dir.join(format!("{name}.json"))).unwrap();
        let baseline = load_run(&text).unwrap();
        let ours = rerun_builtin(&baseline, &text);
        if let Err(why) = compare_runs(&ours, &baseline, &with_points) {
            failures.push(format!("{name}: {why}"));
        }
    }
    assert!(failures.is_empty(), "point mismatches against the Delphi baselines:\n{}", failures.join("\n"));
}

/// The Antimony baselines (`ant_*.json`, and `csum_edelstein.json`, whose
/// parameter is a conserved total): each run's model, parameter and options
/// from the baseline's own `run` section; the start from the steady-state
/// solver, or from the explicit `--start` the Delphi `regen.bat` used.
///
/// `ant_pp2_switch` is run with branch switching and compared on its first
/// three branches only. Its fourth — the fish-only branch continued down
/// through its crossing with the trivial branch at p1 = 0.6 — jumped onto the
/// trivial branch in the Delphi run (fish ≈ 0 while p1 falls to the neutral
/// saddle at 0.4), where ours stays on the fish-only curve; `tests/pp2.rs`
/// checks ours against that curve's closed form.
#[cfg(feature = "antimony")]
#[test]
fn antimony_models_match_the_delphi_baselines() {
    use pkt_bif::antimony::AntimonyProblem;

    let Some(dir) = baselines_dir() else { return };
    let models = dir.parent().unwrap().join("GUIApp").join("Win64").join("Debug").join("models");
    let mut files: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|f| f.starts_with("ant_") || f == "csum_edelstein.json")
        .collect();
    files.sort();
    assert!(files.len() >= 21, "expected the Antimony baselines, found {}", files.len());

    let locations = CompareOptions::default();
    let mut report = Vec::new();
    let mut failures = 0;
    for file in &files {
        let text = std::fs::read_to_string(dir.join(file)).unwrap();
        let baseline = load_run(&text).unwrap();
        let name = baseline.meta.model_name.clone();
        let problem = AntimonyProblem::parse(&std::fs::read_to_string(models.join(format!("{name}.ant"))).unwrap()).unwrap();
        let param = &baseline.meta.active_parameter_names[0];
        let active = problem.parameter_index(param).unwrap_or_else(|| panic!("{file}: no parameter {param}"));
        let lambda0 = problem.parameter_values();
        let start: Option<Vec<f64>> = match file.as_str() {
            "ant_pp2_trivial.json" | "ant_pp2_switch.json" => Some(vec![0.0, 0.0]),
            "ant_pp2_coexist.json" => Some(vec![0.33333333333333, 2.0]),
            _ => None,
        };
        let u0 = match start {
            Some(u) => u,
            None => match problem.find_steady_state(&lambda0) {
                Ok(u) => u,
                Err(e) => {
                    failures += 1;
                    report.push(format!("{file}: no steady state: {e}"));
                    continue;
                }
            },
        };
        let mut options = ContinuationOptions::default();
        apply_options_json(&text, &mut options).unwrap();
        let switching = file == "ant_pp2_switch.json";
        let request = EquilibriumRun {
            problem: &problem,
            model_name: name.clone(),
            model_source: format!("{name}.ant"),
            lambda0,
            active,
            u0,
            direction: baseline.meta.direction,
            options: options.clone(),
        };
        let run = if switching { request.run_switching() } else { request.run() };
        let mut baseline = baseline;
        let ours = match run {
            Ok(mut r) => {
                if switching {
                    // See the note above: Delphi's fourth branch jumped branches.
                    r.branches.truncate(3);
                    baseline.branches.truncate(3);
                }
                load_run(&run_to_json_string(&r.branches, &r.meta, &options, &SerialiseOptions::default())).unwrap()
            }
            Err(e) => {
                failures += 1;
                report.push(format!("{file}: {e}"));
                continue;
            }
        };
        match compare_runs(&ours, &baseline, &locations) {
            Ok(()) => report.push(format!("{file}: ok ({} bifurcations)", baseline.total_bifurcations())),
            Err(why) => {
                failures += 1;
                report.push(format!("{file}: {why}\n    ours:     {}\n    baseline: {}", summary(&ours), summary(&baseline)));
            }
        }
    }
    eprintln!("{}", report.join("\n"));
    assert_eq!(failures, 0, "Antimony baselines that do not match:\n{}", report.join("\n"));
}

/// The codimension-2 baselines (`bifurcata curve`, Delphi `regen.bat`'s
/// `:curve` calls): a fold curve of `bistable` in (kdeg, v0), and Lorenz-84's
/// Hopf curve in (F, G), alone and with `--switch` (the fold curves through
/// each zero-Hopf as children). Compared like the equilibrium baselines:
/// kinds, counts and locations to 6 s.f., every 5th point and the last to
/// 1e-6. They match point for point only because the Antimony adapter's
/// Jacobian is a five-point stencil (see `antimony.rs`).
///
/// And one independent target: `bistable`'s cusp in closed form. With
/// f(X) = v1 X^2 / (Kh^2 + X^2) (v1 = 1, Kh = 0.5) a cusp needs f'' = 0 as
/// well as the fold conditions, which gives X = Kh/sqrt(3), kdeg =
/// 9/(8 sqrt(3) Kh) = 3 sqrt(3)/4 and v0 = 1/8 exactly.
#[cfg(feature = "antimony")]
#[test]
fn codim2_models_match_the_delphi_baselines() {
    use pkt_bif::antimony::AntimonyProblem;
    use pkt_bif::run::{CurveKind, CurveRun};
    use pkt_bif::types::BifurcationKind;

    let Some(dir) = baselines_dir() else { return };
    let models = dir.parent().unwrap().join("GUIApp").join("Win64").join("Debug").join("models");
    let mut failures = Vec::new();
    for (file, kind, switch) in [
        ("bistable_fold.json", CurveKind::Fold, false),
        ("lorenz84_hopf.json", CurveKind::Hopf, false),
        ("lorenz84_hopf_switch.json", CurveKind::Hopf, true),
    ] {
        let text = std::fs::read_to_string(dir.join(file)).unwrap();
        let baseline = load_run(&text).unwrap();
        let name = baseline.meta.model_name.clone();
        let problem = AntimonyProblem::parse(&std::fs::read_to_string(models.join(format!("{name}.ant"))).unwrap()).unwrap();
        let [p, q] = [0, 1].map(|k| {
            let param = &baseline.meta.active_parameter_names[k];
            problem.parameter_index(param).unwrap_or_else(|| panic!("{file}: no parameter {param}"))
        });
        let lambda0 = problem.parameter_values();
        let u0 = problem.find_steady_state(&lambda0).unwrap_or_else(|e| panic!("{file}: no steady state: {e}"));
        let mut options = ContinuationOptions::default();
        apply_options_json(&text, &mut options).unwrap();
        let run = CurveRun {
            problem: &problem,
            model_name: name.clone(),
            model_source: format!("{name}.ant"),
            lambda0,
            active: p,
            second: q,
            u0,
            direction: baseline.meta.direction,
            kind,
            switch,
            options: options.clone(),
        }
        .run()
        .unwrap_or_else(|e| panic!("{file}: {e}"));
        if file == "bistable_fold.json" {
            let cusp = run.branches.iter().flat_map(|b| &b.bifurcations).find(|b| b.kind == BifurcationKind::Cusp).expect("bistable: a cusp");
            let (kdeg, v0) = (cusp.point.lambda[p], cusp.point.lambda[q]);
            assert!((kdeg - 0.75 * 3f64.sqrt()).abs() < 1e-8, "bistable: the cusp at kdeg = 3 sqrt(3)/4 (got {kdeg:.12})");
            assert!((v0 - 0.125).abs() < 1e-8, "bistable: the cusp at v0 = 1/8 (got {v0:.12})");
        }
        let ours = load_run(&run_to_json_string(&run.branches, &run.meta, &options, &SerialiseOptions::default())).unwrap();
        if let Err(why) = compare_runs(&ours, &baseline, &CompareOptions::default()) {
            failures.push(format!("{file}: {why}\n    ours:     {}\n    baseline: {}", summary(&ours), summary(&baseline)));
        }
    }
    assert!(failures.is_empty(), "codim-2 mismatches against the Delphi baselines:\n{}", failures.join("\n"));
}

/// The cycle baselines (`bifurcata cycles`, Delphi `regen.bat`'s `:cycles`,
/// `:cyclesn`, `:cycstart` and `:cycseed` calls): a branch of periodic
/// orbits grown from the first Hopf point on the equilibrium branch, or for
/// Rossler (no Hopf point on its branch) from a trajectory, both ways.
/// `--max-points` bounds the cycle branch only; the Hopf search runs with
/// the model's own block or the default limit, as Delphi's harness does.
#[cfg(feature = "antimony")]
#[test]
fn cycle_models_match_the_delphi_baselines() {
    use pkt_bif::antimony::AntimonyProblem;
    use pkt_bif::run::{CycleRun, CycleSeed};
    use pkt_bif::runspec::RunSpec;

    let Some(dir) = baselines_dir() else { return };
    let models = dir.parent().unwrap().join("GUIApp").join("Win64").join("Debug").join("models");
    let mut report = Vec::new();
    let mut failures = 0;
    for (file, start, trajectory) in [
        ("cyc_selkov.json", None, false),
        ("cyc_tyson.json", None, false),
        ("cyc_lorenz84.json", None, false),
        ("cyc_goodwin.json", None, false),
        ("cyc_MatCont_Manual_815_Chemical_Oscil.json", None, false),
        ("cyc_morris_lecar.json", None, false),
        ("cyc_pp2.json", Some(vec![0.33333333333333, 2.0]), false),
        ("cyc_rossler_traj.json", None, true),
    ] {
        let text = std::fs::read_to_string(dir.join(file)).unwrap();
        let baseline = load_run(&text).unwrap();
        let name = baseline.meta.model_name.clone();
        let source = std::fs::read_to_string(models.join(format!("{name}.ant"))).unwrap();
        let problem = AntimonyProblem::parse(&source).unwrap();
        let param = &baseline.meta.active_parameter_names[0];
        let active = problem.parameter_index(param).unwrap_or_else(|| panic!("{file}: no parameter {param}"));
        let lambda0 = problem.parameter_values();
        let u0 = match (&start, trajectory) {
            (Some(u), _) => u.clone(),
            (None, true) => problem.initial_state(),
            (None, false) => problem.find_steady_state(&lambda0).unwrap_or_else(|e| panic!("{file}: no steady state: {e}")),
        };
        let mut options = ContinuationOptions::default();
        apply_options_json(&text, &mut options).unwrap();
        let cycle_max_points = options.max_points;
        options.max_points = RunSpec::parse(&source).max_steps.unwrap_or(ContinuationOptions::default().max_points);
        let run = CycleRun {
            problem: &problem,
            model_name: name.clone(),
            model_source: format!("{name}.ant"),
            lambda0,
            active,
            u0,
            direction: baseline.meta.direction,
            seed: if trajectory { CycleSeed::trajectory() } else { CycleSeed::Hopf },
            intervals: 20,
            coll_points: 4,
            options,
            cycle_max_points: Some(cycle_max_points),
        };
        let mut opts_out = run.options.clone();
        opts_out.max_points = cycle_max_points;
        let ours = match run.run() {
            Ok(r) => load_run(&run_to_json_string(&r.branches, &r.meta, &opts_out, &SerialiseOptions::default())).unwrap(),
            Err(e) => {
                failures += 1;
                report.push(format!("{file}: {e}"));
                continue;
            }
        };
        // The branch starts AT the Hopf point (AUTO's start, see CycleRun), so
        // its points cannot coincide with Delphi's: the bifurcations are
        // compared by location, and the branch itself by each Delphi point's
        // distance from ours as a curve in (parameter, period).
        let locations = CompareOptions { compare_points: false, ..CompareOptions::default() };
        let (worst, checked) = period_along(&ours, &baseline);
        // Two coefficients are properties of the MESH, not of the orbit, and
        // the mesh histories differ (Delphi starts from a corrected circle,
        // ours at the Hopf point): the trivial multiplier's error (an
        // accuracy diagnostic; Morris-Lecar's fold: 0.061 here, 0.041 in
        // Delphi at 20 intervals) is dropped, and the amplitude (peak to peak
        // over the nodes, so it depends on where they fall on Morris-Lecar's
        // spike: 0.19% apart) is compared to 1% here instead of 1e-3 there.
        let (mut ours, mut baseline) = (ours, baseline);
        let mut amplitudes = Vec::new();
        for run in [&mut ours, &mut baseline] {
            let mut a = Vec::new();
            for b in run.branches.iter_mut() {
                for info in b.bifurcations.iter_mut() {
                    info.normal_form.remove("trivialMultiplierError");
                    a.push(info.normal_form.remove("amplitude"));
                }
            }
            amplitudes.push(a);
        }
        let amplitude_gap = amplitudes[0]
            .iter()
            .zip(&amplitudes[1])
            .map(|(o, b)| match (o, b) {
                (Some(o), Some(b)) => (o - b).abs() / b.abs().max(1e-12),
                (None, None) => 0.0,
                _ => f64::INFINITY,
            })
            .fold(0.0, f64::max);
        if amplitude_gap > 1e-2 {
            failures += 1;
            report.push(format!("{file}: a bifurcation's amplitude differs by {amplitude_gap:.3e} relative"));
            continue;
        }
        // Delphi did not classify bifurcations on a cycle branch; ours does
        // where a normal-form coefficient exists (M7 step 5: a period
        // doubling by the sign of c). Where the baseline says "unknown" ours
        // is left out of the comparison, and checked here instead: Rossler's
        // period-doubling cascade runs through stable doubled orbits, so its
        // first period doubling is supercritical (Delphi's own expectation).
        let mut classified = Vec::new();
        for (bo, bb) in ours.branches.iter_mut().zip(&baseline.branches) {
            for (io, ib) in bo.bifurcations.iter_mut().zip(&bb.bifurcations) {
                if ib.classification == pkt_bif::types::Classification::Unknown {
                    classified.push((io.kind, io.classification));
                    io.classification = pkt_bif::types::Classification::Unknown;
                }
            }
        }
        if file.contains("rossler")
            && !classified.contains(&(pkt_bif::types::BifurcationKind::PeriodDoubling, pkt_bif::types::Classification::Supercritical))
        {
            failures += 1;
            report.push(format!("{file}: Rossler's period doubling should be supercritical: {classified:?}"));
            continue;
        }
        match compare_runs(&ours, &baseline, &locations) {
            Ok(()) if checked > 0 && worst < PERIOD_TOL => {
                report.push(format!("{file}: ok ({} bifurcations; the period at {checked} points to {worst:.2e})", baseline.total_bifurcations()))
            }
            Ok(()) => {
                failures += 1;
                report.push(format!("{file}: the period along the branch differs by {worst:.3e} relative ({checked} points compared)"));
            }
            Err(why) => {
                failures += 1;
                report.push(format!("{file}: {why}\n    ours:     {}\n    baseline: {}", summary(&ours), summary(&baseline)));
            }
        }
    }
    eprintln!("{}", report.join("\n"));
    assert_eq!(failures, 0, "cycle baselines that do not match:\n{}", report.join("\n"));
}

/// Tolerance on a baseline point's distance from our branch, as a fraction
/// of the branch's extent (see `period_along`).
#[cfg(feature = "antimony")]
const PERIOD_TOL: f64 = 1e-4;

/// The largest distance of a baseline point (all but the first) from our branch as a
/// curve in the (parameter, period) plane, each coordinate divided by the
/// baseline branch's extent in it; points beyond our branch's ends are
/// skipped. A distance to the curve, not a difference at a parameter value:
/// near a Hopf point a branch can be almost vertical in the parameter (the
/// catalytic oscillator's period goes from 124 to 138 while q2 moves 8e-4),
/// where interpolating by the parameter is ill-conditioned. Returns (worst,
/// number compared).
#[cfg(feature = "antimony")]
fn period_along(ours: &LoadedRun, baseline: &LoadedRun) -> (f64, usize) {
    let (mut worst, mut checked) = (0.0f64, 0usize);
    for (bo, bb) in ours.branches.iter().zip(&baseline.branches) {
        let span = |f: &dyn Fn(&pkt_bif::types::CurvePoint) -> f64| {
            let (lo, hi) = bb.points.iter().map(f).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
            if hi > lo { hi - lo } else { 1.0 }
        };
        let (sl, sp) = (span(&|p| p.lambda[0]), span(&|p| p.period));
        let xy = |p: &pkt_bif::types::CurvePoint| (p.lambda[0] / sl, p.period / sp);
        // Delphi's first point is its starting circle (corrected at a fixed
        // amplitude), off the branch: Goodwin's period there is 8.6509, the
        // Hopf's and its own next point's 8.6481. Ours starts AT the Hopf.
        for pb in bb.points.iter().skip(1) {
            let (bx, by) = xy(pb);
            // Distance to each segment of our branch; only a projection that
            // falls inside a segment counts, so points past our ends are skipped.
            let best = bo
                .points
                .windows(2)
                .filter_map(|w| {
                    let ((ax, ay), (cx, cy)) = (xy(&w[0]), xy(&w[1]));
                    let (dx, dy) = (cx - ax, cy - ay);
                    let len2 = dx * dx + dy * dy;
                    if len2 == 0.0 {
                        return None;
                    }
                    let f = ((bx - ax) * dx + (by - ay) * dy) / len2;
                    (0.0..=1.0).contains(&f).then(|| ((ax + f * dx - bx).powi(2) + (ay + f * dy - by).powi(2)).sqrt())
                })
                .fold(f64::INFINITY, f64::min);
            if best.is_finite() {
                worst = worst.max(best);
                checked += 1;
            }
        }
    }
    (worst, checked)
}

/// The two cycle codim-2 baselines (Delphi `regen.bat`'s `:cyccurveh` and
/// `:cyccurve`, M7 step 7): Morris-Lecar's fold of cycles in (Iapp, gCa) from
/// its Hopf point, and Rossler's period doubling in (c, a) from a trajectory.
/// Our curve starts at the located point and Delphi's from the last accepted
/// orbit (its Morris-Lecar curve starts 7e-4 away in Iapp), and which way "+"
/// runs depends on a tangent's orientation, so both of our directions are
/// joined into one curve and every Delphi point's distance from it is
/// measured in (first parameter, second parameter, period), each scaled by
/// the baseline's extent; neither has a codimension-2 point. Then Delphi's
/// own independent check, done with ours: at one point of the curve, an M6
/// cycle branch with the second parameter pinned there locates the
/// bifurcation at the curve's first parameter.
#[cfg(feature = "antimony")]
#[test]
fn cycle_curve_models_match_the_delphi_baselines() {
    use pkt_bif::antimony::AntimonyProblem;
    use pkt_bif::cycle_codim2::CycleCurveKind;
    use pkt_bif::run::{CycleCurveRun, CycleRun, CycleSeed};
    use pkt_bif::runspec::RunSpec;

    let Some(dir) = baselines_dir() else { return };
    let models = dir.parent().unwrap().join("GUIApp").join("Win64").join("Debug").join("models");
    let mut report = Vec::new();
    let mut failures = 0;
    // (file, kind, seed by trajectory, intervals, cycle branch max points,
    //  Delphi's cross-check: second parameter value, first parameter there).
    for (file, kind, trajectory, intervals, cycle_max, check) in [
        ("ccyc_morris_lecar_lpc.json", CycleCurveKind::FoldCycle, false, 20, 400, (4.257057725, 90.78124264)),
        ("ccyc_rossler_pd.json", CycleCurveKind::PeriodDoubling, true, 20, 200, (0.1656675455, 3.4893805)),
    ] {
        let text = std::fs::read_to_string(dir.join(file)).unwrap();
        let baseline = load_run(&text).unwrap();
        let name = baseline.meta.model_name.clone();
        let source = std::fs::read_to_string(models.join(format!("{name}.ant"))).unwrap();
        let problem = AntimonyProblem::parse(&source).unwrap();
        let (p1, p2) = (&baseline.meta.active_parameter_names[0], &baseline.meta.active_parameter_names[1]);
        let active = problem.parameter_index(p1).unwrap();
        let second = problem.parameter_index(p2).unwrap();
        let lambda0 = problem.parameter_values();
        let u0 = if trajectory { problem.initial_state() } else { problem.find_steady_state(&lambda0).unwrap() };
        // The curve's options are the baseline's; the cycle branch's search
        // keeps the model's own limit (the harness's rule).
        let mut options = ContinuationOptions::default();
        apply_options_json(&text, &mut options).unwrap();
        let mut search = options.clone();
        search.max_points = RunSpec::parse(&source).max_steps.unwrap_or(ContinuationOptions::default().max_points);
        let cycles = |lambda: Vec<f64>, u: Vec<f64>| CycleRun {
            problem: &problem,
            model_name: name.clone(),
            model_source: format!("{name}.ant"),
            lambda0: lambda,
            active,
            u0: u,
            direction: 1,
            seed: if trajectory { CycleSeed::trajectory() } else { CycleSeed::Hopf },
            intervals,
            coll_points: 4,
            options: search.clone(),
            cycle_max_points: Some(cycle_max),
        };
        let run = CycleCurveRun { cycles: cycles(lambda0.clone(), u0.clone()), second, kind, direction: 0, options: options.clone() };
        let ours = match run.run() {
            Ok(r) => r,
            Err(e) => {
                failures += 1;
                report.push(format!("{file}: {e}"));
                continue;
            }
        };
        // Our two directions as one curve, in (p1, p2, period).
        let mut curve: Vec<[f64; 3]> = ours.branches[1].points.iter().rev().map(|p| [p.lambda[active], p.lambda[second], p.period]).collect();
        curve.extend(ours.branches[0].points.iter().map(|p| [p.lambda[active], p.lambda[second], p.period]));
        let base: Vec<[f64; 3]> = baseline.branches[0].points.iter().map(|p| [p.lambda[0], p.lambda[1], p.period]).collect();
        let extent: Vec<f64> = (0..3)
            .map(|k| {
                let (lo, hi) = base.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| (lo.min(p[k]), hi.max(p[k])));
                if hi > lo { hi - lo } else { 1.0 }
            })
            .collect();
        let scaled = |p: &[f64; 3]| [p[0] / extent[0], p[1] / extent[1], p[2] / extent[2]];
        // Delphi's first point is its starting orbit, not a point of the curve
        // (Morris-Lecar's period there is 135.0896 against 135.42 at its own
        // next point), as on the cycle baselines: skipped.
        let (mut worst, mut checked) = (0.0f64, 0);
        for b in base.iter().skip(1) {
            let bq = scaled(b);
            let best = curve
                .windows(2)
                .filter_map(|w| {
                    let (a, c) = (scaled(&w[0]), scaled(&w[1]));
                    let d: Vec<f64> = (0..3).map(|k| c[k] - a[k]).collect();
                    let len2: f64 = d.iter().map(|x| x * x).sum();
                    if len2 == 0.0 {
                        return None;
                    }
                    let f = (0..3).map(|k| (bq[k] - a[k]) * d[k]).sum::<f64>() / len2;
                    (0.0..=1.0).contains(&f).then(|| (0..3).map(|k| (a[k] + f * d[k] - bq[k]).powi(2)).sum::<f64>().sqrt())
                })
                .fold(f64::INFINITY, f64::min);
            if best.is_finite() {
                worst = worst.max(best);
                checked += 1;
            }
        }
        let ours_codim2: usize = ours.branches.iter().map(|b| b.bifurcations.len()).sum();
        // Delphi's cross-check: our curve's first parameter at the second
        // parameter's check value (between the two nearest points of ours),
        // against an M6 cycle branch with the second parameter pinned there.
        let (q, delphi_p) = check;
        // Quadratically, through the three points nearest the crossing: the
        // curve is steep and curved (Morris-Lecar: dIapp/dgCa ~ -17, points
        // 0.3 apart in Iapp), and a chord is 7e-4 out there.
        let at_q = curve.windows(2).position(|w| (w[0][1] - q) * (w[1][1] - q) <= 0.0).map(|k| {
            let k0 = k.min(curve.len() - 3);
            let (a, b, c) = (curve[k0], curve[k0 + 1], curve[k0 + 2]);
            let l = |x: f64, y: f64, z: f64| (q - y) * (q - z) / ((x - y) * (x - z));
            a[0] * l(a[1], b[1], c[1]) + b[0] * l(b[1], a[1], c[1]) + c[0] * l(c[1], a[1], b[1])
        });
        let mut pinned = lambda0.clone();
        pinned[second] = q;
        let pinned_u0 = if trajectory { u0.clone() } else { problem.find_steady_state(&pinned).unwrap() };
        let located = cycles(pinned, pinned_u0).run().ok().and_then(|r| {
            let wanted = run.seed_kind();
            r.branches.iter().flat_map(|b| b.bifurcations.iter()).find(|b| b.kind == wanted).map(|b| b.point.lambda[active])
        });
        let line = format!(
            "{file}: {checked} Delphi points within {worst:.2e} of our curve; {ours_codim2} codim-2 points; at {p2} = {q}: ours {:?}, a cycle branch locates {:?}, Delphi's {delphi_p}",
            at_q, located
        );
        let cross_ok = match (at_q, located) {
            (Some(a), Some(l)) => (a - l).abs() / l.abs() < 1e-6 && (l - delphi_p).abs() / delphi_p.abs() < 1e-6,
            _ => false,
        };
        if checked < base.len() - 2 || worst > 1e-4 || ours_codim2 != 0 || baseline.total_bifurcations() != 0 || !cross_ok {
            failures += 1;
            report.push(format!("FAIL {line}"));
        } else {
            report.push(format!("ok {line}"));
        }
    }
    eprintln!("{}", report.join("\n"));
    assert_eq!(failures, 0, "cycle codim-2 baselines that do not match:\n{}", report.join("\n"));
}

/// The automatic diagram baselines (Delphi `regen.bat`'s `:diagram` and
/// `:diagramc`, M8 step 4): PP2 from the origin in p1 on [0, 1], depth 3,
/// without and with cycle branches. The tree's SHAPE first (branch count,
/// each branch's parent and the kind and place of the bifurcation it came
/// from), then the numbers:
///
/// - branches 0, 1, 2 and 4 point for point, as the equilibrium baselines;
/// - branch 3, the fish-only branch continued down through its crossing
///   with the trivial branch at p1 = 0.6, JUMPED onto the trivial branch in
///   Delphi (the M3 `ant_pp2_switch` finding: Delphi's copy finds the branch
///   point twice more and the neutral saddle at 0.4 on the trivial branch).
///   Ours stays on the fish-only curve, into negative fish, where p1 tends
///   to 0 only asymptotically (1e-9 at fish = -5), so it ends at the point
///   limit. Checked against the curve's closed form instead;
/// - branch 5, the coexistence branch from the branch point at 0.8219: the
///   same curve, but our first step lands on the branch point (within 1e-10)
///   and is accepted where Delphi's was halved, so the points cannot
///   coincide. Its bifurcations by location, its points against the closed
///   form (fish = 1/p4);
/// - the cycle branch from the Hopf point (with `--cycles`) as a curve in
///   (p1, period), as the cycle baselines are: ours starts AT the Hopf point.
#[cfg(feature = "antimony")]
#[test]
fn diagram_baselines_match_delphi() {
    use pkt_bif::antimony::AntimonyProblem;
    use pkt_bif::diagram::DiagramOptions;
    use pkt_bif::run::DiagramRun;

    let Some(dir) = baselines_dir() else { return };
    let models = dir.parent().unwrap().join("GUIApp").join("Win64").join("Debug").join("models");
    let pick = |r: &LoadedRun, ks: &[usize]| LoadedRun { branches: ks.iter().map(|&k| r.branches[k].clone()).collect(), ..r.clone() };
    for (file, cycles) in [("diag_pp2.json", false), ("diagc_pp2.json", true)] {
        let text = std::fs::read_to_string(dir.join(file)).unwrap();
        let baseline = load_run(&text).unwrap();
        let problem = AntimonyProblem::parse(&std::fs::read_to_string(models.join("pp2.ant")).unwrap()).unwrap();
        let active = problem.parameter_index("p1").unwrap();
        let mut options = ContinuationOptions::default();
        apply_options_json(&text, &mut options).unwrap();
        let run = DiagramRun {
            problem: &problem,
            model_name: "pp2".to_owned(),
            model_source: "pp2.ant".to_owned(),
            lambda0: problem.parameter_values(),
            active,
            u0: vec![0.0, 0.0],
            options: options.clone(),
            diagram: DiagramOptions { max_depth: 3, follow_cycles: cycles, ..DiagramOptions::default() },
        }
        .run()
        .unwrap_or_else(|e| panic!("{file}: {e}"));
        assert_eq!(run.meta.exit_code, 0, "{file}: {}", run.meta.message);
        assert!(run.meta.message.starts_with("complete"), "{file}: the diagram closes, as Delphi's: {}", run.meta.message);
        let ours = load_run(&run_to_json_string(&run.branches, &run.meta, &options, &SerialiseOptions::default())).unwrap();

        // The shape.
        assert_eq!(ours.branches.len(), baseline.branches.len(), "{file}: branch count\n    ours:     {}\n    baseline: {}", summary(&ours), summary(&baseline));
        let origin = |r: &LoadedRun, b: &pkt_bif::types::Branch| {
            b.parent_id.map(|p| {
                let i = r.branches[p].bifurcations.iter().find(|i| Some(i.id) == b.origin_bifurcation_id).expect("the origin is on the parent");
                (p, i.kind, i.point.lambda[0])
            })
        };
        for (bo, bb) in ours.branches.iter().zip(&baseline.branches) {
            match (origin(&ours, bo), origin(&baseline, bb)) {
                (None, None) => {}
                (Some((po, ko, lo)), Some((pb, kb, lb))) => {
                    assert_eq!((po, ko), (pb, kb), "{file}: branch {}'s parent and the kind it came from", bo.id);
                    assert!((lo - lb).abs() < 1e-6, "{file}: branch {} came from p1 = {lo:.10}, Delphi's from {lb:.10}", bo.id);
                }
                (o, b) => panic!("{file}: branch {}: root against child ({o:?}, {b:?})", bo.id),
            }
        }
        // Point for point where both traced the same thing the same way.
        let same = [0, 1, 2, 4];
        if let Err(why) = compare_runs(&pick(&ours, &same), &pick(&baseline, &same), &CompareOptions::default()) {
            panic!("{file}: {why}");
        }
        // Branch 5's bifurcations (the branch point back at 0.8219, the Hopf
        // point at 0.67159) by location, and its points on fish = 1/p4 with
        // sharks from the fish equation.
        let locations = CompareOptions { compare_points: false, ..CompareOptions::default() };
        if let Err(why) = compare_runs(&pick(&ours, &[5]), &pick(&baseline, &[5]), &locations) {
            panic!("{file}: branch 5: {why}");
        }
        let (p2, p3, p4) = (3.0, 5.0, 3.0);
        let worst = ours.branches[5]
            .points
            .iter()
            .map(|p| {
                let (f, s, p1) = (p.u[0], p.u[1], p.lambda[0]);
                let sharks = p2 * (1.0 - f) - p1 * (1.0 - (-p3 * f).exp()) / f;
                (f - 1.0 / p4).abs().max((s - sharks).abs())
            })
            .fold(0.0, f64::max);
        assert!(worst < 1e-8, "{file}: branch 5 on the coexistence branch's closed form to {worst:.2e}");
        // Branch 3 on the fish-only branch: sharks = 0, p1 = p2 f (1 - f) /
        // (1 - exp(-p3 f)), all the way into negative fish. A point ON the
        // crossing with the trivial branch (fish = 0) belongs to both curves
        // and is poorly determined along them: the residual there is fish
        // times the fish-only factor, so the point the step lands on (fish
        // -4.6e-7) is 9e-7 off in p1 while converged. Those are skipped.
        let b3 = &ours.branches[3];
        let off: Vec<f64> = b3
            .points
            .iter()
            .filter(|p| p.u[0].abs() > 1e-5)
            .map(|p| {
                let (f, s, p1) = (p.u[0], p.u[1], p.lambda[0]);
                // exp_m1: near the crossing 1 - exp(-p3 f) cancels.
                s.abs().max((p1 + p2 * f * (1.0 - f) / (-p3 * f).exp_m1()).abs())
            })
            .collect();
        let worst = off.iter().fold(0.0f64, |m, &e| m.max(e));
        assert!(off.len() + 2 >= b3.points.len(), "{file}: at most two points of branch 3 at the crossing ({} of {} checked)", off.len(), b3.points.len());
        assert!(worst < 1e-8, "{file}: branch 3 on the fish-only branch's closed form to {worst:.2e}");
        assert!(b3.points.last().unwrap().u[0] < -4.0, "{file}: branch 3 stays on it, into negative fish");
        assert_eq!(b3.bifurcations.len(), 1, "{file}: one branch point on branch 3, the crossing at 0.6 (Delphi's copy, on the trivial branch, found three things)");

        if cycles {
            // The cycle branch: from the Hopf point on branch 5, as a curve.
            let k = 6;
            let (bo, bb) = (&ours.branches[k], &baseline.branches[k]);
            assert_eq!((bo.points.len(), bo.bifurcations.len()), (bb.points.len(), bb.bifurcations.len()), "{file}: the cycle branch's points (the 200-orbit cap) and bifurcations");
            let (worst, checked) = period_along(&pick(&ours, &[k]), &pick(&baseline, &[k]));
            eprintln!("{file}: the cycle branch, {checked} of Delphi's points within {worst:.2e} of ours");
            assert!(checked > 150 && worst < PERIOD_TOL, "{file}: the cycle branch as a curve in (p1, period): {checked} of Delphi's points within {worst:.2e}");
        }
    }
}
