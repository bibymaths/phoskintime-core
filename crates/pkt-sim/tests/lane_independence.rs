//! Lane independence (owner decision 2026-12-27, ACCEPTANCE.md G5 batch composition): every lane of a batch of
//! independent sets is bit for bit the same set run alone (one lane), whatever sets share its batch, at any width
//! and lane position. Random invented models (`common::model`: blocks of 1 to 18 states, dense and sparse factors,
//! assignments, initial assignments, events on states and discrete variables, steady starts), each lane with its
//! own constants; one-step methods (implicit, explicit, the default SDIRK4) and the multistep methods; timed
//! changes of constants; a model whose lanes fail (finite-time blow-up) beside lanes that do not. A failed lane
//! carries the error its set gives alone.
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions, StepControl};

mod common;
use common::*;

/// Bits equal (±0 equal, NaN equal to NaN).
fn eq(x: f64, y: f64) -> bool {
    x.to_bits() == y.to_bits() || (x == 0.0 && y == 0.0) || (x.is_nan() && y.is_nan())
}

/// The constants of set `k` (of a pool): the base values scaled by a factor of the set and the constant.
fn set(cv: &[f64], k: usize) -> Vec<f64> {
    cv.iter().enumerate().map(|(i, &v)| v * (0.6 + 0.9 * (((k * 7 + i * 3) % 11) as f64 / 10.0))).collect()
}

type Changes1 = Vec<(f64, Vec<(usize, [f64; 1])>)>;

/// The set run alone: Ok(values[t][sel]) or Err(the message a batch gives a failed lane).
fn alone(c: &Compiled, consts: &[f64], ch: &Changes1, sel: &[u32], o: &SimOptions) -> Result<Vec<Vec<f64>>, String> {
    let c1: Vec<[f64; 1]> = consts.iter().map(|&v| [v]).collect();
    match c.simulate_changes::<1>(Some(&c1), ch, &TIMES, sel, o) {
        Ok(r) => Ok(r.values.iter().map(|row| row.iter().map(|v| v[0]).collect()).collect()),
        Err(pkt_model::error::CoreError::SolveFailed { reason, time, .. }) => Err(format!("solve failed at t = {time}: {reason}")),
        Err(e) => Err(format!("{e}")),
    }
}

/// Runs sets `order` (indices into `sets`) as one batch of W lanes and checks each lane against its set alone.
/// Returns the number of lanes compared.
fn check<const W: usize>(
    what: &str,
    c: &Compiled,
    sets: &[Vec<f64>],
    order: &[usize],
    changes: &[(f64, Vec<(usize, Vec<f64>)>)],
    sel: &[u32],
    o: &SimOptions,
    want: &[Result<Vec<Vec<f64>>, String>],
) -> usize {
    assert_eq!(order.len(), W);
    let nc = sets[0].len();
    let consts: Vec<[f64; W]> = (0..nc).map(|i| std::array::from_fn(|q| sets[order[q]][i])).collect();
    let ch: Vec<(f64, Vec<(usize, [f64; W])>)> = changes
        .iter()
        .map(|(t, l)| (*t, l.iter().map(|(i, v)| (*i, std::array::from_fn(|q| v[order[q]]))).collect()))
        .collect();
    let all_fail = order.iter().all(|&k| want[k].is_err());
    match c.simulate_changes::<W>(Some(&consts), &ch, &TIMES, sel, o) {
        Err(e) => {
            assert!(all_fail, "{what} W={W}: the batch failed ({e}) but not every set fails alone");
            // the error is the first lane's, as its set alone gives it
            let got = match e {
                pkt_model::error::CoreError::SolveFailed { reason, time, .. } => format!("solve failed at t = {time}: {reason}"),
                e => format!("{e}"),
            };
            assert_eq!(Some(&got), want[order[0]].as_ref().err(), "{what} W={W}: the batch's error");
            0
        }
        Ok(r) => {
            assert!(!all_fail || W == 1, "{what} W={W}: every set fails alone, the batch did not");
            for (q, &k) in order.iter().enumerate() {
                match (&want[k], &r.lane_errors[q]) {
                    (Ok(v), None) => {
                        for (ti, row) in v.iter().enumerate() {
                            for (si, &x) in row.iter().enumerate() {
                                let y = r.values[ti][si][q];
                                assert!(
                                    eq(x, y),
                                    "{what} W={W} lane {q} (set {k}) t={} sel {si}: alone {x:e} ({:#x}) batch {y:e} ({:#x})",
                                    TIMES[ti],
                                    x.to_bits(),
                                    y.to_bits()
                                );
                            }
                        }
                    }
                    (Err(a), Some(b)) => assert_eq!(a, b, "{what} W={W} lane {q} (set {k}): the error"),
                    (a, b) => panic!("{what} W={W} lane {q} (set {k}): alone {:?}, batch {b:?}", a.as_ref().err()),
                }
            }
            W
        }
    }
}

fn orders<const W: usize>(n: usize, salt: usize) -> Vec<Vec<usize>> {
    let id: Vec<usize> = (0..W).map(|q| (q + salt) % n).collect();
    let rev: Vec<usize> = id.iter().rev().copied().collect();
    let mut sh = id.clone();
    let mut s = (salt as u64).wrapping_mul(0x9E3779B97F4A7C15) | 1;
    for i in (1..W).rev() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        sh.swap(i, (s % (i as u64 + 1)) as usize);
    }
    vec![id, rev, sh]
}

fn run_all(what: &str, c: &Compiled, sets: &[Vec<f64>], changes: &[(f64, Vec<(usize, Vec<f64>)>)], sel: &[u32], o: &SimOptions, wide: bool) -> usize {
    let ch1 = |k: usize| -> Changes1 {
        changes.iter().map(|(t, l)| (*t, l.iter().map(|(i, v)| (*i, [v[k]])).collect())).collect()
    };
    let want: Vec<_> = (0..sets.len()).map(|k| alone(c, &sets[k], &ch1(k), sel, o)).collect();
    let mut n = 0;
    for (salt, ord) in orders::<4>(sets.len(), 1).into_iter().enumerate() {
        let _ = salt;
        n += check::<4>(what, c, sets, &ord, changes, sel, o, &want);
    }
    n += check::<2>(what, c, sets, &[3 % sets.len(), 0], changes, sel, o, &want);
    if wide {
        for ord in orders::<8>(sets.len(), 2) {
            n += check::<8>(what, c, sets, &ord, changes, sel, o, &want);
        }
        n += check::<16>(what, c, sets, &orders::<16>(sets.len(), 3)[2], changes, sel, o, &want);
        n += check::<32>(what, c, sets, &orders::<32>(sets.len(), 4)[2], changes, sel, o, &want);
    }
    n
}

const ONE_STEP: [Method; 7] =
    [Method::Sdirk4, Method::KenCarp5, Method::Kvaerno5, Method::ImplicitEuler, Method::Tsit5, Method::Rk45, Method::Dop853];

#[test]
fn every_lane_is_its_set_alone() {
    let (mut lanes, mut models, mut steady) = (0usize, 0usize, 0usize);
    for seed in 0..32u64 {
        let (json, p) = model(seed, false);
        let c = Compiled::from_json(&json).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
        let cv: Vec<f64> = (0..c.const_ids.len()).map(|i| 0.3 + 0.07 * (i % 13) as f64).collect();
        let sel: Vec<u32> = p.outs.iter().filter_map(|id| c.reg_of(id)).collect();
        let sets: Vec<Vec<f64>> = (0..32).map(|k| set(&cv, k)).collect();
        models += 1;
        steady += usize::from(json.contains("steady_state"));
        for (mi, &m) in ONE_STEP.iter().chain(&[Method::Bdf, Method::Radau5, Method::Lsoda]).enumerate() {
            // an explicit method on a stiff model runs into its step limit: kept small (a lane that fails there is
            // compared as well)
            let o = SimOptions { method: m, max_steps: 4_000, step_control: StepControl::PerLane, ..Default::default() };
            let t = std::time::Instant::now();
            // the wide batches for a few methods, the rest at 2 and 4 lanes
            let wide = (mi < 2 && seed % 2 == 0) || seed % 8 == 0;
            let what = format!("seed {seed} {m:?}");
            lanes += run_all(&what, &c, &sets, &[], &sel, &o, wide);
            if std::env::var_os("LANE_TIMES").is_some() {
                eprintln!("seed {seed} {m:?}: {:.2} s", t.elapsed().as_secs_f64());
            }
        }
    }
    eprintln!("{models} models ({steady} with a steady start), {lanes} lanes compared");
    assert!(lanes > 8_000, "{lanes} lanes compared");
}

#[test]
fn timed_changes_and_the_legacy_path_keep_lanes_independent() {
    let mut lanes = 0;
    for seed in 48..64u64 {
        let (json, p) = model(seed, false);
        let c = Compiled::from_json(&json).unwrap_or_else(|e| panic!("seed {seed}: {e:?}"));
        let cv: Vec<f64> = (0..c.const_ids.len()).map(|i| 0.3 + 0.07 * (i % 13) as f64).collect();
        let sel: Vec<u32> = p.outs.iter().filter_map(|id| c.reg_of(id)).collect();
        let sets: Vec<Vec<f64>> = (0..32).map(|k| set(&cv, k)).collect();
        // two changes of the first two constants (values per set), one between output times, one at one
        let nc = c.const_ids.len().min(2);
        let changes: Vec<(f64, Vec<(usize, Vec<f64>)>)> = [0.5, 1.3]
            .iter()
            .map(|&t| (t, (0..nc).map(|i| (i, (0..32).map(|k| sets[k][i] * (1.5 + 0.01 * k as f64)).collect())).collect()))
            .collect();
        for m in [Method::Sdirk4, Method::KenCarp5, Method::Tsit5, Method::Bdf] {
            let o = SimOptions { method: m, max_steps: 20_000, step_control: StepControl::PerLane, ..Default::default() };
            lanes += run_all(&format!("seed {seed} {m:?} changes"), &c, &sets, &changes, &sel, &o, seed % 4 == 0);
        }
        let o = SimOptions { method: Method::Sdirk4, legacy_sdirk4: true, max_steps: 20_000, step_control: StepControl::PerLane, ..Default::default() };
        lanes += run_all(&format!("seed {seed} legacy sdirk4"), &c, &sets, &[], &sel, &o, false);
    }
    assert!(lanes > 2_000, "{lanes} lanes compared");
}

/// y' = k y^2, y(0) = 1: blows up at t = 1 / k, inside the output times for k > 1/4; other lanes stay finite.
#[test]
fn a_failing_lane_does_not_touch_the_others_and_carries_its_own_error() {
    let c = Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"b","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k","value":0.1}],"discrete":[],"states":[{"id":"y","initial":1.0}],"assignments":[],
        "initial_assignments":[],"reactions":[{"id":"r","rate":["*","k",["*","y","y"]],"stoichiometry":[["y",1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#,
    )
    .unwrap();
    let sel = [c.reg_of("y").unwrap()];
    // sets 0..32: k from 0.02 to 0.9; those above 0.25 blow up before t = 4
    let sets: Vec<Vec<f64>> = (0..32).map(|k| vec![0.02 + 0.028 * k as f64]).collect();
    let mut lanes = 0;
    for m in ONE_STEP.iter().chain(&[Method::Bdf, Method::Radau5, Method::Lsoda]) {
        let o = SimOptions { method: *m, max_steps: 20_000, step_control: StepControl::PerLane, ..Default::default() };
        lanes += run_all(&format!("blowup {m:?}"), &c, &sets, &[], &sel, &o, true);
        // every lane fails: the batch's error is its first lane's, as that set alone gives it
        let want: Vec<_> = (0..sets.len()).map(|k| alone(&c, &sets[k], &Vec::new(), &sel, &o)).collect();
        let doomed = [20, 12, 31, 25];
        assert!(doomed.iter().all(|&k| want[k].is_err()), "{m:?}: sets {doomed:?} fail alone");
        assert_eq!(check::<4>(&format!("blowup {m:?} all fail"), &c, &sets, &doomed, &[], &sel, &o, &want), 0);
    }
    assert!(lanes > 500, "{lanes}");
}
