//! B3 scan features (`Compiled::scan_with`) on invented models: timed changes per sample (merged with the common
//! ones; samples batched by schedule), every sample bit for bit its run alone with per-lane step control (lane
//! widths 1, 2, 4, 8, threads, failing samples), cancel and progress (no result when cancelled; the same bits with
//! callbacks), kept selections and quantiles without trajectories, and the refused inputs.
use pkt_sim::integrate::rk::Method;
use pkt_sim::scan::{merge_changes, Changes, Reduce, ScanHook, ScanOptions, ScanResult};
use pkt_sim::solver::{Compiled, SimOptions, StepControl};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// A' = -k A, B' = k A - m B + c B² (c = 0: no blow-up), A(0) = a, B(0) = 0.2; constants k, m, a, c
fn model() -> Compiled {
    Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"b3","source":{"invented":"scan_b3"},
        "constants":[{"id":"k","value":0.5},{"id":"m","value":0.3},{"id":"a","value":1.0},{"id":"c","value":0.0}],
        "discrete":[],"states":[{"id":"A","initial":null},{"id":"B","initial":0.2}],"assignments":[],
        "initial_assignments":[{"target":"A","math":"a"}],
        "reactions":[{"id":"r1","rate":["*","k","A"],"stoichiometry":[["A",-1],["B",1]]},
                     {"id":"r2","rate":["*","m","B"],"stoichiometry":[["B",-1]]},
                     {"id":"r3","rate":["*","c",["*","B","B"]],"stoichiometry":[["B",1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#,
    )
    .unwrap()
}

const TIMES: [f64; 7] = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0];
const WHICH: [usize; 3] = [0, 2, 3];

/// 11 samples of (k, a, c); sample 6 blows up (c = 2 from B(0) = 0.2 ... B grows past every bound before t = 8)
fn samples() -> Vec<Vec<f64>> {
    (0..11).map(|i| vec![0.2 + 0.09 * i as f64, 0.5 + 0.13 * ((i * 5) % 7) as f64, if i == 6 { 2.0 } else { 0.0 }]).collect()
}

/// per sample: none, a change at the common time, own times, two changes; several samples share a schedule
fn own_changes(n: usize) -> Vec<Changes> {
    (0..n)
        .map(|i| match i % 4 {
            0 => vec![],
            1 => vec![(1.5, vec![(1, 0.1 * (i + 1) as f64)])],
            2 => vec![(1.0, vec![(0, 2.0 + 0.1 * i as f64)]), (4.0, vec![(1, 0.05 * i as f64)])],
            _ => vec![(2.5, vec![(0, 0.3 + 0.01 * i as f64), (1, 0.9)])],
        })
        .collect()
}

fn common() -> Changes {
    vec![(1.5, vec![(0, 1.2)])]
}

fn opts(threads: usize, method: Method) -> ScanOptions {
    ScanOptions {
        sim: SimOptions { rtol: 1e-9, atol: 1e-11, method, step_control: StepControl::PerLane, ..Default::default() },
        threads,
        reductions: vec![Reduce::Mean, Reduce::Integral],
        ..ScanOptions::default()
    }
}

/// a sample alone (one lane): its values (`[time][selection]`) or its error text
fn alone(c: &Compiled, s: &[f64], ch: &Changes, sel: &[u32], o: &SimOptions) -> Result<Vec<Vec<f64>>, String> {
    let mut k: Vec<[f64; 1]> = c.const_default.iter().map(|&v| [v]).collect();
    for (j, &i) in WHICH.iter().enumerate() {
        k[i] = [s[j]];
    }
    type One = Vec<(f64, Vec<(usize, [f64; 1])>)>;
    let ch1: One = ch.iter().map(|(t, l)| (*t, l.iter().map(|&(i, v)| (i, [v])).collect())).collect();
    match c.simulate_changes::<1>(Some(&k), &ch1, &TIMES, sel, o) {
        Ok(r) => Ok(r.values.iter().map(|row| row.iter().map(|v| v[0]).collect()).collect()),
        Err(pkt_model::error::CoreError::SolveFailed { reason, time, .. }) => Err(format!("solve failed at t = {time}: {reason}")),
        Err(e) => panic!("{e}"),
    }
}

fn bits(v: &[Vec<f64>]) -> Vec<u64> {
    v.iter().flatten().map(|x| x.to_bits()).collect()
}

fn scan(c: &Compiled, w: usize, own: Option<&[Changes]>, sel: &[u32], o: &ScanOptions, hook: &dyn ScanHook) -> Option<ScanResult> {
    let smp = samples();
    let ch = common();
    macro_rules! go {
        ($w:literal) => {
            c.scan_with::<$w>(None, &WHICH, &smp, &ch, own, &TIMES, sel, o, hook).unwrap()
        };
    }
    match w {
        1 => go!(1),
        2 => go!(2),
        4 => go!(4),
        _ => go!(8),
    }
}

#[test]
fn merge_changes_by_time_sample_values_win() {
    let common: Changes = vec![(1.0, vec![(2, 5.0), (0, 1.0)]), (3.0, vec![(1, 2.0)])];
    let own: Changes = vec![(1.0, vec![(0, 9.0), (3, 4.0)]), (2.0, vec![(1, 7.0)])];
    let m = merge_changes(&common, &own);
    assert_eq!(m, vec![(1.0, vec![(0, 9.0), (2, 5.0), (3, 4.0)]), (2.0, vec![(1, 7.0)]), (3.0, vec![(1, 2.0)])]);
    assert_eq!(merge_changes(&common, &[]), vec![(1.0, vec![(0, 1.0), (2, 5.0)]), (3.0, vec![(1, 2.0)])]);
    assert!(merge_changes(&[], &[]).is_empty());
}

#[test]
fn every_sample_is_its_run_alone_with_sample_changes() {
    let c = model();
    let sel = [c.reg_of("A").unwrap(), c.reg_of("B").unwrap(), c.reg_of("r2").unwrap()];
    let smp = samples();
    let own = own_changes(smp.len());
    for m in [Method::KenCarp5, Method::Sdirk4, Method::Tsit5, Method::Bdf] {
        let o = opts(1, m);
        let want: Vec<Result<Vec<Vec<f64>>, String>> =
            (0..smp.len()).map(|s| alone(&c, &smp[s], &merge_changes(&common(), &own[s]), &sel, &o.sim)).collect();
        assert!(want[6].is_err(), "{m:?}: sample 6 fails alone");
        assert!(want.iter().enumerate().all(|(s, w)| s == 6 || w.is_ok()), "{m:?}");
        for w in [1, 2, 4, 8] {
            for threads in [1, 3] {
                let o = opts(threads, m);
                let r = scan(&c, w, Some(&own), &sel, &o, &()).unwrap();
                let tr = r.trajectories.as_ref().unwrap();
                for s in 0..smp.len() {
                    match &want[s] {
                        Ok(v) => {
                            assert!(r.failed[s].is_none(), "{m:?} w{w} t{threads} s{s}: {:?}", r.failed[s]);
                            assert_eq!(bits(&tr[s]), bits(v), "{m:?} w{w} t{threads} s{s}");
                        }
                        Err(e) => {
                            assert_eq!(r.failed[s].as_deref(), Some(e.as_str()), "{m:?} w{w} s{s}");
                            assert!(tr[s].iter().flatten().all(|v| v.is_nan()));
                            assert!(r.reduced.iter().all(|red| red[s].iter().all(|v| v.is_nan())));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn without_sample_changes_scan_with_is_scan() {
    let c = model();
    let sel = [c.reg_of("A").unwrap(), c.reg_of("B").unwrap()];
    let smp = samples();
    for sc in [StepControl::PerLane, StepControl::Shared] {
        let mut o = opts(2, Method::KenCarp5);
        o.sim.step_control = sc;
        let a = c.scan::<4>(None, &WHICH, &smp, &common(), &TIMES, &sel, &o).unwrap();
        let b = scan(&c, 4, None, &sel, &o, &()).unwrap();
        assert_eq!(a.failed, b.failed);
        assert_eq!(a.steps, b.steps);
        let ta = a.trajectories.unwrap();
        let tb = b.trajectories.unwrap();
        for s in 0..smp.len() {
            assert_eq!(bits(&ta[s]), bits(&tb[s]));
        }
        // empty own lists for every sample: the same schedule as none, the same batches and bits
        let none: Vec<Changes> = vec![vec![]; smp.len()];
        let e = scan(&c, 4, Some(&none), &sel, &o, &()).unwrap();
        assert_eq!(e.steps, a.steps);
        for s in 0..smp.len() {
            assert_eq!(bits(&e.trajectories.as_ref().unwrap()[s]), bits(&ta[s]));
        }
    }
}

/// cancels before batch `at` (counted over the whole call); records progress
struct Hook {
    at: usize,
    asked: AtomicUsize,
    seen: Mutex<Vec<(usize, usize)>>,
}

impl ScanHook for Hook {
    fn cancelled(&self) -> bool {
        self.asked.fetch_add(1, Ordering::SeqCst) >= self.at
    }
    fn samples_done(&self, done: usize, total: usize) -> bool {
        self.seen.lock().unwrap().push((done, total));
        true
    }
}

#[test]
fn cancel_gives_no_result_and_progress_counts_up() {
    let c = model();
    let sel = [c.reg_of("B").unwrap()];
    let own = own_changes(11);
    for threads in [1, 4] {
        let o = opts(threads, Method::KenCarp5);
        let plain = scan(&c, 2, Some(&own), &sel, &o, &()).unwrap();
        let nb = plain.steps.len();
        // never cancelled: same bits, one progress call per batch, strictly increasing to the total
        let h = Hook { at: usize::MAX, asked: AtomicUsize::new(0), seen: Mutex::new(vec![]) };
        let r = scan(&c, 2, Some(&own), &sel, &o, &h).unwrap();
        for s in 0..11 {
            assert_eq!(bits(&r.trajectories.as_ref().unwrap()[s]), bits(&plain.trajectories.as_ref().unwrap()[s]));
        }
        let seen = h.seen.into_inner().unwrap();
        assert_eq!(seen.len(), nb);
        assert!(seen.windows(2).all(|p| p[1].0 > p[0].0) && seen.iter().all(|p| p.1 == 11));
        assert_eq!(seen.last().unwrap().0, 11);
        for at in [0, 1, nb / 2, nb - 1] {
            let h = Hook { at, asked: AtomicUsize::new(0), seen: Mutex::new(vec![]) };
            assert!(scan(&c, 2, Some(&own), &sel, &o, &h).is_none(), "threads {threads} at {at}");
        }
    }
    // progress returning false ends the scan too
    struct Stop;
    impl ScanHook for Stop {
        fn samples_done(&self, _: usize, _: usize) -> bool {
            false
        }
    }
    assert!(scan(&c, 4, None, &sel, &opts(1, Method::KenCarp5), &Stop).is_none());
}

#[test]
fn kept_selections_and_quantiles_without_trajectories() {
    let c = model();
    let sel = [c.reg_of("A").unwrap(), c.reg_of("B").unwrap(), c.reg_of("r1").unwrap()];
    let own = own_changes(11);
    let full = scan(&c, 4, Some(&own), &sel, &opts(2, Method::KenCarp5), &()).unwrap();
    let qs = [0.0, 0.1, 0.5, 0.975, 1.0];
    let mut o = opts(2, Method::KenCarp5);
    o.keep = Some(vec![2, 0]);
    o.quantiles = qs.to_vec();
    o.keep_trajectories = false;
    let r = scan(&c, 4, Some(&own), &sel, &o, &()).unwrap();
    assert!(r.trajectories.is_none());
    // reductions over every selection, bit for bit those with every trajectory kept
    for k in 0..2 {
        for s in 0..11 {
            assert_eq!(bits(&[r.reduced[k][s].clone()]), bits(&[full.reduced[k][s].clone()]));
        }
    }
    assert_eq!(r.failed, full.failed);
    // the bands: quantiles of the kept columns of the full run
    let kept = ScanResult {
        trajectories: Some(
            full.trajectories.as_ref().unwrap().iter().map(|t| t.iter().map(|row| vec![row[2], row[0]]).collect()).collect(),
        ),
        ..full.clone()
    };
    let want = kept.quantiles(&qs, 2).unwrap();
    assert_eq!(r.bands.len(), qs.len());
    for q in 0..qs.len() {
        assert_eq!(bits(&r.bands[q]), bits(&want[q]));
    }
    // kept, with trajectories: the kept columns
    o.keep_trajectories = true;
    let r = scan(&c, 4, Some(&own), &sel, &o, &()).unwrap();
    for s in 0..11 {
        assert_eq!(bits(&r.trajectories.as_ref().unwrap()[s]), bits(&kept.trajectories.as_ref().unwrap()[s]));
    }
}

#[test]
fn refused_sample_change_inputs() {
    let c = model();
    let sel = [c.reg_of("A").unwrap()];
    let smp = samples();
    let o = opts(1, Method::KenCarp5);
    let run = |own: &[Changes], o: &ScanOptions| c.scan_with::<2>(None, &WHICH, &smp, &common(), Some(own), &TIMES, &sel, o, &());
    let mut own = own_changes(smp.len());
    assert!(run(&own[..3], &o).is_err());
    own[4] = vec![(2.0, vec![(0, 1.0)]), (1.0, vec![(0, 1.0)])];
    assert!(run(&own, &o).is_err());
    own[4] = vec![(0.0, vec![(0, 1.0)])];
    assert!(run(&own, &o).is_err());
    own[4] = vec![(f64::INFINITY, vec![(0, 1.0)])];
    assert!(run(&own, &o).is_err());
    own[4] = vec![(1.0, vec![(99, 1.0)])];
    assert!(run(&own, &o).is_err());
    let own = own_changes(smp.len());
    let mut bad = o.clone();
    bad.keep = Some(vec![1]);
    assert!(run(&own, &bad).is_err());
    let mut bad = o.clone();
    bad.quantiles = vec![1.5];
    assert!(run(&own, &bad).is_err());
    assert!(run(&own, &o).is_ok());
}
