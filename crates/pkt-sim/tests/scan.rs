//! Sample-matrix scans (`Compiled::scan`) on invented models with closed forms: A' = −k A, A(0) = a, so
//! A(t) = a e^{−kt}; and B' = c B², B(0) = 1, which blows up at t = 1/c (a failing sample when 1/c < 8). Checks:
//! every sample's trajectory against the closed form, the reductions and pooled metrics against the trajectories,
//! a partial last batch against the same samples without padding, threads, failing samples (two in one batch,
//! failures that name no lane: multistep methods and a step limit), a reaction rate, a timed change, quantiles,
//! and the refused inputs.
use pkt_sim::integrate::rk::Method;
use pkt_sim::scan::{Pool, Reduce, ScanOptions, ScanResult};
use pkt_sim::solver::{Compiled, SimOptions};

fn decay() -> Compiled {
    Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"sc","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k","value":0.5},{"id":"a","value":1.0}],"discrete":[],
        "states":[{"id":"A","initial":null}],"assignments":[],
        "initial_assignments":[{"target":"A","math":"a"}],
        "reactions":[{"id":"d","rate":["*","k","A"],"stoichiometry":[["A",-1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#,
    )
    .unwrap()
}

/// decay plus B' = c B², B(0) = 1
fn blowup() -> Compiled {
    Compiled::from_json(
        r#"{"format":"phoskintime-core-model/1","id":"sc","source":{"sbml_sha256":"0"},
        "constants":[{"id":"k","value":0.5},{"id":"a","value":1.0},{"id":"c","value":0.0}],"discrete":[],
        "states":[{"id":"A","initial":null},{"id":"B","initial":1.0}],"assignments":[],
        "initial_assignments":[{"target":"A","math":"a"}],
        "reactions":[{"id":"d","rate":["*","k","A"],"stoichiometry":[["A",-1]]},
                     {"id":"g","rate":["*","c",["*","B","B"]],"stoichiometry":[["B",1]]}],
        "rate_rules":[],"events":[],"observables":[],"breakpoints":[]}"#,
    )
    .unwrap()
}

const TIMES: [f64; 6] = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0];

fn samples(n: usize) -> Vec<Vec<f64>> {
    (0..n).map(|i| vec![0.1 + 0.07 * i as f64, 0.5 + 0.11 * ((i * 7) % 5) as f64]).collect()
}

fn opts(threads: usize, method: Method) -> ScanOptions {
    ScanOptions {
        sim: SimOptions { rtol: 1e-10, atol: 1e-12, method, ..Default::default() },
        threads,
        keep_trajectories: true,
        reductions: vec![Reduce::Mean, Reduce::Max, Reduce::Min, Reduce::Last, Reduce::Integral],
        pooled: vec![Pool::Total, Pool::AbsTotal, Pool::Mean, Pool::AbsMean, Pool::Variance, Pool::L2, Pool::MaxAbs],
        ..ScanOptions::default()
    }
}

fn bits(r: &ScanResult) -> Vec<u64> {
    r.trajectories.as_ref().unwrap().iter().flatten().flatten().map(|v| v.to_bits()).collect()
}

#[test]
fn closed_form_reductions_pooled_partial_batch_threads() {
    let c = decay();
    let a = c.reg_of("A").unwrap();
    let smp = samples(22); // 5 full batches of 4 and a partial one of 2
    let r = c.scan::<4>(None, &[0, 1], &smp, &[], &TIMES, &[a], &opts(1, Method::KenCarp5)).unwrap();
    assert_eq!(r.steps.len(), 6);
    assert!(r.failed.iter().all(|f| f.is_none()));
    let tr = r.trajectories.as_ref().unwrap();
    assert_eq!(tr.len(), 22);
    let mut worst = 0.0f64;
    for (s, x) in smp.iter().enumerate() {
        for (k, &t) in TIMES.iter().enumerate() {
            worst = worst.max((tr[s][k][0] - x[1] * (-x[0] * t).exp()).abs() / x[1]);
        }
        let row: Vec<f64> = tr[s].iter().map(|v| v[0]).collect();
        assert_eq!(r.reduced[0][s][0], row.iter().sum::<f64>() / 6.0);
        assert_eq!(r.reduced[1][s][0], row[0]);
        assert_eq!(r.reduced[2][s][0], row[5]);
        assert_eq!(r.reduced[3][s][0], row[5]);
        let trap: f64 = (1..6).map(|k| 0.5 * (TIMES[k] - TIMES[k - 1]) * (row[k] + row[k - 1])).sum();
        assert!((r.reduced[4][s][0] - trap).abs() <= 1e-15 * trap);
        let sum = row.iter().sum::<f64>();
        let mean = sum / 6.0;
        let pooled = [
            sum,
            sum,
            mean,
            mean,
            row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / 6.0,
            row.iter().map(|v| v * v).sum::<f64>().sqrt(),
            row[0],
        ];
        for (k, want) in pooled.iter().enumerate() {
            assert!((r.pooled[k][s] - want).abs() <= 1e-15 * want.abs(), "pool {k}");
        }
    }
    eprintln!("scan vs closed form: worst {worst:.1e}");
    assert!(worst < 1e-8, "{worst:e}");
    // threads: the same batches, the same bits
    let r3 = c.scan::<4>(None, &[0, 1], &smp, &[], &TIMES, &[a], &opts(3, Method::KenCarp5)).unwrap();
    assert_eq!(bits(&r), bits(&r3));
    assert_eq!(r.steps, r3.steps);
    // padding: the last batch (2 samples + 2 copies) equals those two samples in a batch of 2, bit for bit
    for m in [Method::KenCarp5, Method::Sdirk4, Method::Tsit5, Method::Radau5, Method::Bdf, Method::Lsoda] {
        let p4 = c.scan::<4>(None, &[0, 1], &smp[20..], &[], &TIMES, &[a], &opts(1, m)).unwrap();
        let p2 = c.scan::<2>(None, &[0, 1], &smp[20..], &[], &TIMES, &[a], &opts(1, m)).unwrap();
        assert_eq!(bits(&p4), bits(&p2), "{m:?}");
    }
    // without trajectories: the same reductions
    let mut o = opts(2, Method::KenCarp5);
    o.keep_trajectories = false;
    let rn = c.scan::<4>(None, &[0, 1], &smp, &[], &TIMES, &[a], &o).unwrap();
    assert!(rn.trajectories.is_none());
    assert_eq!(rn.reduced, r.reduced);
    assert_eq!(rn.pooled, r.pooled);
}

/// 8 samples of (k, a, c): `bad` blow up at once (c = 1e6), `late` at t = 5 (c = 0.2), the others never (c = 0)
fn blow_samples(bad: &[usize], late: &[usize]) -> Vec<Vec<f64>> {
    samples(8)
        .into_iter()
        .enumerate()
        .map(|(i, mut s)| {
            s.push(if late.contains(&i) { 0.2 } else if bad.contains(&i) { 1e6 } else { 0.0 });
            s
        })
        .collect()
}

fn check_failures(m: Method, bad: &[usize], late: &[usize]) {
    let c = blowup();
    let a = c.reg_of("A").unwrap();
    let smp = blow_samples(bad, late);
    let r = c.scan::<4>(None, &[0, 1, 2], &smp, &[], &TIMES, &[a], &opts(2, m)).unwrap();
    let failing: Vec<usize> = (0..8).filter(|i| bad.contains(i) || late.contains(i)).collect();
    let flagged: Vec<usize> = (0..8).filter(|&i| r.failed[i].is_some()).collect();
    assert_eq!(flagged, failing, "{m:?}: {:?}", r.failed);
    let tr = r.trajectories.as_ref().unwrap();
    for s in 0..8 {
        if failing.contains(&s) {
            assert!(tr[s].iter().all(|v| v[0].is_nan()));
            assert!((0..5).all(|k| r.reduced[k][s][0].is_nan()));
            assert!((0..7).all(|k| r.pooled[k][s].is_nan()));
        } else {
            let x = &smp[s];
            for (k, &t) in TIMES.iter().enumerate() {
                let e = (tr[s][k][0] - x[1] * (-x[0] * t).exp()).abs() / x[1];
                assert!(e < 1e-7, "{m:?} sample {s} t {t}: {e:e}");
            }
        }
    }
}

#[test]
fn failing_samples_two_in_a_batch_and_failures_without_a_lane() {
    for m in [Method::KenCarp5, Method::Sdirk4, Method::Tsit5] {
        check_failures(m, &[0, 1], &[]); // two in one batch, the first two lanes
        check_failures(m, &[2], &[0]); // lane 2 fails early, lane 0 late
        check_failures(m, &[5], &[]);
    }
    // failures that name no lane (the multistep methods, Radau5): each sample alone finds the failing ones
    for m in [Method::Bdf, Method::Lsoda, Method::Radau5] {
        check_failures(m, &[5], &[]);
        check_failures(m, &[0, 1], &[6]);
    }
}

#[test]
fn a_step_limit_of_one_sample() {
    // a fast sample (k = 40) needs more explicit steps than the slow ones: with a limit between the two, the batch
    // fails without a lane; alone, only the fast sample does
    let c = decay();
    let a = c.reg_of("A").unwrap();
    let mut smp = samples(4);
    smp[2][0] = 40.0;
    let mut o = opts(1, Method::Tsit5);
    let alone = |s: &Vec<f64>, o: &ScanOptions| c.scan::<1>(None, &[0, 1], std::slice::from_ref(s), &[], &TIMES, &[a], o).unwrap().steps[0];
    let slow = (0..4).filter(|&i| i != 2).map(|i| alone(&smp[i], &o)).max().unwrap();
    let fast = alone(&smp[2], &o);
    assert!(fast > slow + 2, "{fast} {slow}");
    o.sim.max_steps = (slow + fast) / 2;
    let r = c.scan::<4>(None, &[0, 1], &smp, &[], &TIMES, &[a], &o).unwrap();
    assert_eq!(r.failed.iter().map(|f| f.is_some()).collect::<Vec<_>>(), [false, false, true, false], "{:?}", r.failed);
    let tr = r.trajectories.as_ref().unwrap();
    for s in [0, 1, 3] {
        for (k, &t) in TIMES.iter().enumerate() {
            assert!((tr[s][k][0] - smp[s][1] * (-smp[s][0] * t).exp()).abs() < 1e-8);
        }
    }
}

#[test]
fn reductions_with_one_time_rates_changes_quantiles() {
    let c = decay();
    let (a, d) = (c.reg_of("A").unwrap(), c.reg_of("d").unwrap());
    let smp = samples(7);
    // one output time: the integral is 0, the mean / max / min / last the value
    let r = c.scan::<4>(None, &[0, 1], &smp, &[], &[2.0], &[a, d], &opts(1, Method::KenCarp5)).unwrap();
    for (s, x) in smp.iter().enumerate() {
        let row = &r.trajectories.as_ref().unwrap()[s][0];
        assert!((row[0] - x[1] * (-2.0 * x[0]).exp()).abs() < 1e-8);
        assert_eq!([r.reduced[0][s][0], r.reduced[1][s][0], r.reduced[2][s][0], r.reduced[3][s][0]], [row[0]; 4]);
        assert_eq!(r.reduced[4][s][0], 0.0);
        // the reaction rate d = k A
        assert!((row[1] - x[0] * row[0]).abs() < 1e-15);
    }
    // a timed change of k (to 2) at t = 1.5, the same for every sample
    let r = c
        .scan::<4>(None, &[1], &[vec![1.0], vec![2.0]], &[(1.5, vec![(0, 2.0)])], &TIMES, &[a], &opts(1, Method::KenCarp5))
        .unwrap();
    for (s, a0) in [1.0, 2.0].iter().enumerate() {
        for (k, &t) in TIMES.iter().enumerate() {
            let want = if t <= 1.5 { a0 * (-0.5 * t).exp() } else { a0 * (-0.75f64).exp() * (-2.0 * (t - 1.5)).exp() };
            assert!((r.trajectories.as_ref().unwrap()[s][k][0] - want).abs() < 1e-8 * a0, "{s} {t}");
        }
    }
    // quantiles over the good samples: q = 0 the minimum, 1 the maximum, 0.5 the middle value
    let b = blowup();
    let a2 = b.reg_of("A").unwrap();
    let smp = blow_samples(&[5], &[]);
    let r = b.scan::<4>(None, &[0, 1, 2], &smp, &[], &TIMES, &[a2], &opts(1, Method::KenCarp5)).unwrap();
    let tr = r.trajectories.as_ref().unwrap();
    let q = r.quantiles(&[0.0, 0.5, 1.0], 1).unwrap();
    for k in 0..TIMES.len() {
        let mut col: Vec<f64> = (0..8).filter(|&s| s != 5).map(|s| tr[s][k][0]).collect();
        col.sort_by(|x, y| x.partial_cmp(y).unwrap());
        assert_eq!([q[0][k][0], q[1][k][0], q[2][k][0]], [col[0], col[3], col[6]]);
    }
    assert!(r.quantiles(&[1.5], 1).is_err());
    // no samples: NaN bands of the right shape
    let e = c.scan::<2>(None, &[0], &[], &[], &TIMES, &[a], &opts(1, Method::KenCarp5)).unwrap();
    let qe = e.quantiles(&[0.5], 1).unwrap();
    assert!(qe[0].len() == 6 && qe[0].iter().all(|r| r.len() == 1 && r[0].is_nan()));
}

#[test]
fn refused_inputs() {
    let c = decay();
    let a = c.reg_of("A").unwrap();
    let o = opts(1, Method::KenCarp5);
    let one = [vec![1.0]];
    assert!(c.scan::<2>(None, &[9], &one, &[], &TIMES, &[a], &o).is_err());
    assert!(c.scan::<2>(None, &[0, 0], &[vec![1.0, 1.0]], &[], &TIMES, &[a], &o).is_err());
    assert!(c.scan::<2>(None, &[0, 1], &one, &[], &TIMES, &[a], &o).is_err());
    assert!(c.scan::<2>(Some(&[1.0]), &[0], &one, &[], &TIMES, &[a], &o).is_err());
    assert!(c.scan::<2>(None, &[0], &one, &[], &[2.0, 1.0], &[a], &o).is_err());
    assert!(c.scan::<2>(None, &[0], &one, &[], &[], &[a], &o).is_err());
    assert!(c.scan::<2>(None, &[0], &one, &[], &TIMES, &[99_999], &o).is_err());
    assert!(c.scan::<2>(None, &[0], &one, &[(0.0, vec![(0, 1.0)])], &TIMES, &[a], &o).is_err());
    // with no samples the inputs are checked too
    assert!(c.scan::<2>(None, &[0], &[], &[], &[2.0, 1.0], &[a], &o).is_err());
    let empty = c.scan::<2>(None, &[0], &[], &[], &TIMES, &[a], &o).unwrap();
    assert!(empty.failed.is_empty() && empty.trajectories.unwrap().is_empty());
}

#[test]
fn simulate_changes_two_failing_lanes_of_one_batch() {
    // the replacement lane of the first failure is the second failing one: both are named, the others solved
    let c = blowup();
    let a = c.reg_of("A").unwrap();
    for m in [Method::KenCarp5, Method::Sdirk4, Method::Tsit5] {
        for (bad, late) in [(vec![0usize, 1], vec![]), (vec![2], vec![0usize])] {
            let smp = blow_samples(&bad, &late);
            let mut cs: Vec<[f64; 4]> = c.const_default.iter().map(|&v| [v; 4]).collect();
            for q in 0..4 {
                for k in 0..3 {
                    cs[k][q] = smp[q][k];
                }
            }
            let r = c.simulate_changes::<4>(Some(&cs), &[], &TIMES, &[a], &opts(1, m).sim).unwrap();
            let named: Vec<usize> = (0..4).filter(|&q| r.lane_errors[q].is_some()).collect();
            let mut want: Vec<usize> = bad.iter().chain(&late).copied().collect();
            want.sort();
            assert_eq!(named, want, "{m:?}");
        }
    }
}
