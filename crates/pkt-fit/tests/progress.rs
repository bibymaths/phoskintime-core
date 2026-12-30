//! [`FitHook`]: the results of a multistart and of one fit are the same bit for bit with and without callbacks at 1, 8
//! and 16 threads (ptrf, trf, de, de in lanes and across threads); each start has one `Begun` then one `Done`, `done` counts 1..total; cancel (by
//! `cancelled` or by an event returning false) ends the fit without a result.
use pkt_fit::fit::{
    fit_start, fit_start_with, fit_starts, fit_starts_with, FitEvent, FitHook, FitOptions, Optimizer, StartResult,
};
use pkt_problem::problem::Problem;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

fn problem() -> Problem {
    let meas: Vec<String> = (1..=6)
        .flat_map(|t| {
            let t = f64::from(t);
            let a = (-0.7 * t).exp();
            let b = 0.7 / (0.3 - 0.7) * ((-0.7 * t).exp() - (-0.3 * t).exp());
            [("oa", a), ("ob", b)].map(|(o, v)| format!(r#"{{"observable":"{o}","time":{t},"value":{}}}"#, v + 0.01 * (7.0 * t).sin()))
        })
        .collect();
    let par = |id: &str| format!(r#"{{"id":"{id}","scale":"log10","lower":0.001,"upper":100.0,"nominal":1.0,"estimate":true,"prior":null,"init_prior":null}}"#);
    let obs = |id: &str, x: &str| format!(r#"{{"id":"{id}","math":"{x}","transformation":"lin","noise":0.01,"distribution":"normal"}}"#);
    let p = format!(
        r#"{{"format":"phoskintime-core-problem/1","source":{{}},"t0":0.0,
"model":{{"format":"phoskintime-core-model/1","id":"chain2","source":{{"sbml_sha256":"0"}},
  "constants":[{{"id":"k1","value":1.0}},{{"id":"k2","value":1.0}}],"discrete":[],
  "states":[{{"id":"A","initial":1.0}},{{"id":"B","initial":0.0}}],"assignments":[],"initial_assignments":[],
  "reactions":[{{"id":"r1","rate":["*","k1","A"],"stoichiometry":[["A",-1],["B",1]]}},
    {{"id":"r2","rate":["*","k2","B"],"stoichiometry":[["B",-1]]}}],
  "rate_rules":[],"events":[],"observables":[{},{}],"breakpoints":[]}},
"measurements":[{}],"parameters":[{},{}]}}"#,
        obs("oa", "A"), obs("ob", "B"), meas.join(","), par("k1"), par("k2")
    );
    Problem::from_json(&p).unwrap()
}

#[derive(Default)]
struct Record {
    /// (begun, index, done, total, cost bits, status, residual evaluations)
    events: Mutex<Vec<(bool, usize, usize, usize, u64, &'static str, u64)>>,
}

impl FitHook for Record {
    fn event(&self, e: FitEvent<'_>) -> bool {
        self.events.lock().unwrap().push(match e {
            FitEvent::Begun { index, done, total } => (true, index, done, total, 0, "", 0),
            FitEvent::Done { index, done, total, result: r } => {
                (false, index, done, total, r.cost.to_bits(), r.status, r.residual_evals)
            }
        });
        true
    }
}

fn key(r: &StartResult) -> (Vec<u64>, u64, u64, u64, u64, &'static str, String) {
    let x = r.x.iter().map(|v| v.to_bits()).collect();
    (x, r.cost.to_bits(), r.iterations, r.residual_evals, r.jacobian_evals, r.status, r.termination.clone())
}

fn starts(n: usize) -> Vec<Vec<f64>> {
    (0..n).map(|k| vec![-0.8 + 0.07 * k as f64, -0.2 - 0.05 * k as f64]).collect()
}

fn options() -> Vec<FitOptions> {
    let mut out: Vec<FitOptions> = [Optimizer::Ptrf, Optimizer::Trf, Optimizer::De]
        .map(|optimizer| FitOptions { optimizer, ..FitOptions::default() })
        .into();
    // and the differential evolution with its members in lanes
    let mut lanes = out[2].clone();
    lanes.de.lanes = 4;
    out.push(lanes.clone());
    // and with its generations across threads
    lanes.de.threads = 4;
    out.push(lanes);
    out
}

#[test]
fn callbacks_change_no_result_and_count_the_starts() {
    let p = problem();
    let xs = starts(20);
    for o in options() {
        let plain: Vec<_> = fit_starts(&p, &xs, &o, 1).iter().map(key).collect();
        for threads in [1, 8, 16] {
            let hook = Record::default();
            let with = fit_starts_with(&p, &xs, &o, threads, &hook).unwrap();
            assert_eq!(with.iter().map(key).collect::<Vec<_>>(), plain);
            assert_eq!(fit_starts(&p, &xs, &o, threads).iter().map(key).collect::<Vec<_>>(), plain);
            let events = hook.events.into_inner().unwrap();
            assert_eq!(events.len(), 2 * xs.len());
            assert!(events.iter().all(|e| e.3 == xs.len()));
            let done: Vec<usize> = events.iter().filter(|e| !e.0).map(|e| e.2).collect();
            assert_eq!(done, (1..=xs.len()).collect::<Vec<_>>());
            for (k, r) in with.iter().enumerate() {
                let of: Vec<_> = events.iter().filter(|e| e.1 == k).collect();
                assert_eq!(of.iter().map(|e| e.0).collect::<Vec<_>>(), [true, false], "start {k}");
                assert_eq!((of[1].4, of[1].5, of[1].6), (r.cost.to_bits(), r.status, r.residual_evals));
            }
        }
        let one = fit_start_with(&p, &xs[0], &[], &o, &Record::default()).unwrap();
        assert_eq!(key(&one), key(&fit_start(&p, &xs[0], &o)));
    }
}

/// Cancels once `cancelled` has been asked more than `asks` times, or refuses the event number `refuse`.
struct Cancel {
    asks: usize,
    refuse: usize,
    asked: AtomicUsize,
    events: AtomicUsize,
}

impl Cancel {
    fn new(asks: usize, refuse: usize) -> Self {
        Cancel { asks, refuse, asked: AtomicUsize::new(0), events: AtomicUsize::new(0) }
    }
}

impl FitHook for Cancel {
    fn cancelled(&self) -> bool {
        self.asked.fetch_add(1, Ordering::SeqCst) >= self.asks
    }
    fn event(&self, _: FitEvent<'_>) -> bool {
        self.events.fetch_add(1, Ordering::SeqCst) + 1 != self.refuse
    }
}

#[test]
fn cancel_gives_no_result() {
    let p = problem();
    let xs = starts(20);
    for o in options() {
        for threads in [1, 8] {
            // before anything, inside a start's evaluations, and by an event
            for hook in [Cancel::new(0, 0), Cancel::new(4, 0), Cancel::new(usize::MAX, 3)] {
                assert!(fit_starts_with(&p, &xs, &o, threads, &hook).is_none(), "{}", o.optimizer.name());
                assert!(hook.events.load(Ordering::SeqCst) < 2 * xs.len());
            }
        }
        for hook in [Cancel::new(0, 0), Cancel::new(3, 0), Cancel::new(usize::MAX, 2)] {
            assert!(fit_start_with(&p, &xs[0], &[], &o, &hook).is_none(), "{}", o.optimizer.name());
        }
        // a cancel inside the only start: no `Done`
        let hook = Cancel::new(3, 0);
        assert!(fit_start_with(&p, &xs[0], &[], &o, &hook).is_none());
        assert_eq!(hook.events.load(Ordering::SeqCst), 1);
    }
}
