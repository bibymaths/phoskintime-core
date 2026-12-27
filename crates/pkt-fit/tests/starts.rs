//! Start designs (ACCEPTANCE.md R, B5): the same seed gives the same bits (from any thread), every point is within
//! the bounds, a Latin hypercube has exactly one point in each of the n strata of every dimension on the dimension's
//! scale, and `start` is the start values. The statistical check is `python/tests/test_starts.py`.

use pkt_fit::starts::{design, Sampling, MIN_BOUND};

const LOWER: [f64; 5] = [1e-4, -12.0, 0.0, 0.5, f64::NEG_INFINITY];
const UPPER: [f64; 5] = [1e3, 0.87, 10.0, 0.5, 1.0];
const START: [f64; 5] = [1.0, 0.0, 2.0, 0.5, 0.25];
const LOG: [bool; 5] = [true, false, true, true, false];

fn run(n: usize, s: Sampling, seed: u64) -> Vec<Vec<f64>> {
    design(&LOWER, &UPPER, &START, &LOG, n, s, seed).unwrap()
}

fn bits(rows: &[Vec<f64>]) -> Vec<u64> {
    rows.iter().flatten().map(|v| v.to_bits()).collect()
}

#[test]
fn same_seed_same_bits_within_bounds() {
    for s in Sampling::ALL {
        let a = run(257, s, 3);
        let others: Vec<_> = (0..8).map(|_| std::thread::spawn(move || bits(&run(257, s, 3)))).collect();
        for t in others {
            assert_eq!(t.join().unwrap(), bits(&a), "{s:?}");
        }
        if s != Sampling::Start {
            assert_ne!(bits(&run(257, s, 4)), bits(&a), "{s:?}");
        }
        for row in &a {
            for j in 0..4 {
                assert!(row[j] >= LOWER[j] && row[j] <= UPPER[j], "{s:?} {j} {}", row[j]);
            }
            // an infinite bound: the start value
            assert_eq!(row[4], START[4], "{s:?}");
        }
    }
    assert_eq!(run(3, Sampling::Start, 9), vec![START.to_vec(); 3]);
}

#[test]
fn latin_hypercube_has_one_point_per_stratum() {
    for s in [Sampling::LoguniformLhs, Sampling::UniformLhs] {
        for n in [1, 2, 7, 100, 1000] {
            for seed in 0..20 {
                let rows = run(n, s, seed);
                for j in 0..3 {
                    let log = s == Sampling::LoguniformLhs && LOG[j];
                    let lo = if log && LOWER[j] <= 0.0 { MIN_BOUND } else { LOWER[j] };
                    let f = |v: f64| if log { v.ln() } else { v };
                    let mut strata: Vec<usize> =
                        rows.iter().map(|r| ((f(r[j]) - f(lo)) / (f(UPPER[j]) - f(lo)) * n as f64) as usize).collect();
                    strata.sort_unstable();
                    assert_eq!(strata, (0..n).collect::<Vec<_>>(), "{s:?} n {n} seed {seed} dim {j}");
                }
            }
        }
    }
}

#[test]
fn independent_runs_do_not_depend_on_their_number() {
    for s in [Sampling::Loguniform, Sampling::Uniform] {
        assert_eq!(bits(&run(10, s, 1)), bits(&run(100, s, 1)[..10]));
    }
}

#[test]
fn refusals() {
    assert!(design(&[1.0], &[0.0], &[0.5], &[false], 2, Sampling::Uniform, 0).is_err());
    assert!(design(&[f64::NAN], &[1.0], &[0.5], &[false], 2, Sampling::Uniform, 0).is_err());
    assert!(design(&[0.0], &[1.0], &[0.5], &[false, true], 2, Sampling::Uniform, 0).is_err());
    assert!(design(&[0.0], &[1e-12], &[0.0], &[true], 2, Sampling::Loguniform, 0).is_err());
    assert_eq!(Sampling::from_name("LOGUNIFORM_LHS"), Some(Sampling::default()));
}
