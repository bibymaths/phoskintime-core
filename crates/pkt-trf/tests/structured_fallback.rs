//! The fallback inside an outer iteration: when a structured subproblem solve gives up (here forced by the testing
//! hook `block::GIVE_UP_EVERY`, every third solve), the iteration is factored densely and continues there; the run's
//! decisions are still the dense run's (status, nfev, njev, iterations, active set) and the dense refactorisations
//! are counted. Its own test binary: the hook is process-wide.

mod structured_cases;

use pkt_trf::{least_squares, Options, Structure};
use std::sync::atomic::Ordering;
use structured_cases::*;

#[test]
fn giving_up_mid_iteration_falls_back_to_dense() {
    pkt_trf::block::GIVE_UP_EVERY.store(3, Ordering::Relaxed);
    let (mut refactored, mut structured) = (0usize, 0usize);
    for seed in 0..60u64 {
        let mut r = Rng(seed + 31);
        let nb = r.int(2, 8);
        let ng = r.int(0, 4);
        let mk = || Sites::new(seed, nb, 1, 6, ng, 2);
        let s = mk();
        let n = s.n;
        let bounded = seed % 2 == 0;
        let x0: Vec<f64> = s.x_true.iter().map(|v| v + r.s()).collect();
        let (lb, ub): (Vec<f64>, Vec<f64>) = if bounded {
            x0.iter().map(|&v| (v - 0.1 - r.u(), v + 0.1 + r.u())).unzip()
        } else {
            (vec![f64::NEG_INFINITY; n], vec![f64::INFINITY; n])
        };
        let mut o = Options { structure: Structure::Dense, ..Options::default() };
        let d = least_squares(&mut mk(), &x0, &lb, &ub, &o).unwrap();
        o.structure = Structure::Forced;
        let st = least_squares(&mut mk(), &x0, &lb, &ub, &o).unwrap();
        let tag = format!("seed {seed} n {n} bounded {bounded}");
        assert_eq!(d.status, st.status, "{tag}");
        assert_eq!((d.nfev, d.njev, d.iterations), (st.nfev, st.njev, st.iterations), "{tag}");
        assert_eq!(d.active_mask, st.active_mask, "{tag}");
        assert!((st.cost - d.cost).abs() <= 1e-10 * d.cost, "{tag}");
        refactored += st.dense_factorizations;
        structured += st.structured_factorizations;
    }
    pkt_trf::block::GIVE_UP_EVERY.store(0, Ordering::Relaxed);
    println!("{structured} structured factorisations, {refactored} dense refactorisations after giving up");
    assert!(refactored > 20);
}
