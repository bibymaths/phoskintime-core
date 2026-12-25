//! Fuzz: the whole solver with the structured factorisation against the dense one on 3000 invented block-angular
//! least-squares problems (random blocks, global columns, rows, bounds and starts; SciPy's default tolerances):
//! the decisions must agree — status, nfev, njev, iterations, the step kinds and the active set — and the final cost
//! within 1e-10 relative. Small problems use [`Structure::Forced`]; every fifth is large enough for
//! [`Structure::Auto`] to choose the structure itself.

mod structured_cases;

use pkt_trf::{least_squares, Options, Structure};
use structured_cases::*;

#[test]
fn decisions_agree_on_3000_problems() {
    let (mut structured, mut dense_fallbacks, mut runs) = (0usize, 0usize, 0usize);
    let mut auto_structured = 0usize;
    let mut worst_cost = 0.0f64;
    let mut statuses = std::collections::BTreeMap::new();
    for seed in 0..3000u64 {
        let mut r = Rng(seed.wrapping_mul(0x2545F4914F6CDD1D) + 11);
        let large = seed % 5 == 0;
        let (nb, bmax) = if large { (r.int(6, 12), 6) } else { (r.int(1, 8), r.int(1, 6)) };
        let ng = r.int(0, 4);
        let rpp = r.int(1, 3);
        let mk = || Sites::new(seed, nb, 1, bmax, ng, rpp);
        let s = mk();
        let n = s.n;
        let bounded = r.u() < 0.6;
        let x0: Vec<f64> = s.x_true.iter().map(|v| v + 1.2 * r.s()).collect();
        let (lb, ub): (Vec<f64>, Vec<f64>) = if bounded {
            x0.iter()
                .map(|&v| {
                    // some bounds tight around the start (active at the solution), some one-sided
                    let lo = if r.u() < 0.2 { f64::NEG_INFINITY } else { v - 0.05 - 1.5 * r.u() };
                    let hi = if r.u() < 0.2 { f64::INFINITY } else { v + 0.05 + 1.5 * r.u() };
                    (lo, hi)
                })
                .unzip()
        } else {
            (vec![f64::NEG_INFINITY; n], vec![f64::INFINITY; n])
        };
        let x_scale = if r.u() < 0.3 { Some((0..n).map(|_| 0.2 + 2.0 * r.u()).collect()) } else { None };
        let mut o = Options { structure: Structure::Dense, x_scale, ..Options::default() };
        let d = least_squares(&mut mk(), &x0, &lb, &ub, &o).unwrap();
        o.structure = if large && n >= pkt_trf::block::AUTO_MIN_N { Structure::Auto } else { Structure::Forced };
        let st = least_squares(&mut mk(), &x0, &lb, &ub, &o).unwrap();
        let tag = format!("seed {seed}: n {n} bounded {bounded} {:?}", o.structure);
        assert_eq!(d.status, st.status, "{tag}");
        assert_eq!((d.nfev, d.njev, d.iterations), (st.nfev, st.njev, st.iterations), "{tag}");
        assert_eq!(d.step_kinds, st.step_kinds, "{tag}");
        assert_eq!(d.active_mask, st.active_mask, "{tag}");
        let dc = (st.cost - d.cost).abs() / d.cost.abs().max(1e-300);
        assert!(dc <= 1e-10, "{tag}: cost {dc:e}");
        worst_cost = worst_cost.max(dc);
        structured += st.structured_factorizations;
        dense_fallbacks += st.dense_factorizations;
        if o.structure == Structure::Auto {
            auto_structured += st.structured_factorizations;
        }
        *statuses.entry(format!("{:?}", d.status)).or_insert(0usize) += 1;
        runs += 1;
    }
    println!(
        "{runs} problems agree: {structured} structured factorisations ({auto_structured} chosen by Auto), \
         {dense_fallbacks} dense; statuses {statuses:?}; worst cost rel {worst_cost:.1e}"
    );
    // coverage of the structured path (about 7 outer iterations per problem)
    assert!(structured > 5 * runs);
    assert!(auto_structured > 0);
}

