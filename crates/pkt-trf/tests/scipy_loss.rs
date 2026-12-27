//! The robust losses against SciPy 1.18.1's `least_squares(method="trf", tr_solver="exact", loss=..., f_scale=...)`
//! on the problems of `tools/gen_trf_refs.py --loss` (fixture `tests/fixtures/scipy_trf_loss.json`): every case
//! with every loss and two f_scale values, held to the criteria of the linear loss (`scipy_cases/mod.rs`), and the
//! gradient at the start and at the solution.

mod scipy_cases;

use pkt_trf::{least_squares, InputError, Loss, LossKind, Options};

/// The cases that do NOT meet the criteria (169 of 176 do); ACCEPTANCE.md's B5 loss check is therefore not met in
/// full. Robust losses clamp the Gauss-Newton row weight `rho' + 2 rho'' f^2` at machine epsilon, so outlier rows
/// get residuals of order 1e7 beside Jacobian rows of order 1e-8, and the linear algebra's rounding (this crate's
/// staircase QR, SciPy's gesdd) shows in the iterates:
/// - `rosenbrock_bounded/huber/0.1`, `exp_x0_on_bound/arctan/0.1`, `sinusoid_m300/arctan/1.5`: the same counts,
///   x within 1e-8 (1.1e-9 at most), an iterate's cost 1.9e-10 to 3.6e-9 apart (rule: 1e-10);
/// - `zero_column_bounded/cauchy/1.5`: faer's SVD gives 1.3e-16 where gesdd keeps the zero column's singular value
///   at exactly 0, so the step moves along the null direction and the path differs (final cost 1.4e-11 apart);
/// - `rosenbrock_max_nfev/{huber,cauchy,arctan}/1.5`: decided by rounding (SciPy disagrees with itself) and stopped
///   by the budget, so the final costs differ.
const NOT_MET: [&str; 7] = [
    "rosenbrock_bounded/huber/0.1",
    "exp_x0_on_bound/arctan/0.1",
    "zero_column_bounded/cauchy/1.5",
    "sinusoid_m300/arctan/1.5",
    "rosenbrock_max_nfev/huber/1.5",
    "rosenbrock_max_nfev/cauchy/1.5",
    "rosenbrock_max_nfev/arctan/1.5",
];

#[test]
fn losses_match_scipy() {
    scipy_cases::check_all_not_met("scipy_trf_loss.json", "robust losses, default kernels", &NOT_MET);
}

/// `rows`: the residuals past it keep the linear loss (with every row past it, the linear cost), and the input
/// refusals.
#[test]
fn loss_rows_and_refusals() {
    let f = scipy_cases::fixtures();
    let c = f["cases"].as_array().unwrap().iter().find(|c| c["name"] == "exp_active_bound").unwrap();
    let (x0, lb, ub) = (scipy_cases::vecf(&c["x0"]), scipy_cases::vecf(&c["lb"]), scipy_cases::vecf(&c["ub"]));
    let run = |o: &Options| {
        let mut p = scipy_cases::Case::new("exp_decay", &c["data"], x0.len());
        least_squares(&mut p, &x0, &lb, &ub, o)
    };
    let linear = run(&Options::default()).unwrap();
    for kind in LossKind::ALL {
        // no robust row: the linear run's points and cost up to the summation order
        let none = run(&Options { loss: Some(Loss { kind, f_scale: 0.1, rows: Some(0) }), ..Default::default() }).unwrap();
        assert_eq!((none.nfev, none.njev), (linear.nfev, linear.njev), "{kind:?}");
        assert_eq!(none.x, linear.x, "{kind:?}");
        assert!((none.cost - linear.cost).abs() <= 1e-12 * linear.cost, "{kind:?}");
        // a loss on the first 5 rows lies between
        let o = Options { loss: Some(Loss { kind, f_scale: 0.01, rows: Some(5) }), max_nfev: Some(1), ..Default::default() };
        let some = run(&o).unwrap();
        let by_hand = Loss::new(kind, 0.01).cost(&some.fun[..5]) + 0.5 * some.fun[5..].iter().map(|v| v * v).sum::<f64>();
        assert!((some.cost - by_hand).abs() <= 1e-12 * by_hand, "{kind:?}: {} {by_hand}", some.cost);
    }
    let bad = |loss, secant| run(&Options { loss: Some(loss), secant, ..Default::default() }).unwrap_err();
    let l = Loss::new(LossKind::Cauchy, 1.0);
    for loss in [Loss { f_scale: 0.0, ..l }, Loss { f_scale: f64::NAN, ..l }, Loss { rows: Some(25), ..l }] {
        assert!(matches!(bad(loss, 0), InputError::Loss(_)), "{loss:?}");
    }
    assert!(matches!(bad(l, 1), InputError::Loss(_)));
}
