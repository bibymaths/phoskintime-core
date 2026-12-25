//! pkt-trf against SciPy 1.18.1's `least_squares(method="trf", tr_solver="exact")` on the invented problems of
//! `tools/gen_trf_refs.py` (fixture `tests/fixtures/scipy_trf.json`); the criteria are in `scipy_cases/mod.rs`.

mod scipy_cases;

use pkt_trf::{least_squares_with_callback, Options};

#[test]
fn matches_scipy() {
    scipy_cases::check_all("default kernels");
}

/// The reflected step is taken in these cases (their iterates equal SciPy's, so SciPy takes it too).
#[test]
fn reflected_step_is_exercised() {
    let f = scipy_cases::fixtures();
    for name in ["rosenbrock_bounded", "exp_active_bound", "box_linear_one_sided"] {
        let c = f["cases"].as_array().unwrap().iter().find(|c| c["name"] == name).unwrap();
        let x0 = scipy_cases::vecf(&c["x0"]);
        let mut prob = scipy_cases::Case::new(c["problem"].as_str().unwrap(), &c["data"], x0.len());
        let sol = pkt_trf::least_squares(&mut prob, &x0, &scipy_cases::vecf(&c["lb"]), &scipy_cases::vecf(&c["ub"]), &Options::default()).unwrap();
        assert!(sol.step_kinds[1] > 0, "{name}: no reflected step taken: {:?}", sol.step_kinds);
    }
}

#[test]
#[ignore]
fn debug_case() {
    let name = std::env::var("CASE").unwrap();
    let f = scipy_cases::fixtures();
    let c = f["cases"].as_array().unwrap().iter().find(|c| c["name"] == name.as_str()).unwrap();
    let x0 = scipy_cases::vecf(&c["x0"]);
    let mut prob = scipy_cases::Case::new(c["problem"].as_str().unwrap(), &c["data"], x0.len());
    let sol = least_squares_with_callback(&mut prob, &x0, &scipy_cases::vecf(&c["lb"]), &scipy_cases::vecf(&c["ub"]), &Options::default(), &mut |it| {
        println!("{} {} {:?} {:?}", it.iteration, it.nfev, it.cost, it.x);
        false
    })
    .unwrap();
    println!("{:?}", sol);
}
