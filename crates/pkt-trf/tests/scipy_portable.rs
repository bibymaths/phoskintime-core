//! The SciPy comparisons of `tests/scipy.rs` and `tests/scipy_lsmr.rs` with the portable kernels (the wasm32 path)
//! forced on (one test: the switch is global to the process).

mod scipy_cases;

#[test]
fn matches_scipy_portable_kernels() {
    pkt_trf::kernels::force_portable(true);
    scipy_cases::check_all("portable kernels");
    // the cases of tests/scipy_lsmr.rs's REPORTED
    scipy_cases::check_all_reporting("scipy_trf_lsmr.json", "lsmr, portable kernels", &["powell_bounded"]);
}
