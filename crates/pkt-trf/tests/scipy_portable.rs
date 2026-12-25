//! The SciPy comparison of `tests/scipy.rs` with the portable kernels (the wasm32 path) forced on.

mod scipy_cases;

#[test]
fn matches_scipy_portable_kernels() {
    pkt_trf::kernels::force_portable(true);
    scipy_cases::check_all("portable kernels");
}
