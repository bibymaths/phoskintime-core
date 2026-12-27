//! pkt-trf with the sparse factorisation forced ([`pkt_trf::Structure::Sparse`]) against SciPy 1.18.1's
//! `least_squares(method="trf", tr_solver="exact")` on the invented problems of `tools/gen_trf_refs.py` (fixture
//! `tests/fixtures/scipy_trf.json`), with the criteria of `tests/scipy.rs` (`scipy_cases/mod.rs`).

mod scipy_cases;

#[test]
fn sparse_matches_scipy() {
    scipy_cases::check_all_structure("scipy_trf.json", "structure sparse, default kernels", &[], Some(pkt_trf::Structure::Sparse));
}
