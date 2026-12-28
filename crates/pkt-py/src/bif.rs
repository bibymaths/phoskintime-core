//! Bifurcation analysis (`pkt-bif`): `bif_continue(model, request)` and `bif_hybrid(model, request)`, each taking the
//! model's text (core JSON or SBML) and a JSON request and returning the JSON result (`pkt-bif/1`; keys and
//! defaults: `pkt_bif::api`). The work runs detached from the interpreter. Errors raise `InputError`.

use pyo3::prelude::*;

use crate::common::exceptions::InputError;

/// Equilibrium continuation in one parameter, events per regime (`pkt_bif::api::continue_json`).
#[pyfunction]
fn bif_continue(py: Python<'_>, model: String, request: String) -> PyResult<String> {
    py.detach(move || pkt_bif::api::continue_json(&model, &request)).map_err(InputError::new_err)
}

/// A hybrid cycle through events (`pkt_bif::api::hybrid_json`).
#[pyfunction]
fn bif_hybrid(py: Python<'_>, model: String, request: String) -> PyResult<String> {
    py.detach(move || pkt_bif::api::hybrid_json(&model, &request)).map_err(InputError::new_err)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(bif_continue, m)?)?;
    m.add_function(wrap_pyfunction!(bif_hybrid, m)?)?;
    Ok(())
}
