//! Global sensitivity analysis (B8): the designs and estimators of `pktcore::gsa` on flat row-major arrays;
//! `phoskintime_core.gsa` is the Python surface (shapes, scaling, metrics). The evaluation is `Model.scan`.

use crate::common::{py_err, Real1, Real2};
use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pktcore::gsa::{self, Resamples};
use pktcore::CoreError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// A flat row-major matrix and its column count.
fn matrix(x: Real2) -> (Vec<f64>, usize) {
    let cols = x.0.first().map_or(0, Vec::len);
    (x.0.into_iter().flatten().collect(), cols)
}

fn rows<'py>(py: Python<'py>, flat: Vec<f64>, cols: usize) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let n = flat.len() / cols.max(1);
    let a = Array2::from_shape_vec((n, cols), flat).map_err(|e| py_err(CoreError::Input(format!("internal: {e}"))))?;
    Ok(a.into_pyarray(py))
}

fn identity(groups: Option<Vec<usize>>, d: usize) -> PyResult<Vec<usize>> {
    match groups {
        None => Ok((0..d).collect()),
        Some(g) if g.len() == d => Ok(g),
        Some(g) => Err(py_err(CoreError::Input(format!("{} groups for {d} parameters", g.len())))),
    }
}

/// The size limit of the core before an identity grouping of `d` is built.
fn checked_dim(d: usize) -> PyResult<usize> {
    if d > gsa::SOBOL_MAX_DIM {
        return Err(py_err(CoreError::Input(format!("at most {} parameters, not {d}", gsa::SOBOL_MAX_DIM))));
    }
    Ok(d)
}

#[pyfunction]
fn gsa_morris_sample<'py>(
    py: Python<'py>,
    d: usize,
    trajectories: usize,
    levels: usize,
    seed: u64,
    groups: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let g = identity(groups, checked_dim(d)?)?;
    let out = py.detach(|| gsa::morris_sample_grouped(&g, trajectories, levels, seed)).map_err(py_err)?;
    rows(py, out, d)
}

#[pyfunction]
fn gsa_morris_select(py: Python<'_>, cube: Real2, points: usize, k: usize) -> PyResult<Vec<usize>> {
    let (c, d) = matrix(cube);
    py.detach(|| gsa::morris_select(&c, d, points, k)).map_err(py_err)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gsa_saltelli<'py>(
    py: Python<'py>,
    d: usize,
    n: usize,
    seed: Option<u64>,
    second_order: bool,
    skip: usize,
    groups: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let g = identity(groups, checked_dim(d)?)?;
    let out = py.detach(|| gsa::saltelli_grouped(&g, n, seed, second_order, skip)).map_err(py_err)?;
    rows(py, out, d)
}

#[pyfunction]
fn gsa_fast_sample<'py>(
    py: Python<'py>,
    d: usize,
    n: usize,
    m: usize,
    seed: u64,
    phases: Option<Real1>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let phases = phases.map(|p| p.0);
    let out = py.detach(|| gsa::fast_sample(d, n, m, seed, phases.as_deref())).map_err(py_err)?;
    rows(py, out, d)
}

#[pyfunction]
fn gsa_lhs<'py>(py: Python<'py>, d: usize, n: usize, seed: u64) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let out = py.detach(|| gsa::lhs(d, n, seed)).map_err(py_err)?;
    rows(py, out, d)
}

#[pyfunction]
fn gsa_random<'py>(py: Python<'py>, d: usize, n: usize, seed: u64) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let out = py.detach(|| gsa::random(d, n, seed)).map_err(py_err)?;
    rows(py, out, d)
}

fn resamples<'a>(given: &'a Option<Vec<usize>>, count: usize, seed: u64) -> Resamples<'a> {
    match given {
        Some(r) => Resamples::Given(r, count),
        None => Resamples::Seed(seed, count),
    }
}

fn entry<'py>(py: Python<'py>, d: &Bound<'py, PyDict>, name: &str, v: Vec<f64>) -> PyResult<()> {
    d.set_item(name, PyArray1::from_vec(py, v))
}

/// `y` is `(points, elements)`; the arrays are flat, `(d, elements)` row-major (S2: `(d, d, elements)`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gsa_sobol_indices<'py>(
    py: Python<'py>,
    y: Real2,
    d: usize,
    second_order: bool,
    conf_level: f64,
    count: usize,
    seed: u64,
    given: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (y, elements) = matrix(y);
    checked_dim(d)?;
    let r = py
        .detach(|| gsa::sobol_indices(&y, elements, d, second_order, conf_level, resamples(&given, count, seed)))
        .map_err(py_err)?;
    let out = PyDict::new(py);
    entry(py, &out, "S1", r.s1)?;
    entry(py, &out, "S1_conf", r.s1_conf)?;
    entry(py, &out, "ST", r.st)?;
    entry(py, &out, "ST_conf", r.st_conf)?;
    if let (Some(s2), Some(c)) = (r.s2, r.s2_conf) {
        entry(py, &out, "S2", s2)?;
        entry(py, &out, "S2_conf", c)?;
    }
    Ok(out)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gsa_morris_effects<'py>(
    py: Python<'py>,
    cube: Real2,
    y: Real2,
    levels: usize,
    conf_level: f64,
    count: usize,
    seed: u64,
    given: Option<Vec<usize>>,
    groups: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (cube, d) = matrix(cube);
    let (y, elements) = matrix(y);
    let g = identity(groups, checked_dim(d)?)?;
    let r = py
        .detach(|| {
            gsa::morris_effects_grouped(&cube, &g, &y, elements, levels, conf_level, resamples(&given, count, seed))
        })
        .map_err(py_err)?;
    let out = PyDict::new(py);
    entry(py, &out, "mu", r.mu)?;
    entry(py, &out, "mu_star", r.mu_star)?;
    entry(py, &out, "sigma", r.sigma)?;
    entry(py, &out, "mu_star_conf", r.mu_star_conf)?;
    Ok(out)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gsa_fast_indices<'py>(
    py: Python<'py>,
    y: Real2,
    d: usize,
    m: usize,
    conf_level: f64,
    count: usize,
    seed: u64,
    given: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (y, elements) = matrix(y);
    checked_dim(d)?;
    let r = py
        .detach(|| gsa::fast_indices(&y, elements, d, m, conf_level, resamples(&given, count, seed)))
        .map_err(py_err)?;
    let out = PyDict::new(py);
    entry(py, &out, "S1", r.s1)?;
    entry(py, &out, "S1_conf", r.s1_conf)?;
    entry(py, &out, "ST", r.st)?;
    entry(py, &out, "ST_conf", r.st_conf)?;
    Ok(out)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gsa_morris_sample, m)?)?;
    m.add_function(wrap_pyfunction!(gsa_morris_select, m)?)?;
    m.add_function(wrap_pyfunction!(gsa_saltelli, m)?)?;
    m.add_function(wrap_pyfunction!(gsa_fast_sample, m)?)?;
    m.add_function(wrap_pyfunction!(gsa_lhs, m)?)?;
    m.add_function(wrap_pyfunction!(gsa_random, m)?)?;
    m.add_function(wrap_pyfunction!(gsa_sobol_indices, m)?)?;
    m.add_function(wrap_pyfunction!(gsa_morris_effects, m)?)?;
    m.add_function(wrap_pyfunction!(gsa_fast_indices, m)?)?;
    Ok(())
}
