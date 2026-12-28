//! Profile likelihoods: `Problem.profile`, the restart walk of [`pktcore::profile`].

use crate::common::{py_err, Cancelled, Control, Real1, SimArgs};
use crate::fit::{thread_count, FitArgs};
use crate::problem::PyProblem;
use numpy::IntoPyArray;
use pktcore::profile::{profile_with, ProfileHook, ProfilePoint, ProfileSettings, Side, Stop};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::sync::Mutex;

/// The walk's callbacks on a [`Control`]: the first exception of a callable (or [`Cancelled`]) is kept and ends the
/// walk.
struct Hook {
    control: Control,
    error: Mutex<Option<PyErr>>,
}

impl Hook {
    /// Whether the walk goes on after `call`.
    fn run(&self, call: impl FnOnce(&Control) -> PyResult<()>) -> bool {
        if self.error.lock().unwrap().is_some() {
            return false;
        }
        // not under the lock: the callable takes the GIL, and may take long
        match call(&self.control) {
            Ok(()) => true,
            Err(e) => {
                self.error.lock().unwrap().get_or_insert(e);
                false
            }
        }
    }
}

impl ProfileHook for Hook {
    fn cancelled(&self) -> bool {
        !self.run(Control::check)
    }

    fn parameters_done(&self, done: usize, total: usize) -> bool {
        self.run(|c| c.progress(done, total))
    }
}

fn side_name(s: Side) -> &'static str {
    match s {
        Side::Below => "below",
        Side::Above => "above",
    }
}

fn stop_name(s: Stop) -> &'static str {
    match s {
        Stop::Crossed => "crossed",
        Stop::Bound => "bound",
        Stop::Failed => "failed",
        Stop::MaxPoints => "max_points",
        Stop::BelowReference => "below_reference",
        Stop::StoppedElsewhere => "stopped_elsewhere",
    }
}

fn point_dict<'py>(py: Python<'py>, q: &ProfilePoint) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("index", q.index)?;
    d.set_item("side", side_name(q.side))?;
    d.set_item("value", q.value)?;
    d.set_item("x", q.x.clone().into_pyarray(py))?;
    d.set_item("cost", q.cost)?;
    d.set_item("delta", q.delta)?;
    d.set_item("ok", q.ok)?;
    d.set_item("step_number", q.step_number)?;
    d.set_item("best_restart", q.best_restart)?;
    d.set_item("n_failed", q.n_failed)?;
    d.set_item("n_agree", q.n_agree)?;
    d.set_item("jump", q.jump)?;
    d.set_item("predictor_error", q.predictor_error)?;
    d.set_item("branch_jump", q.branch_jump)?;
    Ok(d)
}

#[pymethods]
impl PyProblem {
    /// Profile likelihoods of the parameters `indices` (into x) from `x_ref`, whose cost (½ Σ r², priors included)
    /// is `cost_ref`: each parameter is held at a walk of values towards each bound and the others are refitted
    /// from the previous point and `restarts` jittered copies of it (`pktcore::profile`, where the walk, the step
    /// rule, `jitter` and the diagnostics are defined). The profile value `delta` is `(cost - cost_ref) / factor`;
    /// a side ends when it reaches `threshold`, its bound, `max_points`, or no refit converges at `min_step`; a
    /// value below `-abort_below` ends the whole walk (the reference is not the minimum). The refit options are
    /// `fit_start`'s, except that `max_nfev` defaults to 200.
    ///
    /// `threads` (0: every core) run the refits of all parameters, sides and restarts of a step; the result is the
    /// same for any number. `progress(done, total)` counts the finished parameters; `cancel()` is asked before
    /// every refit (from the refits' threads) and a true value raises `phoskintime_core.Cancelled`.
    ///
    /// Returns a dict: `points` (in the order found; per point `index`, `side` ('below' or 'above'), `value`, `x`,
    /// `cost`, `delta`, `ok`, `step_number`, `best_restart`, `n_failed`, `n_agree`, `jump`, `predictor_error`,
    /// `branch_jump`), `stops` (`index`, `side`, `reason`: `crossed`, `bound`, `failed`, `max_points`,
    /// `below_reference`, `stopped_elsewhere`), `intervals` (`{index: (lower, upper)}`, linear between the points
    /// around the crossing of `threshold`, None where a side did not cross; meaningless when `beat` is not None),
    /// `beat` (the lowest point below the reference, else None), `n_refits`, `unresolved` and `branch_jumps`
    /// (indices into `points`).
    #[pyo3(signature = (x_ref, indices, *, cost_ref, threshold, factor, abort_below=None, restarts=8,
                        jitter=vec![0.5, 2.0, 6.0], initial_step=0.1, min_step=0.01, max_step=1.0, step_factor=2.0,
                        max_cost_fraction=0.2, max_points=100, seed=42, predictor=false, agree_fraction=1e-3,
                        jump_tolerance=0.5, threads=0, progress=None, cancel=None, optimizer=None, ptrf_structure=None,
                        ptrf_secant=None, ptrf_tr_solver=None, ftol=None, xtol=None, gtol=None, max_nfev=None,
                        max_iter=None, rtol=None, atol=None, method=None, max_steps=None, newton_tol=None))]
    #[allow(clippy::too_many_arguments)]
    fn profile<'py>(
        &self,
        py: Python<'py>,
        x_ref: Real1,
        indices: Vec<usize>,
        cost_ref: f64,
        threshold: f64,
        factor: f64,
        abort_below: Option<f64>,
        restarts: usize,
        jitter: Vec<f64>,
        initial_step: f64,
        min_step: f64,
        max_step: f64,
        step_factor: f64,
        max_cost_fraction: f64,
        max_points: usize,
        seed: u64,
        predictor: bool,
        agree_fraction: f64,
        jump_tolerance: f64,
        threads: usize,
        progress: Option<Py<PyAny>>,
        cancel: Option<Py<PyAny>>,
        optimizer: Option<String>,
        ptrf_structure: Option<String>,
        ptrf_secant: Option<usize>,
        ptrf_tr_solver: Option<String>,
        ftol: Option<f64>,
        xtol: Option<f64>,
        gtol: Option<f64>,
        max_nfev: Option<u64>,
        max_iter: Option<u64>,
        rtol: Option<f64>,
        atol: Option<f64>,
        method: Option<String>,
        max_steps: Option<usize>,
        newton_tol: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let x_ref = x_ref.0;
        let args = FitArgs {
            optimizer, ptrf_structure, ptrf_secant, ptrf_tr_solver, ftol, xtol, gtol, max_nfev, max_iter, sim: SimArgs { rtol, atol, method, max_steps, newton_tol },
            // the walk refits with the linear loss (its cost is ½ Σ r²)
            loss: None, loss_scale: None,
        };
        let mut fit = args.options().map_err(py_err)?;
        let defaults = ProfileSettings::default();
        // the walk's own evaluation limit (the tolerances' defaults are the fit's)
        if max_nfev.is_none() {
            fit.max_nfev = defaults.fit.max_nfev;
        }
        let s = ProfileSettings {
            restarts, jitter, initial_step, min_step, max_step, step_factor, max_cost_fraction, max_points, seed, fit,
            threads: thread_count(threads, usize::MAX), predictor, agree_fraction, jump_tolerance,
        };
        let hook = Hook { control: Control::new(py, progress, cancel)?, error: Mutex::new(None) };
        let p = &self.problem;
        let r = py
            .detach(|| profile_with(p, &x_ref, &indices, cost_ref, threshold, factor, abort_below, &s, &hook))
            .map_err(py_err)?;
        if let Some(e) = hook.error.into_inner().unwrap() {
            return Err(e);
        }
        let r = r.ok_or_else(|| Cancelled::new_err("cancelled"))?;
        let d = PyDict::new(py);
        let points = PyList::empty(py);
        for q in &r.points {
            points.append(point_dict(py, q)?)?;
        }
        d.set_item("points", points)?;
        let stops = PyList::empty(py);
        for &(index, side, why) in &r.stopped {
            let sd = PyDict::new(py);
            sd.set_item("index", index)?;
            sd.set_item("side", side_name(side))?;
            sd.set_item("reason", stop_name(why))?;
            stops.append(sd)?;
        }
        d.set_item("stops", stops)?;
        let intervals = PyDict::new(py);
        for &i in &indices {
            intervals.set_item(i, r.interval(i, x_ref[i], threshold))?;
        }
        d.set_item("intervals", intervals)?;
        d.set_item("beat", r.beat.as_ref().map(|q| point_dict(py, q)).transpose()?)?;
        d.set_item("n_refits", r.n_refits)?;
        d.set_item("unresolved", r.unresolved)?;
        d.set_item("branch_jumps", r.branch_jumps)?;
        Ok(d)
    }
}

/// Nothing to add to the module: the method above is part of `Problem`.
pub(crate) fn register(_m: &Bound<'_, PyModule>) -> PyResult<()> {
    Ok(())
}
