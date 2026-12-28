//! Fits in the browser: a `phoskintime-core` problem document and one fit per start ([`pkt_fit::fit::fit_start`]
//! with [`FitOptions::default`], the native defaults: ptrf and KenCarp5). A multistart is one call per start, so
//! that the JavaScript host can spread the starts over workers, report progress and cancel.
//!
//! Options (JSON object, every field optional): `"rtol"`, `"atol"`, `"ftol"`, `"xtol"`, `"gtol"`, `"max_nfev"`,
//! `"max_iter"`.

use pkt_fit::fit::{fit_start, FitOptions};
use pkt_problem::problem::Problem;
use serde_json::{json, Value};

/// A loaded problem.
pub struct FitProblem(Problem);

impl FitProblem {
    /// Load a problem document (JSON text).
    pub fn new(problem_json: &str) -> Result<FitProblem, String> {
        Problem::from_json(problem_json).map(FitProblem).map_err(|e| e.to_string())
    }

    /// The number of estimated parameters (the length of a start).
    pub fn n_x(&self) -> usize {
        self.0.n_x()
    }

    /// One fit from `x0` (on the parameter scales); the result as JSON text, the fields of the native per-start
    /// result without its wall time. Not-finite numbers are null.
    pub fn fit_start(&self, x0: &[f64], options_json: &str) -> Result<String, String> {
        let req: Value = serde_json::from_str(options_json).map_err(|e| format!("options JSON: {e}"))?;
        if x0.len() != self.0.n_x() || x0.iter().any(|v| !v.is_finite()) {
            return Err(format!("x0 must be {} finite values", self.0.n_x()));
        }
        let mut o = FitOptions::default();
        for (key, v) in req.as_object().ok_or("options must be an object")? {
            let number = || v.as_f64().filter(|x| *x >= 0.0).ok_or_else(|| format!("{key} must be a number >= 0"));
            match key.as_str() {
                "rtol" => o.sim.rtol = number()?,
                "atol" => o.sim.atol = number()?,
                "ftol" => o.ftol = number()?,
                "xtol" => o.xtol = number()?,
                "gtol" => o.gtol = number()?,
                "max_nfev" => o.max_nfev = number()? as u64,
                "max_iter" => o.max_iter = number()? as u64,
                _ => return Err(format!("unknown fit option {key:?}")),
            }
        }
        let r = fit_start(&self.0, x0, &o);
        Ok(json!({"x": r.x, "cost": r.cost, "data_cost": r.data_cost, "prior_cost": r.prior_cost, "nll": r.nll,
                  "termination": r.termination, "status": r.status, "converged": r.converged,
                  "iterations": r.iterations, "residual_evals": r.residual_evals,
                  "jacobian_evals": r.jacobian_evals, "failed_simulations": r.failed_simulations})
        .to_string())
    }
}
