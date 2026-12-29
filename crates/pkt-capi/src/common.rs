//! The simulation and fit settings and the check of x, as pkt-py has them.

use crate::value::Args;
use crate::{input, Failure};
use pktcore::fit::{FitOptions, Optimizer};
use pktcore::problem::Problem;
use pktcore::rk::Method;
use pktcore::{CoreError, SimOptions};

pub fn method_names() -> Vec<&'static str> {
    Method::ALL.iter().map(|m| m.name()).collect()
}

pub fn optimizer_names() -> Vec<&'static str> {
    Optimizer::ALL.iter().map(|o| o.name()).collect()
}

/// Simulation settings; `None` keeps the default of the class (`Problem`: the fit's; `Model`: `SimOptions`).
#[derive(Debug, Clone, Default)]
pub struct SimArgs {
    pub rtol: Option<f64>,
    pub atol: Option<f64>,
    pub method: Option<String>,
    pub max_steps: Option<usize>,
    pub newton_tol: Option<f64>,
}

impl SimArgs {
    /// The arguments `rtol`, `atol`, `method`, `max_steps`, `newton_tol` (absent ones: None).
    pub fn of(a: &Args) -> Result<SimArgs, Failure> {
        Ok(SimArgs {
            rtol: a.opt_f64("rtol")?,
            atol: a.opt_f64("atol")?,
            method: a.opt_str("method")?,
            max_steps: a.opt_usize("max_steps")?,
            newton_tol: a.opt_f64("newton_tol")?,
        })
    }

    pub fn options(&self) -> Result<SimOptions, CoreError> {
        self.over(FitOptions::default().sim)
    }

    pub fn over(&self, mut o: SimOptions) -> Result<SimOptions, CoreError> {
        if let Some(v) = self.rtol {
            o.rtol = v;
        }
        if let Some(v) = self.atol {
            o.atol = v;
        }
        if let Some(m) = &self.method {
            o.method = Method::from_name(m).ok_or_else(|| {
                CoreError::Input(format!("unknown integration method '{m}' (one of {})", method_names().join(", ")))
            })?;
        }
        if let Some(n) = self.max_steps {
            o.max_steps = n;
        }
        if let Some(v) = self.newton_tol {
            if v.is_nan() || v <= 0.0 {
                return Err(CoreError::Input(format!("newton_tol must be > 0, got {v}")));
            }
            o.newton_tol = v;
        }
        Ok(o)
    }
}

/// x must have one finite value per estimated parameter.
pub fn check_x(p: &Problem, x: &[f64], what: &str) -> Result<(), CoreError> {
    if x.len() != p.n_x() {
        return Err(CoreError::Input(format!("{what} has {} values, the problem estimates {}", x.len(), p.n_x())));
    }
    if let Some(k) = x.iter().position(|v| !v.is_finite()) {
        return Err(CoreError::Input(format!("{what}[{k}] = {} is not finite", x[k])));
    }
    Ok(())
}

pub fn finite(v: f64, what: &str) -> Result<f64, CoreError> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(CoreError::Input(format!("{what} = {v} is not finite")))
    }
}

pub fn threads_of(threads: usize) -> usize {
    match threads {
        0 => std::thread::available_parallelism().map_or(1, |v| v.get()),
        t => t,
    }
}

pub fn unknown(method: &str) -> Failure {
    input(format!("internal: unknown call '{method}'"))
}
