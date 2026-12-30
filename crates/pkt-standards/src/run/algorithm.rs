//! KiSAO ids as the core's methods and settings.
//!
//! | KiSAO | algorithm | core |
//! |---|---|---|
//! | 0000019, 0000433, 0000496 | CVODE, CVODE-like, CVODES | `bdf` |
//! | 0000288, 0000535 | BDF, VODE | `bdf` |
//! | 0000088, 0000089, 0000094, 0000560 | LSODA, LSODAR, Livermore solver, LSODA/LSODAR | `lsoda` |
//! | 0000304 | Radau | `radau` |
//! | 0000087 | Dormand-Prince | `dopri5` |
//! | 0000030 | Euler forward (needs the step size 0000483) | `euler` |
//! | 0000031 | Euler backward | `implicit_euler` |
//! | 0000282, 0000407, 0000408, 0000409, 0000569 | KINSOL, steady state root finding, Newton, NLEQ2 | the rest solve (steady state only) |
//!
//! Parameters: 0000209 relative tolerance, 0000211 absolute tolerance, 0000415 maximum number of steps, 0000467
//! maximum step size (0: none), 0000559 initial step size, 0000483 step size (Euler). Any other parameter and any
//! other algorithm is refused. Without a tolerance in the file or the call: rtol 1e-10, atol 1e-12.

use pktcore::rk::Method;
use pktcore::SimOptions;

use super::Options;
use crate::sedml::Algorithm;
use crate::{invalid, unsupported, Error};

const DEFAULT_RTOL: f64 = 1e-10;
const DEFAULT_ATOL: f64 = 1e-12;
/// The largest max |dy/dt| of an accepted steady state, without a tolerance in the file or the call.
const STEADY_TOL: f64 = 1e-10;

fn number(id: &str) -> Result<u32, Error> {
    let digits = id.strip_prefix("KISAO:").or_else(|| id.strip_prefix("KISAO_"));
    digits.filter(|d| d.len() == 7).and_then(|d| d.parse().ok()).ok_or_else(|| invalid(format!("'{id}' is not a KiSAO id")))
}

fn refused(a: &str, what: &str) -> Error {
    unsupported(format!("algorithm {a} ({what})"), "algorithm")
}

fn value<T: std::str::FromStr>(id: &str, v: &str) -> Result<T, Error> {
    v.trim().parse().map_err(|_| invalid(format!("algorithm parameter {id}: value '{v}'")))
}

/// The settings of a time course.
pub(super) fn time_course(a: &Algorithm, o: &Options) -> Result<SimOptions, Error> {
    let mut s = SimOptions { rtol: DEFAULT_RTOL, atol: DEFAULT_ATOL, ..SimOptions::default() };
    if let Some(m) = o.method {
        s.method = m;
    } else {
        s.method = match number(&a.kisao)? {
            19 | 433 | 496 | 288 | 535 => Method::Bdf,
            88 | 89 | 94 | 560 => Method::Lsoda,
            304 => Method::Radau5,
            87 => Method::Dopri5,
            30 => Method::Euler,
            31 => Method::ImplicitEuler,
            27 | 29 | 39 | 48 => return Err(refused(&a.kisao, "stochastic simulation")),
            _ => return Err(refused(&a.kisao, "not a method the core has")),
        };
        for p in &a.parameters {
            match number(&p.kisao)? {
                209 => s.rtol = value(&p.kisao, &p.value)?,
                211 => s.atol = value(&p.kisao, &p.value)?,
                415 => s.max_steps = value(&p.kisao, &p.value)?,
                467 => {
                    let h: f64 = value(&p.kisao, &p.value)?;
                    s.controller.dtmax = (h > 0.0).then_some(h);
                }
                559 => {
                    let h: f64 = value(&p.kisao, &p.value)?;
                    s.h0 = (h > 0.0).then_some(h);
                }
                483 if s.method == Method::Euler => s.controller.constant = Some(value(&p.kisao, &p.value)?),
                _ => return Err(unsupported(format!("algorithm parameter {}", p.kisao), format!("algorithm {}", a.kisao))),
            }
        }
        if s.method == Method::Euler && s.controller.constant.is_none() {
            return Err(refused(&a.kisao, "forward Euler without the step size KISAO:0000483"));
        }
    }
    s.rtol = o.rtol.unwrap_or(s.rtol);
    s.atol = o.atol.unwrap_or(s.atol);
    s.max_steps = o.max_steps.unwrap_or(s.max_steps);
    Ok(s)
}

/// The tolerance on max |dy/dt| of a steady state.
pub(super) fn steady(a: &Algorithm, o: &Options) -> Result<f64, Error> {
    if !matches!(number(&a.kisao)?, 282 | 407 | 408 | 409 | 569) {
        return Err(refused(&a.kisao, "not a steady state method the core has"));
    }
    let mut tol = STEADY_TOL;
    for p in &a.parameters {
        match number(&p.kisao)? {
            211 => tol = value(&p.kisao, &p.value)?,
            _ => return Err(unsupported(format!("algorithm parameter {}", p.kisao), format!("algorithm {}", a.kisao))),
        }
    }
    Ok(o.atol.unwrap_or(tol))
}
