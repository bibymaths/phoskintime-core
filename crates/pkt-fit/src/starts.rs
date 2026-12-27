//! Start designs of a multistart, under the names of sbmlsim's `SamplingType`, drawn from the core's own random
//! streams (SplitMix64 per dimension; owner decision 2026-12-27): the same seed gives the same bits on every platform,
//! and not sbmlsim's points.
//!
//! The rule of which dimensions are drawn on the log scale is the one sbmlsim 0.84.0 documents: the two
//! `loguniform` designs draw a parameter with a logarithmic scale log-uniform between its bounds (a lower bound which
//! is not positive replaced by [`MIN_BOUND`]) and every other one uniform; the two `uniform` designs draw every
//! parameter uniform in its linear value. A parameter with an infinite bound starts from its start value in every
//! run. The `_lhs` designs are Latin hypercubes: in every drawn dimension each of the `n` equal strata of the
//! dimension's scale holds exactly one point. The two other designs draw each run independently (their first `n`
//! runs do not depend on how many are asked for).

use crate::rng::SplitMix;
use pkt_model::error::CoreError;
use pkt_problem::problem::{Problem, Scale};

/// The lower bound of a log-uniform draw whose lower bound is not positive (sbmlsim's `min_bound`).
pub const MIN_BOUND: f64 = 1e-10;

/// A start design.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Sampling {
    /// log-uniform, independent runs
    Loguniform,
    /// uniform, independent runs
    Uniform,
    /// log-uniform Latin hypercube (the default, as sbmlsim's)
    #[default]
    LoguniformLhs,
    /// uniform Latin hypercube
    UniformLhs,
    /// every run at the start values
    Start,
}

impl Sampling {
    /// Every design.
    pub const ALL: [Sampling; 5] =
        [Sampling::Loguniform, Sampling::Uniform, Sampling::LoguniformLhs, Sampling::UniformLhs, Sampling::Start];
    /// Lower-case name of sbmlsim's member.
    pub fn name(self) -> &'static str {
        match self {
            Sampling::Loguniform => "loguniform",
            Sampling::Uniform => "uniform",
            Sampling::LoguniformLhs => "loguniform_lhs",
            Sampling::UniformLhs => "uniform_lhs",
            Sampling::Start => "start",
        }
    }
    /// The design with the [`Sampling::name`] `s`, in either case.
    pub fn from_name(s: &str) -> Option<Self> {
        let s = s.to_ascii_lowercase();
        Self::ALL.iter().copied().find(|d| d.name() == s)
    }
    fn is_log(self) -> bool {
        matches!(self, Sampling::Loguniform | Sampling::LoguniformLhs)
    }
    fn is_lhs(self) -> bool {
        matches!(self, Sampling::LoguniformLhs | Sampling::UniformLhs)
    }
}

/// Uniform in (0, 1), every value representable (so never 1).
fn open_unit(rng: &mut SplitMix) -> f64 {
    ((rng.next() >> 12) as f64 + 0.5) / (1u64 << 52) as f64
}

/// The `n` points of dimension `j` in (0, 1).
fn unit_column(n: usize, j: usize, sampling: Sampling, seed: u64) -> Vec<f64> {
    let mut rng = SplitMix::new(seed, [0x7374_6172, j as u64, u64::from(sampling.is_lhs()), 0]);
    if !sampling.is_lhs() {
        return (0..n).map(|_| open_unit(&mut rng)).collect();
    }
    let mut strata: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        strata.swap(i, (rng.next() % (i as u64 + 1)) as usize);
    }
    strata.iter().map(|&k| (k as f64 + open_unit(&mut rng)) / n as f64).collect()
}

/// `n` points between `lower` and `upper` (linear values), one row per run. `log[j]`: parameter `j` has a
/// logarithmic scale; `start`: the start values. Errors: lengths that differ, a lower bound above its upper bound, a
/// log-uniform draw whose upper bound is not above the (replaced) lower one.
pub fn design(
    lower: &[f64],
    upper: &[f64],
    start: &[f64],
    log: &[bool],
    n: usize,
    sampling: Sampling,
    seed: u64,
) -> Result<Vec<Vec<f64>>, CoreError> {
    let d = lower.len();
    if upper.len() != d || start.len() != d || log.len() != d {
        return Err(CoreError::Input("start design: bounds, start values and scales differ in length".into()));
    }
    if sampling == Sampling::Start {
        return Ok(vec![start.to_vec(); n]);
    }
    let mut rows = vec![start.to_vec(); n];
    for j in 0..d {
        let (mut lo, hi) = (lower[j], upper[j]);
        #[allow(clippy::neg_cmp_op_on_partial_ord)] // a NaN bound is refused too
        if !(lo <= hi) {
            return Err(CoreError::Input(format!("start design: parameter {j} has bounds [{lo}, {hi}]")));
        }
        if !lo.is_finite() || !hi.is_finite() {
            continue;
        }
        let in_log = sampling.is_log() && log[j];
        if in_log {
            if lo <= 0.0 {
                lo = MIN_BOUND;
            }
            if hi < lo {
                return Err(CoreError::Input(format!("start design: parameter {j} has no log range up to {hi}")));
            }
        }
        let u = unit_column(n, j, sampling, seed);
        let (a, b) = if in_log { (libm::log(lo), libm::log(hi)) } else { (lo, hi) };
        for (row, &u) in rows.iter_mut().zip(&u) {
            let v = a + u * (b - a);
            row[j] = if in_log { libm::exp(v) } else { v }.clamp(lo, hi);
        }
    }
    Ok(rows)
}

/// `n` starts of a fit of `p`, on the parameter scales (rows for [`crate::fit::fit_starts`]), inside the bounds.
/// `Start` gives the nominal x. The arithmetic here is libm's; the bounds it starts from are the problem's, which its
/// loading computes with the platform's logarithms.
pub fn start_values(p: &Problem, n: usize, sampling: Sampling, seed: u64) -> Result<Vec<Vec<f64>>, CoreError> {
    let nominal = p.x_nominal();
    if sampling == Sampling::Start {
        return Ok(vec![nominal; n]);
    }
    let (lo, hi) = p.bounds();
    let scale: Vec<Scale> = p.est.iter().map(|&i| p.params[i].scale).collect();
    let linear = |x: &[f64]| -> Vec<f64> { x.iter().zip(&scale).map(|(&v, &s)| unscaled(s, v)).collect() };
    let log: Vec<bool> = scale.iter().map(|&s| s != Scale::Lin).collect();
    // the log-uniform draw of a log parameter is uniform in x itself: drawn there, without a round trip through exp
    let in_x: Vec<bool> = log.iter().map(|&l| l && sampling.is_log()).collect();
    let pick = |x: &[f64], lin: &[f64]| -> Vec<f64> {
        x.iter().zip(lin).zip(&in_x).map(|((&a, &b), &k)| if k { a } else { b }).collect()
    };
    let (mut low, mut up) = (pick(&lo, &linear(&lo)), pick(&hi, &linear(&hi)));
    for j in 0..low.len() {
        // a log parameter whose lower bound is 0 (x = -inf) is drawn from MIN_BOUND
        if in_x[j] && low[j] == f64::NEG_INFINITY {
            low[j] = scaled(scale[j], MIN_BOUND);
        }
        if up[j] < low[j] {
            up[j] = low[j];
        }
    }
    let start = pick(&nominal, &linear(&nominal));
    let as_drawn: Vec<bool> = log.iter().zip(&in_x).map(|(&l, &k)| l && !k).collect();
    let mut rows = design(&low, &up, &start, &as_drawn, n, sampling, seed)?;
    for row in &mut rows {
        for j in 0..row.len() {
            if !in_x[j] {
                row[j] = scaled(scale[j], row[j]);
            }
            row[j] = row[j].max(lo[j]).min(hi[j]);
        }
    }
    Ok(rows)
}

/// [`Scale::unscale`] with libm's functions.
fn unscaled(s: Scale, x: f64) -> f64 {
    match s {
        Scale::Lin => x,
        Scale::Log => libm::exp(x),
        Scale::Log10 => libm::pow(10.0, x),
    }
}

/// [`Scale::apply`] with libm's logarithms.
fn scaled(s: Scale, v: f64) -> f64 {
    match s {
        Scale::Lin => v,
        Scale::Log => libm::log(v),
        Scale::Log10 => libm::log10(v),
    }
}
