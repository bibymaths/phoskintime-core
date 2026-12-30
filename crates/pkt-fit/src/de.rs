//! Differential evolution ([`Optimizer::De`](crate::fit::Optimizer::De)): sbmlsim-core's global fit, on basin's `De`.
//!
//! The settings are those of an sbmlsim fit ([`DeOptions::default`]): `best1bin`, one synchronous ("deferred")
//! update per generation, 5 members per parameter (at least 5), recombination 0.7, the mutation scale drawn from
//! [0.5, 1) once per generation, a Latin hypercube as the first population over the bounds, and SciPy's stopping
//! rule after a generation, `std(costs) <= atol + tol |mean(costs)|` with every cost finite, or `max_generations`.
//! The best member is then polished with `ptrf` (the fit's tolerances; `max_nfev` is the polish's budget), and the
//! polished point is taken when its cost is lower, as SciPy does. The trajectory is not SciPy's or sbmlsim's (other
//! generators): runs compare statistically.
//!
//! A run draws from the stream of ([`DeOptions::seed`], [`DeOptions::run`]) alone. A generation's members are
//! drawn before any is evaluated and selected after all are, so they can be evaluated across threads
//! ([`DeOptions::threads`]) with the same bits; [`fit_starts`](crate::fit::fit_starts), which gives start `k` the run
//! `run + k`, returns the same bits for any number of threads. The start's `x0` is not used (held parameters keep
//! their values from it).

use crate::density::LANE_WIDTHS;
use crate::rng::SplitMix;

/// Settings of [`Optimizer::De`](crate::fit::Optimizer::De).
#[derive(Debug, Clone, PartialEq)]
pub struct DeOptions {
    /// the seed of the fit
    pub seed: u64,
    /// index of the run in the fit (a multistart's start `k` is run `run + k`)
    pub run: u64,
    /// members per estimated parameter (the population has at least 5)
    pub popsize: usize,
    /// recombination probability CR
    pub cr: f64,
    /// the mutation scale F is drawn from [min, max) once per generation
    pub dither: (f64, f64),
    /// relative tolerance of the stopping rule
    pub tol: f64,
    /// absolute tolerance of the stopping rule
    pub atol: f64,
    /// cap on the generations (SciPy's `maxiter`)
    pub max_generations: u64,
    /// polish the best member with `ptrf`
    pub polish: bool,
    /// members of a generation simulated together, one lane each with its own step control: one of
    /// [`LANE_WIDTHS`]; 1 (the default) is one at a time. Changes no result bit. Off by default: lanes saved no wall
    /// time (docs/BENCHMARKS.md "Differential evolution in lanes").
    pub lanes: usize,
    /// threads that evaluate a generation's members (the polish runs on one). 0 (the default): in a multistart the
    /// threads the starts leave over (`threads / starts`), else one. Changes no result bit.
    pub threads: usize,
}

impl Default for DeOptions {
    fn default() -> Self {
        DeOptions { seed: 0, run: 0, popsize: 5, cr: 0.7, dither: (0.5, 1.0), tol: 0.01, atol: 0.0, max_generations: 1000, polish: true, lanes: 1, threads: 0 }
    }
}

impl DeOptions {
    /// Why basin's solver cannot run with these settings, if it cannot.
    pub(crate) fn check(&self, lo: &[f64], hi: &[f64]) -> Result<(), String> {
        if !(self.cr >= 0.0 && self.cr <= 1.0) {
            return Err(format!("de_cr must be in [0, 1], got {}", self.cr));
        }
        let (a, b) = self.dither;
        if !(a > 0.0 && b.is_finite() && a < b) {
            return Err(format!("de_dither must be 0 < min < max, got ({a}, {b})"));
        }
        if !(self.tol >= 0.0 && self.atol >= 0.0) {
            return Err(format!("de_tol and de_atol must be >= 0, got {} and {}", self.tol, self.atol));
        }
        if !LANE_WIDTHS.contains(&self.lanes) {
            return Err(format!("de_lanes must be 1, 2, 4 or 8, not {}", self.lanes));
        }
        if self.popsize == 0 {
            return Err("de_popsize must be >= 1".into());
        }
        if lo.iter().chain(hi).any(|v| !v.is_finite()) {
            return Err("differential evolution needs finite bounds".into());
        }
        Ok(())
    }

    /// The population size for `n` estimated parameters.
    pub(crate) fn population_size(&self, n: usize) -> usize {
        self.popsize.saturating_mul(n).max(5)
    }

    /// The seed of basin's generator and the first population (a Latin hypercube in [lo, hi]) of this run.
    pub(crate) fn draw(&self, lo: &[f64], hi: &[f64]) -> (u64, Vec<Vec<f64>>) {
        let mut rng = SplitMix::new(self.seed, [0x6465, self.run, 0, 0]);
        let solver_seed = rng.next();
        let size = self.population_size(lo.len());
        let mut population = vec![vec![0.0; lo.len()]; size];
        let mut order: Vec<usize> = (0..size).collect();
        for j in 0..lo.len() {
            for i in (1..size).rev() {
                order.swap(i, (rng.next() % (i as u64 + 1)) as usize);
            }
            for (member, &stratum) in population.iter_mut().zip(&order) {
                let u = (stratum as f64 + rng.uniform()) / size as f64;
                member[j] = (lo[j] + u * (hi[j] - lo[j])).clamp(lo[j], hi[j]);
            }
        }
        (solver_seed, population)
    }
}

/// SciPy's convergence of a population.
pub(crate) fn population_converged(costs: &[f64], tol: f64, atol: f64) -> bool {
    if costs.is_empty() || costs.iter().any(|c| !c.is_finite()) {
        return false;
    }
    let n = costs.len() as f64;
    let mean = costs.iter().sum::<f64>() / n;
    let std = (costs.iter().map(|c| (c - mean) * (c - mean)).sum::<f64>() / n).sqrt();
    std <= atol + tol * mean.abs()
}
