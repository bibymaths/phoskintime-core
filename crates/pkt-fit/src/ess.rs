//! Enhanced scatter search ([`Optimizer::Ess`](crate::fit::Optimizer::Ess)): a global-local hybrid in the manner of
//! "Dynamic optimization of bioprocesses: efficient and robust numerical strategies" and "An evolutionary method for
//! complex-process optimization" (eSS; Comput. Oper. Res. 37, 2010, doi:10.1016/j.cor.2009.07.004), opt-in
//! (SOLVER_GAPS G-06).
//!
//! A run, on the box of the estimated parameters (finite bounds needed):
//!
//! 1. a diverse set of [`EssOptions::diverse`] points (a Latin hypercube) is evaluated;
//! 2. the reference set takes its best half of [`EssOptions::refset`] members by cost and fills the other half with
//!    the points farthest (in the box scaled to the unit cube) from those already in it;
//! 3. each iteration, every pair `(i, j)` of members makes a child around each of them: around `x_i`, uniform in the
//!    box centred on `x_i` with half-widths `|x_j - x_i| (1 + β) / 2`, `β = (|rank_i - rank_j| - 1) / (b - 2)`,
//!    clipped to the bounds (eSS's hyper-rectangles); a member is replaced by its best child when that is better;
//! 4. a local search (`ptrf` with the fit's tolerances) starts from the best child of an iteration when it beats the
//!    best member so far, at most every [`EssOptions::local_every`] iterations, and from the best member at the end;
//!    a local solution replaces the worst member unless it is within [`EssOptions::distinct`] (unit cube) of one;
//! 5. a member not improved for [`EssOptions::stuck`] iterations is replaced by a new random point.
//!
//! It stops after [`EssOptions::max_iterations`] iterations, when the evaluations ([`FitOptions::max_nfev`],
//! `1000 n` when 0, local searches included) or the time ([`FitOptions::max_seconds`]) are used up. A run draws from
//! the stream of ([`EssOptions::seed`], [`EssOptions::run`]) alone; evaluations are one after another.
//!
//! [`FitOptions::max_nfev`]: crate::fit::FitOptions::max_nfev
//! [`FitOptions::max_seconds`]: crate::fit::FitOptions::max_seconds

use crate::rng::SplitMix;

/// Settings of [`Optimizer::Ess`](crate::fit::Optimizer::Ess).
#[derive(Debug, Clone, PartialEq)]
pub struct EssOptions {
    /// the seed of the fit
    pub seed: u64,
    /// index of the run in the fit (a multistart's start `k` is run `run + k`)
    pub run: u64,
    /// size of the diverse set; 0: `10 n` (at least 20)
    pub diverse: usize,
    /// size of the reference set (at least 4); 0: 10
    pub refset: usize,
    /// cap on the iterations
    pub max_iterations: u64,
    /// iterations at least between two local searches (1: whenever a child beats the best)
    pub local_every: u64,
    /// iterations without improvement after which a member is replaced
    pub stuck: u64,
    /// distance (unit cube, max norm) below which a local solution is a member already there
    pub distinct: f64,
}

impl Default for EssOptions {
    fn default() -> Self {
        EssOptions { seed: 0, run: 0, diverse: 0, refset: 0, max_iterations: 200, local_every: 5, stuck: 20, distinct: 1e-3 }
    }
}

impl EssOptions {
    /// Why a run cannot start with these settings, if it cannot.
    pub(crate) fn check(&self, lo: &[f64], hi: &[f64]) -> Result<(), String> {
        if lo.iter().chain(hi).any(|v| !v.is_finite()) {
            return Err("scatter search needs finite bounds".into());
        }
        if self.refset != 0 && self.refset < 4 {
            return Err(format!("ess_refset must be 0 or >= 4, got {}", self.refset));
        }
        if !(self.distinct >= 0.0 && self.distinct.is_finite()) {
            return Err(format!("ess_distinct must be finite and >= 0, got {}", self.distinct));
        }
        if self.local_every == 0 {
            return Err("ess_local_every must be >= 1".into());
        }
        Ok(())
    }
    pub(crate) fn sizes(&self, n: usize) -> (usize, usize) {
        let b = if self.refset == 0 { 10 } else { self.refset };
        let d = if self.diverse == 0 { (10 * n).max(20) } else { self.diverse };
        (d.max(b), b)
    }
    pub(crate) fn rng(&self) -> SplitMix {
        SplitMix::new(self.seed, [0x657373, self.run, 0, 0])
    }
}

/// A Latin hypercube of `size` points in `[lo, hi]`.
pub(crate) fn hypercube(rng: &mut SplitMix, lo: &[f64], hi: &[f64], size: usize) -> Vec<Vec<f64>> {
    let mut pts = vec![vec![0.0; lo.len()]; size];
    let mut order: Vec<usize> = (0..size).collect();
    for j in 0..lo.len() {
        for i in (1..size).rev() {
            order.swap(i, (rng.next() % (i as u64 + 1)) as usize);
        }
        for (p, &s) in pts.iter_mut().zip(&order) {
            let u = (s as f64 + rng.uniform()) / size as f64;
            p[j] = (lo[j] + u * (hi[j] - lo[j])).clamp(lo[j], hi[j]);
        }
    }
    pts
}

/// Max-norm distance of `a` and `b` in the box scaled to the unit cube.
pub(crate) fn unit_dist(a: &[f64], b: &[f64], lo: &[f64], hi: &[f64]) -> f64 {
    (0..a.len()).map(|k| (a[k] - b[k]).abs() / (hi[k] - lo[k])).fold(0.0, f64::max)
}

/// The reference set from the evaluated diverse set: indices of the best `b/2` by cost, then the farthest points.
pub(crate) fn initial_refset(pts: &[Vec<f64>], costs: &[f64], b: usize, lo: &[f64], hi: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..pts.len()).collect();
    order.sort_by(|&i, &j| costs[i].total_cmp(&costs[j]).then(i.cmp(&j)));
    let mut set: Vec<usize> = order[..b / 2].to_vec();
    while set.len() < b.min(pts.len()) {
        let far = (0..pts.len())
            .filter(|i| !set.contains(i))
            .map(|i| (i, set.iter().map(|&s| unit_dist(&pts[i], &pts[s], lo, hi)).fold(f64::INFINITY, f64::min)))
            .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
        match far {
            Some((i, _)) => set.push(i),
            None => break,
        }
    }
    set
}

/// The child of members `xi` (ranked `ri`, better) and `xj` (ranked `rj`) in a set of `b`: uniform in the box centred
/// on `xi` with half-widths `|xj - xi| (1 + β) / 2`, clipped to the bounds.
pub(crate) fn child(rng: &mut SplitMix, xi: &[f64], xj: &[f64], ri: usize, rj: usize, b: usize, lo: &[f64], hi: &[f64]) -> Vec<f64> {
    let beta = (ri.abs_diff(rj) as f64 - 1.0) / ((b as f64 - 2.0).max(1.0));
    (0..xi.len())
        .map(|k| {
            let half = 0.5 * (xj[k] - xi[k]).abs() * (1.0 + beta);
            let u = 2.0 * rng.uniform() - 1.0;
            (xi[k] + u * half).clamp(lo[k], hi[k])
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refset_takes_the_best_then_the_far_points() {
        let pts = vec![vec![0.5], vec![0.51], vec![0.0], vec![1.0], vec![0.52]];
        let costs = [1.0, 0.5, 9.0, 8.0, 0.7];
        let s = initial_refset(&pts, &costs, 4, &[0.0], &[1.0]);
        assert_eq!(&s[..2], &[1, 4]);
        assert!(s[2..].contains(&2) && s[2..].contains(&3), "{s:?}");
    }

    #[test]
    fn children_stay_in_the_bounds_and_around_the_better_member() {
        let mut r = SplitMix::new(1, [0; 4]);
        for _ in 0..1000 {
            let c = child(&mut r, &[0.2, 0.9], &[0.6, 0.1], 0, 1, 10, &[0.0, 0.0], &[1.0, 1.0]);
            assert!((0.0..=0.4).contains(&c[0]) && (0.5..=1.0).contains(&c[1]), "{c:?}");
        }
    }
}
