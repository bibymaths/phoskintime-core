//! Distinct optima of a multistart: the converged starts grouped by the optimum they reached.
//!
//! A start joins the first optimum (in cost order) whose representative, its lowest start, it matches in both
//! cost (`|cost - cost_rep| <= cost_rtol * |cost_rep| + cost_atol`) and position (distance `<= x_tol`); otherwise
//! it starts a new optimum. There is no chaining: membership is decided against the representative only. Ties in
//! cost are broken by start index, so the grouping is deterministic, but along a flat direction (equal costs) which
//! starts end up together can depend on that order.
//!
//! Distance: the largest coordinate difference on the parameter scale, in e-folds for ln parameters, × ln 10 for
//! log10 ones (the same unit), and as a fraction of the box width for lin ones (of `max(1, |x_rep|)` when a bound
//! is infinite).
//!
//! Two optima with equal cost (within the cost tolerance) at different points are a flat or non-identifiable
//! direction rather than two minima; the higher one records the lower one in `same_cost_as`.
//!
//! The starts that did not converge (status other than converged / xtol) or ended with a non-finite cost are
//! listed apart and never join an optimum.

use crate::fit::StartResult;
use pkt_model::error::CoreError;
use pkt_problem::problem::{Problem, Scale};

/// Tolerances of [`distinct_optima`]. Defaults: `cost_rtol` 1e-6 (the G3 tolerance on the best objective),
/// `cost_atol` 1e-12, `x_tol` 1e-3.
#[derive(Debug, Clone, Copy)]
pub struct OptimaSettings {
    /// relative cost tolerance
    pub cost_rtol: f64,
    /// absolute cost tolerance
    pub cost_atol: f64,
    /// largest distance from the representative (see the module docs for the unit)
    pub x_tol: f64,
}

impl Default for OptimaSettings {
    fn default() -> Self {
        OptimaSettings { cost_rtol: 1e-6, cost_atol: 1e-12, x_tol: 1e-3 }
    }
}

/// One optimum: the starts that reached it.
#[derive(Debug, Clone, PartialEq)]
pub struct Optimum {
    /// position in cost order (0: the lowest)
    pub rank: usize,
    /// the representative's cost
    pub cost: f64,
    /// `cost` minus the lowest optimum's cost
    pub cost_gap: f64,
    /// the representative: the member with the lowest cost (index into the results)
    pub representative: usize,
    /// the members, representative first, by cost then index (indices into the results)
    pub members: Vec<usize>,
    /// the largest distance of a member from the representative
    pub spread: f64,
    /// the rank of a lower optimum with the same cost (within the cost tolerance) at a different point
    pub same_cost_as: Option<usize>,
}

/// Result of [`distinct_optima`].
#[derive(Debug, Clone, PartialEq)]
pub struct Optima {
    /// the optima, by cost
    pub optima: Vec<Optimum>,
    /// the starts that did not converge or whose cost is not finite (indices into the results)
    pub unconverged: Vec<usize>,
}

/// The distinct optima of `results` (fits of `p`; see the module docs). Errors: a tolerance that is negative or NaN.
pub fn distinct_optima(p: &Problem, results: &[StartResult], s: &OptimaSettings) -> Result<Optima, CoreError> {
    let (lo, hi) = p.bounds();
    let scales: Vec<Scale> = p.est.iter().map(|&i| p.params[i].scale).collect();
    let pts: Vec<(&[f64], f64, bool)> = results.iter().map(|r| (r.x.as_slice(), r.cost, r.converged)).collect();
    group(&scales, &lo, &hi, &pts, s)
}

impl OptimaSettings {
    /// Every tolerance is a number >= 0.
    pub fn check(&self) -> Result<(), CoreError> {
        let ok = |v: f64| !v.is_nan() && v >= 0.0;
        if ok(self.cost_rtol) && ok(self.cost_atol) && ok(self.x_tol) {
            Ok(())
        } else {
            Err(CoreError::Input(format!("optima tolerances must be >= 0: {self:?}")))
        }
    }
}

/// The distance of the module docs between `a` and the representative `rep`.
pub fn distance(scales: &[Scale], lo: &[f64], hi: &[f64], a: &[f64], rep: &[f64]) -> f64 {
    let mut d = 0.0f64;
    for k in 0..rep.len() {
        let diff = (a[k] - rep[k]).abs();
        let v = match scales[k] {
            Scale::Log => diff,
            Scale::Log10 => diff * std::f64::consts::LN_10,
            Scale::Lin => {
                let w = hi[k] - lo[k];
                diff / if w.is_finite() && w > 0.0 { w } else { rep[k].abs().max(1.0) }
            }
        };
        // NaN propagates: a NaN coordinate is far from everything
        d = if v.is_nan() || d.is_nan() { f64::NAN } else { d.max(v) };
    }
    d
}

/// [`distinct_optima`] on points `(x, cost, converged)` with the problem's scales and bounds.
pub fn group(scales: &[Scale], lo: &[f64], hi: &[f64], pts: &[(&[f64], f64, bool)], s: &OptimaSettings) -> Result<Optima, CoreError> {
    s.check()?;
    let usable = |i: usize| pts[i].2 && pts[i].1.is_finite();
    let mut ok: Vec<usize> = (0..pts.len()).filter(|&i| usable(i)).collect();
    let unconverged: Vec<usize> = (0..pts.len()).filter(|&i| !usable(i)).collect();
    ok.sort_by(|&a, &b| pts[a].1.total_cmp(&pts[b].1).then(a.cmp(&b)));
    let same_cost = |c: f64, rep: f64| (c - rep).abs() <= s.cost_rtol * rep.abs() + s.cost_atol;
    let mut optima: Vec<Optimum> = vec![];
    for i in ok {
        let (x, c, _) = pts[i];
        let near = optima.iter_mut().find(|o| {
            same_cost(c, o.cost) && distance(scales, lo, hi, x, pts[o.representative].0) <= s.x_tol
        });
        match near {
            Some(o) => {
                o.spread = o.spread.max(distance(scales, lo, hi, x, pts[o.representative].0));
                o.members.push(i);
            }
            None => optima.push(Optimum {
                rank: optima.len(),
                cost: c,
                cost_gap: 0.0,
                representative: i,
                members: vec![i],
                spread: 0.0,
                same_cost_as: None,
            }),
        }
    }
    let best = optima.first().map(|o| o.cost).unwrap_or(f64::NAN);
    for k in 0..optima.len() {
        optima[k].cost_gap = optima[k].cost - best;
        optima[k].same_cost_as = (0..k).find(|&q| same_cost(optima[k].cost, optima[q].cost));
    }
    Ok(Optima { optima, unconverged })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(pts: &[(&[f64], f64, bool)], s: &OptimaSettings) -> Optima {
        let sc = [Scale::Log, Scale::Log10, Scale::Lin];
        group(&sc, &[-10.0, -5.0, 0.0], &[10.0, 5.0, 2.0], pts, s).unwrap()
    }

    #[test]
    fn starts_at_one_optimum_merge_and_others_stay_apart() {
        let a = [0.0, 1.0, 1.0];
        let a2 = [0.0004, 1.0, 1.0008]; // 4e-4 e-folds, 8e-4 / 2 of the lin width
        let b = [0.5, 1.0, 1.0]; // same cost, half an e-fold away: a flat direction
        let c = [3.0, -2.0, 0.5];
        let nan = [f64::NAN, 0.0, 0.0];
        let pts: Vec<(&[f64], f64, bool)> = vec![
            (&c, 2.0, true),
            (&a2, 1.0 + 5e-7, true),
            (&a, 1.0, true),
            (&b, 1.0, true),
            (&a, 1.0, false),
            (&nan, f64::NAN, true),
        ];
        let o = run(&pts, &OptimaSettings::default());
        assert_eq!(o.unconverged, vec![4, 5]);
        assert_eq!(o.optima.len(), 3);
        assert_eq!(o.optima[0].members, vec![2, 1]);
        assert_eq!(o.optima[0].representative, 2);
        assert!((o.optima[0].spread - 4e-4).abs() < 1e-12);
        assert_eq!(o.optima[1].members, vec![3]);
        assert_eq!(o.optima[1].same_cost_as, Some(0));
        assert_eq!(o.optima[2].members, vec![0]);
        assert_eq!(o.optima[2].same_cost_as, None);
        assert_eq!(o.optima[2].cost_gap, 1.0);
        assert_eq!(o.optima.iter().map(|o| o.rank).collect::<Vec<_>>(), vec![0, 1, 2]);
    }

    #[test]
    fn cost_and_distance_both_decide() {
        let a = [0.0, 0.0, 1.0];
        let far_cost = [0.0, 0.0, 1.0];
        let log10_far = [0.0, 0.001, 1.0]; // 0.001 decades = 2.3e-3 e-folds > 1e-3
        let pts: Vec<(&[f64], f64, bool)> = vec![(&a, 1.0, true), (&far_cost, 1.0 + 1e-5, true), (&log10_far, 1.0, true)];
        let o = run(&pts, &OptimaSettings::default());
        assert_eq!(o.optima.len(), 3);
        // the cost tie between 0 and 2 is broken by index
        assert_eq!(o.optima[0].representative, 0);
        assert_eq!(o.optima[1].representative, 2);
        assert_eq!(o.optima[1].same_cost_as, Some(0));
        assert_eq!(o.optima[2].representative, 1);
        assert_eq!(o.optima[2].same_cost_as, None);
        let loose = OptimaSettings { cost_rtol: 1e-4, x_tol: 1e-2, ..Default::default() };
        assert_eq!(run(&pts, &loose).optima.len(), 1);
    }

    #[test]
    fn bad_tolerances_are_refused() {
        let sc = [Scale::Log];
        for s in [OptimaSettings { x_tol: f64::NAN, ..Default::default() }, OptimaSettings { cost_rtol: -1.0, ..Default::default() }] {
            assert!(group(&sc, &[0.0], &[1.0], &[], &s).is_err());
        }
    }

    #[test]
    fn no_converged_start_gives_no_optimum() {
        let a = [0.0, 0.0, 1.0];
        let o = run(&[(&a, 1.0, false)], &OptimaSettings::default());
        assert!(o.optima.is_empty());
        assert_eq!(o.unconverged, vec![0]);
    }
}
