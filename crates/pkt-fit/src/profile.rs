//! Profile likelihoods: each parameter held at a sequence of values, the others refitted at every value
//! ([`fit_start_held`]), walking from a reference point towards each bound.
//!
//! The walk is the one with restarts (PhosKinTime's `networkmodel/uncertainty/profile_walk.py`, which replaced a
//! walk that refits from the previous point only and so stays in that point's valley): at every step the free
//! parameters are refitted from the previous point's solution (restart 0) and from `restarts` jittered copies of
//! it, and the best refit is the point. The step is halved while the profile rises by more than
//! `max_cost_fraction × threshold` in one step (or every refit fails) and multiplied by `step_factor` while it
//! rises by less than half of that. A side ends when it has crossed the threshold with at least two points,
//! reaches its bound, fails at the smallest step, or has `max_points` points. A refit more than `abort_below`
//! below the reference ends the walk after its round: the reference is not the minimum (the caller refits it from
//! the returned point and walks again).
//!
//! All sides move in rounds; the refits of a round are independent (each start is drawn from a seed of (seed,
//! parameter, side, step, restart)), run in parallel, and are collected before any side moves: the result does
//! not depend on the number of threads.
//!
//! Units: the profile value is `(cost - cost_ref) / factor`, `cost` = ½ Σ r² of the problem, priors included:
//! for PhosKinTime's data-term profiles pass the problem without priors (its reference profiles the data-only
//! problem) and choose `factor` so that the value is on the scale of the threshold. Steps are in decades for ln /
//! log10 parameters (as the reference, whose x is log10 θ) and in the parameter's own units for lin ones (the
//! reference has no lin parameters). `jitter` standard deviations are in ln units; for a lin parameter the noise
//! is additive, `sd × max(|x|, 1e-2 × (upper − lower))` (1 when a bound is infinite), so that a value at or near
//! 0 moves too; an infinite jitter draws a start uniformly in the box.
//!
//! Diagnostics (they change no point): `jump` is the distance (as [`crate::optima::distance`], over the
//! coordinates other than the profiled one) of a point from the side's previous point (the reference for the
//! first); `predictor_error` its distance from the linear extrapolation of the side's two previous points (the
//! reference counts as one; NaN before there are two on the current branch), a large error (`> jump_tolerance`)
//! marks a branch jump: the refitted parameters left the branch they were following, so the profile between the
//! two points is not one curve, and the jump point starts a new branch. A point without a prediction (a side's
//! first, the first after a jump) is tested by its `jump` instead (`> jump_tolerance`), which also flags a steep but
//! continuous move. `n_agree` counts the converged refits within `agree_fraction × threshold` of the point's (in
//! profile units); a point that only one of several refits (restarts or the predictor) reached is unresolved:
//! another start could still go lower.
//! `predictor` (off by default; PhosKinTime's walk has no such start) adds one refit per step from the linear
//! extrapolation, restart number `restarts + 1`.
//!
//! [`fit_start_held`]: crate::fit::fit_start_held

use crate::fit::{fit_start_held, FitOptions, StartResult};
use crate::rng::SplitMix;
use pkt_model::error::CoreError;
use pkt_problem::problem::{Problem, Scale};

/// Settings of a profile walk (see the module docs). Steps are in decades for ln / log10 parameters and in the
/// parameter's own units for lin ones. Defaults: 8 restarts, jitter 0.5, 2, 6, steps 0.1 (0.01 to 1), factor 2,
/// fraction 0.2, 100 points, seed 42, `fit` as [`FitOptions::default`] with `max_nfev` 200, 1 thread, no predictor,
/// agreement 1e-3 of the threshold, jump tolerance 0.5.
#[derive(Debug, Clone)]
pub struct ProfileSettings {
    /// jittered refits per step, besides the one from the previous point's solution
    pub restarts: usize,
    /// standard deviations of the restarts' jitter (ln units), taken in turn
    pub jitter: Vec<f64>,
    /// first step of every side
    pub initial_step: f64,
    /// smallest step: halving stops here and the step's result is accepted or the side fails
    pub min_step: f64,
    /// largest step
    pub max_step: f64,
    /// factor (>= 1) the step grows by after a small rise
    pub step_factor: f64,
    /// the largest rise of the profile accepted in one step (above the minimum step), as a fraction of `threshold`
    pub max_cost_fraction: f64,
    /// most points per side
    pub max_points: usize,
    /// seed of the restarts' starts (PhosKinTime: the run's seed, 42 by default)
    pub seed: u64,
    /// the refits (PhosKinTime: TRF, ftol = xtol = gtol = 1e-8, at most 200 evaluations)
    pub fit: FitOptions,
    /// refits run on this many threads (1: on the calling thread; wasm32: always 1)
    pub threads: usize,
    /// one more refit per step from the linear extrapolation of the side's last two points (restart `restarts + 1`)
    pub predictor: bool,
    /// a refit agrees with a point when its value is within this fraction of the threshold
    pub agree_fraction: f64,
    /// a point whose distance from the linear extrapolation exceeds this is a branch jump
    pub jump_tolerance: f64,
}

impl Default for ProfileSettings {
    fn default() -> Self {
        // initial/min/max step, step_factor and max_cost_fraction equal sbmlsim 0.84.0's (MIT)
        // `fit/identifiability.py:ProfileSettings`, taken here from PhosKinTime's profile_walk.py.
        ProfileSettings {
            restarts: 8,
            jitter: vec![0.5, 2.0, 6.0],
            initial_step: 0.1,
            min_step: 0.01,
            max_step: 1.0,
            step_factor: 2.0,
            max_cost_fraction: 0.2,
            max_points: 100,
            seed: 42,
            fit: FitOptions { ftol: 1e-8, xtol: 1e-8, gtol: 1e-8, max_nfev: 200, ..FitOptions::default() },
            threads: 1,
            predictor: false,
            agree_fraction: 1e-3,
            jump_tolerance: 0.5,
        }
    }
}

/// Direction of a walk from the reference point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// towards the lower bound
    Below,
    /// towards the upper bound
    Above,
}

/// A point of a profile: parameter `index` (into x) held at `value`; `delta` = (cost − cost_ref) / factor.
#[derive(Debug, Clone)]
pub struct ProfilePoint {
    /// the profiled parameter (index into x)
    pub index: usize,
    /// the side of the reference the point is on
    pub side: Side,
    /// the value the parameter is held at, on its scale
    pub value: f64,
    /// the full parameter vector of the best refit (of the first refit if all failed)
    pub x: Vec<f64>,
    /// `½ Σ r²` of the best refit; NaN if every refit failed
    pub cost: f64,
    /// `(cost - cost_ref) / factor`; NaN if every refit failed
    pub delta: f64,
    /// whether some refit converged
    pub ok: bool,
    /// the side's step count when the point was made (from 1; rejected steps count)
    pub step_number: usize,
    /// the restart the point came from (0: the previous point's solution); None: every refit failed
    pub best_restart: Option<usize>,
    /// refits of the step that did not converge or had a non-finite cost
    pub n_failed: usize,
    /// converged refits within `agree_fraction × threshold` of the point (0 if every refit failed)
    pub n_agree: usize,
    /// distance from the side's previous point (the reference for the first), the profiled coordinate left out
    pub jump: f64,
    /// distance from the linear extrapolation of the side's two previous points; NaN before there are two on the
    /// current branch (a branch jump starts a new one)
    pub predictor_error: f64,
    /// `predictor_error > jump_tolerance`; without a prediction `jump > jump_tolerance`
    pub branch_jump: bool,
}

/// Why a side of a profile ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// the profile reached the threshold and the side has at least two points
    Crossed,
    /// the parameter is at its bound
    Bound,
    /// every refit failed at the smallest step
    Failed,
    /// the side has `max_points` points
    MaxPoints,
    /// a refit went more than `abort_below` below the reference
    BelowReference,
    /// another side found a point below the reference
    StoppedElsewhere,
}

/// Result of [`profile`].
#[derive(Debug, Clone)]
pub struct ProfileResult {
    /// every side's points in the order found (the reference is not among them)
    pub points: Vec<ProfilePoint>,
    /// why each side stopped: (index, side, reason)
    pub stopped: Vec<(usize, Side, Stop)>,
    /// the lowest point below the reference by more than `abort_below`, if any
    pub beat: Option<ProfilePoint>,
    /// number of refits run
    pub n_refits: usize,
    /// points (indices into `points`) that only one of several refits (restarts or the predictor) reached
    pub unresolved: Vec<usize>,
    /// points (indices into `points`) that are branch jumps
    pub branch_jumps: Vec<usize>,
}

impl ProfileResult {
    /// The profile interval of parameter `index` at `threshold`: per side the value where the profile first
    /// crosses it (linear between the last point below and the first at or above; failed points skipped), None
    /// where the side did not cross or the index was not profiled. Meaningless when `beat` is set (the reference
    /// is not the minimum).
    pub fn interval(&self, index: usize, x_ref: f64, threshold: f64) -> (Option<f64>, Option<f64>) {
        let side = |s: Side| {
            let mut prev = (x_ref, 0.0);
            for p in self.points.iter().filter(|p| p.index == index && p.side == s && p.ok) {
                if p.delta >= threshold {
                    let f = (threshold - prev.1) / (p.delta - prev.1);
                    return Some(prev.0 + f * (p.value - prev.0));
                }
                prev = (p.value, p.delta);
            }
            None
        };
        (side(Side::Below), side(Side::Above))
    }
}

struct Walker {
    index: usize,
    side: Side,
    x: Vec<f64>,
    /// the point before `x` on this side (None while `x` is the reference)
    prev: Option<Vec<f64>>,
    delta: f64,
    step: f64,
    step_number: usize,
    n_points: usize,
}

/// Callbacks of a walk ([`profile_with`]); they change no result bit.
pub trait ProfileHook: Sync {
    /// Asked before every refit (on the thread which would run it) and once more after the last round: true ends
    /// the walk, which then returns no result.
    fn cancelled(&self) -> bool {
        false
    }

    /// `done` of the `total` profiled parameters have both sides stopped. Called on the calling thread, `done`
    /// strictly increasing up to `total`; false ends the walk like [`ProfileHook::cancelled`].
    fn parameters_done(&self, _done: usize, _total: usize) -> bool {
        true
    }
}

/// No callbacks.
impl ProfileHook for () {}

/// Profiles of the parameters `indices` (into x) from `x_ref`, whose cost is `cost_ref`.
#[allow(clippy::too_many_arguments)]
pub fn profile(
    p: &Problem,
    x_ref: &[f64],
    indices: &[usize],
    cost_ref: f64,
    threshold: f64,
    factor: f64,
    abort_below: Option<f64>,
    s: &ProfileSettings,
) -> Result<ProfileResult, CoreError> {
    let r = profile_with(p, x_ref, indices, cost_ref, threshold, factor, abort_below, s, &())?;
    Ok(r.expect("a walk without callbacks is not cancelled"))
}

/// [`profile`] with callbacks: None when `hook` ended the walk.
#[allow(clippy::too_many_arguments)]
pub fn profile_with(
    p: &Problem,
    x_ref: &[f64],
    indices: &[usize],
    cost_ref: f64,
    threshold: f64,
    factor: f64,
    abort_below: Option<f64>,
    s: &ProfileSettings,
    hook: &dyn ProfileHook,
) -> Result<Option<ProfileResult>, CoreError> {
    let n = p.n_x();
    if x_ref.len() != n || indices.iter().any(|&i| i >= n) {
        return Err(CoreError::Input("x_ref or an index does not match the problem".into()));
    }
    if s.fit.loss.is_some() {
        // the threshold is a likelihood ratio; a robust cost is not one
        return Err(CoreError::Input("a profile likelihood has the linear loss".into()));
    }
    if indices.iter().enumerate().any(|(k, i)| indices[..k].contains(i)) {
        return Err(CoreError::Input("an index is listed twice".into()));
    }
    {
        let (lo, hi) = p.bounds();
        if let Some(k) = (0..n).find(|&k| !x_ref[k].is_finite() || x_ref[k] < lo[k] || x_ref[k] > hi[k]) {
            return Err(CoreError::Input(format!("x_ref[{k}] = {} is not finite or outside its bounds", x_ref[k])));
        }
    }
    if !(s.step_factor >= 1.0 && s.max_cost_fraction > 0.0 && s.max_points >= 1) {
        return Err(CoreError::Input("step_factor must be >= 1, max_cost_fraction > 0, max_points >= 1".into()));
    }
    if !(0.0 < s.min_step && s.min_step <= s.initial_step && s.initial_step <= s.max_step) {
        return Err(CoreError::Input("steps must satisfy 0 < min_step <= initial_step <= max_step".into()));
    }
    if s.restarts > 0 && (s.jitter.is_empty() || s.jitter.iter().any(|&j| !(j > 0.0))) {
        return Err(CoreError::Input("jitter must be positive standard deviations".into()));
    }
    if s.agree_fraction.is_nan() || s.agree_fraction < 0.0 || s.jump_tolerance.is_nan() || s.jump_tolerance < 0.0 {
        return Err(CoreError::Input("agree_fraction and jump_tolerance must be >= 0".into()));
    }
    if !(threshold > 0.0 && factor > 0.0 && cost_ref.is_finite()) {
        return Err(CoreError::Input("threshold and factor must be > 0 and cost_ref finite".into()));
    }
    let (lo, hi) = p.bounds();
    let scales: Vec<Scale> = p.est.iter().map(|&i| p.params[i].scale).collect();
    // a step in decades (ln / log10) or own units (lin), on the parameter's scale
    let step_on_scale = |i: usize, step: f64| match scales[i] {
        Scale::Log => step * std::f64::consts::LN_10,
        Scale::Log10 | Scale::Lin => step,
    };
    let mut out = ProfileResult { points: vec![], stopped: vec![], beat: None, n_refits: 0, unresolved: vec![], branch_jumps: vec![] };
    let far = |a: &[f64], b: &[f64], held: usize| {
        let mut a = a.to_vec();
        a[held] = b[held];
        crate::optima::distance(&scales, &lo, &hi, &a, b)
    };
    // the linear extrapolation of the walker's last two points to `value` (None before there are two)
    let predict = |w: &Walker, value: f64| -> Option<Vec<f64>> {
        let prev = w.prev.as_ref()?;
        let i = w.index;
        let t = (value - w.x[i]) / (w.x[i] - prev[i]);
        if !t.is_finite() {
            return None;
        }
        Some((0..n).map(|k| if k == i { value } else { (w.x[k] + t * (w.x[k] - prev[k])).clamp(lo[k], hi[k]) }).collect())
    };
    let mut sides = vec![];
    for &i in indices {
        for side in [Side::Below, Side::Above] {
            let bound = if side == Side::Below { lo[i] } else { hi[i] };
            if (x_ref[i] - bound).abs() <= 1e-9 {
                out.stopped.push((i, side, Stop::Bound));
            } else {
                sides.push(Walker { index: i, side, x: x_ref.to_vec(), prev: None, delta: 0.0, step: s.initial_step, step_number: 0, n_points: 0 });
            }
        }
    }
    let max_rise = s.max_cost_fraction * threshold;
    // report the parameters without a walking side, when their number has grown
    let mut reported = 0;
    let mut report = |sides: &[Walker]| {
        let done = indices.iter().filter(|&&i| sides.iter().all(|w| w.index != i)).count();
        if done == reported {
            return true;
        }
        reported = done;
        hook.parameters_done(done, indices.len())
    };
    if !report(&sides) {
        return Ok(None);
    }
    while !sides.is_empty() {
        // the round's refits
        let mut tasks: Vec<Task> = vec![];
        for (k, w) in sides.iter_mut().enumerate() {
            w.step_number += 1;
            let i = w.index;
            let d = step_on_scale(i, w.step);
            let value = if w.side == Side::Below { (w.x[i] - d).max(lo[i]) } else { (w.x[i] + d).min(hi[i]) };
            for r in 0..=s.restarts {
                let mut start = if r == 0 {
                    w.x.clone()
                } else {
                    let key = [i as u64, (w.side == Side::Above) as u64, w.step_number as u64, r as u64];
                    jitter_start(&w.x, &lo, &hi, &scales, i, s.jitter[(r - 1) % s.jitter.len()], s.seed, key)
                };
                start[i] = value;
                tasks.push(Task { side: k, index: i, value, start });
            }
            if s.predictor {
                if let Some(start) = predict(w, value) {
                    tasks.push(Task { side: k, index: i, value, start });
                }
            }
        }
        let Some(results) = run_refits(p, &tasks, &s.fit, s.threads, hook) else { return Ok(None) };
        out.n_refits += tasks.len();
        let mut still = vec![];
        let mut per: Vec<Vec<(usize, &StartResult)>> = vec![vec![]; sides.len()];
        let mut value_of = vec![0.0; sides.len()];
        let mut r_of = vec![0usize; sides.len()];
        for (t, res) in tasks.iter().zip(&results) {
            per[t.side].push((r_of[t.side], res));
            r_of[t.side] += 1;
            value_of[t.side] = t.value;
        }
        for (k, mut w) in sides.into_iter().enumerate() {
            let refits = &per[k];
            let value = value_of[k];
            let good: Vec<&(usize, &StartResult)> = refits.iter().filter(|(_, f)| f.converged && f.cost.is_finite()).collect();
            let at_min = w.step <= s.min_step * (1.0 + 1e-12);
            if good.is_empty() {
                if at_min {
                    out.stopped.push((w.index, w.side, Stop::Failed));
                    out.points.push(ProfilePoint {
                        index: w.index, side: w.side, value, x: refits[0].1.x.clone(), cost: f64::NAN, delta: f64::NAN,
                        ok: false, step_number: w.step_number, best_restart: None, n_failed: refits.len(), n_agree: 0,
                        jump: f64::NAN, predictor_error: f64::NAN, branch_jump: false,
                    });
                } else {
                    w.step = (w.step / 2.0).max(s.min_step);
                    still.push(w);
                }
                continue;
            }
            let &&(r, best) = good
                .iter()
                .min_by(|a, b| a.1.cost.partial_cmp(&b.1.cost).unwrap().then(a.0.cmp(&b.0)))
                .unwrap();
            let delta = (best.cost - cost_ref) / factor;
            let agree = s.agree_fraction * threshold;
            let n_agree = good.iter().filter(|(_, f)| (f.cost - best.cost) / factor <= agree).count();
            let predictor_error = predict(&w, value).map_or(f64::NAN, |q| far(&best.x, &q, w.index));
            let jump = far(&best.x, &w.x, w.index);
            // without a prediction (a side's first point, the first after a jump) the jump itself is tested
            let branch_jump = if predictor_error.is_nan() { jump > s.jump_tolerance } else { predictor_error > s.jump_tolerance };
            let point = ProfilePoint {
                index: w.index, side: w.side, value, x: best.x.clone(), cost: best.cost, delta, ok: true,
                step_number: w.step_number, best_restart: Some(r), n_failed: refits.len() - good.len(), n_agree,
                jump, predictor_error, branch_jump,
            };
            let beating = abort_below.is_some_and(|a| delta < -a);
            if !beating && delta - w.delta > max_rise && !at_min {
                w.step = (w.step / 2.0).max(s.min_step);
                still.push(w);
                continue;
            }
            if refits.len() > 1 && n_agree == 1 {
                out.unresolved.push(out.points.len());
            }
            if point.branch_jump {
                out.branch_jumps.push(out.points.len());
            }
            out.points.push(point.clone());
            w.n_points += 1;
            if delta - w.delta < max_rise / 2.0 {
                w.step = (w.step * s.step_factor).min(s.max_step);
            }
            // a branch jump starts a new branch: the next prediction does not reach across it
            let before = std::mem::replace(&mut w.x, point.x.clone());
            w.prev = if point.branch_jump { None } else { Some(before) };
            w.delta = delta;
            let bound = if w.side == Side::Below { lo[w.index] } else { hi[w.index] };
            if beating {
                out.stopped.push((w.index, w.side, Stop::BelowReference));
                if out.beat.as_ref().is_none_or(|b| point.delta < b.delta) {
                    out.beat = Some(point);
                }
            } else if (value - bound).abs() <= 1e-12 {
                out.stopped.push((w.index, w.side, Stop::Bound));
            } else if delta >= threshold && w.n_points >= 2 {
                out.stopped.push((w.index, w.side, Stop::Crossed));
            } else if w.n_points >= s.max_points {
                out.stopped.push((w.index, w.side, Stop::MaxPoints));
            } else {
                still.push(w);
            }
        }
        sides = still;
        if out.beat.is_some() {
            for w in &sides {
                out.stopped.push((w.index, w.side, Stop::StoppedElsewhere));
            }
            sides.clear();
        }
        if !report(&sides) {
            return Ok(None);
        }
    }
    Ok((!hook.cancelled()).then_some(out))
}

/// One refit of a round: the walker (`side`, an index into the round's sides), the held coordinate and value,
/// and the full start (the held coordinate at `value`).
struct Task {
    side: usize,
    index: usize,
    value: f64,
    start: Vec<f64>,
}

/// The refits of a round, in task order, on `threads` threads (each refit on one thread); None when `hook` ended
/// the walk, which it is asked before every refit.
fn run_refits(p: &Problem, tasks: &[Task], o: &FitOptions, threads: usize, hook: &dyn ProfileHook) -> Option<Vec<StartResult>> {
    let one = |t: &Task| (!hook.cancelled()).then(|| fit_start_held(p, &t.start, &[t.index], o));
    #[cfg(target_arch = "wasm32")]
    {
        let _ = threads;
        tasks.iter().map(one).collect()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = threads.max(1).min(tasks.len().max(1));
        if threads == 1 {
            return tasks.iter().map(one).collect();
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let done: std::sync::Mutex<Vec<Option<StartResult>>> = std::sync::Mutex::new((0..tasks.len()).map(|_| None).collect());
        std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(|| loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if k >= tasks.len() {
                        break;
                    }
                    let Some(r) = one(&tasks[k]) else { break };
                    done.lock().unwrap()[k] = Some(r);
                });
            }
        });
        // a refit is missing only when the walk was ended
        done.into_inner().unwrap().into_iter().collect()
    }
}

/// A jittered copy of `x` for one restart: normal noise of standard deviation `sd` (ln units: on a ln scale as
/// it is, / ln 10 on log10, additive × max(|x|, 1e-2 × width) on lin), clipped to the bounds; `sd` infinite: uniform in the box.
/// Coordinate `held` is not moved. Deterministic in (seed, key).
#[allow(clippy::too_many_arguments)]
fn jitter_start(x: &[f64], lo: &[f64], hi: &[f64], scales: &[Scale], held: usize, sd: f64, seed: u64, key: [u64; 4]) -> Vec<f64> {
    let mut rng = SplitMix::new(seed, key);
    let mut out: Vec<f64> = (0..x.len())
        .map(|k| {
            let v = if sd.is_infinite() {
                if lo[k].is_finite() && hi[k].is_finite() { lo[k] + rng.uniform() * (hi[k] - lo[k]) } else { x[k] }
            } else {
                let z = rng.normal() * sd;
                match scales[k] {
                    Scale::Log => x[k] + z,
                    Scale::Log10 => x[k] + z / std::f64::consts::LN_10,
                    Scale::Lin => {
                        let w = hi[k] - lo[k];
                        let unit = if w.is_finite() { (1e-2 * w).max(x[k].abs()) } else { x[k].abs().max(1.0) };
                        x[k] + z * unit
                    }
                }
            };
            v.clamp(lo[k], hi[k])
        })
        .collect();
    out[held] = x[held];
    out
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jitter_moves_a_lin_value_at_zero_and_keeps_the_held_one() {
        let x = [0.0, 1.5, 2.0];
        let (lo, hi) = ([-1.0, -10.0, -5.0], [1.0, 10.0, 5.0]);
        let sc = [Scale::Lin, Scale::Log, Scale::Log10];
        let a = jitter_start(&x, &lo, &hi, &sc, 2, 2.0, 42, [0, 1, 1, 1]);
        let b = jitter_start(&x, &lo, &hi, &sc, 2, 2.0, 42, [0, 1, 1, 1]);
        let c = jitter_start(&x, &lo, &hi, &sc, 2, 2.0, 42, [0, 1, 1, 2]);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a[0] != 0.0 && a[1] != 1.5 && a[2] == 2.0);
        assert!(a.iter().zip(lo.iter().zip(&hi)).all(|(v, (l, h))| v >= l && v <= h));
    }
}
