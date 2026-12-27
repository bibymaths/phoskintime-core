//! The log density of the posterior at many points in one call: the points in batches of lanes (one SIMD run per
//! experiment and batch, [`Problem::evaluate_lanes`]) on threads; an MCMC sampler's walkers (zeus's
//! `vectorize=True`) in one call.
//!
//! - The value at x is `-nll` ([`DensityValue::Nll`], the default: the PEtab negative log-likelihood with the
//!   priors and every normalising constant, so `exp` of it is the posterior density up to the evidence) or `-cost`
//!   ([`DensityValue::Cost`], minus the least-squares cost `½ Σ r²`, which differs from `-nll` by a constant of the
//!   problem; PhosKinTime's MCMC target is minus its objective, which is this cost).
//! - A point is `-inf` where its density is 0 or not defined: a component not finite, a component outside its
//!   bounds ([`DensityOptions::bounds`], on by default: the priors are truncated at the bounds), a simulation that
//!   fails, or a value that is not finite. The other points of its batch are unaffected.
//! - Bits: with per-lane step control ([`pkt_sim::solver::StepControl::PerLane`], the default of
//!   [`SimOptions`]) every lane of a batch is its point simulated alone, so each value has the bits of
//!   [`Problem::evaluate`] of that point alone, for every lane width, thread count, batch composition and order
//!   (`tests/density.rs`). With [`pkt_sim::solver::StepControl::Shared`] (an option) a value depends on the other
//!   points of its batch (the batches are the points in order, `lanes` at a time, after the `-inf` points are taken
//!   out, the last batch padded with copies of its last point), but not on the thread count.
//! - Threads take the batches in order; the result does not depend on their number. Errors other than a failed
//!   simulation (an input of the wrong length, an invalid option) are returned, the one of the first batch in point
//!   order.

use crate::fit::FitOptions;
use pkt_model::error::CoreError;
use pkt_problem::problem::{Eval, Problem};
use pkt_sim::solver::SimOptions;

/// What [`log_density`] gives at a point (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DensityValue {
    /// `-nll`: the log posterior density with every normalising constant (the default).
    #[default]
    Nll,
    /// `-cost`: minus the least-squares cost `½ Σ r²` (`-nll` plus a constant of the problem).
    Cost,
}

impl DensityValue {
    /// Every value, in the order of [`DensityValue::name`].
    pub const ALL: [DensityValue; 2] = [DensityValue::Nll, DensityValue::Cost];

    /// The value's name: `nll` or `cost`.
    pub fn name(self) -> &'static str {
        match self {
            DensityValue::Nll => "nll",
            DensityValue::Cost => "cost",
        }
    }

    /// The value of a name given by [`DensityValue::name`].
    pub fn from_name(name: &str) -> Option<DensityValue> {
        DensityValue::ALL.into_iter().find(|v| v.name() == name)
    }
}

/// The lane widths [`DensityOptions::lanes`] takes (0 picks [`DEFAULT_LANES`]).
pub const LANE_WIDTHS: [usize; 4] = [1, 2, 4, 8];

/// The lane width of `lanes = 0`.
// Measured (B7, erekose, one thread, KenCarp5 at the fit defaults): see docs/BENCHMARKS.md "Batched log density".
pub const DEFAULT_LANES: usize = 4;

/// Options of [`log_density`].
#[derive(Debug, Clone)]
pub struct DensityOptions {
    /// the simulation (default: the fit's, `FitOptions::default().sim`, so that the density is minus the fit's
    /// objective; its `step_control` decides whether the lanes are independent)
    pub sim: SimOptions,
    /// points per batch: one of [`LANE_WIDTHS`], or 0 for [`DEFAULT_LANES`]
    pub lanes: usize,
    /// threads (0: every available core), at most one per batch
    pub threads: usize,
    /// what is computed at a point
    pub value: DensityValue,
    /// a point outside the bounds is -inf (default true); false evaluates it
    pub bounds: bool,
}

impl Default for DensityOptions {
    fn default() -> Self {
        DensityOptions { sim: FitOptions::default().sim, lanes: 0, threads: 0, value: DensityValue::Nll, bounds: true }
    }
}

/// Callbacks of [`log_density_with`]; they change no result bit.
pub trait DensityHook: Sync {
    /// Asked before every batch (on the thread which would run it): true ends the call, which then returns no
    /// result.
    fn cancelled(&self) -> bool {
        false
    }

    /// `done` of the `total` points are evaluated (the `-inf` points known before any simulation count from the
    /// start). Called after each batch, from the thread that ran it, one call at a time and `done` strictly
    /// increasing up to `total`; false ends the call like [`DensityHook::cancelled`].
    fn points_done(&self, _done: usize, _total: usize) -> bool {
        true
    }
}

/// No callbacks.
impl DensityHook for () {}

/// The log density at every point of `xs` (each of [`Problem::n_x`] values, on the parameter scales): see the
/// module docs.
pub fn log_density(p: &Problem, xs: &[Vec<f64>], o: &DensityOptions) -> Result<Vec<f64>, CoreError> {
    Ok(log_density_with(p, xs, o, &())?.expect("a call without callbacks is not cancelled"))
}

/// [`log_density`] with callbacks: None when cancelled.
pub fn log_density_with(p: &Problem, xs: &[Vec<f64>], o: &DensityOptions, hook: &dyn DensityHook) -> Result<Option<Vec<f64>>, CoreError> {
    let lanes = match o.lanes {
        0 => DEFAULT_LANES,
        w if LANE_WIDTHS.contains(&w) => w,
        w => return Err(CoreError::Input(format!("lanes must be one of 1, 2, 4, 8 (or 0 for {DEFAULT_LANES}), not {w}"))),
    };
    let n = p.n_x();
    if let Some(i) = xs.iter().position(|x| x.len() != n) {
        return Err(CoreError::Input(format!("point {i} has {} values, the problem estimates {n}", xs[i].len())));
    }
    let (lo, hi) = p.bounds();
    let mut out = vec![f64::NEG_INFINITY; xs.len()];
    // the points that are simulated: finite, and inside the bounds unless they are off
    let live: Vec<usize> = (0..xs.len())
        .filter(|&i| {
            let x = &xs[i];
            x.iter().all(|v| v.is_finite()) && (!o.bounds || (0..n).all(|k| x[k] >= lo[k] && x[k] <= hi[k]))
        })
        .collect();
    let batches: Vec<&[usize]> = live.chunks(lanes).collect();
    let total = xs.len();
    let known = total - live.len();
    let run = |b: usize| -> Result<Vec<f64>, CoreError> {
        let pts: Vec<&[f64]> = batches[b].iter().map(|&i| xs[i].as_slice()).collect();
        match lanes {
            1 => one(p, pts[0], o).map(|v| vec![v]),
            2 => batch::<2>(p, &pts, o),
            4 => batch::<4>(p, &pts, o),
            _ => batch::<8>(p, &pts, o),
        }
    };
    let results = run_batches(batches.len(), o.threads, known, total, &|b| batches[b].len(), &run, hook);
    let Some(results) = results else { return Ok(None) };
    for (b, r) in results.into_iter().enumerate() {
        for (&i, v) in batches[b].iter().zip(r?) {
            out[i] = v;
        }
    }
    Ok(Some(out))
}

/// The batches `0..count` on `threads` threads (0: every core), in order; None when cancelled. The results of the
/// batches from the first failed one on may be missing (Err in their place); the first Err in batch order is the
/// same for every thread count (every batch before it was started, and so finished).
fn run_batches(
    count: usize,
    threads: usize,
    known: usize,
    total: usize,
    size: &(dyn Fn(usize) -> usize + Sync),
    run: &(dyn Fn(usize) -> Result<Vec<f64>, CoreError> + Sync),
    hook: &dyn DensityHook,
) -> Option<Vec<Result<Vec<f64>, CoreError>>> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let cancelled = AtomicBool::new(false);
    let done = Mutex::new(known);
    let slots: Mutex<Vec<Option<Result<Vec<f64>, CoreError>>>> = Mutex::new((0..count).map(|_| None).collect());
    let work = || loop {
        if stop.load(Ordering::SeqCst) {
            break;
        }
        let b = next.fetch_add(1, Ordering::SeqCst);
        if b >= count {
            break;
        }
        if hook.cancelled() {
            cancelled.store(true, Ordering::SeqCst);
            stop.store(true, Ordering::SeqCst);
            break;
        }
        let r = run(b);
        let failed = r.is_err();
        slots.lock().unwrap()[b] = Some(r);
        if failed {
            // later batches are not started; the ones before this were, and finish
            stop.store(true, Ordering::SeqCst);
            continue;
        }
        let mut d = done.lock().unwrap();
        *d += size(b);
        if !hook.points_done(*d, total) {
            cancelled.store(true, Ordering::SeqCst);
            stop.store(true, Ordering::SeqCst);
        }
    };
    #[cfg(target_arch = "wasm32")]
    {
        let _ = threads;
        work();
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let t = if threads == 0 { std::thread::available_parallelism().map_or(1, |n| n.get()) } else { threads };
        let t = t.max(1).min(count.max(1));
        if t == 1 {
            work();
        } else {
            std::thread::scope(|s| {
                for _ in 0..t {
                    s.spawn(work);
                }
            });
        }
    }
    if cancelled.load(Ordering::SeqCst) {
        return None;
    }
    let slots = slots.into_inner().unwrap();
    // up to the first error every slot is filled
    let mut out = Vec::with_capacity(count);
    for s in slots {
        match s {
            Some(Ok(v)) => out.push(Ok(v)),
            Some(Err(e)) => {
                out.push(Err(e));
                break;
            }
            None => unreachable!("a batch before the first error was not run"),
        }
    }
    Some(out)
}

/// The value of an evaluation (`-inf` where it is not finite).
fn value(e: &Eval, v: DensityValue) -> f64 {
    let d = match v {
        DensityValue::Nll => -e.nll,
        DensityValue::Cost => -e.cost(),
    };
    if d.is_finite() { d } else { f64::NEG_INFINITY }
}

/// One point alone: [`Problem::evaluate`]; a failed simulation is `-inf`.
fn one(p: &Problem, x: &[f64], o: &DensityOptions) -> Result<f64, CoreError> {
    match p.evaluate(x, &o.sim) {
        Ok(e) => Ok(value(&e, o.value)),
        Err(CoreError::SolveFailed { .. }) => Ok(f64::NEG_INFINITY),
        Err(e) => Err(e),
    }
}

/// Up to W points in one batch ([`Problem::evaluate_lanes`]); the unused lanes repeat the last point. A failed
/// lane is `-inf`; an Err of a failed simulation (every lane of an experiment failed: every point fails) is `-inf`
/// for all.
fn batch<const W: usize>(p: &Problem, pts: &[&[f64]], o: &DensityOptions) -> Result<Vec<f64>, CoreError> {
    let n = p.n_x();
    let last = pts.len() - 1;
    let xs: Vec<[f64; W]> = (0..n).map(|k| std::array::from_fn(|q| pts[q.min(last)][k])).collect();
    match p.evaluate_lanes::<W>(&xs, &o.sim) {
        Ok(evs) => Ok(evs[..pts.len()].iter().map(|e| e.as_ref().map_or(f64::NEG_INFINITY, |e| value(e, o.value))).collect()),
        Err(CoreError::SolveFailed { .. }) => Ok(vec![f64::NEG_INFINITY; pts.len()]),
        Err(e) => Err(e),
    }
}
