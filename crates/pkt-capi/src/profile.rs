//! `Problem.profile`, moved from `crates/pkt-py/src/profile.rs`.

use crate::control::Control;
use crate::fit::{thread_count, FitArgs};
use crate::problem::PktProblem;
use crate::value::{Args, Dict, Value};
use crate::Failure;
use pktcore::profile::{profile_with, ProfileHook, ProfilePoint, ProfileSettings, Side, Stop};

struct Hook<'a>(&'a Control);

impl ProfileHook for Hook<'_> {
    fn cancelled(&self) -> bool {
        !self.0.go_on()
    }

    fn parameters_done(&self, done: usize, total: usize) -> bool {
        self.0.progress(done, total)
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

fn point_dict(q: &ProfilePoint) -> Value {
    let mut d = Dict::new();
    d.set("index", Value::uint(q.index));
    d.set("side", Value::str(side_name(q.side)));
    d.set("value", Value::float(q.value));
    d.set("x", Value::vec_f64(q.x.clone()));
    d.set("cost", Value::float(q.cost));
    d.set("delta", Value::float(q.delta));
    d.set("ok", Value::Bool(q.ok));
    d.set("step_number", Value::uint(q.step_number));
    d.set("best_restart", Value::opt(q.best_restart, Value::uint));
    d.set("n_failed", Value::uint(q.n_failed));
    d.set("n_agree", Value::uint(q.n_agree));
    d.set("jump", Value::float(q.jump));
    d.set("predictor_error", Value::float(q.predictor_error));
    d.set("branch_jump", Value::Bool(q.branch_jump));
    d.value()
}

pub(crate) fn profile(h: &PktProblem, a: &Args, control: &Control) -> Result<Value, Failure> {
    let x_ref = a.vec("x_ref")?;
    let indices = a.usizes("indices")?;
    // the walk refits with the linear loss (its cost is ½ Σ r²): no loss argument
    let args = FitArgs::of(a)?;
    let max_nfev = args.max_nfev;
    let mut fit = args.options()?;
    let defaults = ProfileSettings::default();
    // the walk's own evaluation limit (the tolerances' defaults are the fit's)
    if max_nfev.is_none() {
        fit.max_nfev = defaults.fit.max_nfev;
    }
    let (cost_ref, threshold, factor) = (a.f64("cost_ref")?, a.f64("threshold")?, a.f64("factor")?);
    let abort_below = a.opt_f64("abort_below")?;
    let s = ProfileSettings {
        restarts: a.usize("restarts")?,
        jitter: a.vec("jitter")?,
        initial_step: a.f64("initial_step")?,
        min_step: a.f64("min_step")?,
        max_step: a.f64("max_step")?,
        step_factor: a.f64("step_factor")?,
        max_cost_fraction: a.f64("max_cost_fraction")?,
        max_points: a.usize("max_points")?,
        seed: a.u64("seed")?,
        fit,
        threads: thread_count(a.usize("threads")?, usize::MAX),
        predictor: a.bool("predictor")?,
        agree_fraction: a.f64("agree_fraction")?,
        jump_tolerance: a.f64("jump_tolerance")?,
    };
    let r = profile_with(&h.problem, &x_ref, &indices, cost_ref, threshold, factor, abort_below, &s, &Hook(control))?;
    control.raised()?;
    let r = r.ok_or_else(|| control.failure())?;
    let mut d = Dict::new();
    d.set("points", Value::List(r.points.iter().map(point_dict).collect()));
    let stops = r.stopped.iter().map(|&(index, side, why)| {
        let mut sd = Dict::new();
        sd.set("index", Value::uint(index));
        sd.set("side", Value::str(side_name(side)));
        sd.set("reason", Value::str(stop_name(why)));
        sd.value()
    });
    d.set("stops", Value::List(stops.collect()));
    let intervals = indices
        .iter()
        .map(|&i| {
            let (lo, hi) = r.interval(i, x_ref[i], threshold);
            (Value::uint(i), Value::Tuple(vec![Value::opt(lo, Value::Float), Value::opt(hi, Value::Float)]))
        })
        .collect();
    d.set("intervals", Value::Dict(intervals));
    d.set("beat", r.beat.as_ref().map_or(Value::None, point_dict));
    d.set("n_refits", Value::UInt(r.n_refits as u64));
    d.set("unresolved", Value::uints(&r.unresolved));
    d.set("branch_jumps", Value::uints(&r.branch_jumps));
    Ok(d.value())
}
