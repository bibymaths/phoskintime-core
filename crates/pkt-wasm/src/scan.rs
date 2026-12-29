//! Batched scans ([`pkt_sim::scan`]), their quantiles, and rest states for the browser host.
//!
//! A scan request (JSON; the samples are a row-major `n_samples x names` array beside it):
//! `{"names": [id], "times": [...], "selections": [id], "constants": {id: v}, "changes": [[t, {id: v}]],
//! "sample_changes": [[[t, {id: v}]] | null, ...], "reductions": ["mean"|"max"|"min"|"last"|"integral"],
//! "pooled": ["total"|"abs_total"|"mean"|"abs_mean"|"variance"|"l2"|"max_abs"], "keep": [id],
//! "keep_trajectories": bool, "lanes": 1|2|4|8|16|32, "step_control": "per_lane"|"shared", "t0", "rtol", "atol",
//! "method", "controller"}`. Only `names`, `times` and `selections` are required.

use crate::engine::{controller, Engine};
use pkt_sim::rk::Method;
use pkt_sim::scan::{Changes, Pool, Reduce, ScanOptions, ScanResult};
use pkt_sim::solver::{SimOptions, StepControl};
use pkt_sim::steady::{RestLimits, RestStatus};
use serde_json::{json, Value};

/// A scan's numbers, flat and in sample order.
#[derive(Debug, Clone, Default)]
pub struct ScanOut {
    /// `[sample][time][kept]`; empty when not kept
    pub values: Vec<f64>,
    /// `[reduction][sample][selection]`
    pub reduced: Vec<f64>,
    /// `[pool][sample]`
    pub pooled: Vec<f64>,
    /// per sample: why its solve failed
    pub failed: Vec<Option<String>>,
    /// accepted steps of each batch
    pub steps: Vec<usize>,
}

fn reduction(n: &str) -> Result<Reduce, String> {
    Ok(match n {
        "mean" => Reduce::Mean,
        "max" => Reduce::Max,
        "min" => Reduce::Min,
        "last" => Reduce::Last,
        "integral" => Reduce::Integral,
        _ => return Err(format!("unknown reduction {n:?}")),
    })
}

fn pooling(n: &str) -> Result<Pool, String> {
    Ok(match n {
        "total" => Pool::Total,
        "abs_total" => Pool::AbsTotal,
        "mean" => Pool::Mean,
        "abs_mean" => Pool::AbsMean,
        "variance" => Pool::Variance,
        "l2" => Pool::L2,
        "max_abs" => Pool::MaxAbs,
        _ => return Err(format!("unknown pooled value {n:?}")),
    })
}

fn strings<'a>(v: &'a Value, what: &str) -> Result<Vec<&'a str>, String> {
    match v {
        Value::Null => Ok(vec![]),
        _ => v
            .as_array()
            .and_then(|a| a.iter().map(Value::as_str).collect())
            .ok_or_else(|| format!("{what} must be an array of strings")),
    }
}

fn numbers(v: &Value, what: &str) -> Result<Vec<f64>, String> {
    v.as_array()
        .and_then(|a| a.iter().map(Value::as_f64).collect())
        .ok_or_else(|| format!("{what} must be an array of numbers"))
}

impl Engine {
    fn constant(&self, name: &str) -> Result<usize, String> {
        self.model.const_ids.iter().position(|c| c == name).ok_or_else(|| format!("unknown constant '{name}'"))
    }

    /// `{id: value}` as (index, value), sorted by index.
    fn assignments(&self, v: &Value) -> Result<Vec<(usize, f64)>, String> {
        let mut out = match v {
            Value::Null => vec![],
            _ => v
                .as_object()
                .ok_or("constants must be an object {id: value}")?
                .iter()
                .map(|(k, x)| {
                    let x = x.as_f64().ok_or_else(|| format!("constant '{k}' must be a finite number"))?;
                    Ok((self.constant(k)?, x))
                })
                .collect::<Result<Vec<_>, String>>()?,
        };
        out.sort_by_key(|p| p.0);
        Ok(out)
    }

    fn timed(&self, v: &Value) -> Result<Changes, String> {
        match v {
            Value::Null => Ok(vec![]),
            _ => v
                .as_array()
                .ok_or("changes must be an array")?
                .iter()
                .map(|e| {
                    let t = e[0].as_f64().ok_or("a change is [time, {id: value}]")?;
                    Ok((t, self.assignments(&e[1])?))
                })
                .collect(),
        }
    }

    fn base(&self, v: &Value) -> Result<Vec<f64>, String> {
        let mut base = self.model.const_default.clone();
        for (i, x) in self.assignments(v)? {
            base[i] = x;
        }
        Ok(base)
    }

    /// Scan `samples` (row-major, one row per sample, `names.len()` values) on one thread; see the module.
    pub fn scan(&self, request_json: &str, samples: &[f64]) -> Result<ScanOut, String> {
        let req: Value = serde_json::from_str(request_json).map_err(|e| format!("request JSON: {e}"))?;
        let which: Vec<usize> = strings(&req["names"], "names")?.iter().map(|n| self.constant(n)).collect::<Result<_, _>>()?;
        if which.is_empty() || samples.len() % which.len() != 0 {
            return Err(format!("{} sample values are not rows of {} names", samples.len(), which.len()));
        }
        if samples.iter().any(|v| !v.is_finite()) {
            return Err("samples must be finite".into());
        }
        let rows: Vec<Vec<f64>> = samples.chunks(which.len()).map(<[f64]>::to_vec).collect();
        let sel = strings(&req["selections"], "selections")?;
        let reg = sel
            .iter()
            .map(|s| self.model.reg_of(s).ok_or_else(|| format!("unknown selection '{s}'")))
            .collect::<Result<Vec<_>, _>>()?;
        let times = numbers(&req["times"], "times")?;
        let d = SimOptions::default();
        let sim = SimOptions {
            t0: req["t0"].as_f64().unwrap_or(d.t0),
            rtol: req["rtol"].as_f64().unwrap_or(d.rtol),
            atol: req["atol"].as_f64().unwrap_or(d.atol),
            method: match req["method"].as_str() {
                None => d.method,
                Some(n) => Method::from_name(n).ok_or_else(|| format!("unknown method {n:?}"))?,
            },
            controller: if req["controller"].is_null() { d.controller } else { controller(&req["controller"]) },
            step_control: match req["step_control"].as_str() {
                None => d.step_control,
                Some("per_lane") => StepControl::PerLane,
                Some("shared") => StepControl::Shared,
                Some(n) => return Err(format!("unknown step control {n:?}")),
            },
            ..d
        };
        let keep = match &req["keep"] {
            Value::Null => None,
            v => Some(
                strings(v, "keep")?
                    .iter()
                    .map(|n| sel.iter().position(|s| s == n).ok_or_else(|| format!("keep: '{n}' is not a selection")))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        };
        let o = ScanOptions {
            sim,
            threads: 1,
            keep_trajectories: req["keep_trajectories"].as_bool().unwrap_or(true),
            reductions: strings(&req["reductions"], "reductions")?.into_iter().map(reduction).collect::<Result<_, _>>()?,
            pooled: strings(&req["pooled"], "pooled")?.into_iter().map(pooling).collect::<Result<_, _>>()?,
            keep,
            quantiles: vec![],
        };
        let base = self.base(&req["constants"])?;
        let changes = self.timed(&req["changes"])?;
        let own = match &req["sample_changes"] {
            Value::Null => None,
            v => Some(
                v.as_array()
                    .ok_or("sample_changes must be an array")?
                    .iter()
                    .map(|l| self.timed(l))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
        };
        macro_rules! at {
            ($w:literal) => {
                self.model.scan_with::<$w>(Some(&base), &which, &rows, &changes, own.as_deref(), &times, &reg, &o, &())
            };
        }
        let r = match req["lanes"].as_u64().unwrap_or(2) {
            1 => at!(1),
            2 => at!(2),
            4 => at!(4),
            8 => at!(8),
            16 => at!(16),
            32 => at!(32),
            _ => return Err("lanes must be 1, 2, 4, 8, 16 or 32".into()),
        }
        .map_err(|e| e.to_string())?
        .expect("a scan without callbacks is not cancelled");
        Ok(ScanOut {
            values: r.trajectories.into_iter().flatten().flatten().flatten().collect(),
            reduced: r.reduced.into_iter().flatten().flatten().collect(),
            pooled: r.pooled.into_iter().flatten().collect(),
            failed: r.failed,
            steps: r.steps,
        })
    }

    /// The rest state from `"guess"` (in the order of `ids().states`; left out: the model's initial state):
    /// request `{"t0", "tol" (1e-8), "constants", "guess", "max_time"}`, result as the Python
    /// `Model.steady_state` without its wall time, plus `"states"` (the ids of `y`). Not-finite numbers are null.
    pub fn steady_state(&self, request_json: &str) -> Result<String, String> {
        let req: Value = serde_json::from_str(request_json).map_err(|e| format!("request JSON: {e}"))?;
        let t0 = req["t0"].as_f64().unwrap_or(0.0);
        let tol = req["tol"].as_f64().unwrap_or(1e-8);
        let consts: Vec<[f64; 1]> = self.base(&req["constants"])?.into_iter().map(|v| [v]).collect();
        let guess: Option<Vec<[f64; 1]>> = match &req["guess"] {
            Value::Null => None,
            v => Some(numbers(v, "guess")?.into_iter().map(|v| [v]).collect()),
        };
        let limits = RestLimits { max_time: req["max_time"].as_f64(), wall_time: None, max_simulated_time: None, cancel: None };
        let out = self
            .model
            .steady_state_at::<1>(Some(&consts), t0, guess.as_deref(), tol, &limits)
            .map_err(|e| e.to_string())?;
        let (info, status) = (&out.info, out.status[0]);
        let accepted = info.accepted[0];
        let mut reason = info.reason[0].clone();
        if let RestStatus::MaxTime = status {
            let why = reason.map_or_else(String::new, |r| format!(": {r}"));
            reason = Some(format!("stopped at the {} limit{why}", status.name()));
        } else if accepted && !info.stability_checked {
            reason = Some("stability not checked (a large block, or past the wall-time limit)".into());
        }
        let lam = info.max_real_eigenvalue[0];
        let y: Vec<f64> = out.y.iter().map(|v| v[0]).collect();
        Ok(json!({"states": self.model.state_ids, "y": accepted.then_some(y), "accepted": accepted,
                  "status": status.name(), "max_abs_rate": info.max_abs_rate[0], "min_state": info.min_state[0],
                  "max_real_eigenvalue": (info.stability_checked && !lam.is_nan()).then_some(lam),
                  "stability_checked": info.stability_checked, "rounding_floor": info.rounding_floor[0],
                  "reason": reason, "tolerance": tol, "time_reached": out.time[0], "steps": info.iterations,
                  "conservation_laws": self.model.conservation_laws().len()})
        .to_string())
    }
}

/// Quantiles `qs` over the samples that did not fail, `[q][time][kept]`, of `values` (`[sample][time][kept]`, one
/// `failed` flag per sample): [`ScanResult::quantiles`], for a scan put together from chunks.
pub fn quantiles(values: &[f64], failed: &[u8], n_times: usize, n_kept: usize, qs: &[f64]) -> Result<Vec<f64>, String> {
    let row = n_times * n_kept;
    if row == 0 || values.len() != failed.len() * row {
        return Err(format!("{} values are not {} samples of {n_times} x {n_kept}", values.len(), failed.len()));
    }
    let r = ScanResult {
        trajectories: Some(values.chunks(row).map(|s| s.chunks(n_kept).map(<[f64]>::to_vec).collect()).collect()),
        reduced: vec![],
        pooled: vec![],
        failed: failed.iter().map(|&f| (f != 0).then(String::new)).collect(),
        times: vec![0.0; n_times],
        steps: vec![],
        bands: vec![],
    };
    let q = r.quantiles(qs, n_kept).map_err(|e| e.to_string())?;
    Ok(q.into_iter().flatten().flatten().collect())
}
