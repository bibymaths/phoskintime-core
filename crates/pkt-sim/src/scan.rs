//! Batched evaluation of a sample matrix: many parameter sets of one model, `W` at a time on the lanes, the
//! batches spread over threads (Morris / Sobol designs, scenario scans, posterior or GP draws, dose pages).
//!
//! Each sample sets the constants `which` (indices into `const_ids`, no index twice) on top of the base
//! constants. Samples are grouped into batches of `W` in their order; a last, partial batch is filled with copies
//! of its first sample (a copy has the same error as its source, so the shared step control is that of the batch
//! without it), and the copies' results are dropped. The grouping does not depend on the number of threads, so
//! the result does not either. The lanes of a batch share the step control: a sample's values are those of its
//! batch, bit for bit, and within the solver tolerance of the sample run alone (another `W` or sample order gives
//! other batches).
//!
//! Failures: a sample whose solve fails is reported in `failed`, its values and reductions NaN. A failure that
//! names its lane is handled by [`Compiled::simulate_changes`] (the lane is replaced by a good one and the batch
//! solved again, so the others' results are those of the batch without it); "too many steps" names the lane that
//! limited the most steps. A failure that names no lane (a multistep failure on the first step of a stop interval,
//! the adjoint's backward-step failures) makes the scan solve each sample of the batch alone to find
//! the failing ones and then the batch without them; if that batch still fails, every sample of the batch takes
//! its result alone. Input errors (sizes, times, options) are errors of the whole scan.
//!
//! Outputs per sample: the trajectories (`[time][selection]`, optional) and
//! - reductions per selection over the output times ([`Reduce`]): mean, max, min, last and the trapezoid integral
//!   (0 with one time); NaN in, NaN out;
//! - pooled reductions over every selection and time ([`Pool`], PhosKinTime's scalar Morris targets: total,
//!   absolute total, mean, absolute mean, variance, L2 norm, max |v|), over the finite values only (0 when none
//!   is), as PhosKinTime's `_compute_scalar_metric`.
//!
//! Reductions are taken inside each batch, so without trajectories the memory is that of the reductions.
//! [`ScanResult::quantiles`] gives bands over the samples that did not fail.
//!
//! Timed changes (`changes`) are the same for every sample: their times and values; per-sample values or schedules
//! are not supported here.

use crate::solver::{Compiled, SimOptions};
use pkt_model::error::CoreError;

/// A reduction of one selection over the output times to one number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reduce {
    /// arithmetic mean of the values at the output times (not weighted by time)
    Mean,
    /// largest value (NaN if any is NaN)
    Max,
    /// smallest value (NaN if any is NaN)
    Min,
    /// value at the last output time
    Last,
    /// trapezoid integral over the output times
    Integral,
}

/// A reduction of every selection at every output time to one number (the finite values only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pool {
    /// sum
    Total,
    /// sum of absolute values
    AbsTotal,
    /// arithmetic mean
    Mean,
    /// mean of absolute values
    AbsMean,
    /// population variance (NumPy's `var`)
    Variance,
    /// square root of the sum of squares
    L2,
    /// largest absolute value
    MaxAbs,
}

/// Options of [`Compiled::scan`]. Defaults: default [`SimOptions`], 1 thread, trajectories kept, no reductions.
#[derive(Debug, Clone)]
pub struct ScanOptions {
    /// simulation options of every batch
    pub sim: SimOptions,
    /// batches run on this many threads (wasm32: 1)
    pub threads: usize,
    /// keep every sample's trajectory (memory: samples × times × selections)
    pub keep_trajectories: bool,
    /// reductions over time, one result per sample and selection
    pub reductions: Vec<Reduce>,
    /// pooled reductions over all selections and times, one result per sample
    pub pooled: Vec<Pool>,
}

impl Default for ScanOptions {
    fn default() -> Self {
        ScanOptions { sim: SimOptions::default(), threads: 1, keep_trajectories: true, reductions: vec![], pooled: vec![] }
    }
}

/// Result of [`Compiled::scan`]; samples are in the order given.
#[derive(Debug, Clone)]
pub struct ScanResult {
    /// `[sample][time][selection]` when kept
    pub trajectories: Option<Vec<Vec<Vec<f64>>>>,
    /// `[reduction][sample][selection]`, in `ScanOptions::reductions` order
    pub reduced: Vec<Vec<Vec<f64>>>,
    /// `[pool][sample]`, in `ScanOptions::pooled` order
    pub pooled: Vec<Vec<f64>>,
    /// per sample: why its solve failed
    pub failed: Vec<Option<String>>,
    /// the output times
    pub times: Vec<f64>,
    /// accepted steps of each batch's final solve (0 when no solve of the batch succeeded; the sum over its
    /// samples when they were solved alone)
    pub steps: Vec<usize>,
}

impl ScanResult {
    /// Quantiles `qs` (in [0, 1]) over the samples that did not fail, `[q][time][selection]` (linear between order
    /// statistics, NumPy's default); NaN values of good samples are left out (NumPy would give NaN); NaN where no
    /// value is left. Needs the trajectories.
    pub fn quantiles(&self, qs: &[f64], n_selections: usize) -> Result<Vec<Vec<Vec<f64>>>, CoreError> {
        let tr = self.trajectories.as_ref().ok_or_else(|| CoreError::Input("quantiles need the trajectories".into()))?;
        if qs.iter().any(|q| !(0.0..=1.0).contains(q)) {
            return Err(CoreError::Input("quantiles must be in [0, 1]".into()));
        }
        let ok: Vec<&Vec<Vec<f64>>> = tr.iter().zip(&self.failed).filter(|(_, f)| f.is_none()).map(|(t, _)| t).collect();
        let (nt, ns) = (self.times.len(), n_selections);
        let mut out = vec![vec![vec![f64::NAN; ns]; nt]; qs.len()];
        let mut col = Vec::with_capacity(ok.len());
        for t in 0..nt {
            for s in 0..ns {
                col.clear();
                col.extend(ok.iter().map(|tr| tr[t][s]).filter(|v| !v.is_nan()));
                if col.is_empty() {
                    continue;
                }
                col.sort_by(|a, b| a.partial_cmp(b).unwrap());
                for (k, &q) in qs.iter().enumerate() {
                    let pos = q * (col.len() - 1) as f64;
                    let (i, f) = (pos.floor() as usize, pos - pos.floor());
                    let hi = col[(i + 1).min(col.len() - 1)];
                    out[k][t][s] = col[i] + f * (hi - col[i]);
                }
            }
        }
        Ok(out)
    }
}

/// NaN-propagating max / min
fn nmax(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}
fn nmin(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }
}

fn reduce(r: Reduce, times: &[f64], traj: &[Vec<f64>], s: usize) -> f64 {
    let v = traj.iter().map(|row| row[s]);
    let first = traj[0][s];
    match r {
        Reduce::Mean => v.sum::<f64>() / traj.len() as f64,
        Reduce::Max => v.fold(first, nmax),
        Reduce::Min => v.fold(first, nmin),
        Reduce::Last => traj[traj.len() - 1][s],
        Reduce::Integral => {
            (1..traj.len()).fold(0.0, |acc, k| acc + 0.5 * (times[k] - times[k - 1]) * (traj[k][s] + traj[k - 1][s]))
                + if first.is_nan() { f64::NAN } else { 0.0 }
        }
    }
}

fn pool(p: Pool, traj: &[Vec<f64>]) -> f64 {
    let v: Vec<f64> = traj.iter().flatten().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return 0.0;
    }
    let n = v.len() as f64;
    match p {
        Pool::Total => v.iter().sum(),
        Pool::AbsTotal => v.iter().map(|x| x.abs()).sum(),
        Pool::Mean => v.iter().sum::<f64>() / n,
        Pool::AbsMean => v.iter().map(|x| x.abs()).sum::<f64>() / n,
        Pool::Variance => {
            let m = v.iter().sum::<f64>() / n;
            v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n
        }
        Pool::L2 => v.iter().map(|x| x * x).sum::<f64>().sqrt(),
        Pool::MaxAbs => v.iter().fold(0.0, |a, x| a.max(x.abs())),
    }
}

/// The constants of `W` lanes holding samples `lanes[q]` (`[const][lane]`).
fn lane_consts<const W: usize>(base: &[f64], which: &[usize], samples: &[Vec<f64>], lanes: &[usize; W]) -> Vec<[f64; W]> {
    let mut c: Vec<[f64; W]> = base.iter().map(|&v| [v; W]).collect();
    for (q, &s) in lanes.iter().enumerate() {
        for (k, &ci) in which.iter().enumerate() {
            c[ci][q] = samples[s][k];
        }
    }
    c
}

/// One batch's per-sample output: trajectories (kept or not), reductions, pooled, failure, and the steps.
struct BatchOut {
    traj: Vec<Vec<Vec<f64>>>,
    reduced: Vec<Vec<Vec<f64>>>,
    pooled: Vec<Vec<f64>>,
    failed: Vec<Option<String>>,
    steps: usize,
}

type Batch = Result<BatchOut, CoreError>;
/// a timed change on the lanes: time, (constant, value per lane)
type LaneChange<const W: usize> = (f64, Vec<(usize, [f64; W])>);
/// one lane's trajectory (`[time][selection]`) or why it failed
type LaneOut = Result<Vec<Vec<f64>>, String>;

impl Compiled {
    /// Simulate every sample (values of the constants `which`, on top of `base` or the model's constants) at the
    /// output `times`, `W` samples per batch, with the timed `changes` of every sample; see the module doc.
    #[allow(clippy::too_many_arguments)]
    pub fn scan<const W: usize>(
        &self,
        base: Option<&[f64]>,
        which: &[usize],
        samples: &[Vec<f64>],
        changes: &[(f64, Vec<(usize, f64)>)],
        times: &[f64],
        selections: &[u32],
        o: &ScanOptions,
    ) -> Result<ScanResult, CoreError> {
        let base: Vec<f64> = match base {
            Some(b) if b.len() == self.const_regs.len() => b.to_vec(),
            Some(b) => return Err(CoreError::Input(format!("{} base constants, the model has {}", b.len(), self.const_regs.len()))),
            None => self.const_default.clone(),
        };
        if which.iter().any(|&i| i >= self.const_regs.len()) {
            return Err(CoreError::Input("a varied constant index is outside the model".into()));
        }
        if which.iter().enumerate().any(|(k, i)| which[..k].contains(i)) {
            return Err(CoreError::Input("a varied constant is listed twice".into()));
        }
        if let Some(k) = samples.iter().position(|s| s.len() != which.len()) {
            return Err(CoreError::Input(format!("sample {k} has {} values, {} constants vary", samples[k].len(), which.len())));
        }
        if times.is_empty() {
            return Err(CoreError::Input("no output times".into()));
        }
        if let Some(&r) = selections.iter().find(|&&r| r as usize >= self.regs.n as usize) {
            return Err(CoreError::Input(format!("selection register {r} is outside the model")));
        }
        // the inputs a batch would refuse, once for the whole scan (also when there are no samples)
        if !(o.sim.rtol > 0.0 && o.sim.rtol.is_finite()) || !(o.sim.atol >= 0.0 && o.sim.atol.is_finite()) {
            return Err(CoreError::Input(format!("rtol must be > 0 and atol >= 0 (finite); got {}, {}", o.sim.rtol, o.sim.atol)));
        }
        if times.windows(2).any(|p| p[1] < p[0]) || times[0] < o.sim.t0 {
            return Err(CoreError::Input("output times must be sorted and not before t0".into()));
        }
        if changes.windows(2).any(|p| p[1].0 < p[0].0) || changes.iter().any(|c| c.0.is_nan() || c.0 <= o.sim.t0) {
            return Err(CoreError::Input("timed changes must be sorted and after t0".into()));
        }
        if changes.iter().flat_map(|c| &c.1).any(|&(i, _)| i >= self.const_regs.len()) {
            return Err(CoreError::Input("timed change of an unknown constant".into()));
        }
        let ch: Vec<LaneChange<W>> =
            changes.iter().map(|(t, l)| (*t, l.iter().map(|&(i, v)| (i, [v; W])).collect())).collect();
        let nb = samples.len().div_ceil(W);
        let ns = selections.len();
        let nan_traj = || vec![vec![f64::NAN; ns]; times.len()];
        // solve W lanes holding samples `lanes`: per lane its trajectory or its error; Err only for input errors
        let solve = |lanes: &[usize; W]| -> Result<(Vec<LaneOut>, usize), CoreError> {
            let c = lane_consts::<W>(&base, which, samples, lanes);
            match self.simulate_changes::<W>(Some(&c), &ch, times, selections, &o.sim) {
                Ok(r) => Ok((
                    (0..W)
                        .map(|q| match &r.lane_errors[q] {
                            Some(e) => Err(e.clone()),
                            None => Ok(r.values.iter().map(|row| row.iter().map(|v| v[q]).collect()).collect()),
                        })
                        .collect(),
                    r.steps,
                )),
                Err(CoreError::SolveFailed { reason, time, .. }) => {
                    let e = format!("solve failed at t = {time}: {reason}");
                    Ok(((0..W).map(|_| Err(e.clone())).collect(), 0))
                }
                Err(e) => Err(e),
            }
        };
        let run = |b: usize| -> Batch {
            let first = b * W;
            let real = (samples.len() - first).min(W);
            let mut lanes = [first; W];
            for (q, l) in lanes.iter_mut().enumerate().take(real) {
                *l = first + q;
            }
            let (mut per, mut steps) = solve(&lanes)?;
            let lane_less = steps == 0 && per[..real].iter().all(|r| r.is_err());
            if lane_less && real > 0 {
                // a failure without a lane (or every lane failed): each sample alone, then the batch without the
                // failing ones
                let mut alone = Vec::with_capacity(real);
                let mut alone_steps = 0;
                for q in 0..real {
                    let (r, st) = solve(&[first + q; W])?;
                    alone_steps += st;
                    alone.push(r.into_iter().next().unwrap());
                }
                if let Some(good) = (0..real).find(|&q| alone[q].is_ok()) {
                    let mut l2 = lanes;
                    for q in 0..W {
                        if q >= real || alone[q].is_err() {
                            l2[q] = first + good;
                        }
                    }
                    let (again, st) = solve(&l2)?;
                    if st > 0 && (0..real).all(|q| alone[q].is_err() || again[q].is_ok()) {
                        per = (0..real)
                            .map(|q| if let Err(e) = &alone[q] { Err(e.clone()) } else { again[q].clone() })
                            .collect();
                        steps = st;
                    } else {
                        per = alone;
                        steps = alone_steps;
                    }
                } else {
                    per = alone;
                }
            }
            let mut out = BatchOut {
                traj: Vec::new(),
                reduced: vec![Vec::with_capacity(real); o.reductions.len()],
                pooled: vec![Vec::with_capacity(real); o.pooled.len()],
                failed: Vec::with_capacity(real),
                steps,
            };
            for r in per.into_iter().take(real) {
                let (t, f) = match r {
                    Ok(t) => (t, None),
                    Err(e) => (nan_traj(), Some(e)),
                };
                for (k, &red) in o.reductions.iter().enumerate() {
                    out.reduced[k].push((0..ns).map(|s| if f.is_some() { f64::NAN } else { reduce(red, times, &t, s) }).collect());
                }
                for (k, &pl) in o.pooled.iter().enumerate() {
                    out.pooled[k].push(if f.is_some() { f64::NAN } else { pool(pl, &t) });
                }
                out.failed.push(f);
                if o.keep_trajectories {
                    out.traj.push(t);
                }
            }
            Ok(out)
        };
        let batches = run_batches(nb, o.threads, &run)?;
        let mut res = ScanResult {
            trajectories: o.keep_trajectories.then(Vec::new),
            reduced: vec![Vec::with_capacity(samples.len()); o.reductions.len()],
            pooled: vec![Vec::with_capacity(samples.len()); o.pooled.len()],
            failed: Vec::with_capacity(samples.len()),
            times: times.to_vec(),
            steps: Vec::with_capacity(nb),
        };
        for b in batches {
            for (k, r) in b.reduced.into_iter().enumerate() {
                res.reduced[k].extend(r);
            }
            for (k, p) in b.pooled.into_iter().enumerate() {
                res.pooled[k].extend(p);
            }
            res.failed.extend(b.failed);
            res.steps.push(b.steps);
            if let Some(all) = res.trajectories.as_mut() {
                all.extend(b.traj);
            }
        }
        Ok(res)
    }
}

/// Run batches 0..nb on `threads` threads, results in batch order; the first input error (in batch order) wins.
fn run_batches(nb: usize, threads: usize, run: &(dyn Fn(usize) -> Batch + Sync)) -> Result<Vec<BatchOut>, CoreError> {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = threads;
        (0..nb).map(run).collect()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = threads.max(1).min(nb.max(1));
        if threads == 1 {
            return (0..nb).map(run).collect();
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        let done: std::sync::Mutex<Vec<Option<Batch>>> = std::sync::Mutex::new((0..nb).map(|_| None).collect());
        std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(|| loop {
                    let b = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if b >= nb {
                        break;
                    }
                    let r = run(b);
                    done.lock().unwrap()[b] = Some(r);
                });
            }
        });
        done.into_inner().unwrap().into_iter().map(|r| r.expect("every batch ran")).collect()
    }
}
