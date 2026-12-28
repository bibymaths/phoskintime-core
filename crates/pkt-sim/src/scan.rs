//! Batched evaluation of a sample matrix: many parameter sets of one model, `W` at a time on the lanes, the
//! batches spread over threads (Morris / Sobol designs, scenario scans, posterior or GP draws, dose pages).
//!
//! Each sample sets the constants `which` (indices into `const_ids`, no index twice) on top of the base
//! constants. Samples are grouped into batches of `W` in their order; a last, partial batch is filled with copies
//! of its first sample (a copy has the same error as its source, so the shared step control is that of the batch
//! without it), and the copies' results are dropped. The grouping does not depend on the number of threads, so
//! the result does not either. With per-lane step control (`SimOptions::step_control`, an option) every lane is
//! bit for bit its sample run alone (one lane), whatever its batch; with shared control (the default) the lanes of a batch share
//! one step size: a sample's values are those of its batch, bit for bit, and within the solver tolerance of the
//! sample run alone (another `W` or sample order gives other batches).
//!
//! Timed changes: `changes` are common to every sample; [`Compiled::scan_with`] also takes changes per sample
//! (their own times and values), merged with the common ones ([`merge_changes`]). Only samples whose merged
//! changes have the same schedule (times, and the constants set at each) share a batch, so a lane stops only where
//! its own run stops and stays its run alone.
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
//! [`Compiled::scan_with`] takes a [`ScanHook`]: cancel before each batch and progress after it (no result when
//! cancelled). `ScanOptions::keep` keeps the trajectories of some selections only (memory: samples × times × kept),
//! `ScanOptions::quantiles` gives bands of them without keeping them.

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
    /// positions in the selections whose trajectories are kept (None: every selection); reductions and pooled
    /// values are over every selection (memory: samples × times × kept)
    pub keep: Option<Vec<usize>>,
    /// quantiles (in [0, 1]) of the kept trajectories over the samples that did not fail, into
    /// [`ScanResult::bands`]; the trajectories are kept for them inside the call and dropped after unless
    /// `keep_trajectories`
    pub quantiles: Vec<f64>,
}

impl Default for ScanOptions {
    fn default() -> Self {
        ScanOptions { sim: SimOptions::default(), threads: 1, keep_trajectories: true, reductions: vec![], pooled: vec![], keep: None, quantiles: vec![] }
    }
}

/// Result of [`Compiled::scan`]; samples are in the order given.
#[derive(Debug, Clone)]
pub struct ScanResult {
    /// `[sample][time][kept selection]` when kept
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
    /// `[q][time][kept selection]` of `ScanOptions::quantiles` ([`ScanResult::quantiles`]); empty without them
    pub bands: Vec<Vec<Vec<f64>>>,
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
/// timed changes of one run: `(time, [(constant index, value)])`, sorted by time
pub type Changes = Vec<(f64, Vec<(usize, f64)>)>;

/// Callbacks of [`Compiled::scan_with`]; they change no result bit.
pub trait ScanHook: Sync {
    /// Asked before every batch (on the thread which would run it): true ends the scan, which then returns no
    /// result.
    fn cancelled(&self) -> bool {
        false
    }

    /// `done` of the `total` samples are solved. Called after each batch, from the thread that ran it, one call at
    /// a time and `done` strictly increasing up to `total`; false ends the scan like [`ScanHook::cancelled`].
    fn samples_done(&self, _done: usize, _total: usize) -> bool {
        true
    }
}

/// No callbacks.
impl ScanHook for () {}

/// The changes of one sample: the common ones merged with its own, by time; at a time both give, one change with
/// the common values first and the sample's after them (a sample's value of a constant wins), sorted by constant
/// index, each constant once.
pub fn merge_changes(common: &[(f64, Vec<(usize, f64)>)], own: &[(f64, Vec<(usize, f64)>)]) -> Changes {
    let mut times: Vec<f64> = common.iter().chain(own).map(|c| c.0).collect();
    times.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    times.dedup_by(|a, b| a.to_bits() == b.to_bits() || a == b);
    times
        .into_iter()
        .map(|t| {
            let mut set: Vec<(usize, f64)> = Vec::new();
            for &(i, v) in common.iter().chain(own).filter(|c| c.0 == t).flat_map(|c| &c.1) {
                match set.iter_mut().find(|p| p.0 == i) {
                    Some(p) => p.1 = v,
                    None => set.push((i, v)),
                }
            }
            set.sort_by_key(|p| p.0);
            (t, set)
        })
        .collect()
}

/// a run's change times (bits) and the constants set at each
type Schedule = Vec<(u64, Vec<usize>)>;

/// The schedule of a run's changes: its times (bits) and the constants each one sets. Samples of one schedule can
/// share a batch.
fn schedule(ch: &Changes) -> Schedule {
    ch.iter().map(|(t, l)| (t.to_bits(), l.iter().map(|p| p.0).collect())).collect()
}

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
        let r = self.scan_with::<W>(base, which, samples, changes, None, times, selections, o, &())?;
        Ok(r.expect("a scan without callbacks is not cancelled"))
    }

    /// [`Compiled::scan`] with timed changes per sample and callbacks: `sample_changes[s]` (one list per sample,
    /// sorted, after t0) are merged with the common `changes` ([`merge_changes`]). Samples whose merged changes have
    /// the same schedule (times, and the constants set at each) are batched together, in sample order, the
    /// schedules in the order of their first sample; without `sample_changes` this is one schedule, the batches of
    /// [`Compiled::scan`]. `steps` is then per batch in that order. `hook` is asked before every batch and told
    /// after it; None when it ended the scan (no result, nothing partial).
    #[allow(clippy::too_many_arguments)]
    pub fn scan_with<const W: usize>(
        &self,
        base: Option<&[f64]>,
        which: &[usize],
        samples: &[Vec<f64>],
        changes: &[(f64, Vec<(usize, f64)>)],
        sample_changes: Option<&[Changes]>,
        times: &[f64],
        selections: &[u32],
        o: &ScanOptions,
        hook: &dyn ScanHook,
    ) -> Result<Option<ScanResult>, CoreError> {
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
        if let Some(keep) = &o.keep {
            if keep.iter().any(|&k| k >= selections.len()) {
                return Err(CoreError::Input("a kept selection is outside the selections".into()));
            }
        }
        // the inputs a batch would refuse, once for the whole scan (also when there are no samples)
        if !(o.sim.rtol > 0.0 && o.sim.rtol.is_finite()) || !(o.sim.atol >= 0.0 && o.sim.atol.is_finite()) {
            return Err(CoreError::Input(format!("rtol must be > 0 and atol >= 0 (finite); got {}, {}", o.sim.rtol, o.sim.atol)));
        }
        if times.windows(2).any(|p| p[1] < p[0]) || times[0] < o.sim.t0 {
            return Err(CoreError::Input("output times must be sorted and not before t0".into()));
        }
        let check_changes = |ch: &[(f64, Vec<(usize, f64)>)], what: &str| -> Result<(), CoreError> {
            if ch.windows(2).any(|p| p[1].0 < p[0].0) || ch.iter().any(|c| !c.0.is_finite() || c.0 <= o.sim.t0) {
                return Err(CoreError::Input(format!("{what} must be sorted and after t0")));
            }
            if ch.iter().flat_map(|c| &c.1).any(|&(i, _)| i >= self.const_regs.len()) {
                return Err(CoreError::Input(format!("{what}: change of an unknown constant")));
            }
            Ok(())
        };
        check_changes(changes, "timed changes")?;
        // per sample its merged changes (None: the common ones), and the batches (sample indices, at most W each)
        let merged: Option<Vec<Changes>> = match sample_changes {
            None => None,
            Some(sc) => {
                if sc.len() != samples.len() {
                    return Err(CoreError::Input(format!("{} sample change lists for {} samples", sc.len(), samples.len())));
                }
                for (k, own) in sc.iter().enumerate() {
                    check_changes(own, &format!("timed changes of sample {k}"))?;
                }
                Some(sc.iter().map(|own| merge_changes(changes, own)).collect())
            }
        };
        let batches: Vec<Vec<usize>> = match &merged {
            None => (0..samples.len()).collect::<Vec<_>>().chunks(W).map(<[usize]>::to_vec).collect(),
            Some(m) => {
                let mut groups: Vec<(Schedule, Vec<usize>)> = Vec::new();
                for (s, ch) in m.iter().enumerate() {
                    let key = schedule(ch);
                    match groups.iter_mut().find(|g| g.0 == key) {
                        Some(g) => g.1.push(s),
                        None => groups.push((key, vec![s])),
                    }
                }
                groups.iter().flat_map(|g| g.1.chunks(W).map(<[usize]>::to_vec)).collect()
            }
        };
        let common: Vec<LaneChange<W>> =
            changes.iter().map(|(t, l)| (*t, l.iter().map(|&(i, v)| (i, [v; W])).collect())).collect();
        // the changes on the lanes holding samples `lanes` (all of one schedule)
        let lane_changes = |lanes: &[usize; W]| -> Vec<LaneChange<W>> {
            let Some(m) = &merged else { return common.clone() };
            m[lanes[0]]
                .iter()
                .enumerate()
                .map(|(k, (t, l))| {
                    let vals = l
                        .iter()
                        .enumerate()
                        .map(|(j, &(i, _))| (i, std::array::from_fn(|q| m[lanes[q]][k].1[j].1)))
                        .collect();
                    (*t, vals)
                })
                .collect()
        };
        let nb = batches.len();
        let ns = selections.len();
        let nan_traj = || vec![vec![f64::NAN; ns]; times.len()];
        // solve W lanes holding samples `lanes`: per lane its trajectory or its error; Err only for input errors
        let solve = |lanes: &[usize; W]| -> Result<(Vec<LaneOut>, usize), CoreError> {
            let c = lane_consts::<W>(&base, which, samples, lanes);
            let ch = lane_changes(lanes);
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
        let keep_traj = o.keep_trajectories || !o.quantiles.is_empty();
        let run = |b: usize| -> Batch {
            let idx = &batches[b];
            let real = idx.len();
            // a lane past the batch's samples repeats its first sample
            let lanes: [usize; W] = std::array::from_fn(|q| idx[if q < real { q } else { 0 }]);
            let (mut per, mut steps) = solve(&lanes)?;
            let lane_less = steps == 0 && per[..real].iter().all(|r| r.is_err());
            if lane_less && real > 0 {
                // a failure without a lane (or every lane failed): each sample alone, then the batch without the
                // failing ones
                let mut alone = Vec::with_capacity(real);
                let mut alone_steps = 0;
                for &s in idx {
                    let (r, st) = solve(&[s; W])?;
                    alone_steps += st;
                    alone.push(r.into_iter().next().unwrap());
                }
                if let Some(good) = (0..real).find(|&q| alone[q].is_ok()) {
                    let mut l2 = lanes;
                    for q in 0..W {
                        if q >= real || alone[q].is_err() {
                            l2[q] = idx[good];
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
                if keep_traj {
                    out.traj.push(match &o.keep {
                        None => t,
                        Some(keep) => t.iter().map(|row| keep.iter().map(|&k| row[k]).collect()).collect(),
                    });
                }
            }
            Ok(out)
        };
        let sizes: Vec<usize> = batches.iter().map(Vec::len).collect();
        let Some(done) = run_batches(nb, o.threads, samples.len(), &sizes, &run, hook) else { return Ok(None) };
        // back in sample order
        let n = samples.len();
        let mut traj: Vec<Option<Vec<Vec<f64>>>> = (0..n).map(|_| None).collect();
        let mut reduced: Vec<Vec<Vec<f64>>> = vec![vec![Vec::new(); n]; o.reductions.len()];
        let mut pooled: Vec<Vec<f64>> = vec![vec![f64::NAN; n]; o.pooled.len()];
        let mut failed: Vec<Option<String>> = vec![None; n];
        let mut steps = Vec::with_capacity(nb);
        for (b, r) in done.into_iter().enumerate() {
            let mut bo = r?;
            for (j, &s) in batches[b].iter().enumerate() {
                for (k, red) in reduced.iter_mut().enumerate() {
                    red[s] = std::mem::take(&mut bo.reduced[k][j]);
                }
                for (k, pl) in pooled.iter_mut().enumerate() {
                    pl[s] = bo.pooled[k][j];
                }
                failed[s] = bo.failed[j].take();
                if keep_traj {
                    traj[s] = Some(std::mem::take(&mut bo.traj[j]));
                }
            }
            steps.push(bo.steps);
        }
        let trajectories: Option<Vec<Vec<Vec<f64>>>> =
            keep_traj.then(|| traj.into_iter().map(|t| t.expect("every sample ran")).collect());
        let mut res = ScanResult { trajectories, reduced, pooled, failed, times: times.to_vec(), steps, bands: Vec::new() };
        if !o.quantiles.is_empty() {
            let nk = o.keep.as_ref().map_or(ns, Vec::len);
            res.bands = res.quantiles(&o.quantiles, nk)?;
            if !o.keep_trajectories {
                res.trajectories = None;
            }
        }
        Ok(Some(res))
    }
}

/// Run batches 0..nb on `threads` threads, results in batch order; None when the hook ended the scan. After an
/// input error later batches are not started (Err in their place); the first Err in batch order is the same for
/// every thread count (every batch before it was started, and so finished).
fn run_batches(
    nb: usize,
    threads: usize,
    total: usize,
    sizes: &[usize],
    run: &(dyn Fn(usize) -> Batch + Sync),
    hook: &dyn ScanHook,
) -> Option<Vec<Batch>> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let ended = AtomicBool::new(false);
    let done = Mutex::new(0usize);
    let slots: Mutex<Vec<Option<Batch>>> = Mutex::new((0..nb).map(|_| None).collect());
    let work = || loop {
        if stop.load(Ordering::SeqCst) {
            break;
        }
        let b = next.fetch_add(1, Ordering::SeqCst);
        if b >= nb {
            break;
        }
        if hook.cancelled() {
            ended.store(true, Ordering::SeqCst);
            stop.store(true, Ordering::SeqCst);
            break;
        }
        let r = run(b);
        let failed = r.is_err();
        slots.lock().unwrap()[b] = Some(r);
        if failed {
            stop.store(true, Ordering::SeqCst);
            continue;
        }
        let mut d = done.lock().unwrap();
        *d += sizes[b];
        if !hook.samples_done(*d, total) {
            ended.store(true, Ordering::SeqCst);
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
        let t = threads.max(1).min(nb.max(1));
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
    if ended.load(Ordering::SeqCst) {
        return None;
    }
    let slots = slots.into_inner().unwrap();
    // after an input error, the first Err in batch order; the batches after it may be missing
    let mut out = Vec::with_capacity(nb);
    for s in slots {
        match s {
            Some(Err(e)) => {
                out.push(Err(e));
                return Some(out);
            }
            Some(ok) => out.push(ok),
            None => {
                out.push(Err(CoreError::Input("internal: a batch did not run".into())));
                return Some(out);
            }
        }
    }
    Some(out)
}
