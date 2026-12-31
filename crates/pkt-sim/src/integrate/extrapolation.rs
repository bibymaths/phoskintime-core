//! Linearly implicit Euler extrapolation with the rows in parallel (SOLVER_GAPS G-16, opt-in): the method of the
//! SEULEX class ("Solving Ordinary Differential Equations II", Section IV.9; the parallel variant: "Parallel
//! implicit extrapolation" reviews as cited for [S43] in SOLVER_GAPS), on the core's block structure.
//!
//! A step of size H from (t, y₀) computes, for row j = 1..k, `n_j = j` linearly implicit Euler substeps of size
//! `h = H / n_j` with the Jacobian at the step's start:
//!
//! ```text
//!     (I - h J(t, y₀)) Δ_m = h f(t + m h, y_m),   y_{m+1} = y_m + Δ_m,
//! ```
//!
//! solved block by block as the Rosenbrock methods do (the block's factors of `I - h J_bb`, the off-block products
//! from the forward-mode tapes at the step's start). The rows' end values `T_{j,1}` have an asymptotic error
//! expansion in powers of h, so the Aitken-Neville table `T_{j,l+1} = T_{j,l} + (T_{j,l} - T_{j-1,l}) / (n_j /
//! n_{j-l} - 1)` gives `T_{k,k}` of order k; `T_{k,k} - T_{k,k-1}` is the error estimate (RMS, scale atol + rtol
//! max(|y|, |y_new|)), the step `H · clamp(0.9 err^(-1/k), 0.2, 4)`.
//!
//! The rows only share the start: with [`ExtrapolationOptions::threads`] above 1 they run on that many threads, each
//! with its own work space, row j paired with row k + 1 - j for balance. A row's arithmetic does not depend on where
//! it runs, so the results are the same bits for every number of threads.
//!
//! One lane. Refused: events, `delay()`, algebraic rules, steady-state starts and pre-equilibration, and models with
//! time switches (piecewise functions of time).

use crate::solver::{Compiled, SimOptions, Work};
use pkt_kernels::lanes;
use pkt_model::error::CoreError;

/// Settings of [`Compiled::simulate_extrapolated`].
#[derive(Debug, Clone, Copy)]
pub struct ExtrapolationOptions {
    /// rows of the table (the order), at least 2
    pub order: usize,
    /// threads for the rows (1: serial; 0: the machine's available parallelism)
    pub threads: usize,
}

impl Default for ExtrapolationOptions {
    fn default() -> Self {
        ExtrapolationOptions { order: 6, threads: 1 }
    }
}

/// Output of [`Compiled::simulate_extrapolated`].
#[derive(Debug, Clone)]
pub struct ExtrapolationResult {
    /// outputs, one row per time, one entry per selection
    pub values: Vec<Vec<f64>>,
    /// accepted steps
    pub steps: usize,
    /// rejected steps
    pub rejected: usize,
}

impl Compiled {
    /// One row: `n` linearly implicit Euler substeps of `H / n` from the snapshot `snap` (registers at (t, y₀) with
    /// every assignment). None where a factorisation failed or a value is not finite.
    fn lie_row(&self, w: &mut Work<1>, snap: &[[f64; 1]], y0: &[[f64; 1]], t: f64, hh: f64, n: usize) -> Option<Vec<f64>> {
        let ns = self.n_states();
        if w.k.len() < ns {
            w.k.resize(ns, [0.0; 1]);
        }
        let h = hh / n as f64;
        w.r.copy_from_slice(snap);
        for bi in 0..self.blocks.len() {
            self.factor(w, bi, h).ok()?;
        }
        w.y.copy_from_slice(y0);
        for m in 0..n {
            self.rhs_at(w, t + m as f64 * h, false, 0);
            w.r.copy_from_slice(snap);
            for &a in &self.tan_regs {
                w.r[a as usize] = [0.0; 1];
            }
            lanes::run::<1>(&self.time_jvp, &mut w.r);
            for (bi, blk) in self.blocks.iter().enumerate() {
                lanes::run::<1>(&blk.val_jvp, &mut w.r);
                for k in 0..blk.states.len() {
                    let i = blk.states[k];
                    let jv = w.r[self.tan[blk.freg[k] as usize] as usize][0];
                    w.rhs[k] = [h * (w.k[i][0] + jv)];
                }
                self.solve_block(w, bi);
                for k in 0..blk.states.len() {
                    let x = w.rhs[k];
                    if !x[0].is_finite() {
                        return None;
                    }
                    w.r[self.tan[blk.sreg[k] as usize] as usize] = x;
                }
                lanes::run::<1>(&blk.post_jvp, &mut w.r);
            }
            for blk in &self.blocks {
                for k in 0..blk.states.len() {
                    let i = blk.states[k];
                    w.y[i][0] += w.r[self.tan[blk.sreg[k] as usize] as usize][0];
                }
            }
        }
        Some(w.y.iter().map(|v| v[0]).collect())
    }

    /// Simulate with parallel linearly implicit Euler extrapolation (module docs) from the constants `consts` (None:
    /// the defaults), reading `selections` at `times` (sorted, from `o.t0`).
    ///
    /// # Errors
    ///
    /// [`CoreError::Unsupported`] for the refused features, [`CoreError::Input`] for unsorted times or an order
    /// below 2, and [`CoreError::SolveFailed`] for a step below its minimum or `max_steps`.
    pub fn simulate_extrapolated(
        &self,
        consts: Option<&[f64]>,
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
        e: ExtrapolationOptions,
    ) -> Result<ExtrapolationResult, CoreError> {
        let what = if self.algebraic.iter().any(|&a| a) {
            Some("algebraic rules")
        } else if !self.events.is_empty() {
            Some("events")
        } else if !self.delays.is_empty() {
            Some("delay()")
        } else if self.steady.is_some() || o.preequilibration.is_some() {
            Some("a steady-state start or pre-equilibration")
        } else if !self.switch_regs.is_empty() {
            Some("time switches")
        } else {
            None
        };
        if let Some(what) = what {
            return Err(CoreError::unsupported(format!("extrapolation with {what}"), "extrapolation"));
        }
        if e.order < 2 {
            return Err(CoreError::Input("extrapolation needs an order of at least 2".into()));
        }
        if times.windows(2).any(|p| p[1] < p[0]) || times.first().is_some_and(|&t| t < o.t0) {
            return Err(CoreError::Input("times must be sorted and not before t0".into()));
        }
        let k = e.order;
        let threads = match e.threads {
            0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
            n => n,
        }
        .min(k.div_ceil(2))
        .max(1);
        // the rows of each thread: j paired with k + 1 - j
        let mut groups: Vec<Vec<usize>> = vec![vec![]; threads];
        for p in 0..k.div_ceil(2) {
            let g = &mut groups[p % threads];
            g.push(p + 1);
            if k - p != p + 1 {
                g.push(k - p);
            }
        }
        let ns = self.n_states();
        let mut w = self.take_work::<1>();
        let c1: Option<Vec<[f64; 1]>> = consts.map(|c| c.iter().map(|&v| [v]).collect());
        self.start(&mut w, c1.as_deref(), o.t0)?;
        let mut y: Vec<f64> = self.state_regs.iter().map(|&r| w.r[r as usize][0]).collect();
        let mut res = ExtrapolationResult { values: Vec::with_capacity(times.len()), steps: 0, rejected: 0 };
        let record = |w: &mut Work<1>, t: f64, y: &[f64], res: &mut ExtrapolationResult| {
            let yl: Vec<[f64; 1]> = y.iter().map(|&v| [v]).collect();
            self.eval_at(w, t, &yl);
            res.values.push(selections.iter().map(|&s| w.r[s as usize][0]).collect());
        };
        let mut t = o.t0;
        let mut next = 0;
        while next < times.len() && times[next] <= t {
            record(&mut w, t, &y, &mut res);
            next += 1;
        }
        let span = (times.last().copied().unwrap_or(o.t0) - o.t0).abs().max(1e-300);
        let mut hh = o.h0.unwrap_or(1e-3 * span).min(span);
        let hmin = 1e-14 * span.max(1.0);
        while next < times.len() {
            let stop = times[next];
            if res.steps + res.rejected >= o.max_steps {
                return Err(CoreError::SolveFailed { lane: Some(0), reason: "extrapolation: max_steps".into(), time: t });
            }
            let last = t + hh >= stop;
            let step = if last { stop - t } else { hh };
            // the start: registers at (t, y) with every assignment
            let yl: Vec<[f64; 1]> = y.iter().map(|&v| [v]).collect();
            self.eval_at(&mut w, t, &yl);
            let snap = w.r.clone();
            let mut rows: Vec<Option<Vec<f64>>> = vec![None; k + 1];
            if threads == 1 {
                for j in 1..=k {
                    rows[j] = self.lie_row(&mut w, &snap, &yl, t, step, j);
                }
            } else {
                let got: Vec<Vec<(usize, Option<Vec<f64>>)>> = std::thread::scope(|s| {
                    let hs: Vec<_> = groups
                        .iter()
                        .map(|g| {
                            let (snap, yl) = (&snap, &yl);
                            s.spawn(move || {
                                let mut tw = self.take_work::<1>();
                                g.iter().map(|&j| (j, self.lie_row(&mut tw, snap, yl, t, step, j))).collect::<Vec<_>>()
                            })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().unwrap_or_default()).collect()
                });
                for (j, r) in got.into_iter().flatten() {
                    rows[j] = r;
                }
            }
            let ok = rows[1..].iter().all(Option::is_some);
            let mut err = f64::INFINITY;
            let mut y_new = vec![];
            if ok {
                // Aitken-Neville on n_j = j
                let mut tab: Vec<Vec<f64>> = rows[1..].iter().map(|r| r.clone().unwrap_or_default()).collect();
                let mut lower = vec![];
                for l in 1..k {
                    if l == k - 1 {
                        // T_{k,k-1}: the order below, for the estimate
                        lower = tab[k - 1].clone();
                    }
                    for j in (l..k).rev() {
                        let ratio = (j + 1) as f64 / (j - l + 1) as f64 - 1.0;
                        let (a, b) = (tab[j].clone(), &tab[j - 1]);
                        tab[j] = a.iter().zip(b).map(|(x, y)| x + (x - y) / ratio).collect();
                    }
                }
                // tab[k-1] is T_{k,k}
                y_new = tab[k - 1].clone();
                let e2: f64 = (0..ns)
                    .map(|i| {
                        let sc = o.atol + o.rtol * y[i].abs().max(y_new[i].abs());
                        ((y_new[i] - lower[i]) / sc).powi(2)
                    })
                    .sum::<f64>();
                err = if ns > 0 { (e2 / ns as f64).sqrt() } else { 0.0 };
                if !err.is_finite() || y_new.iter().any(|v| !v.is_finite()) {
                    err = f64::INFINITY;
                }
            }
            let fac = if err.is_finite() && err > 0.0 {
                (0.9 * libm::pow(err, -1.0 / k as f64)).clamp(0.2, 4.0)
            } else if err == 0.0 {
                4.0
            } else {
                0.2
            };
            if err <= 1.0 {
                t = if last { stop } else { t + step };
                y = y_new;
                res.steps += 1;
                while next < times.len() && times[next] <= t {
                    record(&mut w, t, &y, &mut res);
                    next += 1;
                }
                if !last || fac < 1.0 {
                    hh = step * fac;
                }
            } else {
                res.rejected += 1;
                hh = step * fac;
                if hh < hmin {
                    return Err(CoreError::SolveFailed { lane: Some(0), reason: "extrapolation: step size below its minimum".into(), time: t });
                }
            }
        }
        Ok(res)
    }
}
