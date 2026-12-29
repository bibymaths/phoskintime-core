//! State events: triggers that are not a comparison of time with a constant expression (ACCEPTANCE.md, "State
//! events"). One lane at a time (a batch is run lane by lane, so every lane is the same bits as its set alone).
//!
//! A trigger's truth is followed along the solution. After an accepted step it is sampled at a quarter, half, three
//! quarters and the end of the step (Runge-Kutta: cubic Hermite from the states and rates at both ends; BDF: its
//! interpolant). Where an event's trigger goes from false to true between two samples, the switch is located to
//! `EVENT_TOL max(1, |t|)` in time by Illinois on the trigger's margin (one relational comparison) or by bisection
//! (anything else). Runge-Kutta methods take the step again from its start for every trial point, so the located
//! state has the method's own order; BDF reads its interpolant. The events fire at the right end of the bracket.
//! Two switches of one trigger between two samples are not seen.
//!
//! Firing is SBML's: on a change from false to true (`initialValue` before `t0`); events triggered at one instant
//! run one at a time in declaration order (there are no priorities), a later one seeing the earlier ones'
//! assignments when `useValuesFromTriggerTime` is false; a non-persistent one whose trigger turns false before it
//! runs is dropped; assignments that make other triggers true add them, up to `MAX_CASCADE` per instant.

use super::*;
use crate::rk::Tableau;
use pkt_kernels::lanes;

/// A trigger's switch is bracketed to this, times `max(1, |t|)`.
pub(crate) const EVENT_TOL: f64 = 1e-12;
/// The most events run at one instant before the run fails (events that keep triggering each other).
const MAX_CASCADE: usize = 1000;
const MAX_LOCATE: usize = 200;
const SAMPLES: [f64; 4] = [0.25, 0.5, 0.75, 1.0];

/// A located switch: the fraction of the step, the states there and the triggers' truths just before.
pub(crate) type Found<const W: usize> = (f64, Vec<[f64; W]>, Vec<bool>);

impl Compiled {
    /// Whether an event's trigger is located during the run.
    pub fn has_state_events(&self) -> bool {
        self.events.iter().any(|e| e.kind == TriggerKind::State)
    }

    /// Each state event's trigger at the current registers (time, states and assignments evaluated); false for the
    /// others. NaN is false.
    fn truths_now<const W: usize>(&self, w: &mut Work<W>) -> Vec<bool> {
        self.events
            .iter()
            .map(|e| {
                e.kind == TriggerKind::State && {
                    lanes::run::<W>(&e.state.tape, &mut w.r);
                    let v = w.r[e.state.reg as usize][0];
                    v != 0.0 && !v.is_nan()
                }
            })
            .collect()
    }

    fn truths_at<const W: usize>(&self, w: &mut Work<W>, t: f64, y: &[[f64; W]]) -> Vec<bool> {
        self.eval_at(w, t, y);
        self.truths_now(w)
    }

    /// Run the events triggered at `t`: state events whose truth is now true and was false (`prev`), and the time
    /// events `due`. `w` holds `t` and the states `w.y`; on return the registers and `w.y` hold the new values and
    /// `prev` the truths. Returns whether any event ran.
    pub(crate) fn cascade<const W: usize>(
        &self,
        w: &mut Work<W>,
        t: f64,
        prev: &mut [bool],
        due: &[usize],
    ) -> Result<bool, CoreError> {
        let y = w.y.clone();
        let now = self.truths_at(w, t, &y);
        // (event, its values when taken at trigger time)
        let mut queue: Vec<(usize, Option<Vec<[f64; W]>>)> = Vec::new();
        let add: Vec<usize> = (0..self.events.len())
            .filter(|&e| due.contains(&e) || (now[e] && !prev[e]))
            .collect();
        for e in add {
            let v = self.events[e].state_values_now(w);
            queue.push((e, v));
        }
        prev.copy_from_slice(&now);
        let mut ran = 0;
        while !queue.is_empty() {
            let (e, stored) = queue.remove(0);
            ran += 1;
            if ran > MAX_CASCADE {
                return Err(CoreError::SolveFailed {
                    lane: Some(0),
                    reason: "events keep triggering each other at one time".into(),
                    time: t,
                });
            }
            let ev = &self.events[e];
            let vals = match stored {
                Some(v) => v,
                None => ev.values(w),
            };
            for (&(target, _), v) in ev.assign.iter().zip(&vals) {
                w.r[target as usize] = *v;
            }
            self.refresh(w);
            for (i, &reg) in self.state_regs.iter().enumerate() {
                w.y[i] = w.r[reg as usize];
            }
            let y = w.y.clone();
            let now = self.truths_at(w, t, &y);
            for (k, ev) in self.events.iter().enumerate() {
                if ev.kind != TriggerKind::State {
                    continue;
                }
                if now[k] && !prev[k] && !queue.iter().any(|q| q.0 == k) {
                    let v = ev.state_values_now(w);
                    let at = queue.iter().position(|q| q.0 > k).unwrap_or(queue.len());
                    queue.insert(at, (k, v));
                }
                if !now[k] && !ev.state.persistent {
                    queue.retain(|q| q.0 != k);
                }
            }
            prev.copy_from_slice(&now);
        }
        Ok(ran > 0)
    }

    /// The state events at `t0`: their truths before it are their `initialValue`s. Time events true at `t0` with a
    /// false initial value run in the same instant. Returns the truths.
    pub(crate) fn state_events_start<const W: usize>(
        &self,
        w: &mut Work<W>,
        t0: f64,
        ev_time: &[[f64; W]],
        fired: &mut [[bool; W]],
    ) -> Result<(Vec<bool>, bool), CoreError> {
        let mut due = Vec::new();
        for (e, ev) in self.events.iter().enumerate() {
            let te = ev_time[e][0];
            let true_now = match ev.kind {
                TriggerKind::Rising => te <= t0,
                TriggerKind::Falling => t0 < te,
                TriggerKind::State => false,
            };
            if true_now && !ev.initial_value {
                due.push(e);
                fired[e] = [true; W];
            }
        }
        let mut prev: Vec<bool> =
            self.events.iter().map(|e| e.kind == TriggerKind::State && e.initial_value).collect();
        let ran = self.cascade(w, t0, &mut prev, &due)?;
        Ok((prev, ran))
    }

    /// At a stop: the timed changes due, then the events (time events due at `stop` and whatever the changes or the
    /// step made true). Returns whether anything changed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn state_stop<const W: usize>(
        &self,
        w: &mut Work<W>,
        stop: f64,
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        next_change: &mut usize,
        ev_time: &[[f64; W]],
        fired: &mut [[bool; W]],
        prev: &mut [bool],
    ) -> Result<bool, CoreError> {
        w.r[0] = splat(stop);
        let mut changed = false;
        while *next_change < changes.len() && changes[*next_change].0 <= stop {
            for &(i, v) in &changes[*next_change].1 {
                w.r[self.const_regs[i] as usize] = v;
            }
            *next_change += 1;
            changed = true;
        }
        if changed {
            self.refresh(w);
        }
        let due: Vec<usize> = (0..self.events.len())
            .filter(|&e| self.events[e].kind == TriggerKind::Rising && ev_time[e][0] == stop && !fired[e][0])
            .collect();
        for &e in &due {
            fired[e] = [true; W];
        }
        changed |= self.cascade(w, stop, prev, &due)?;
        if changed {
            w.have.iter_mut().for_each(|v| *v = false);
        }
        Ok(changed)
    }

    /// Follow the triggers over the step `[t, t + h]` and locate the first false-to-true switch. `sample(theta)`:
    /// the states at `t + theta h` from the interpolant; `exact(w, theta)`: those a step of `theta h` gives (BDF:
    /// the interpolant again). `prev`: the truths at `t`; without a switch it is left holding those at `t + h`.
    pub(crate) fn find_state_event<const W: usize>(
        &self,
        w: &mut Work<W>,
        t: f64,
        h: f64,
        prev: &mut [bool],
        sample: &dyn Fn(f64) -> Vec<[f64; W]>,
        exact: &mut dyn FnMut(&mut Work<W>, f64) -> Result<Vec<[f64; W]>, CoreError>,
    ) -> Result<Option<Found<W>>, CoreError> {
        let mut cur = prev.to_vec();
        let mut lo = 0.0;
        for theta in SAMPLES {
            let y = sample(theta);
            let now = self.truths_at(w, t + theta * h, &y);
            let cands: Vec<usize> = (0..now.len()).filter(|&e| now[e] && !cur[e]).collect();
            if !cands.is_empty() {
                if let Some(found) = self.locate(w, t, h, (lo, theta), &cur, &cands, exact)? {
                    return Ok(Some(found));
                }
                // the step's own states do not switch there: the interpolant's doing
                continue;
            }
            cur = now;
            lo = theta;
        }
        prev.copy_from_slice(&cur);
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn locate<const W: usize>(
        &self,
        w: &mut Work<W>,
        t: f64,
        h: f64,
        (mut lo, mut hi): (f64, f64),
        before: &[bool],
        cands: &[usize],
        exact: &mut dyn FnMut(&mut Work<W>, f64) -> Result<Vec<[f64; W]>, CoreError>,
    ) -> Result<Option<Found<W>>, CoreError> {
        let margin = match cands {
            [e] => self.events[*e].state.margin_reg,
            _ => None,
        };
        // (states, truths, whether a candidate is true, its margin) a step of theta h ends at
        let at = |w: &mut Work<W>,
                  exact: &mut dyn FnMut(&mut Work<W>, f64) -> Result<Vec<[f64; W]>, CoreError>,
                  theta: f64|
         -> Result<(Vec<[f64; W]>, Vec<bool>, bool, f64), CoreError> {
            let y = exact(w, theta)?;
            let tr = self.truths_at(w, t + theta * h, &y);
            let hit = cands.iter().any(|&e| tr[e]);
            let m = margin.map_or(f64::NAN, |r| w.r[r as usize][0]);
            Ok((y, tr, hit, m))
        };
        let (mut y_hi, _, hit, mut m_hi) = at(w, exact, hi)?;
        if !hit {
            return Ok(None);
        }
        let (mut tr_lo, mut m_lo) = (before.to_vec(), f64::NAN);
        if lo > 0.0 {
            let (y, tr, hit, m) = at(w, exact, lo)?;
            if hit {
                (hi, y_hi, m_hi, lo) = (lo, y, m, 0.0);
            } else {
                (tr_lo, m_lo) = (tr, m);
            }
        }
        if lo == 0.0 && m_lo.is_nan() && margin.is_some() {
            let y = exact(w, 0.0)?;
            self.truths_at(w, t, &y);
            m_lo = w.r[margin.unwrap_or(0) as usize][0];
        }
        let tol = EVENT_TOL * t.abs().max(1.0) / h.abs();
        // Illinois: which end moved last (its other end's margin is halved when it moves again)
        let mut side = 0i8;
        for _ in 0..MAX_LOCATE {
            if hi - lo <= tol {
                break;
            }
            let delta = 0.5 * tol;
            let mid = 0.5 * (lo + hi);
            let mut c = hi - m_hi * (hi - lo) / (m_hi - m_lo);
            if !(c.is_finite() && m_lo <= 0.0 && m_hi >= 0.0) {
                c = mid;
            }
            c = if 2.0 * delta < hi - lo { c.clamp(lo + delta, hi - delta) } else { mid };
            if !(c > lo && c < hi) {
                break;
            }
            let (y, tr, hit, m) = at(w, exact, c)?;
            if hit {
                (hi, y_hi, m_hi) = (c, y, m);
                if side == 1 {
                    m_lo *= 0.5;
                }
                side = 1;
            } else {
                (lo, tr_lo, m_lo) = (c, tr, m);
                if side == -1 {
                    m_hi *= 0.5;
                }
                side = -1;
            }
        }
        Ok(Some((hi, y_hi, tr_lo)))
    }

    /// A step of `h` from `t` and `w.y`, its end states (factors made anew after a failed Newton iteration).
    fn retake<const W: usize>(
        &self,
        w: &mut Work<W>,
        t: f64,
        h: f64,
        o: &SimOptions,
        tab: &Tableau,
    ) -> Result<Vec<[f64; W]>, CoreError> {
        for _ in 0..2 {
            if self.try_step_rk(w, t, h, o, tab).is_ok() {
                return Ok(self.state_regs.iter().map(|&r| w.r[r as usize]).collect());
            }
            w.have.iter_mut().for_each(|v| *v = false);
        }
        Err(CoreError::SolveFailed { lane: Some(0), reason: "Newton failed while locating an event".into(), time: t })
    }

    /// The Runge-Kutta step loop of a model with state events (one lane), from the outputs at `t0` on.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn integrate_state_rk<const W: usize>(
        &self,
        w: &mut Work<W>,
        o: &SimOptions,
        tab: &Tableau,
        mut h: f64,
        times: &[f64],
        selections: &[u32],
        stops: &[f64],
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        ev_time: &[[f64; W]],
        fired: &mut [[bool; W]],
        prev: &mut [bool],
        res: &mut SimResult<W>,
        mut next_out: usize,
    ) -> Result<(), CoreError> {
        let ns = self.n_states();
        let ctl = o.controller;
        if let Some(hc) = ctl.constant {
            h = hc;
        }
        if let Some(dm) = ctl.dtmax {
            h = h.min(dm);
        }
        let mut prev_err = [1.0f64; 2];
        let mut t = o.t0;
        let mut last_rejected = false;
        let mut next_change = 0;
        let limits = [0usize; W];
        for &stop in stops {
            // whether the stop's changes and events were run by an event located at it
            let mut at_stop_done = false;
            while t < stop {
                let hmin = 1e-13 * t.abs().max(1.0);
                let mut hh = h;
                let mut last = false;
                if t + hh >= stop * (1.0 - 1e-14) || t + hh >= stop {
                    hh = stop - t;
                    last = true;
                } else if t + 2.0 * hh > stop {
                    hh = (stop - t) / 2.0;
                }
                crate::multistep::too_many(res, o, t, &limits)?;
                let err = match self.try_step_rk(w, t, hh, o, tab) {
                    Ok(e) => e,
                    Err(_) => {
                        res.newton_failures += 1;
                        res.rejected += 1;
                        h = hh * 0.25;
                        last_rejected = true;
                        if h < hmin || ctl.constant.is_some() {
                            return Err(CoreError::SolveFailed {
                                lane: Some(0),
                                reason: "Newton failed at the smallest step".into(),
                                time: t,
                            });
                        }
                        continue;
                    }
                };
                let em = if ctl.constant.is_some() { 0.0 } else { err.iter().copied().fold(0.0f64, f64::max) };
                let accept = em <= 1.0;
                let fac = if ctl.constant.is_some() {
                    1.0
                } else {
                    ctl.factor(em, prev_err, accept, last_rejected, tab.err_order)
                };
                if !accept {
                    res.rejected += 1;
                    h = hh * fac;
                    last_rejected = true;
                    if h < hmin {
                        return Err(CoreError::SolveFailed {
                            lane: Some(0),
                            reason: "step size below its minimum (error test)".into(),
                            time: t,
                        });
                    }
                    continue;
                }
                res.steps += 1;
                if ctl.constant.is_none() {
                    prev_err = [if em > 0.0 && em.is_finite() { em } else { 1.0 }, prev_err[0]];
                }
                last_rejected = false;
                h = if let Some(hc) = ctl.constant {
                    hc
                } else if last && fac >= 1.0 {
                    h.max(hh * fac)
                } else {
                    hh * fac
                };
                if let Some(dm) = ctl.dtmax {
                    h = h.min(dm);
                }
                let y0 = w.y.clone();
                let y1: Vec<[f64; W]> = self.state_regs.iter().map(|&r| w.r[r as usize]).collect();
                let mut t_new = if last { stop } else { t + hh };
                // the rates at both ends, for the samples
                let rates = |w: &mut Work<W>, at: f64, y: &[[f64; W]]| -> Vec<[f64; W]> {
                    self.eval_at(w, at, y);
                    let mut f = vec![[0.0; W]; ns];
                    for blk in &self.blocks {
                        for (k, &s) in blk.states.iter().enumerate() {
                            f[s] = w.r[blk.freg[k] as usize];
                        }
                    }
                    f
                };
                let f0 = rates(w, t, &y0);
                let f1 = rates(w, t + hh, &y1);
                let sample = |x: f64| -> Vec<[f64; W]> {
                    if x == 1.0 {
                        return y1.clone();
                    }
                    let (x2, x3) = (x * x, x * x * x);
                    let (a, b, c, d) = (2.0 * x3 - 3.0 * x2 + 1.0, x3 - 2.0 * x2 + x, -2.0 * x3 + 3.0 * x2, x3 - x2);
                    (0..ns)
                        .map(|i| {
                            std::array::from_fn(|q| {
                                a * y0[i][q] + hh * b * f0[i][q] + c * y1[i][q] + hh * d * f1[i][q]
                            })
                        })
                        .collect()
                };
                let mut exact = |w: &mut Work<W>, x: f64| -> Result<Vec<[f64; W]>, CoreError> {
                    if x == 1.0 {
                        Ok(y1.clone())
                    } else if x == 0.0 {
                        Ok(y0.clone())
                    } else {
                        self.retake(w, t, x * hh, o, tab)
                    }
                };
                let found = self.find_state_event(w, t, hh, prev, &sample, &mut exact)?;
                let mut y_new = y1.clone();
                let mut event = false;
                if let Some((theta, y, before)) = found {
                    event = true;
                    if theta < 1.0 {
                        t_new = (t + theta * hh).max(t.next_up());
                        y_new = y;
                        // within the location's tolerance of the stop: at the stop
                        if stop - t_new <= EVENT_TOL * t.abs().max(1.0) {
                            t_new = stop;
                            y_new = self.retake(w, t, stop - t, o, tab)?;
                        }
                    }
                    prev.copy_from_slice(&before);
                }
                t = t_new;
                w.y.copy_from_slice(&y_new);
                self.eval_at(w, t, &y_new);
                if event {
                    w.have.iter_mut().for_each(|v| *v = false);
                    if t >= stop {
                        self.state_stop(w, stop, changes, &mut next_change, ev_time, fired, prev)?;
                        at_stop_done = true;
                    } else {
                        self.cascade(w, t, prev, &[])?;
                    }
                }
            }
            if !at_stop_done {
                self.state_stop(w, stop, changes, &mut next_change, ev_time, fired, prev)?;
            }
            while next_out < times.len() && times[next_out] <= stop {
                res.values.push(selections.iter().map(|&reg| w.r[reg as usize]).collect());
                next_out += 1;
            }
        }
        Ok(())
    }
}

impl TimeEvent {
    /// The values it assigns, at the current registers.
    fn values<const W: usize>(&self, w: &mut Work<W>) -> Vec<[f64; W]> {
        lanes::run::<W>(&self.value_tape, &mut w.r);
        self.assign.iter().map(|&(_, v)| w.r[v as usize]).collect()
    }

    /// The values, if taken at trigger time (else they are computed when the event runs). A time event takes them at
    /// trigger time unless its file says otherwise.
    fn state_values_now<const W: usize>(&self, w: &mut Work<W>) -> Option<Vec<[f64; W]>> {
        self.state.use_values_at_trigger.then(|| self.values(w))
    }
}
