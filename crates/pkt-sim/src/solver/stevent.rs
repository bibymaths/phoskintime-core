//! State events: triggers that are not a comparison of time with a constant expression (ACCEPTANCE.md, "State
//! events"). One lane at a time (a batch is run lane by lane, so every lane is the same bits as its set alone).
//!
//! A trigger's truth is followed along the solution. After an accepted step it is sampled at a quarter, half, three
//! quarters and the end of the step (Runge-Kutta: cubic Hermite from the states and rates at both ends; BDF: its
//! interpolant). Where an event's trigger goes from false to true between two samples, the switch is located to
//! `EVENT_TOL max(1, |t|)` in time by Illinois on the trigger's margin (one relational comparison) or by bisection
//! (anything else). Runge-Kutta methods take the step again from its start for every trial point, so the located
//! state has the method's own order; BDF reads its interpolant. The events fire at the right end of the bracket.
//! Two switches of one trigger between two samples are not seen, unless `SimOptions::event_isolation` adds the
//! critical points of an affine trigger margin to the samples (Runge-Kutta: guaranteed for the interpolant).
//!
//! `eq` and `neq` are true (false) at single instants only: the change of sign of `lhs - rhs` between two samples is
//! located (Illinois), and there `eq` is taken as true and `neq` as false (an `eq` event fires at the instant; a
//! `neq` event fires as the sides part again). A change of sign by a jump of `lhs - rhs` is no crossing, and a
//! touch without a change of sign is not seen.
//!
//! Firing is SBML's: on a change from false to true (`initialValue` before `t0`). An event with a delay is queued
//! and runs at that time (a stop). Events of one instant run one at a time: the highest priority first (equal
//! priorities in a pseudo-random order of fixed seed), then those without one in declaration order; a later one sees
//! the earlier ones' assignments when `useValuesFromTriggerTime` is false; a non-persistent one whose trigger is
//! seen false before it runs is dropped; assignments that make other triggers true add them, up to `MAX_CASCADE`
//! per instant. The engine takes this path for models with state events, delays, priorities or `delay()`
//! (ACCEPTANCE.md, "Event delays, priorities and `delay()`").

use super::delay::Segment;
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

/// One execution of an event that is due at `time`.
struct Pending<const W: usize> {
    time: f64,
    event: usize,
    /// its values, when taken at trigger time
    vals: Option<Vec<[f64; W]>>,
    /// the snapshot (executions of this instant before the trigger) they were taken at
    src: usize,
}

/// The events of one run.
pub(crate) struct EventRun<const W: usize> {
    /// each state event's trigger's truth at the last point looked at
    pub(crate) prev: Vec<bool>,
    /// delayed executions not yet run, in the order they were made
    pending: Vec<Pending<W>>,
    /// times where a discontinuity comes back through `delay()`
    pub(crate) stops: Vec<f64>,
    /// the state of the tie-break's generator (`SimOptions::event_seed`, default 0: a run is reproducible)
    rng: u64,
    /// events without a priority run in a drawn order too (`event_seed` given)
    shuffle: bool,
}

impl<const W: usize> EventRun<W> {
    pub(crate) fn new(prev: Vec<bool>, seed: Option<u64>) -> Self {
        EventRun { prev, pending: Vec::new(), stops: Vec::new(), rng: seed.unwrap_or(0), shuffle: seed.is_some() }
    }

    /// The next time after `t` this run must stop at for itself (infinity: none).
    fn next_after(&self, t: f64) -> f64 {
        let tol = EVENT_TOL * t.abs().max(1.0);
        self.pending
            .iter()
            .map(|p| p.time)
            .chain(self.stops.iter().copied())
            .filter(|&x| x > t + tol)
            .fold(f64::INFINITY, f64::min)
    }

    /// splitmix64
    fn draw(&mut self, n: usize) -> usize {
        self.rng = self.rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}

impl Compiled {
    /// Whether the run takes the event path of `stevent`: a trigger located during the run, an event with a delay or
    /// priority, or a `delay()`.
    pub fn has_state_events(&self) -> bool {
        self.has_event_queue() || self.events.iter().any(|e| e.kind == TriggerKind::State)
    }

    /// Whether a run under `o` takes the event path: [`Compiled::has_state_events`], or a seeded order of events
    /// that could fire together.
    pub(crate) fn event_path(&self, o: &SimOptions) -> bool {
        self.has_state_events() || (o.event_seed.is_some() && self.events.len() > 1)
    }

    /// Whether the model has a `delay()`.
    pub fn has_delays(&self) -> bool {
        !self.delays.is_empty()
    }

    /// A delay or priority of an event, or a `delay()`: Runge-Kutta methods only.
    pub(crate) fn has_event_queue(&self) -> bool {
        !self.delays.is_empty() || self.events.iter().any(|e| e.delay.is_some() || e.priority.is_some())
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

    fn equalities(&self) -> impl Iterator<Item = (usize, Equality)> + '_ {
        self.events.iter().enumerate().flat_map(|(e, ev)| ev.state.equalities.iter().map(move |&q| (e, q)))
    }

    fn set_forced<const W: usize>(w: &mut Work<W>, q: Equality, on: bool) {
        w.r[q.forced as usize] = splat(if on { 1.0 } else { 0.0 });
    }

    /// The `lhs - rhs` of every equality, after the triggers' tapes ran (`truths_now`).
    fn margins<const W: usize>(&self, w: &Work<W>) -> Vec<f64> {
        self.equalities().map(|(_, q)| w.r[q.margin as usize][0]).collect()
    }

    /// The first point of `(lo, hi]` where the `k`-th equality's `lhs - rhs` (`m_lo` at `lo`, `m_hi` of the other
    /// sign at `hi`) has changed sign, or None where it jumps over zero.
    #[allow(clippy::too_many_arguments)]
    fn cross<const W: usize>(
        &self,
        w: &mut Work<W>,
        t: f64,
        h: f64,
        (mut lo, mut hi): (f64, f64),
        (mut m_lo, mut m_hi): (f64, f64),
        k: usize,
        exact: &mut dyn FnMut(&mut Work<W>, f64) -> Result<Vec<[f64; W]>, CoreError>,
    ) -> Result<Option<f64>, CoreError> {
        let size = m_lo.abs().max(m_hi.abs());
        let tol = EVENT_TOL * t.abs().max(1.0) / h.abs();
        // the margins as they are (Illinois halves its copies)
        let (mut at_lo, mut at_hi) = (m_lo, m_hi);
        let mut side = 0i8;
        for _ in 0..MAX_LOCATE {
            if hi - lo <= tol || at_hi == 0.0 {
                break;
            }
            let delta = 0.5 * tol;
            let mut c = hi - m_hi * (hi - lo) / (m_hi - m_lo);
            c = if c.is_finite() && 2.0 * delta < hi - lo { c.clamp(lo + delta, hi - delta) } else { 0.5 * (lo + hi) };
            if !(c > lo && c < hi) {
                break;
            }
            let y = exact(w, c)?;
            self.truths_at(w, t + c * h, &y);
            let m = self.margins(w)[k];
            if m.is_nan() {
                return Ok(None);
            }
            if m == 0.0 || (m < 0.0) == (at_hi < 0.0) {
                (hi, m_hi, at_hi) = (c, m, m);
                if side == 1 {
                    m_lo *= 0.5;
                }
                side = 1;
            } else {
                (lo, m_lo, at_lo) = (c, m, m);
                if side == -1 {
                    m_hi *= 0.5;
                }
                side = -1;
            }
        }
        Ok((at_hi == 0.0 || (at_hi - at_lo).abs() <= 1e-6 * size).then_some(hi))
    }

    /// An event has triggered: its values (when taken now), then its execution queued after its delay, or added to
    /// the instant's `pool`.
    fn trigger<const W: usize>(
        &self,
        w: &mut Work<W>,
        e: usize,
        t: f64,
        run: &mut EventRun<W>,
        pool: &mut Vec<Pending<W>>,
        src: usize,
    ) -> Result<(), CoreError> {
        let ev = &self.events[e];
        let vals = ev.state_values_now(w);
        let mut time = t;
        if let Some((tape, reg)) = &ev.delay {
            lanes::run::<W>(tape, &mut w.r);
            let d = w.r[*reg as usize][0];
            if !(d >= 0.0) {
                return Err(CoreError::SolveFailed {
                    lane: Some(0),
                    reason: format!("event '{}' has a delay of {d}", ev.id),
                    time: t,
                });
            }
            time = t + d;
        }
        if time > t + EVENT_TOL * t.abs().max(1.0) {
            run.pending.push(Pending { time, event: e, vals, src: 0 });
        } else {
            pool.push(Pending { time: t, event: e, vals, src });
        }
        Ok(())
    }

    /// The index in `pool` of the execution to run next: highest priority (ties drawn), else the first event
    /// without one.
    fn pick<const W: usize>(&self, w: &mut Work<W>, run: &mut EventRun<W>, pool: &[Pending<W>]) -> usize {
        let mut best = f64::NAN;
        let mut top: Vec<usize> = Vec::new();
        for (i, p) in pool.iter().enumerate() {
            let Some((tape, reg)) = &self.events[p.event].priority else { continue };
            lanes::run::<W>(tape, &mut w.r);
            let v = w.r[*reg as usize][0];
            if v.is_nan() {
                continue;
            }
            if top.is_empty() || v > best {
                (best, top) = (v, vec![i]);
            } else if v == best {
                top.push(i);
            }
        }
        match top.len() {
            0 if run.shuffle && pool.len() > 1 => run.draw(pool.len()),
            0 => (0..pool.len()).min_by_key(|&i| (pool[i].event, i)).unwrap_or(0),
            1 => top[0],
            n => top[run.draw(n)],
        }
    }

    /// Run the executions due at `t`: the queued ones, state events whose truth is now true and was false, and the
    /// time events `due`. `w` holds `t` and the states `w.y`; on return the registers and `w.y` hold the new values
    /// and `run.prev` the truths. Returns whether any event ran.
    pub(crate) fn cascade<const W: usize>(
        &self,
        w: &mut Work<W>,
        t: f64,
        run: &mut EventRun<W>,
        due: &[usize],
    ) -> Result<bool, CoreError> {
        let y = w.y.clone();
        let now = self.truths_at(w, t, &y);
        let keep = |k: usize, now: &[bool]| {
            let ev = &self.events[k];
            ev.kind != TriggerKind::State || ev.state.persistent || now[k]
        };
        run.pending.retain(|p| keep(p.event, &now));
        let tol = EVENT_TOL * t.abs().max(1.0);
        let mut pool: Vec<Pending<W>> = Vec::new();
        let mut i = 0;
        while i < run.pending.len() {
            if run.pending[i].time <= t + tol {
                pool.push(run.pending.remove(i));
            } else {
                i += 1;
            }
        }
        // equalities taken at their instant, and their margins then: released once an assignment moves them
        let mut held: Vec<(Equality, u64)> = self
            .equalities()
            .filter(|(_, q)| w.r[q.forced as usize][0] != 0.0)
            .map(|(_, q)| (q, w.r[q.margin as usize][0].to_bits()))
            .collect();
        let mut jump = w.jrec.is_some().then(|| Jump { t, snaps: vec![self.snapshot(w)], ops: vec![], roots: vec![] });
        for e in 0..self.events.len() {
            if due.contains(&e) || (now[e] && !run.prev[e]) {
                if let Some(j) = jump.as_mut() {
                    j.roots.push((e, [true; W]));
                }
                self.trigger(w, e, t, run, &mut pool, 0)?;
            }
        }
        run.prev.copy_from_slice(&now);
        let mut ran = 0;
        while !pool.is_empty() {
            let at = self.pick(w, run, &pool);
            let p = pool.remove(at);
            ran += 1;
            if ran > MAX_CASCADE {
                return Err(CoreError::SolveFailed {
                    lane: Some(0),
                    reason: "events keep triggering each other at one time".into(),
                    time: t,
                });
            }
            let ev = &self.events[p.event];
            let vals = match p.vals {
                Some(v) => v,
                None => ev.values(w),
            };
            if let Some(j) = jump.as_mut() {
                let src = if ev.state.use_values_at_trigger { p.src } else { j.ops.len() };
                j.ops.push(JumpOp { event: p.event, src: [src; W], mask: [true; W] });
            }
            for (&(target, _), v) in ev.assign.iter().zip(&vals) {
                w.r[target as usize] = *v;
            }
            // (state targets are read back into the states before anything re-evaluates them)
            for (i, &reg) in self.state_regs.iter().enumerate() {
                w.y[i] = w.r[reg as usize];
            }
            self.refresh(w);
            if let Some(j) = jump.as_mut() {
                j.snaps.push(self.snapshot(w));
            }
            let y = w.y.clone();
            let mut now = self.truths_at(w, t, &y);
            let before = held.len();
            held.retain(|&(q, m)| {
                let same = w.r[q.margin as usize][0].to_bits() == m;
                if !same {
                    Self::set_forced(w, q, false);
                }
                same
            });
            if held.len() != before {
                now = self.truths_at(w, t, &y);
            }
            for k in 0..self.events.len() {
                if self.events[k].kind != TriggerKind::State {
                    continue;
                }
                if now[k] && !run.prev[k] {
                    self.trigger(w, k, t, run, &mut pool, jump.as_ref().map_or(0, |j| j.ops.len()))?;
                }
                if !keep(k, &now) {
                    pool.retain(|q| q.event != k);
                    run.pending.retain(|q| q.event != k);
                }
            }
            run.prev.copy_from_slice(&now);
        }
        // the instant is over
        let forced: Vec<Equality> =
            self.equalities().map(|(_, q)| q).filter(|q| w.r[q.forced as usize][0] != 0.0).collect();
        if !forced.is_empty() || !held.is_empty() {
            for q in forced {
                Self::set_forced(w, q, false);
            }
            let y = w.y.clone();
            let now = self.truths_at(w, t, &y);
            run.prev.copy_from_slice(&now);
        }
        if ran > 0 {
            self.delay_stops(w, t, &mut run.stops);
            if let (Some(rec), Some(j)) = (w.jrec.as_mut(), jump) {
                rec.push(j);
            }
        }
        Ok(ran > 0)
    }

    /// The state events at `t0`: their truths before it are their `initialValue`s. Time events true at `t0` with a
    /// false initial value run in the same instant. Returns the run's events.
    pub(crate) fn state_events_start<const W: usize>(
        &self,
        w: &mut Work<W>,
        t0: f64,
        ev_time: &[[f64; W]],
        fired: &mut [[bool; W]],
        seed: Option<u64>,
    ) -> Result<(EventRun<W>, bool), CoreError> {
        for (_, q) in self.equalities() {
            Self::set_forced(w, q, false);
        }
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
        let mut run = EventRun::new(
            self.events.iter().map(|e| e.kind == TriggerKind::State && e.initial_value).collect(),
            seed,
        );
        self.delay_stops(w, t0, &mut run.stops);
        let knots: Vec<f64> = self.knots(&w.r).collect();
        for b in knots {
            self.delay_stops(w, b, &mut run.stops);
        }
        let ran = self.cascade(w, t0, &mut run, &due)?;
        Ok((run, ran))
    }

    /// At a stop: the timed changes due, then the events (queued executions, time events due at `stop` and whatever
    /// the changes or the step made true). Returns whether anything changed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn state_stop<const W: usize>(
        &self,
        w: &mut Work<W>,
        stop: f64,
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        next_change: &mut usize,
        ev_time: &[[f64; W]],
        fired: &mut [[bool; W]],
        run: &mut EventRun<W>,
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
        // at the stop itself the history is read from the right
        if let Some(h) = w.hist.as_mut() {
            h.step_t = stop;
        }
        if changed {
            self.refresh(w);
        }
        changed |= self.dae_stop(w, stop);
        let due: Vec<usize> = (0..self.events.len())
            .filter(|&e| self.events[e].kind == TriggerKind::Rising && ev_time[e][0] == stop && !fired[e][0])
            .collect();
        for &e in &due {
            fired[e] = [true; W];
        }
        changed |= self.cascade(w, stop, run, &due)?;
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
        run: &mut EventRun<W>,
        sample: &dyn Fn(f64) -> Vec<[f64; W]>,
        exact: &mut dyn FnMut(&mut Work<W>, f64) -> Result<Vec<[f64; W]>, CoreError>,
    ) -> Result<Option<Found<W>>, CoreError> {
        self.find_state_event_at(w, t, h, run, sample, exact, &SAMPLES)
    }

    /// The critical points in (0, 1) of the affine triggers' margins along a cubic `sample` (event isolation): the
    /// margin at θ = 0, 1/3, 2/3, 1 gives its cubic exactly; the roots of its derivative split the step into
    /// monotone pieces. Merged with [`SAMPLES`], sorted.
    pub(crate) fn isolating_samples<const W: usize>(&self, w: &mut Work<W>, t: f64, h: f64, sample: &dyn Fn(f64) -> Vec<[f64; W]>) -> Vec<f64> {
        let mut th: Vec<f64> = SAMPLES.to_vec();
        let regs: Vec<u32> = self
            .events
            .iter()
            .filter(|e| e.kind == TriggerKind::State && e.state.margin_affine)
            .filter_map(|e| e.state.margin_reg)
            .collect();
        if regs.is_empty() {
            return th;
        }
        let nodes = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
        let mut vals = vec![[[0.0f64; W]; 4]; regs.len()];
        for (k, &x) in nodes.iter().enumerate() {
            let y = sample(x);
            self.truths_at(w, t + x * h, &y);
            for (j, &r) in regs.iter().enumerate() {
                vals[j][k] = w.r[r as usize];
            }
        }
        for v in &vals {
            for q in 0..W {
                // Newton's divided differences on the nodes, then the power form c0 + c1 x + c2 x² + c3 x³
                let f: [f64; 4] = std::array::from_fn(|k| v[k][q]);
                let d1 = [(f[1] - f[0]) * 3.0, (f[2] - f[1]) * 3.0, (f[3] - f[2]) * 3.0];
                let d2 = [(d1[1] - d1[0]) * 1.5, (d1[2] - d1[1]) * 1.5];
                let d3 = d2[1] - d2[0];
                // p(x) = f0 + d1_0 x + d2_0 x (x - 1/3) + d3 x (x - 1/3)(x - 2/3)
                let c1 = d1[0] - d2[0] / 3.0 + d3 * 2.0 / 9.0;
                let c2 = d2[0] - d3;
                let c3 = d3;
                // p'(x) = c1 + 2 c2 x + 3 c3 x²
                let (a, b, c) = (3.0 * c3, 2.0 * c2, c1);
                let mut roots = vec![];
                if a.abs() > 1e-300 {
                    let disc = b * b - 4.0 * a * c;
                    if disc >= 0.0 {
                        let s = disc.sqrt();
                        let qq = -0.5 * (b + b.signum() * s);
                        roots.push(qq / a);
                        if qq != 0.0 {
                            roots.push(c / qq);
                        }
                    }
                } else if b.abs() > 1e-300 {
                    roots.push(-c / b);
                }
                th.extend(roots.into_iter().filter(|x| x.is_finite() && *x > 0.0 && *x < 1.0));
            }
        }
        th.sort_by(f64::total_cmp);
        th.dedup();
        th
    }

    /// [`Compiled::find_state_event`] at the sample fractions `thetas` (sorted, ending at 1).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn find_state_event_at<const W: usize>(
        &self,
        w: &mut Work<W>,
        t: f64,
        h: f64,
        run: &mut EventRun<W>,
        sample: &dyn Fn(f64) -> Vec<[f64; W]>,
        exact: &mut dyn FnMut(&mut Work<W>, f64) -> Result<Vec<[f64; W]>, CoreError>,
        thetas: &[f64],
    ) -> Result<Option<Found<W>>, CoreError> {
        let mut cur = run.prev.clone();
        let mut lo = 0.0;
        let atoms: Vec<(usize, Equality)> = self.equalities().collect();
        let mut margins = Vec::new();
        if !atoms.is_empty() {
            let y = exact(w, 0.0)?;
            self.truths_at(w, t, &y);
            margins = self.margins(w);
        }
        for &theta in thetas {
            let y = sample(theta);
            let now = self.truths_at(w, t + theta * h, &y);
            let next = if atoms.is_empty() { Vec::new() } else { self.margins(w) };
            // the equalities' crossings in this interval, in order
            let mut roots: Vec<(f64, usize)> = Vec::new();
            for k in 0..atoms.len() {
                let (a, b) = (margins[k], next[k]);
                if (a < 0.0 && b > 0.0) || (a > 0.0 && b < 0.0) {
                    if let Some(c) = self.cross(w, t, h, (lo, theta), (a, b), k, exact)? {
                        roots.push((c, k));
                    }
                }
            }
            roots.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let same = EVENT_TOL * t.abs().max(1.0) / h.abs();
            let mut i = 0;
            while i < roots.len() {
                let c = roots[i].0;
                let mut j = i + 1;
                while j < roots.len() && roots[j].0 - c <= same {
                    j += 1;
                }
                let here: Vec<Equality> = roots[i..j].iter().map(|r| atoms[r.1].1).collect();
                let at = roots[j - 1].0;
                i = j;
                let y = exact(w, at)?;
                let plain = self.truths_at(w, t + at * h, &y);
                for &q in &here {
                    Self::set_forced(w, q, true);
                }
                let taken = self.truths_at(w, t + at * h, &y);
                for &q in &here {
                    Self::set_forced(w, q, false);
                }
                // (`now`: the truths after the crossing, for a `neq` that fires as the sides part)
                let fires = (0..taken.len()).any(|e| (taken[e] && !cur[e]) || (!taken[e] && now[e]));
                if !fires {
                    continue;
                }
                // a switch of another trigger before the crossing comes first
                let cands: Vec<usize> = (0..plain.len()).filter(|&e| plain[e] && !cur[e]).collect();
                if !cands.is_empty() && at - same > lo {
                    if let Some(found) = self.locate(w, t, h, (lo, at - same), &cur, &cands, exact)? {
                        return Ok(Some(found));
                    }
                }
                let before = (0..taken.len()).map(|e| taken[e] && cur[e]).collect();
                // `neq` needs no holding: it is true again just after, where the events run
                for &q in here.iter().filter(|q| !q.neq) {
                    Self::set_forced(w, q, true);
                }
                return Ok(Some((at, y, before)));
            }
            margins = next;
            let cands: Vec<usize> = (0..now.len()).filter(|&e| now[e] && !cur[e]).collect();
            if !cands.is_empty() {
                if let Some(found) = self.locate(w, t, h, (lo, theta), &cur, &cands, exact)? {
                    return Ok(Some(found));
                }
                // the step's own states do not switch there: the interpolant's doing
                continue;
            }
            // a non-persistent event seen false drops its queued executions
            run.pending.retain(|p| {
                let ev = &self.events[p.event];
                ev.kind != TriggerKind::State || ev.state.persistent || now[p.event]
            });
            cur = now;
            lo = theta;
        }
        run.prev.copy_from_slice(&cur);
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

    /// [`SimOptions::delay_history_control`]: the error of the cubic Hermite interpolant of the step just taken from
    /// `t` (its new state in `w.r`) at its midpoint, against a half step from `t`, scaled by the tolerances (<= 1:
    /// accurate enough). `w.r` and the stages are the full step's again on return.
    fn history_error<const W: usize>(
        &self,
        w: &mut Work<W>,
        t: f64,
        hh: f64,
        o: &SimOptions,
        tab: &Tableau,
    ) -> Result<f64, CoreError> {
        let ns = self.n_states();
        let r1 = w.r.clone();
        let k1 = w.k.clone();
        let y0 = w.y.clone();
        let y1: Vec<[f64; W]> = self.state_regs.iter().map(|&r| r1[r as usize]).collect();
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
        // the end rates from inside the step where the stages hold them (a switch at the step's end then counts
        // from the side the step took)
        let (f0, f1) = match step_end_rates(tab, &k1, ns) {
            (Some(a), Some(b)) => (a, b),
            (a, b) => {
                let a = a.unwrap_or_else(|| rates(w, t, &y0));
                let b = b.unwrap_or_else(|| rates(w, t + hh, &y1));
                (a, b)
            }
        };
        let mid = self.retake(w, t, 0.5 * hh, o, tab);
        w.r.copy_from_slice(&r1);
        w.k.copy_from_slice(&k1);
        w.y.copy_from_slice(&y0);
        let mid = mid?;
        let mut e = 0.0f64;
        for i in 0..ns {
            for q in 0..W {
                // the cubic Hermite at 1/2: (y0 + y1)/2 + h (f0 - f1)/8
                let c = 0.5 * (y0[i][q] + y1[i][q]) + 0.125 * hh * (f0[i][q] - f1[i][q]);
                let sc = o.atol + o.rtol * y0[i][q].abs().max(y1[i][q].abs());
                e = e.max((mid[i][q] - c).abs() / sc);
            }
        }
        Ok(if e.is_finite() { e } else { f64::INFINITY })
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
        run: &mut EventRun<W>,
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
        // `stops`: the outputs, knots, changes and event times; the run's own (queued events, delayed
        // discontinuities) are taken in between
        let mut si = 0;
        // whether the stop's changes and events were run by an event located at it
        let mut at_stop_done = false;
        while si < stops.len() {
            let fixed = stops[si];
            let next_stop = |run: &EventRun<W>, t: f64| {
                let own = run.next_after(t);
                if own < fixed - EVENT_TOL * fixed.abs().max(1.0) {
                    own
                } else {
                    fixed
                }
            };
            let mut stop = next_stop(run, t);
            while t < stop {
                let hmin = self.hmin(t);
                if let Some(hi) = w.hist.as_mut() {
                    hi.step_t = t;
                }
                // method of steps: no step longer than a delay
                let mut hh = h.min(self.shortest_delay(w));
                let mut last = false;
                if t + hh >= stop * (1.0 - 1e-14) || t + hh >= stop {
                    hh = stop - t;
                    last = true;
                } else if t + 2.0 * hh > stop {
                    hh = (stop - t) / 2.0;
                }
                crate::multistep::too_many(res, o, t, &limits)?;
                if w.hist.as_ref().is_some_and(|hi| hi.bad) {
                    return Err(CoreError::SolveFailed { lane: Some(0), reason: "a delay() of a negative or NaN time".into(), time: t });
                }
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
                let mut em = if ctl.constant.is_some() { 0.0 } else { err.iter().copied().fold(0.0f64, f64::max) };
                if o.delay_history_control && ctl.constant.is_none() && em <= 1.0 && !self.delays.is_empty() {
                    em = em.max(self.history_error(w, t, hh, o, tab)?);
                }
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
                let stages_k: Vec<[f64; W]> =
                    if o.delay_history_control && w.hist.is_some() { w.k[..tab.s * ns].to_vec() } else { Vec::new() };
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
                let found = if o.event_isolation {
                    let th = self.isolating_samples(w, t, hh, &sample);
                    self.find_state_event_at(w, t, hh, run, &sample, &mut exact, &th)?
                } else {
                    self.find_state_event(w, t, hh, run, &sample, &mut exact)?
                };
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
                    run.prev.copy_from_slice(&before);
                }
                if w.hist.is_some() {
                    let held = self.held_now(w);
                    // under delay_history_control a whole step stores its end rate from inside the step
                    let inner = (o.delay_history_control && !event && t_new == t + hh)
                        .then(|| step_end_rates(tab, &stages_k, ns).1)
                        .flatten();
                    let f_new = match inner {
                        Some(f) => f,
                        None => rates(w, t_new, &y_new),
                    };
                    if let Some(hi) = w.hist.as_mut() {
                        hi.seg.push(Segment { t, h: t_new - t, y0: y0.clone(), f0: f0.clone(), y1: y_new.clone(), f1: f_new, held });
                    }
                }
                if o.record_states > 0 && (res.steps - 1) % o.record_states == 0 {
                    res.step_y.push((res.steps - 1, y0.clone()));
                }
                if o.record_steps {
                    res.step_log.push((t, t_new - t));
                }
                t = t_new;
                w.y.copy_from_slice(&y_new);
                self.eval_at(w, t, &y_new);
                if event {
                    w.have.iter_mut().for_each(|v| *v = false);
                    if t >= stop {
                        self.state_stop(w, stop, changes, &mut next_change, ev_time, fired, run)?;
                        at_stop_done = true;
                    } else {
                        self.cascade(w, t, run, &[])?;
                        stop = next_stop(run, t);
                    }
                }
            }
            if !at_stop_done {
                if w.hist.is_some() {
                    // the history read from the right at the stop, for the outputs there
                    if let Some(hi) = w.hist.as_mut() {
                        hi.step_t = stop;
                    }
                    let y = w.y.clone();
                    self.eval_at(w, stop, &y);
                }
                self.state_stop(w, stop, changes, &mut next_change, ev_time, fired, run)?;
            }
            at_stop_done = false;
            if stop == fixed {
                while next_out < times.len() && times[next_out] <= stop {
                    res.values.push(selections.iter().map(|&reg| w.r[reg as usize]).collect());
                    next_out += 1;
                }
                si += 1;
            }
        }
        if o.record_states > 0 {
            res.step_y.push((res.steps, w.y.clone()));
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

/// The rates at a step's start and end where its stages hold them (`k`: the stage derivatives, stage-major, `ns`
/// states): an explicit first stage at `c = 0`, a stiffly accurate last stage at `c = 1`; None: not held.
#[allow(clippy::type_complexity)]
fn step_end_rates<const W: usize>(tab: &Tableau, k: &[[f64; W]], ns: usize) -> (Option<Vec<[f64; W]>>, Option<Vec<[f64; W]>>) {
    let last = tab.s - 1;
    if k.len() < tab.s * ns {
        return (None, None);
    }
    let start = (tab.diag[0] == 0.0 && tab.c[0] == 0.0).then(|| k[..ns].to_vec());
    let end = (tab.stiffly_accurate && tab.c[last] == 1.0).then(|| k[last * ns..(last + 1) * ns].to_vec());
    (start, end)
}
