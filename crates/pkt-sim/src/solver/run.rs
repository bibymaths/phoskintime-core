//! The simulation loop: output stops, breakpoints, events, timed changes and the result.

use super::switches::around;
use super::*;

impl Compiled {
    /// Simulate `W` parameter sets (one per lane) and return the selections at the output `times` (sorted, at or
    /// after `opts.t0`). `consts`: the constants per lane in `const_ids` order (None: the model's values).
    pub fn simulate<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
    ) -> Result<SimResult<W>, CoreError> {
        self.simulate_changes::<W>(consts, &[], times, selections, o)
    }

    /// [`Compiled::simulate`] with timed changes of constants: `changes[k] = (time, [(constant index, value per
    /// lane)])`, sorted by time, after `opts.t0`. At a change the integration stops, the constants take their new
    /// values, every assignment is evaluated again, and the outputs at that time show the new values (as a
    /// segment-wise run of an SBML engine does).
    ///
    /// A lane whose solve fails is reported in `lane_errors` and the batch is solved again with that lane replaced
    /// by a copy of a lane that has not failed; a copy does not change the shared step control, so the other lanes'
    /// results are those of the batch without the failed set. The failed lane's values are NaN. Err only when every
    /// lane fails or the input is invalid; with one lane (`W = 1`) a failed solve is therefore the solver's own Err,
    /// with its time, and `lane_errors` of an Ok result is all None.
    pub fn simulate_changes<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
    ) -> Result<SimResult<W>, CoreError> {
        self.simulate_changes_from::<W>(consts, changes, None, times, selections, o)
    }

    /// [`Compiled::simulate_changes`] with, when `y0` is given, each lane started from its own states at `opts.t0`
    /// (per state, per lane, state order): they replace the initial values and the initial assignments of states,
    /// the initial assignments of constants and discrete variables are evaluated again from them, and a
    /// steady-state start of the model is not run. Events due at t0 apply to them as at any start. With `None` this
    /// is `simulate_changes`. Step control and `lane_errors` as there. Err also for a wrong number of states, a
    /// state not finite, or a start state together with a pre-equilibration in `opts`.
    ///
    /// The above is [`Y0Mode::State`] (`SimOptions::y0_mode`). With [`Y0Mode::Initial`] `y0` gives the states'
    /// initial values instead and every initial assignment is evaluated from them, those of states included.
    pub fn simulate_changes_from<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        y0: Option<&[[f64; W]]>,
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
    ) -> Result<SimResult<W>, CoreError> {
        if let Some(y0) = y0 {
            self.check_start_state(y0)?;
            if o.preequilibration.is_some() {
                return Err(CoreError::Input("a start state together with a pre-equilibration (use one of them)".into()));
            }
        }
        if self.has_algebraic_rules() {
            if !matches!(o.method, crate::rk::Method::Radau5 | crate::rk::Method::Bdf) || o.legacy_sdirk4 {
                let method = if o.legacy_sdirk4 { "the legacy sdirk4" } else { o.method.name() };
                return Err(CoreError::unsupported(
                    &format!("method {method} with algebraic rules (use radau5 or bdf)"),
                    "algebraic rules",
                ));
            }
            if o.preequilibration.is_some() || o.record_stages || o.record_states > 0 {
                return self.refuse_dae("a pre-equilibration, sensitivities or an adjoint").map(|()| unreachable!());
            }
            if let Some(j) = selections.iter().position(|&r| {
                self.state_rate_of(r).is_some_and(|i| self.algebraic[i])
            }) {
                return Err(CoreError::unsupported("the state rate of an algebraic variable", &format!("selection {j}")));
            }
        }
        if selections.iter().any(|&r| self.is_derived(r)) {
            return self.fluxes_of::<W>(times, selections, |inner| {
                self.simulate_changes_from::<W>(consts, changes, y0, times, inner, o)
            });
        }
        // state events: every lane on its own, whatever the step control (ACCEPTANCE.md, "State events")
        if W > 1 && self.event_path(o) {
            return match y0 {
                None => self.simulate_events_each::<W>(consts, changes, times, selections, o),
                Some(y0) => self.simulate_each_from::<W>(consts, changes, y0, times, selections, o),
            };
        }
        // per-lane step control, when asked for (`SimOptions::step_control`; `perlane`)
        if Self::per_lane::<W>(o) {
            if o.reuse != FactorReuse::default() && !o.method.rosenbrock() && o.method.tableau().is_some() {
                return Err(CoreError::unsupported("a non-default SimOptions::reuse with per-lane step control", "options"));
            }
            return match y0 {
                None => self.simulate_lanes::<W>(consts, changes, times, selections, o),
                Some(y0) => self.simulate_lanes_from::<W>(consts, changes, y0, times, selections, o),
            };
        }
        let mut c: Vec<[f64; W]> = match consts {
            Some(c) => c.to_vec(),
            None => self.const_default.iter().map(|&v| [v; W]).collect(),
        };
        let mut ch: Vec<(f64, Vec<(usize, [f64; W])>)> = changes.to_vec();
        let mut y: Option<Vec<[f64; W]>> = y0.map(<[[f64; W]]>::to_vec);
        let mut errors: Vec<Option<String>> = vec![None; W];
        // src[q]: the lane whose inputs lane q holds (itself, or the good lane a failed one was replaced with)
        let mut src: [usize; W] = std::array::from_fn(|q| q);
        loop {
            let run = self.simulate_batch_from::<W>(Some(&c), &ch, times, selections, o, false, y.as_deref());
            match run.map(|(r, _)| r) {
                Ok(mut r) => {
                    for (q, e) in errors.iter().enumerate() {
                        if e.is_some() {
                            for row in r.values.iter_mut() {
                                for v in row.iter_mut() {
                                    v[q] = f64::NAN;
                                }
                            }
                        }
                    }
                    r.lane_errors = errors;
                    return Ok(r);
                }
                Err(CoreError::SolveFailed { lane: Some(q), reason, time }) if W > 1 && errors[src[q]].is_none() => {
                    // the failing inputs are those of src[q] (q itself, or a copy of the lane it was replaced with:
                    // a copy fails as its source does); every failed lane then takes the inputs of a good one
                    let s = src[q];
                    errors[s] = Some(format!("solve failed at t = {time}: {reason}"));
                    let Some(good) = (0..W).find(|&k| errors[k].is_none()) else {
                        return Err(CoreError::SolveFailed { lane: Some(q), reason, time });
                    };
                    for l in (0..W).filter(|&l| errors[l].is_some()) {
                        src[l] = good;
                        for v in c.iter_mut().chain(y.iter_mut().flatten()) {
                            v[l] = v[good];
                        }
                        for (_, list) in ch.iter_mut() {
                            for (_, v) in list.iter_mut() {
                                v[l] = v[good];
                            }
                        }
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// [`Compiled::simulate_changes`] of one set from the states `y0` at `opts.t0` (state order). They replace the
    /// initial values and the initial assignments of states, the initial assignments of constants and discrete
    /// variables are evaluated again from them, and a steady-state start of the model is not run. Events due at t0
    /// apply to them as at any start. Err for a wrong number of states, a state not finite, or a
    /// pre-equilibration in `opts`.
    pub fn simulate_from(
        &self,
        consts: Option<&[[f64; 1]]>,
        changes: &[(f64, Vec<(usize, [f64; 1])>)],
        y0: &[f64],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
    ) -> Result<SimResult<1>, CoreError> {
        let y0: Vec<[f64; 1]> = y0.iter().map(|&v| [v]).collect();
        self.simulate_changes_from::<1>(consts, changes, Some(&y0), times, selections, o)
    }

    /// The per-lane batch of [`Compiled::simulate_changes_from`] from given states: as
    /// [`Compiled::simulate_lanes`] does it from the model's start.
    fn simulate_lanes_from<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        y0: &[[f64; W]],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
    ) -> Result<SimResult<W>, CoreError> {
        // the multistep methods, the legacy SDIRK4 path, the Rosenbrock methods and outputs that are not stops: each lane alone
        if o.method.tableau().is_none() || o.legacy_sdirk4 || o.method.rosenbrock() || o.outputs != OutputMode::Stop {
            return self.simulate_each_from::<W>(consts, changes, y0, times, selections, o);
        }
        let (mut r, raw) = self.simulate_batch_from::<W>(consts, changes, times, selections, o, true, Some(y0))?;
        if raw.iter().all(|e| e.is_some()) {
            let (reason, time) = raw[0].clone().unwrap_or_default();
            return Err(CoreError::SolveFailed { lane: Some(0), reason, time });
        }
        for (q, e) in r.lane_errors.iter().enumerate() {
            if e.is_some() {
                for row in r.values.iter_mut() {
                    for v in row.iter_mut() {
                        v[q] = f64::NAN;
                    }
                }
            }
        }
        Ok(r)
    }

    /// A batch of a model with state events: every lane run alone, as per-lane step control reports it.
    fn simulate_events_each<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
    ) -> Result<SimResult<W>, CoreError> {
        let (mut r, raw) = self.simulate_each::<W>(consts, changes, times, selections, o)?;
        if raw.iter().all(|e| e.is_some()) {
            let (reason, time) = raw[0].clone().unwrap_or_default();
            return Err(CoreError::SolveFailed { lane: Some(0), reason, time });
        }
        for (q, e) in r.lane_errors.iter().enumerate() {
            if e.is_some() {
                for row in r.values.iter_mut() {
                    for v in row.iter_mut() {
                        v[q] = f64::NAN;
                    }
                }
            }
        }
        Ok(r)
    }

    fn simulate_each_from<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        y0: &[[f64; W]],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
    ) -> Result<SimResult<W>, CoreError> {
        let c = self.consts_or_default::<W>(consts);
        let mut out = SimResult::<W> {
            times: times.to_vec(),
            values: vec![vec![[f64::NAN; W]; selections.len()]; times.len()],
            steps: 0,
            rejected: 0,
            newton_failures: 0,
            jac_evals: 0,
            newton_iters: 0,
            factor_secs: 0.0,
            lane_errors: vec![None; W],
            steady: None,
            step_log: vec![],
            jumps: vec![],
            step_y: vec![],
            step_stages: vec![],
            ms: None,
            record_truncated: false,
            start_y: vec![],
        };
        let mut first = None;
        for q in 0..W {
            let c1: Vec<[f64; 1]> = c.iter().map(|v| [v[q]]).collect();
            let y1: Vec<[f64; 1]> = y0.iter().map(|v| [v[q]]).collect();
            let ch1: Vec<(f64, Vec<(usize, [f64; 1])>)> =
                changes.iter().map(|(t, l)| (*t, l.iter().map(|&(i, v)| (i, [v[q]])).collect())).collect();
            match self.simulate_changes_from::<1>(Some(&c1), &ch1, Some(&y1), times, selections, o) {
                Ok(r) => {
                    for (row, src) in out.values.iter_mut().zip(&r.values) {
                        for (v, s) in row.iter_mut().zip(src) {
                            v[q] = s[0];
                        }
                    }
                    out.steps = out.steps.max(r.steps);
                    out.rejected = out.rejected.max(r.rejected);
                }
                Err(CoreError::SolveFailed { reason, time, .. }) => {
                    out.lane_errors[q] = Some(perlane::lane_text(&reason, time));
                    first.get_or_insert((reason, time));
                }
                Err(e) => return Err(e),
            }
        }
        match first {
            Some((reason, time)) if out.lane_errors.iter().all(|e| e.is_some()) => {
                Err(CoreError::SolveFailed { lane: Some(0), reason, time })
            }
            _ => Ok(out),
        }
    }

    /// One run of the W lanes. `per_lane`: per-lane step control (`perlane`; a One-step method), a lane whose
    /// start or solve fails is reported in `lane_errors` and the others go on.
    pub(crate) fn simulate_batch_mode<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
        per_lane: bool,
    ) -> Result<(SimResult<W>, Vec<perlane::LaneFail>), CoreError> {
        self.simulate_batch_from::<W>(consts, changes, times, selections, o, per_lane, None)
    }

    /// [`Compiled::simulate_batch_mode`] from the states `y0` when given (see [`Compiled::simulate_from`]).
    #[allow(clippy::too_many_arguments)]
    fn simulate_batch_from<const W: usize>(
        &self,
        consts: Option<&[[f64; W]]>,
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        times: &[f64],
        selections: &[u32],
        o: &SimOptions,
        per_lane: bool,
        y0: Option<&[[f64; W]]>,
    ) -> Result<(SimResult<W>, Vec<perlane::LaneFail>), CoreError> {
        // per lane: a lane whose steady state or pre-equilibration is not accepted (its reason and time)
        let mut pre_err: Vec<perlane::LaneFail> = vec![None; W];
        if changes.windows(2).any(|p| p[1].0 < p[0].0) || changes.iter().any(|c| !(c.0 > o.t0)) {
            return Err(CoreError::Input("timed changes must be sorted and after t0".into()));
        }
        if changes.iter().flat_map(|c| &c.1).any(|&(i, _)| i >= self.const_regs.len()) {
            return Err(CoreError::Input("timed change of an unknown constant".into()));
        }
        // event times are computed once per run: a timed change of a constant one reads is refused (also when the
        // event has fired already or its gate is false: conservative)
        if let Some((ev, i)) = changes
            .iter()
            .flat_map(|c| &c.1)
            .find_map(|&(i, _)| self.events.iter().find(|ev| ev.consts.contains(&i)).map(|ev| (ev, i)))
        {
            return Err(CoreError::unsupported(
                format!("a timed change of '{}', which the time or trigger of event '{}' reads", self.const_ids[i], ev.id),
                &ev.id,
            ));
        }
        if o.method.rosenbrock() {
            let what = if self.algebraic.iter().any(|&a| a) {
                Some("algebraic rules")
            } else if !self.delays.is_empty() {
                Some("delay()")
            } else if o.record_stages {
                Some("recorded stages (forward sensitivities)")
            } else if o.legacy_sdirk4 {
                Some("the legacy SDIRK4")
            } else {
                None
            };
            if let Some(what) = what {
                return Err(CoreError::unsupported(format!("method {} with {what}", o.method.name()), "options"));
            }
        }
        let state_events = self.event_path(o);
        if state_events {
            let what = if o.record_stages {
                Some("recording a run's stages (forward sensitivities) of a model with state events")
            } else if self.steady.is_some() || o.preequilibration.is_some() {
                Some("a steady-state start or pre-equilibration of a model with state events")
            } else if self.has_event_queue() && matches!(o.method, crate::rk::Method::Bdf) {
                Some("event delays, priorities and delay() with bdf (use a Runge-Kutta method)")
            } else if !self.delays.is_empty() && !changes.is_empty() {
                Some("timed changes of constants in a model with delay()")
            } else if matches!(o.method, crate::rk::Method::Radau5 | crate::rk::Method::Lsoda) || o.legacy_sdirk4 {
                Some("state events with radau5, lsoda or the legacy sdirk4 (use a Runge-Kutta method or bdf)")
            } else {
                None
            };
            if let Some(what) = what {
                return Err(CoreError::unsupported(what, "events"));
            }
        }
        if o.outputs != OutputMode::Stop && o.method.tableau().is_some() {
            let what = if state_events {
                Some("state events")
            } else if per_lane {
                Some("per-lane step control")
            } else if !self.delays.is_empty() {
                Some("delay()")
            } else if o.legacy_sdirk4 {
                Some("the legacy SDIRK4")
            } else if o.record_steps || o.record_states > 0 || o.record_stages {
                Some("recorded steps, states or stages (sensitivities and adjoints)")
            } else {
                None
            };
            if let Some(what) = what {
                let mode = if o.outputs == OutputMode::Step { "output by side steps (OutputMode::Step)" } else { "dense output (OutputMode::Dense)" };
                return Err(CoreError::unsupported(format!("{mode} with {what}"), "options"));
            }
        }
        if o.factor_precision == FactorPrecision::Single {
            let implicit_rk = o.method.tableau().is_some_and(|t| t.ros.is_none() && t.diag.iter().any(|&d| d > 0.0));
            let what = if !implicit_rk {
                Some(format!("method {}", o.method.name()))
            } else if o.legacy_sdirk4 {
                Some("the legacy SDIRK4".into())
            } else if o.record_steps || o.record_states > 0 || o.record_stages {
                Some("sensitivities and adjoints (recorded steps, states or stages)".into())
            } else {
                None
            };
            if let Some(what) = what {
                return Err(CoreError::unsupported(format!("single-precision factors with {what}"), "factor_precision"));
            }
        }
        if o.delay_history_control && !self.delays.is_empty() && (o.method.tableau().is_none() || o.legacy_sdirk4) {
            return Err(CoreError::unsupported(
                format!("delay_history_control with method {} (Runge-Kutta methods only)", o.method.name()),
                "delay_history_control",
            ));
        }
        let mut w = self.take_work::<W>();
        let t0 = o.t0;
        if !(o.rtol > 0.0 && o.rtol.is_finite()) || !(o.atol >= 0.0 && o.atol.is_finite()) {
            return Err(CoreError::Input(format!("rtol must be > 0 and atol >= 0 (finite); got {}, {}", o.rtol, o.atol)));
        }
        if times.windows(2).any(|p| p[1] < p[0]) || times.first().is_some_and(|&t| t < t0) {
            return Err(CoreError::Input("output times must be sorted and not before t0".into()));
        }
        let mut steady_info = None;
        let rest = if y0.is_some() { None } else { self.rest_phase(o)? };
        match (&o.preequilibration, consts) {
            (Some(pre), _) => {
                let c_run = self.consts_or_default::<W>(consts);
                self.start(&mut w, Some(&self.pre_consts(&c_run, pre)), t0)?;
            }
            // (a start state with a pre-equilibration was refused above)
            (None, c) => self.start_from(&mut w, c, t0, y0, o.y0_mode)?,
        }
        if let Some((t_hold, tol)) = rest {
            // with a pre-equilibration the initial assignments keep their values from the start (PEtab); a model's own
            // steady-state start evaluates them again from the rest state (PhosKinTime's steady_state_all)
            let info = if o.preequilibration.is_some() {
                self.rest_state(&mut w, t_hold, tol, true, &mut crate::steady::Budget::none())
            } else {
                self.rest_state_settled(&mut w, t_hold, tol, t0, o.rest_settle, &mut crate::steady::Budget::none())
            };
            let failing: Vec<usize> = (0..W).filter(|&q| !info.accepted[q]).collect();
            if per_lane && failing.len() < W {
                for &q in &failing {
                    let reason = format!(
                        "no accepted {}: {}",
                        if o.preequilibration.is_some() {
                            "pre-equilibration (a stable rest state: residual within the tolerance, every eigenvalue \
                             of the Jacobian negative, no negative state)"
                        } else {
                            "steady state (initial_condition_policy steady_state_all)"
                        },
                        info.reason[q].clone().unwrap_or_default()
                    );
                    pre_err[q] = Some((reason, t_hold));
                }
            } else if let Some(&q) = failing.first() {
                return Err(CoreError::SolveFailed {
                    lane: Some(q),
                    reason: format!(
                        "no accepted {}: {}",
                        if o.preequilibration.is_some() {
                            "pre-equilibration (a stable rest state: residual within the tolerance, every eigenvalue \
                             of the Jacobian negative, no negative state)"
                        } else {
                            "steady state (initial_condition_policy steady_state_all)"
                        },
                        info.reason[q].clone().unwrap_or_default()
                    ),
                    time: t_hold,
                });
            }
            steady_info = Some(info);
            if let Some(pre) = &o.preequilibration {
                // no event fires in the rest phase: refuse one whose trigger holds under the pre-equilibration
                // constants at t0 (its state across the switch is not modelled)
                for ev in &self.events {
                    lanes::run::<W>(&ev.time_tape, &mut w.r);
                    let te = w.r[ev.time_reg as usize];
                    // (per lane: not for a lane that failed its pre-equilibration; alone, its set reports that)
                    if te.iter().zip(&pre_err).any(|(&te, f)| {
                        f.is_none()
                            && match ev.kind {
                                TriggerKind::Rising => te <= t0,
                                TriggerKind::Falling => t0 < te,
                                TriggerKind::State => false,
                            }
                    }) {
                        return Err(CoreError::unsupported(
                            format!("event '{}', whose trigger holds during pre-equilibration", ev.id),
                            &ev.id,
                        ));
                    }
                }
                self.end_preequilibration(&mut w, &self.consts_or_default::<W>(consts), pre);
            }
        }
        // event times per lane
        let mut ev_time: Vec<[f64; W]> = Vec::with_capacity(self.events.len());
        for ev in &self.events {
            lanes::run::<W>(&ev.time_tape, &mut w.r);
            ev_time.push(w.r[ev.time_reg as usize]);
        }
        let tend = times.last().copied().unwrap_or(t0);
        // OutputMode::Step: the outputs are not stops (only the end is); they come from side steps
        let side = o.outputs != OutputMode::Stop && o.method.tableau().is_some();
        let dense = o.outputs == OutputMode::Dense;
        let mut stops: Vec<f64> =
            if side { vec![tend].into_iter().filter(|&t| t > t0).collect() } else { times.iter().copied().filter(|&t| t > t0).collect() };
        stops.extend(self.knots_in(&w.r, t0, tend));
        for (e, ev) in self.events.iter().enumerate() {
            if ev.kind == TriggerKind::Rising {
                for q in 0..W {
                    let te = ev_time[e][q];
                    if te.is_finite() && te > t0 && te <= tend {
                        stops.push(te);
                    }
                }
            }
        }
        stops.extend(changes.iter().map(|c| c.0).filter(|&t| t <= tend));
        stops.sort_by(|a, b| a.partial_cmp(b).unwrap());
        stops.dedup();
        let mut next_change = 0;

        let mut res = SimResult { times: times.to_vec(), values: Vec::with_capacity(times.len()), steps: 0,
            rejected: 0, newton_failures: 0, jac_evals: 0, newton_iters: 0, factor_secs: 0.0, steady: steady_info.clone(), lane_errors: pre_err.iter().map(|f| f.as_ref().map(|(r, t)| perlane::lane_text(r, *t))).collect(), step_log: Vec::new(), step_y: Vec::new(), jumps: Vec::new(),
            step_stages: if o.record_stages { Vec::with_capacity(w.rec_cap) } else { Vec::new() }, ms: None,
            record_truncated: false, start_y: if o.record_states > 0 { w.y.clone() } else { Vec::new() } };
        if o.record_states > 0 && !self.events.is_empty() {
            w.jrec = Some(Vec::new());
        }
        let mut fired = vec![[false; W]; self.events.len()];
        // events at t0: a trigger true at t0 fires only when its initial value is false
        let mut event_run = super::stevent::EventRun::new(Vec::new(), None);
        let ran = if state_events {
            let (p, ran) = self.state_events_start(&mut w, t0, &ev_time, &mut fired, o.event_seed)?;
            event_run = p;
            ran
        } else {
            self.events_at(&mut w, t0, &ev_time, &mut fired, true)
        };
        self.dae_check(&mut w, t0)?;
        if ran {
            // an event may assign states: the integration starts from the registers' values (as at every stop)
            w.have.iter_mut().for_each(|v| *v = false);
            for i in 0..self.n_states() {
                w.y[i] = w.r[self.state_regs[i] as usize];
            }
        }
        let mut next_out = 0;
        let record = |w: &Work<W>, res: &mut SimResult<W>| {
            res.values.push(selections.iter().map(|&reg| w.r[reg as usize]).collect());
        };
        while next_out < times.len() && times[next_out] <= t0 {
            record(&w, &mut res);
            next_out += 1;
        }
        if next_out == times.len() {
            // no output after t0: no step; the start state is still recorded (the sensitivities start from it)
            if o.record_states > 0 {
                res.step_y.push((0, w.y.clone()));
            }
            res.jumps = w.jrec.take().unwrap_or_default();
            return Ok((res, pre_err));
        }
        // first step (shared: from the largest scaled state and rate over the lanes; per lane: each lane's own)
        let first = |d0: f64, d1: f64| {
            if d0 < 1e-5 || d1 < 1e-5 || !d1.is_finite() {
                1e-6
            } else {
                (0.01 * d0 / d1).clamp(1e-10, 1.0)
            }
        };
        let (mut h, h_lanes) = match o.h0 {
            Some(h) => (h, [h; W]),
            None => {
                let f = self.rates(&mut w);
                let (mut d0, mut d1) = (0.0f64, 0.0f64);
                let (mut d0l, mut d1l) = ([0.0f64; W], [0.0f64; W]);
                for i in 0..self.n_states() {
                    for q in 0..W {
                        let sc = o.atol + o.rtol * w.y[i][q].abs();
                        d0 = d0.max((w.y[i][q] / sc).abs());
                        d1 = d1.max((f[i][q] / sc).abs());
                        d0l[q] = d0l[q].max((w.y[i][q] / sc).abs());
                        d1l[q] = d1l[q].max((f[i][q] / sc).abs());
                    }
                }
                (first(d0, d1), std::array::from_fn(|q| first(d0l[q], d1l[q])))
            }
        };
        let tab = o.method.tableau();
        crate::rk::check(o.method, tab.as_ref(), &o.controller)?;
        let Some(tab) = tab else {
            crate::multistep::check_controller(o.method, &o.controller)?;
            // hard stops: knots, events, changes and the end (outputs come from the method's interpolant if it has one)
            let mut hard: Vec<f64> = self.knots_in(&w.r, t0, tend).collect();
            for (e, ev) in self.events.iter().enumerate() {
                if ev.kind == TriggerKind::Rising {
                    for q in 0..W {
                        let te = ev_time[e][q];
                        if te.is_finite() && te > t0 && te <= tend {
                            hard.push(te);
                        }
                    }
                }
            }
            hard.extend(changes.iter().map(|c| c.0).filter(|&t| t <= tend));
            hard.push(tend);
            hard.sort_by(|a, b| a.partial_cmp(b).unwrap());
            hard.dedup();
            if o.record_states > 0 {
                res.step_y.push((0, w.y.clone()));
            }
            let mut ctx = crate::multistep::Ctx {
                times,
                selections,
                stops: &stops,
                hard,
                changes,
                ev_time: &ev_time,
                fired: &mut fired,
                events: &mut event_run,
                next_out,
                h0: h,
                next_change: 0,
            };
            match o.method {
                crate::rk::Method::Radau5 => self.integrate_radau(&mut w, o, &mut ctx, &mut res)?,
                crate::rk::Method::Bdf => self.integrate_bdf(&mut w, o, &mut ctx, &mut res)?,
                crate::rk::Method::Lsoda => self.integrate_lsoda(&mut w, o, &mut ctx, &mut res)?,
                _ => unreachable!(),
            }
            res.jac_evals = w.jac_evals;
            res.newton_iters = w.newton_iters;
            res.factor_secs = w.factor_secs;
            res.jumps = w.jrec.take().unwrap_or_default();
            return Ok((res, pre_err));
        };
        if state_events {
            self.integrate_state_rk(
                &mut w, o, &tab, h, times, selections, &stops, changes, &ev_time, &mut fired, &mut event_run, &mut res, next_out,
            )?;
            res.jac_evals = w.jac_evals;
            res.newton_iters = w.newton_iters;
            res.factor_secs = w.factor_secs;
            res.jumps = w.jrec.take().unwrap_or_default();
            return Ok((res, pre_err));
        }
        if per_lane {
            self.integrate_lanes(&mut w, o, &tab, h_lanes, times, selections, changes, &ev_time, &mut fired, &mut res, &mut pre_err, next_out);
            return Ok((res, pre_err));
        }
        let ctl = o.controller;
        if let Some(hc) = ctl.constant {
            h = hc;
        }
        if let Some(dm) = ctl.dtmax {
            h = h.min(dm);
        }
        let mut prev_err = [1.0f64; 2];
        let mut t = t0;
        let mut last_rejected = false;
        // per lane, how many steps it limited (the largest error, or a Newton failure): the lane a run that exceeds
        // max_steps is named for
        let mut limits = [0usize; W];
        // OutputMode::Step: the start of the current step (time, states, registers) and the work of the side steps
        let (mut t_prev, mut y_prev, mut r_prev) = (t, if side { w.y.clone() } else { Vec::new() }, if side { w.r.clone() } else { Vec::new() });
        let mut ws = if side { Some(self.take_work::<W>()) } else { None };
        for &stop in &stops {
            while t < stop {
                let hmin = self.hmin(t);
                let mut hh = h;
                let mut last = false;
                if t + hh >= stop * (1.0 - 1e-14) || t + hh >= stop {
                    hh = stop - t;
                    last = true;
                } else if t + 2.0 * hh > stop {
                    hh = (stop - t) / 2.0;
                }
                crate::multistep::too_many(&res, o, t, &limits)?;
                if o.record_stages && !o.legacy_sdirk4 && w.stage_save.is_none() {
                    w.stage_save = Some(vec![vec![[0.0; W]; self.n_states()]; tab.s]);
                }
                let step = if o.legacy_sdirk4 { self.try_step(&mut w, t, hh, o) } else { self.try_step_rk(&mut w, t, hh, o, &tab) };
                match step {
                    Err(bad) => {
                        if let Some(q) = bad.iter().position(|&b| b) {
                            limits[q] += 1;
                        }
                        res.newton_failures += 1;
                        res.rejected += 1;
                        h = hh * 0.25;
                        last_rejected = true;
                        if h < hmin || ctl.constant.is_some() {
                            let lane = bad.iter().position(|&b| b);
                            return Err(CoreError::SolveFailed {
                                lane,
                                reason: "Newton failed at the smallest step".into(),
                                time: t,
                            });
                        }
                    }
                    Ok(err) => {
                        let em = if ctl.constant.is_some() { 0.0 } else { err.iter().copied().fold(0.0f64, f64::max) };
                        if ctl.constant.is_none() {
                            limits[crate::multistep::worst_lane(&err)] += 1;
                        }
                        let accept = em <= 1.0;
                        let mut fac = if ctl.constant.is_some() {
                            1.0
                        } else {
                            ctl.factor(em, prev_err, accept, last_rejected, tab.err_order)
                        };
                        if accept {
                            let rec = !res.record_truncated;
                            if rec && o.record_states > 0 && res.steps % o.record_states == 0 {
                                res.step_y.push((res.steps, w.y.clone()));
                            }
                            for i in 0..self.n_states() {
                                w.y[i] = w.r[self.state_regs[i] as usize];
                            }
                            if rec && o.record_steps {
                                res.step_log.push((t, hh));
                            }
                            if let Some(sv) = w.stage_save.as_ref().filter(|_| rec && o.record_stages) {
                                // the stages, then the step's end state (before any event at the step's end)
                                for v in sv {
                                    res.step_stages.extend_from_slice(v);
                                }
                                res.step_stages.extend_from_slice(&w.y);
                            }
                            if rec && o.record_limit > 0 {
                                let ns = self.n_states();
                                let n = (res.step_y.len() * ns + res.step_stages.len()) * W;
                                if n > o.record_limit {
                                    res.record_truncated = true;
                                    res.step_y = Vec::new();
                                    res.step_log = Vec::new();
                                    res.step_stages = Vec::new();
                                }
                            }
                            t = if last { stop } else { t + hh };
                            res.steps += 1;
                            if let Some(ws) = ws.as_mut() {
                                // the outputs inside the step, each from a side step from its start; one at its end
                                // (not a stop) from the step itself; one at a stop after that stop's changes
                                let mut ends = false;
                                while next_out < times.len() && times[next_out] < t {
                                    if dense {
                                        self.dense_output(&w, ws, &y_prev, &r_prev, t_prev, t, times[next_out], &tab, &mut ends);
                                    } else {
                                        self.side_output(ws, &y_prev, &r_prev, t_prev, times[next_out], o, &tab)?;
                                    }
                                    res.values.push(selections.iter().map(|&reg| ws.r[reg as usize]).collect());
                                    next_out += 1;
                                }
                                if !last {
                                    while next_out < times.len() && times[next_out] == t {
                                        record(&w, &mut res);
                                        next_out += 1;
                                    }
                                }
                                t_prev = t;
                                y_prev.copy_from_slice(&w.y);
                                r_prev.copy_from_slice(&w.r);
                            }
                            if ctl.constant.is_none() {
                                prev_err = [if em > 0.0 && em.is_finite() { em } else { 1.0 }, prev_err[0]];
                            }
                            let _ = &mut fac;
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
                        } else {
                            res.rejected += 1;
                            h = hh * fac;
                            last_rejected = true;
                            if h < hmin {
                                let lane = err.iter().position(|&e| e > 1.0);
                                return Err(CoreError::SolveFailed {
                                    lane,
                                    reason: "step size below its minimum (error test)".into(),
                                    time: t,
                                });
                            }
                        }
                    }
                }
            }
            self.at_stop(&mut w, stop, changes, &mut next_change, &ev_time, &mut fired);
            while next_out < times.len() && times[next_out] <= stop {
                record(&w, &mut res);
                next_out += 1;
            }
            if side {
                t_prev = t;
                y_prev.copy_from_slice(&w.y);
                r_prev.copy_from_slice(&w.r);
            }
        }
        if let Some(ws) = ws.as_ref() {
            w.jac_evals += ws.jac_evals;
            w.newton_iters += ws.newton_iters;
            w.factor_secs += ws.factor_secs;
        }
        if o.record_states > 0 && !res.record_truncated {
            res.step_y.push((res.steps, w.y.clone()));
        }
        if o.record_stages {
            w.rec_cap = res.step_stages.len();
        }
        res.jac_evals = w.jac_evals;
        res.newton_iters = w.newton_iters;
        res.factor_secs = w.factor_secs;
        res.jumps = w.jrec.take().unwrap_or_default();
        Ok((res, pre_err))
    }

    /// [`OutputMode::Dense`]: the registers of `ws` at `tout` inside the accepted step from (`t_prev`, `y_prev`,
    /// `r_prev`) to `t1` (`w`: the run's work, its stages and new states those of that step), from the step's
    /// continuous extension: the tableau's published one, or the cubic Hermite interpolant of the end values and
    /// derivatives. `ends`: whether `ws.ee` already holds the end derivatives of this step (Hermite).
    #[allow(clippy::too_many_arguments)]
    fn dense_output<const W: usize>(
        &self,
        w: &Work<W>,
        ws: &mut Work<W>,
        y_prev: &[[f64; W]],
        r_prev: &[[f64; W]],
        t_prev: f64,
        t1: f64,
        tout: f64,
        tab: &crate::rk::Tableau,
        ends: &mut bool,
    ) {
        let ns = self.n_states();
        let h = t1 - t_prev;
        let th = (tout - t_prev) / h;
        if ws.rr.len() < ns {
            ws.rr.resize(ns, [0.0; W]);
        }
        if !tab.dense.is_empty() {
            for i in 0..ns {
                ws.rr[i] = y_prev[i];
            }
            for (j, row) in tab.dense.iter().enumerate() {
                let mut p = 0.0;
                for &c in row {
                    p = p * th + c;
                }
                let bj = h * th * p;
                if bj == 0.0 {
                    continue;
                }
                for i in 0..ns {
                    let kj = w.k[j * ns + i];
                    for q in 0..W {
                        ws.rr[i][q] += bj * kj[q];
                    }
                }
            }
        } else {
            // f0 = f(t_prev, y_prev) and f1 = f(t1, y1) in ws.ee[..ns] and ws.ee[ns..2ns], once per step
            if !*ends {
                if ws.ee.len() < 2 * ns {
                    ws.ee.resize(2 * ns, [0.0; W]);
                }
                if ws.k.len() < 2 * ns {
                    ws.k.resize(2 * ns, [0.0; W]);
                }
                let last = tab.s - 1;
                for (side, (ts, ys)) in [(t_prev, y_prev), (t1, &w.y[..ns])].into_iter().enumerate() {
                    let reuse = if side == 0 {
                        (tab.diag[0] == 0.0 && tab.c[0] == 0.0).then_some(0)
                    } else {
                        (tab.stiffly_accurate && tab.c[last] == 1.0).then_some(last)
                    };
                    if let Some(st) = reuse {
                        for i in 0..ns {
                            ws.ee[side * ns + i] = w.k[st * ns + i];
                        }
                    } else {
                        ws.r.copy_from_slice(r_prev);
                        ws.rr[..ns].copy_from_slice(ys);
                        self.rhs_at(ws, ts, true, 0);
                        for i in 0..ns {
                            ws.ee[side * ns + i] = ws.k[i];
                        }
                    }
                }
                *ends = true;
            }
            // cubic Hermite: y0 h00 + h f0 h10 + y1 h01 + h f1 h11
            let (t2, t3) = (th * th, th * th * th);
            let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
            let h10 = t3 - 2.0 * t2 + th;
            let h01 = -2.0 * t3 + 3.0 * t2;
            let h11 = t3 - t2;
            for i in 0..ns {
                let (y0, y1, f0, f1) = (y_prev[i], w.y[i], ws.ee[i], ws.ee[ns + i]);
                ws.rr[i] = std::array::from_fn(|q| h00 * y0[q] + h * h10 * f0[q] + h01 * y1[q] + h * h11 * f1[q]);
            }
        }
        ws.r.copy_from_slice(r_prev);
        ws.r[0] = [tout; W];
        for (i, &reg) in self.state_regs.iter().enumerate() {
            ws.r[reg as usize] = ws.rr[i];
        }
        self.set_delays(ws);
        lanes::run::<W>(&self.all_tape, &mut ws.r);
    }

    /// [`OutputMode::Step`]: the registers of `ws` at `tout`, from steps of the run's method from (`t_prev`, `y_prev`,
    /// `r_prev`), the start of the step that passed `tout`. One step, or 2, 4, ... equal pieces when one fails Newton
    /// or the error test; fresh factors each time, so the result depends only on that start and `tout`.
    #[allow(clippy::too_many_arguments)]
    fn side_output<const W: usize>(
        &self,
        ws: &mut Work<W>,
        y_prev: &[[f64; W]],
        r_prev: &[[f64; W]],
        t_prev: f64,
        tout: f64,
        o: &SimOptions,
        tab: &crate::rk::Tableau,
    ) -> Result<(), CoreError> {
        let mut pieces = 1usize;
        loop {
            ws.y.copy_from_slice(y_prev);
            ws.r.copy_from_slice(r_prev);
            ws.have.iter_mut().for_each(|v| *v = false);
            let mut t = t_prev;
            let mut ok = true;
            for k in 0..pieces {
                let to = if k + 1 == pieces { tout } else { t_prev + (tout - t_prev) * (k + 1) as f64 / pieces as f64 };
                match self.try_step_rk(ws, t, to - t, o, tab) {
                    Ok(err) if o.controller.constant.is_some() || err.iter().all(|&e| e <= 1.0) => {
                        for i in 0..self.n_states() {
                            ws.y[i] = ws.r[self.state_regs[i] as usize];
                        }
                        t = to;
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                return Ok(());
            }
            if pieces >= 64 {
                return Err(CoreError::SolveFailed {
                    lane: None,
                    reason: "side step to an output time failed in 64 pieces (OutputMode::Step)".into(),
                    time: t_prev,
                });
            }
            pieces *= 2;
        }
    }

    /// At a stop (the registers hold the states at `stop` with their assignments): apply the timed changes due and
    /// fire the events due. Returns whether anything changed (a discontinuity: factors are dropped, `w.y` updated).
    pub(crate) fn at_stop<const W: usize>(
        &self,
        w: &mut Work<W>,
        stop: f64,
        changes: &[(f64, Vec<(usize, [f64; W])>)],
        next_change: &mut usize,
        ev_time: &[[f64; W]],
        fired: &mut [[bool; W]],
    ) -> bool {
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
            w.have.iter_mut().for_each(|v| *v = false);
        }
        if self.dae_stop(w, stop) {
            w.have.iter_mut().for_each(|v| *v = false);
            changed = true;
        }
        // just past a switch time the rates are others: a multistep history starts again
        if self.switch_regs.iter().any(|&g| w.r[g as usize].iter().any(|&at| around(at)[1] == stop)) {
            w.have.iter_mut().for_each(|v| *v = false);
            changed = true;
        }
        if self.events_at(w, stop, ev_time, fired, false) {
            w.have.iter_mut().for_each(|v| *v = false);
            for i in 0..self.n_states() {
                w.y[i] = w.r[self.state_regs[i] as usize];
            }
            changed = true;
        }
        changed
    }

    /// Fire the events due at `t` (per lane); returns whether any fired. The registers then hold the new values
    /// with every assignment re-evaluated.
    pub(crate) fn events_at<const W: usize>(
        &self,
        w: &mut Work<W>,
        t: f64,
        ev_time: &[[f64; W]],
        fired: &mut [[bool; W]],
        at_start: bool,
    ) -> bool {
        self.events_at_lanes(w, t, ev_time, fired, at_start, [true; W]).iter().any(|&f| f)
    }

    /// [`Compiled::events_at`] for the lanes of `mask` only; returns the lanes where an event fired.
    pub(crate) fn events_at_lanes<const W: usize>(
        &self,
        w: &mut Work<W>,
        t: f64,
        ev_time: &[[f64; W]],
        fired: &mut [[bool; W]],
        at_start: bool,
        mask: [bool; W],
    ) -> [bool; W] {
        let mut lanes_fired = [false; W];
        if self.events.is_empty() {
            return lanes_fired;
        }
        let mut any = false;
        let mut due: Vec<[bool; W]> = vec![[false; W]; self.events.len()];
        for (e, ev) in self.events.iter().enumerate() {
            for q in 0..W {
                let te = ev_time[e][q];
                let fire = if at_start {
                    let true_now = match ev.kind {
                        TriggerKind::Rising => te <= t,
                        TriggerKind::Falling => t < te,
                        TriggerKind::State => false,
                    };
                    true_now && !ev.initial_value
                } else {
                    ev.kind == TriggerKind::Rising && te == t
                };
                if fire && mask[q] && !fired[e][q] {
                    due[e][q] = true;
                    fired[e][q] = true;
                    lanes_fired[q] = true;
                    any = true;
                }
            }
        }
        if !any {
            return lanes_fired;
        }
        // values of every due event from the state before any of them (use values from trigger time); an event
        // that takes them when it runs (`useValuesFromTriggerTime` false) reads them after the earlier ones
        let mut vals: Vec<Vec<[f64; W]>> = Vec::new();
        for ev in &self.events {
            lanes::run::<W>(&ev.value_tape, &mut w.r);
            vals.push(ev.assign.iter().map(|&(_, v)| w.r[v as usize]).collect());
        }
        let mut jump = w.jrec.is_some().then(|| super::Jump {
            t,
            snaps: vec![self.snapshot(w)],
            ops: vec![],
            roots: if at_start { vec![] } else { (0..self.events.len()).map(|e| (e, due[e])).filter(|r| r.1.contains(&true)).collect() },
        });
        let mut done = [false; W];
        for (e, ev) in self.events.iter().enumerate() {
            let late: [bool; W] = std::array::from_fn(|q| !ev.state.use_values_at_trigger && due[e][q] && done[q]);
            if late.iter().any(|&l| l) {
                self.refresh(w);
                lanes::run::<W>(&ev.value_tape, &mut w.r);
                for (k, &(_, v)) in ev.assign.iter().enumerate() {
                    for q in 0..W {
                        if late[q] {
                            vals[e][k][q] = w.r[v as usize][q];
                        }
                    }
                }
            }
            for (k, &(target, _)) in ev.assign.iter().enumerate() {
                let mut cur = w.r[target as usize];
                for q in 0..W {
                    if due[e][q] {
                        cur[q] = vals[e][k][q];
                    }
                }
                w.r[target as usize] = cur;
            }
            for q in 0..W {
                done[q] |= due[e][q];
            }
            if let Some(j) = jump.as_mut().filter(|_| due[e].contains(&true)) {
                let at = j.ops.len();
                j.ops.push(super::JumpOp { event: e, src: std::array::from_fn(|q| if late[q] { at } else { 0 }), mask: due[e] });
                j.snaps.push(self.snapshot(w));
            }
        }
        self.refresh(w);
        if let (Some(rec), Some(j)) = (w.jrec.as_mut(), jump) {
            rec.push(j);
        }
        lanes_fired
    }
}

impl Compiled {
    /// The states and discrete variables in the registers.
    pub(crate) fn snapshot<const W: usize>(&self, w: &Work<W>) -> (Vec<[f64; W]>, Vec<[f64; W]>) {
        let read = |regs: &[u32]| regs.iter().map(|&r| w.r[r as usize]).collect();
        (read(&self.state_regs), read(&self.discrete_regs))
    }

    /// The rest phase of a run: (time held, acceptance tolerance) of the model's steady-state start or of the
    /// options' pre-equilibration; both is refused, as are bad overrides.
    pub(crate) fn rest_phase(&self, o: &SimOptions) -> Result<Option<(f64, f64)>, CoreError> {
        match (&self.steady, &o.preequilibration) {
            (Some(_), Some(_)) => Err(CoreError::Input(
                "pre-equilibration of a model with its own steady_state start (use one of them)".into(),
            )),
            (Some(spec), None) => Ok(Some((spec.t_hold, spec.tol))),
            (None, Some(pre)) => {
                if !(pre.tol > 0.0 && pre.tol.is_finite()) {
                    return Err(CoreError::Input(format!("pre-equilibration tolerance {} must be > 0", pre.tol)));
                }
                if pre.constants.iter().any(|&(i, v)| i >= self.const_regs.len() || !v.is_finite()) {
                    return Err(CoreError::Input("pre-equilibration: an unknown constant or a value not finite".into()));
                }
                // a constant set by an initial assignment: the start overwrites an override of it, and after the
                // switch it would keep its value from the overrides
                for (t, deps) in &self.ia_const_deps {
                    if let Some(&(i, _)) = pre.constants.iter().find(|&&(i, _)| deps.contains(&i)) {
                        return Err(CoreError::unsupported(
                            &format!(
                                "pre-equilibration overriding '{}', which the initial assignment of the constant '{}' reads or sets",
                                self.const_ids[i], self.const_ids[*t]
                            ),
                            &self.const_ids[*t],
                        ));
                    }
                }
                Ok(Some((o.t0, pre.tol)))
            }
            (None, None) => Ok(None),
        }
    }

    /// The model times the integration stops at exactly: the literal breakpoints, and around each switch time of the
    /// constants in the registers `r` (of every lane) the numbers next to it ([`around`]).
    pub(crate) fn knots<'a, const W: usize>(&'a self, r: &'a [[f64; W]]) -> impl Iterator<Item = f64> + 'a {
        let switched = self.switch_regs.iter().flat_map(|&g| r[g as usize]).filter(|t| t.is_finite()).flat_map(around);
        self.breakpoints.iter().copied().chain(switched)
    }

    /// Constants set by an initial assignment and the constants their values read (the target included): a value
    /// given for such a target is overwritten at the start.
    pub fn initial_assignment_constants(&self) -> &[(usize, Vec<usize>)] {
        &self.ia_const_deps
    }

    pub(crate) fn consts_or_default<const W: usize>(&self, consts: Option<&[[f64; W]]>) -> Vec<[f64; W]> {
        match consts {
            Some(c) => c.to_vec(),
            None => self.const_default.iter().map(|&v| [v; W]).collect(),
        }
    }

    /// The constants of the pre-equilibration phase: the run's with the overrides.
    pub(crate) fn pre_consts<const W: usize>(&self, c_run: &[[f64; W]], pre: &PreEquilibration) -> Vec<[f64; W]> {
        let mut c = c_run.to_vec();
        if c.len() == self.const_regs.len() {
            for &(i, v) in &pre.constants {
                c[i] = [v; W];
            }
        }
        c
    }

    /// After the rest phase: the overridden constants take the run's values, the constants' dependents and the
    /// assignments are evaluated again at the time and the (rest) states in the registers.
    pub(crate) fn end_preequilibration<const W: usize>(&self, w: &mut Work<W>, c_run: &[[f64; W]], pre: &PreEquilibration) {
        for &(i, _) in &pre.constants {
            w.r[self.const_regs[i] as usize] = c_run[i];
        }
        lanes::run::<W>(&self.const_tape, &mut w.r);
        self.refresh(w);
    }
}
