//! `delay(x, d)` (ACCEPTANCE.md, "Event delays, priorities and `delay()`"): method of steps. Every distinct call is
//! replaced, before the tapes are built, by a register that [`Compiled::set_delays`] fills at each evaluation time
//! from the run's history: the cubic Hermite interpolant of the states and rates of every accepted step, with the
//! values events set held over the step. An `x` of time and constants only is the expression at `t - d`. Before
//! `t0` it is the model's start evaluated at `t - d` (initial assignments and rules read that time; a value without
//! time in it is constant there), as the SBML Test Suite expects.

use super::*;
use pkt_kernels::lanes;

/// `k` such that `t + k d` of a discontinuity at `t` is a stop.
const SMOOTHING: usize = 4;
/// Times this close (times `max(1, |t|)`) are the same for the history.
const SAME: f64 = 1e-12;

/// One `delay(x, d)`: the register holding its value and the tapes of `x` and `d`.
#[derive(Debug, Clone)]
pub(crate) struct DelaySpec {
    pub(crate) sym: u32,
    pub(crate) x: Tape,
    pub(crate) x_reg: u32,
    pub(crate) d: Tape,
    pub(crate) d_reg: u32,
    /// `x` reads time and constants no event assigns only
    pub(crate) pure: bool,
    /// `d` reads constants no event assigns only: its value caps the steps (else a delay shorter than the step
    /// reads the last segment's interpolant beyond its end)
    pub(crate) constant_d: bool,
    /// reverse tapes (the adjoint's, SOLVER_GAPS G-11): `x_adj` from the seed in `x_seed` into the adjoints of the
    /// states, constants and discrete variables (`adj_of`) and of time (`t_adj`); `d_adj` from `d_seed` into the
    /// constants' adjoints. Empty until the adjoint tapes are built.
    pub(crate) x_adj: Tape,
    pub(crate) x_seed: u32,
    pub(crate) t_adj: u32,
    pub(crate) d_adj: Tape,
    pub(crate) d_seed: u32,
    /// `x` reads only time, states, constants and discrete variables (no assignment): the form `x_adj` is exact for
    pub(crate) x_plain: bool,
    /// `x` reads a discrete variable (which events set: the adjoint across events refuses it)
    pub(crate) x_reads_discrete: bool,
}

/// An accepted step `[t, t + h]`.
pub(crate) struct Segment<const W: usize> {
    pub(crate) t: f64,
    pub(crate) h: f64,
    pub(crate) y0: Vec<[f64; W]>,
    pub(crate) f0: Vec<[f64; W]>,
    pub(crate) y1: Vec<[f64; W]>,
    pub(crate) f1: Vec<[f64; W]>,
    /// the registers events set ([`Compiled::held_regs`]) during the step
    pub(crate) held: Vec<[f64; W]>,
}

/// The history of one run.
pub(crate) struct History<const W: usize> {
    t0: f64,
    /// the registers before the initial assignments ran
    r0: Vec<[f64; W]>,
    pub(crate) seg: Vec<Segment<W>>,
    /// the start of the step being taken: an evaluation later than it reads left limits, one at it right limits
    pub(crate) step_t: f64,
    scratch: Vec<[f64; W]>,
    /// a negative or NaN delay seen
    pub(crate) bad: bool,
}

impl Compiled {
    /// Fill the delay registers for the time and states in `w.r`.
    pub(crate) fn set_delays<const W: usize>(&self, w: &mut Work<W>) {
        if self.delays.is_empty() {
            return;
        }
        let Some(mut h) = w.hist.take() else { return };
        let t = w.r[0];
        for dl in &self.delays {
            let d = self.delay_of(&mut h.scratch, &w.r, dl);
            let mut out = [f64::NAN; W];
            // (event runs are one lane wide: each lane is evaluated on its own)
            for q in 0..W {
                if !(d[q] >= 0.0) {
                    h.bad = true;
                    continue;
                }
                let ta = t[q] - d[q];
                let tol = SAME * ta.abs().max(1.0);
                let before = d[q] > 0.0 && !dl.pure && ta <= h.t0 + tol && (ta < h.t0 - tol || h.seg.is_empty());
                if before {
                    h.scratch.copy_from_slice(&h.r0);
                    h.scratch[0] = [ta; W];
                    lanes::run::<W>(&self.init_tape, &mut h.scratch);
                } else {
                    h.scratch.copy_from_slice(&w.r);
                    if d[q] > 0.0 {
                        h.scratch[0] = [ta; W];
                    }
                    if d[q] > 0.0 && !dl.pure {
                        let left = t[q] > h.step_t;
                        let n = h.seg.partition_point(|s| if left { s.t < ta - tol } else { s.t <= ta + tol });
                        if let Some(s) = h.seg.get(n.saturating_sub(1)) {
                            let x = (ta - s.t) / s.h;
                            let (x2, x3) = (x * x, x * x * x);
                            let (a, b, c, e) =
                                (2.0 * x3 - 3.0 * x2 + 1.0, x3 - 2.0 * x2 + x, -2.0 * x3 + 3.0 * x2, x3 - x2);
                            for (i, &reg) in self.state_regs.iter().enumerate() {
                                h.scratch[reg as usize] = std::array::from_fn(|p| {
                                    a * s.y0[i][p] + s.h * b * s.f0[i][p] + c * s.y1[i][p] + s.h * e * s.f1[i][p]
                                });
                            }
                            for (&reg, &v) in self.held_regs.iter().zip(&s.held) {
                                h.scratch[reg as usize] = v;
                            }
                        }
                    }
                }
                lanes::run::<W>(&self.all_tape, &mut h.scratch);
                lanes::run::<W>(&dl.x, &mut h.scratch);
                out[q] = h.scratch[dl.x_reg as usize][q];
            }
            w.r[dl.sym as usize] = out;
        }
        w.hist = Some(h);
    }

    fn delay_of<const W: usize>(&self, scratch: &mut [[f64; W]], r: &[[f64; W]], dl: &DelaySpec) -> [f64; W] {
        scratch.copy_from_slice(r);
        lanes::run::<W>(&self.all_tape, scratch);
        lanes::run::<W>(&dl.d, scratch);
        scratch[dl.d_reg as usize]
    }

    /// Start a run's history; `r0`: the registers before the initial assignments ran.
    pub(crate) fn start_history<const W: usize>(&self, w: &mut Work<W>, t0: f64, r0: Vec<[f64; W]>) {
        let scratch = r0.clone();
        w.hist = Some(Box::new(History { t0, r0, seg: Vec::new(), step_t: t0, scratch, bad: false }));
    }

    /// The registers events set, as they are now.
    pub(crate) fn held_now<const W: usize>(&self, w: &Work<W>) -> Vec<[f64; W]> {
        self.held_regs.iter().map(|&r| w.r[r as usize]).collect()
    }

    /// The smallest positive constant delay (infinity without one): no step is longer.
    pub(crate) fn shortest_delay<const W: usize>(&self, w: &mut Work<W>) -> f64 {
        let mut m = f64::INFINITY;
        self.each_delay(w, |dl, d| {
            if dl.constant_d {
                m = m.min(d);
            }
        });
        m
    }

    /// Add `at + k d` (k <= 4), where a discontinuity at `at` comes back through the delays.
    pub(crate) fn delay_stops<const W: usize>(&self, w: &mut Work<W>, at: f64, out: &mut Vec<f64>) {
        self.each_delay(w, |_, d| out.extend((1..=SMOOTHING).map(|k| at + k as f64 * d)));
    }

    fn each_delay<const W: usize>(&self, w: &mut Work<W>, mut f: impl FnMut(&DelaySpec, f64)) {
        if self.delays.is_empty() {
            return;
        }
        let Some(mut h) = w.hist.take() else { return };
        for dl in &self.delays {
            let d = self.delay_of(&mut h.scratch, &w.r, dl)[0];
            if d > 0.0 {
                f(dl, d);
            }
        }
        w.hist = Some(h);
    }
}
