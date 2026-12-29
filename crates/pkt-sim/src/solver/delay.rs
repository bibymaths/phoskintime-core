//! `delay(x, d)` (ACCEPTANCE.md, "Event delays, priorities and `delay()`"): method of steps. Every distinct call is
//! replaced, before the tapes are built, by a register that [`Compiled::set_delays`] fills at each evaluation time
//! from the run's history: the cubic Hermite interpolant of the states and rates of every accepted step, with the
//! values events set held over the step. An `x` of time and constants only is the expression at `t - d`.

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
    /// each `x` at `t0`
    x0: Vec<[f64; W]>,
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
        for (k, dl) in self.delays.iter().enumerate() {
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
                if d[q] > 0.0 && !dl.pure && ta <= h.t0 + tol && (ta < h.t0 - tol || h.seg.is_empty()) {
                    out[q] = h.x0[k][q];
                    continue;
                }
                h.scratch.copy_from_slice(&w.r);
                if d[q] > 0.0 {
                    h.scratch[0] = [ta; W];
                    if !dl.pure {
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

    /// Start a run's history: `w` holds the start (the delay registers not yet set).
    pub(crate) fn start_history<const W: usize>(&self, w: &mut Work<W>, t0: f64) {
        let mut scratch = w.r.clone();
        lanes::run::<W>(&self.all_tape, &mut scratch);
        let x0 = self
            .delays
            .iter()
            .map(|dl| {
                lanes::run::<W>(&dl.x, &mut scratch);
                scratch[dl.x_reg as usize]
            })
            .collect();
        w.hist = Some(Box::new(History { t0, x0, seg: Vec::new(), step_t: t0, scratch, bad: false }));
    }

    /// The registers events set, as they are now.
    pub(crate) fn held_now<const W: usize>(&self, w: &Work<W>) -> Vec<[f64; W]> {
        self.held_regs.iter().map(|&r| w.r[r as usize]).collect()
    }

    /// The smallest positive delay at the current registers (infinity without one): no step is longer.
    pub(crate) fn shortest_delay<const W: usize>(&self, w: &mut Work<W>) -> f64 {
        let mut m = f64::INFINITY;
        self.each_delay(w, |d| m = m.min(d));
        m
    }

    /// Add `at + k d` (k <= 4), where a discontinuity at `at` comes back through the delays.
    pub(crate) fn delay_stops<const W: usize>(&self, w: &mut Work<W>, at: f64, out: &mut Vec<f64>) {
        self.each_delay(w, |d| out.extend((1..=SMOOTHING).map(|k| at + k as f64 * d)));
    }

    fn each_delay<const W: usize>(&self, w: &mut Work<W>, mut f: impl FnMut(f64)) {
        if self.delays.is_empty() {
            return;
        }
        let Some(mut h) = w.hist.take() else { return };
        for dl in &self.delays {
            let d = self.delay_of(&mut h.scratch, &w.r, dl)[0];
            if d > 0.0 {
                f(d);
            }
        }
        w.hist = Some(h);
    }
}
