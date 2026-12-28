//! Bifurcations of periodic orbits followed in two parameters (specification
//! section 7.5, Stage 5; M7). Delphi: `Bifurcata.CycleCodim2`.
//!
//! **The formulation is the EXTENDED system** (M7 decision 2): the null
//! vector is carried as unknowns, as AUTO and Delphi do. A minimally
//! augmented system would need the gradient of its bordered scalar for every
//! node value, a contraction of the collocation operator's second derivative
//! against an adjoint that carries the quadrature weights: the trap that once
//! made Delphi's fold-of-cycles coefficient mesh-dependent.
//!
//! **The fold of cycles.** Unknowns (x, T, v, h, lambda_p, lambda_q):
//!
//! ```text
//! x' - T f(x, lambda) = 0               x(1) - x(0) = 0     int <x, xref'> = 0
//! v' - T f_x(x, lambda) v - h f = 0     v(1) - v(0) = 0     int <v, xref'> = 0
//!                                                           int <v, v> + h^2 = 1
//! ```
//!
//! The second block is the first differentiated in (x, T) along (v, h), so a
//! nonzero (v, h) says the boundary value problem's Jacobian in (x, T) is
//! singular: a fold of cycles. h is not decoration: the null direction lives
//! in (x, T), and a fold can turn with the period changing.
//!
//! **The period doubling** is the same with h dropped, v(1) = -v(0), and no
//! phase row for v: an antiperiodic v cannot absorb a multiple of x' (which
//! is periodic), so there is no translation freedom for a phase row to
//! remove. Unknowns (x, T, v, lambda_p, lambda_q). It has no closed form: a
//! multiplier at -1 needs time-varying transverse dynamics, so a PD curve is
//! checked against `floquet_multipliers`, a different construction.
//!
//! **The Neimark-Sacker** carries a COMPLEX null vector v_re + i v_im and the
//! rotation angle theta as one more unknown: v(1) = exp(i theta) v(0). f_x is
//! real, so the two parts obey the same collocation equation and mix only at
//! the boundary. A complex null vector is fixed only up to a complex scalar:
//! the normalisation int |v|^2 = 1 settles its modulus, and one more row its
//! phase (the imaginary part of the inner product with a reference, refreshed
//! at each accepted point). Unknowns (x, T, v_re, v_im, theta, lambda_p,
//! lambda_q), 3n per node. A sign error in the rotation hides at theta = pi,
//! where sin theta = 0 and the condition is the period doubling's: test away
//! from 0 and pi.
//!
//! **The layout interleaves x and v per node** (M7 decision 4): node k holds
//! (x_k, v_k), so the matrix has the almost-block-diagonal shape of an orbit
//! of dimension 2n with trailing columns (T, h, lambda_p, lambda_q; no h for
//! a period doubling), and condensation applies to it unchanged. Rows: per interval, per collocation
//! point, the n orbit rows then the n null-vector rows; then x's
//! periodicity, v's boundary condition, the two phase rows and the
//! normalisation (the engine appends the arclength row).
//!
//! **The Jacobian is analytic in its blocks** (M7 decision 3). The x block is
//! the orbit Jacobian; the v block uses the same collocation coefficients
//! with f_x; the one new term, the derivative of f_x(x) v in x, comes from
//! [`BifurcationProblem::jacobian_directional_derivative`] (by default one
//! central difference of the model's own Jacobian along v, so a model with an
//! exact Jacobian, libroadrunner_nitro's, gets an accurate second derivative
//! without supplying one).

use std::cell::{Cell, RefCell};

use crate::collocation::{MULTIPLIER_CONFIRM_TOL, PeriodicOrbitSystem, TRIVIAL_MULTIPLIER_TOL, floquet_multipliers, signed_geometric_mean, trivial_index};
use crate::complex::{Complex, cx};
use crate::condensation::BlockShape;
use crate::continuation::DefiningSystem;
use crate::derivatives::FdDirectional;
use crate::linalg::{Lu, null_vector};
use crate::matrix::Matrix;
use crate::newton::NonlinearSystem;
use crate::problem::BifurcationProblem;
use crate::types::{BifurcationInfo, BifurcationKind, Classification, Confidence, CurvePoint, SolveCode, SolveStatus};

/// Below this adjoint overlap a coefficient's sign change is a pole.
const COEFFICIENT_OVERLAP_TOL: f64 = 1e-3;

/// Which bifurcation of cycles a curve follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CycleCurveKind {
    /// A fold of cycles (LPC): a multiplier at +1 with the branch turning.
    FoldCycle,
    /// A period doubling (PD): a multiplier at -1.
    PeriodDoubling,
    /// A Neimark-Sacker (NS): a complex pair exp(+-i theta) on the unit
    /// circle.
    NeimarkSacker,
}

impl CycleCurveKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            CycleCurveKind::FoldCycle => "foldCycle",
            CycleCurveKind::PeriodDoubling => "periodDoubling",
            CycleCurveKind::NeimarkSacker => "neimarkSacker",
        }
    }

    /// Whether the null vector carries a period component h.
    fn has_h(&self) -> bool {
        *self == CycleCurveKind::FoldCycle
    }

    /// Whether the null vector is complex, with the angle theta an unknown.
    fn is_complex(&self) -> bool {
        *self == CycleCurveKind::NeimarkSacker
    }

    /// Null-vector blocks per node: 1, or 2 (real and imaginary parts).
    fn null_blocks(&self) -> usize {
        1 + usize::from(self.is_complex())
    }
}

/// What a test-function slot watches.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Slot {
    /// theta minus this (a strong resonance on a Neimark-Sacker curve).
    Angle(f64),
    /// A remaining multiplier at +1.
    AtPlusOne,
    /// A remaining multiplier at -1.
    AtMinusOne,
    /// Two remaining multipliers with product 1 (a pair on the circle).
    Pair,
    /// The curve's own normal-form coefficient (CPC, GPD).
    Coefficient,
}

/// The parts of a point: the orbit's unknowns (node values with T appended),
/// the null vector's real part, its imaginary part (empty unless complex), h
/// (0 unless a fold) and theta (0 unless complex).
pub struct CurveParts {
    pub orbit: Vec<f64>,
    pub v: Vec<f64>,
    pub v_im: Vec<f64>,
    pub h: f64,
    pub theta: f64,
}

/// A bifurcation of cycles continued in two parameters: the extended system
/// above, as a [`DefiningSystem`] for the ordinary engine.
pub struct CycleCurveSystem<P: BifurcationProblem> {
    kind: CycleCurveKind,
    orbit: RefCell<PeriodicOrbitSystem<P>>,
    /// The parameters in the model's list: the first (bounded) and the second.
    p: usize,
    q: usize,
    n: usize,
    nodes: usize,
    auto_phase: Cell<bool>,
    /// A complex null vector's phase reference (real, imaginary), refreshed
    /// at each accepted point as the orbit's is.
    v_ref: RefCell<Option<(Vec<f64>, Vec<f64>)>>,
}

impl<P: BifurcationProblem> CycleCurveSystem<P> {
    /// A curve of `kind` in parameters `p` (the first, bounded by the
    /// continuation's range) and `q`, the others at `lambda0`, on a uniform
    /// mesh of `nint` intervals of `m` collocation points.
    pub fn new(kind: CycleCurveKind, problem: P, lambda0: &[f64], p: usize, q: usize, nint: usize, m: usize) -> Result<Self, SolveStatus> {
        if p >= lambda0.len() || q >= lambda0.len() || p == q {
            return Err(SolveStatus::fail(
                SolveCode::InvalidInput,
                format!("cycle curve: parameters {p} and {q} must be two different ones of the {}", lambda0.len()),
            ));
        }
        let orbit = PeriodicOrbitSystem::new(problem, lambda0, nint, m)?;
        let (n, nodes) = (orbit.state_dim(), orbit.node_count());
        Ok(Self { kind, orbit: RefCell::new(orbit), p, q, n, nodes, auto_phase: Cell::new(true), v_ref: RefCell::new(None) })
    }

    pub fn kind(&self) -> CycleCurveKind {
        self.kind
    }

    /// The orbit system (mesh, reference, node layout).
    pub fn orbit(&self) -> std::cell::Ref<'_, PeriodicOrbitSystem<P>> {
        self.orbit.borrow()
    }

    /// The orbit system, mutably: to adopt a mesh or a reference before a
    /// run. Not during one.
    pub fn orbit_mut(&self) -> std::cell::RefMut<'_, PeriodicOrbitSystem<P>> {
        self.orbit.borrow_mut()
    }

    pub fn state_dim(&self) -> usize {
        self.n
    }

    /// Unknowns per node: x and the null vector's blocks.
    fn width(&self) -> usize {
        self.n * (1 + self.kind.null_blocks())
    }

    pub fn index_t(&self) -> usize {
        self.width() * self.nodes
    }

    /// h's index (a fold of cycles only).
    pub fn index_h(&self) -> Option<usize> {
        self.kind.has_h().then(|| self.index_t() + 1)
    }

    /// theta's index (a Neimark-Sacker only).
    pub fn index_theta(&self) -> Option<usize> {
        self.kind.is_complex().then(|| self.index_t() + 1)
    }

    pub fn index_p(&self) -> usize {
        self.index_t() + 1 + usize::from(self.kind.has_h()) + usize::from(self.kind.is_complex())
    }

    pub fn index_q(&self) -> usize {
        self.index_p() + 1
    }

    /// Trailing columns: T, h (fold) or theta (NS), lambda_p, lambda_q.
    fn border_cols(&self) -> usize {
        self.index_q() + 1 - self.index_t()
    }

    /// A complex null vector's phase reference (real, imaginary parts), for
    /// a Neimark-Sacker: the last accepted null vector, or the start's.
    pub fn null_reference(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        self.v_ref.borrow().clone()
    }

    /// Re-point the phase references at each accepted point (on by default).
    /// Off holds the residual fixed, as a Jacobian check needs.
    pub fn set_auto_phase(&self, on: bool) {
        self.auto_phase.set(on);
    }

    /// Pack a point from its parts (`orbit` and `v` node-major, n per node),
    /// adopting the orbit as the phase reference, as a start must. For a
    /// Neimark-Sacker use [`pack_complex`](Self::pack_complex). `h` is
    /// ignored for a period doubling.
    pub fn pack(&self, orbit: &[f64], period: f64, v: &[f64], h: f64, value_p: f64, value_q: f64) -> Vec<f64> {
        assert!(!self.kind.is_complex(), "a Neimark-Sacker point is packed with pack_complex");
        self.pack_parts(orbit, period, &[v], h, value_p, value_q)
    }

    /// Pack a Neimark-Sacker point: the null vector v_re + i v_im with
    /// v(1) = exp(i theta) v(0), at parameter values `values` (lambda_p,
    /// lambda_q). The null vector also becomes the reference
    /// that fixes its phase, so that condition holds exactly at the point
    /// packed.
    pub fn pack_complex(&self, orbit: &[f64], period: f64, v_re: &[f64], v_im: &[f64], theta: f64, values: (f64, f64)) -> Vec<f64> {
        assert!(self.kind.is_complex(), "pack_complex is for a Neimark-Sacker");
        let mut x = self.pack_parts(orbit, period, &[v_re, v_im], 0.0, values.0, values.1);
        x[self.index_theta().unwrap()] = theta;
        *self.v_ref.borrow_mut() = Some((v_re.to_vec(), v_im.to_vec()));
        x
    }

    fn pack_parts(&self, orbit: &[f64], period: f64, nulls: &[&[f64]], h: f64, value_p: f64, value_q: f64) -> Vec<f64> {
        let (n, w) = (self.n, self.width());
        let mut x = vec![0.0; self.system_dim()];
        for k in 0..self.nodes {
            x[k * w..k * w + n].copy_from_slice(&orbit[k * n..(k + 1) * n]);
            for (b, v) in nulls.iter().enumerate() {
                x[k * w + (b + 1) * n..k * w + (b + 2) * n].copy_from_slice(&v[k * n..(k + 1) * n]);
            }
        }
        x[self.index_t()] = period;
        if let Some(ih) = self.index_h() {
            x[ih] = h;
        }
        x[self.index_p()] = value_p;
        x[self.index_q()] = value_q;
        let mut inner = orbit[..n * self.nodes].to_vec();
        inner.push(period);
        self.sync_lambda(&x);
        self.orbit.borrow_mut().set_reference(&inner);
        x
    }

    /// The pieces back: (orbit node values with T appended, as the orbit
    /// system's unknowns; v, its real part for a Neimark-Sacker; h, 0 unless
    /// a fold). [`parts`](Self::parts) has everything.
    pub fn unpack(&self, x: &[f64]) -> (Vec<f64>, Vec<f64>, f64) {
        let parts = self.parts(x);
        (parts.orbit, parts.v, parts.h)
    }

    /// Every part of a point.
    pub fn parts(&self, x: &[f64]) -> CurveParts {
        let (n, w) = (self.n, self.width());
        let complex = self.kind.is_complex();
        let mut orbit = vec![0.0; n * self.nodes + 1];
        let mut v = vec![0.0; n * self.nodes];
        let mut v_im = if complex { vec![0.0; n * self.nodes] } else { Vec::new() };
        for k in 0..self.nodes {
            orbit[k * n..(k + 1) * n].copy_from_slice(&x[k * w..k * w + n]);
            v[k * n..(k + 1) * n].copy_from_slice(&x[k * w + n..k * w + 2 * n]);
            if complex {
                v_im[k * n..(k + 1) * n].copy_from_slice(&x[k * w + 2 * n..k * w + 3 * n]);
            }
        }
        orbit[n * self.nodes] = x[self.index_t()];
        CurveParts { orbit, v, v_im, h: self.index_h().map_or(0.0, |i| x[i]), theta: self.index_theta().map_or(0.0, |i| x[i]) }
    }

    /// The test-function slots of this kind of curve, in order (Delphi's,
    /// plus R2 on a period-doubling curve, which MatCont reports: a second
    /// multiplier joining the critical one at -1).
    fn slots(&self) -> Vec<Slot> {
        use std::f64::consts::PI;
        match self.kind {
            CycleCurveKind::FoldCycle => vec![Slot::AtMinusOne, Slot::Pair, Slot::Coefficient],
            CycleCurveKind::PeriodDoubling => vec![Slot::AtPlusOne, Slot::Pair, Slot::AtMinusOne, Slot::Coefficient],
            CycleCurveKind::NeimarkSacker => vec![
                Slot::Angle(0.0),
                Slot::Angle(PI),
                Slot::Angle(2.0 * PI / 3.0),
                Slot::Angle(PI / 2.0),
                Slot::AtPlusOne,
                Slot::AtMinusOne,
                Slot::Pair,
                Slot::Coefficient,
            ],
        }
    }

    /// What each slot reports.
    fn slot_kinds(&self) -> Vec<BifurcationKind> {
        use BifurcationKind as K;
        match self.kind {
            CycleCurveKind::FoldCycle => vec![K::FoldFlip, K::FoldNeimarkSacker, K::CuspCycle],
            CycleCurveKind::PeriodDoubling => vec![K::FoldFlip, K::FlipNeimarkSacker, K::Resonance12, K::GeneralisedFlip],
            CycleCurveKind::NeimarkSacker => vec![
                K::Resonance11,
                K::Resonance12,
                K::Resonance13,
                K::Resonance14,
                K::FoldNeimarkSacker,
                K::FlipNeimarkSacker,
                K::DoubleNeimarkSacker,
                K::Chenciner,
            ],
        }
    }

    /// The Floquet multipliers at x with the trivial one (nearest +1) and the
    /// critical one (nearest +1 again for a fold, nearest -1 for a period
    /// doubling) or pair (nearest exp(+-i theta)) removed: what a second
    /// bifurcation would have to show up in. With the trivial multiplier's
    /// error.
    pub fn remaining_multipliers(&self, x: &[f64]) -> Result<(Vec<Complex>, f64), String> {
        self.sync_lambda(x);
        let parts = self.parts(x);
        let (mult, trivial) = floquet_multipliers(&self.orbit.borrow(), &parts.orbit)?;
        let mut keep = vec![true; mult.len()];
        keep[trivial_index(&mult)] = false;
        let one = cx(1.0, 0.0);
        let (ct, st) = (parts.theta.cos(), parts.theta.sin());
        let wanted = if self.kind.is_complex() { 2 } else { 1 };
        for _ in 0..wanted {
            let distance = |z: Complex| match self.kind {
                CycleCurveKind::FoldCycle => (z - one).modulus(),
                CycleCurveKind::PeriodDoubling => (z + one).modulus(),
                CycleCurveKind::NeimarkSacker => (z - cx(ct, st)).modulus().min((z - cx(ct, -st)).modulus()),
            };
            if let Some(k) = (0..mult.len()).filter(|&k| keep[k]).min_by(|&a, &b| distance(mult[a]).total_cmp(&distance(mult[b]))) {
                keep[k] = false;
            }
        }
        Ok((mult.iter().zip(&keep).filter(|(_, k)| **k).map(|(z, _)| *z).collect(), trivial))
    }

    /// The fold-of-cycles coefficient at a point of a fold-of-cycles curve
    /// ([`fold_cycle_coefficient`], with the curve's own null vector and
    /// phase reference, which it does not move: it runs inside the test
    /// functions, at bisection trials too).
    pub fn fold_cycle_coefficient(&self, x: &[f64]) -> Result<Coefficient, String> {
        if self.kind != CycleCurveKind::FoldCycle {
            return Err("the fold-of-cycles coefficient is defined on a fold-of-cycles curve".to_owned());
        }
        self.sync_lambda(x);
        let parts = self.parts(x);
        fold_cycle_coefficient(&self.orbit.borrow(), &parts.orbit, &parts.v, parts.h)
    }

    /// The period-doubling coefficient at a point of a period-doubling curve.
    pub fn period_doubling_coefficient(&self, x: &[f64]) -> Result<Coefficient, String> {
        if self.kind != CycleCurveKind::PeriodDoubling {
            return Err("the period-doubling coefficient is defined on a period-doubling curve".to_owned());
        }
        self.sync_lambda(x);
        let parts = self.parts(x);
        period_doubling_coefficient(&self.orbit.borrow(), &parts.orbit, &parts.v)
    }

    /// This curve's own coefficient (Delphi's conventions: the fold's a, the
    /// period doubling's c in unit time), for CPC and GPD.
    fn coefficient(&self, x: &[f64]) -> Result<Coefficient, String> {
        match self.kind {
            CycleCurveKind::FoldCycle => self.fold_cycle_coefficient(x),
            CycleCurveKind::PeriodDoubling => self.period_doubling_coefficient(x),
            // Re d, whose sign is the criticality (CH where it vanishes).
            CycleCurveKind::NeimarkSacker => {
                self.sync_lambda(x);
                let parts = self.parts(x);
                let (d, overlap) = neimark_sacker_coefficient(&self.orbit.borrow(), &parts.orbit, &parts.v, &parts.v_im, parts.theta)?;
                Ok(Coefficient { value: d.re, overlap })
            }
        }
    }

    /// Move the orbit system's parameters to x's.
    fn sync_lambda(&self, x: &[f64]) {
        let mut orbit = self.orbit.borrow_mut();
        let mut l = orbit.lambda().to_vec();
        l[self.p] = x[self.index_p()];
        l[self.q] = x[self.index_q()];
        orbit.set_lambda(&l);
    }
}

impl<P: BifurcationProblem> DefiningSystem for CycleCurveSystem<P> {
    fn system_dim(&self) -> usize {
        self.width() * self.nodes + self.border_cols()
    }

    /// The first parameter's index in x (not in the model's list).
    fn active_parameter_index(&self) -> usize {
        self.index_p()
    }

    /// Rows: per collocation point, x's n then each null block's n; then x's
    /// periodicity, the null vector's boundary condition, x's phase, v's phase
    /// (fold) or the complex null vector's phase (NS), the normalisation.
    fn residual(&self, x: &[f64], g: &mut [f64]) {
        self.sync_lambda(x);
        let orbit = self.orbit.borrow();
        let n = self.n;
        let parts = self.parts(x);
        let nulls: Vec<&[f64]> = if self.kind.is_complex() { vec![&parts.v, &parts.v_im] } else { vec![&parts.v] };
        let (inner, h) = (&parts.orbit, parts.h);
        let t_period = inner[n * self.nodes];
        let lambda = orbit.lambda().to_vec();
        let (mut f, mut a) = (vec![0.0; n], Matrix::zeros(n, n));
        let width = self.width();
        let mut row = 0;
        for j in 0..orbit.intervals() {
            for c in 0..orbit.collocation_points() {
                let (xv, dx) = orbit.state_at(inner, j, c);
                orbit.problem().residual(&xv, &lambda, &mut f);
                orbit.problem().jacobian(&xv, &lambda, &mut a);
                for i in 0..n {
                    g[row + i] = dx[i] - t_period * f[i];
                }
                for (b, v) in nulls.iter().enumerate() {
                    // f_x is real, so the real and imaginary parts obey the
                    // same equation and mix only at the boundary.
                    let (vv, dv) = orbit.state_at(v, j, c);
                    for i in 0..n {
                        let av: f64 = (0..n).map(|k| a[(i, k)] * vv[k]).sum();
                        g[row + (b + 1) * n + i] = dv[i] - t_period * av - h * f[i];
                    }
                }
                row += width;
            }
        }
        let last = (self.nodes - 1) * n;
        for i in 0..n {
            g[row + i] = inner[last + i] - inner[i];
        }
        row += n;
        // The one row that differs between the three: the null vector returns
        // multiplied by the critical multiplier, +1, -1 or exp(i theta).
        match self.kind {
            CycleCurveKind::FoldCycle | CycleCurveKind::PeriodDoubling => {
                let sign = if self.kind == CycleCurveKind::FoldCycle { 1.0 } else { -1.0 };
                for i in 0..n {
                    g[row + i] = parts.v[last + i] - sign * parts.v[i];
                }
                row += n;
            }
            CycleCurveKind::NeimarkSacker => {
                let (ct, st) = (parts.theta.cos(), parts.theta.sin());
                for i in 0..n {
                    g[row + i] = parts.v[last + i] - (ct * parts.v[i] - st * parts.v_im[i]);
                    g[row + n + i] = parts.v_im[last + i] - (st * parts.v[i] + ct * parts.v_im[i]);
                }
                row += 2 * n;
            }
        }
        g[row] = orbit.phase_integral(inner);
        row += 1;
        match self.kind {
            // A periodic v inherits the orbit's translation freedom (v + eps x'
            // solves the same equations): this, the phase condition
            // differentiated, removes it. An antiperiodic v has none.
            CycleCurveKind::FoldCycle => {
                g[row] = orbit.phase_integral(&parts.v);
                row += 1;
            }
            CycleCurveKind::PeriodDoubling => {}
            // exp(i phi) v solves the same problem for any phi, and the
            // normalisation fixes only the modulus: drive the imaginary part
            // of <v, v_ref> to zero, which pins the rotation and nothing else.
            CycleCurveKind::NeimarkSacker => {
                g[row] = match &*self.v_ref.borrow() {
                    Some((re, im)) => orbit.integral_inner(&parts.v_im, re) - orbit.integral_inner(&parts.v, im),
                    None => 0.0,
                };
                row += 1;
            }
        }
        // Without this the null block is homogeneous and v = 0 solves it.
        let mut norm = orbit.integral_inner(&parts.v, &parts.v) + h * h - 1.0;
        if self.kind.is_complex() {
            norm += orbit.integral_inner(&parts.v_im, &parts.v_im);
        }
        g[row] = norm;
    }

    fn jacobian(&self, x: &[f64], dg: &mut Matrix) {
        self.sync_lambda(x);
        let orbit = self.orbit.borrow();
        let problem = orbit.problem();
        let (n, w) = (self.n, self.width());
        let dim = self.system_dim();
        dg.resize_zeroed(dim - 1, dim);
        dg.fill(0.0);
        let parts = self.parts(x);
        let nulls: Vec<&[f64]> = if self.kind.is_complex() { vec![&parts.v, &parts.v_im] } else { vec![&parts.v] };
        let (inner, h) = (&parts.orbit, parts.h);
        let t_period = inner[n * self.nodes];
        let lambda = orbit.lambda().to_vec();
        let (ct, ch, cp, cq) = (self.index_t(), self.index_h(), self.index_p(), self.index_q());
        let (mut f, mut fp, mut fq) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let (mut a, mut dav, mut ap, mut aq) = (Matrix::zeros(n, n), Matrix::zeros(n, n), Matrix::zeros(n, n), Matrix::zeros(n, n));
        let mut row = 0;
        for j in 0..orbit.intervals() {
            for c in 0..orbit.collocation_points() {
                let (lv, ld, _) = orbit.coll_coeffs(j, c);
                let (xv, _) = orbit.state_at(inner, j, c);
                problem.residual(&xv, &lambda, &mut f);
                problem.jacobian(&xv, &lambda, &mut a);
                problem.parameter_derivative(&xv, &lambda, self.p, &mut fp);
                problem.parameter_derivative(&xv, &lambda, self.q, &mut fq);
                problem.jacobian_parameter_derivative(&xv, &lambda, self.p, &mut ap);
                problem.jacobian_parameter_derivative(&xv, &lambda, self.q, &mut aq);
                // x rows: d/dx of x' - T f(x).
                for i in 0..n {
                    for (k, (&l, &d)) in lv.iter().zip(&ld).enumerate() {
                        let col = orbit.node_of(j, k) * w;
                        dg[(row + i, col + i)] += d;
                        for p in 0..n {
                            dg[(row + i, col + p)] -= t_period * a[(i, p)] * l;
                        }
                    }
                    dg[(row + i, ct)] = -f[i];
                    dg[(row + i, cp)] = -t_period * fp[i];
                    dg[(row + i, cq)] = -t_period * fq[i];
                }
                // Each null block's rows: d/dv of v' - T f_x v, and d/dx of
                // -T f_x(x) v - h f(x).
                for (b, v) in nulls.iter().enumerate() {
                    let (vv, _) = orbit.state_at(v, j, c);
                    problem.jacobian_directional_derivative(&xv, &lambda, &vv, &mut dav);
                    let (rv, off) = (row + (b + 1) * n, (b + 1) * n);
                    for i in 0..n {
                        for (k, (&l, &d)) in lv.iter().zip(&ld).enumerate() {
                            let col = orbit.node_of(j, k) * w;
                            dg[(rv + i, col + off + i)] += d;
                            for p in 0..n {
                                dg[(rv + i, col + off + p)] -= t_period * a[(i, p)] * l;
                                dg[(rv + i, col + p)] -= (t_period * dav[(i, p)] + h * a[(i, p)]) * l;
                            }
                        }
                        let av: f64 = (0..n).map(|k| a[(i, k)] * vv[k]).sum();
                        let apv: f64 = (0..n).map(|k| ap[(i, k)] * vv[k]).sum();
                        let aqv: f64 = (0..n).map(|k| aq[(i, k)] * vv[k]).sum();
                        dg[(rv + i, ct)] = -av;
                        if let Some(ch) = ch {
                            dg[(rv + i, ch)] = -f[i];
                        }
                        dg[(rv + i, cp)] = -t_period * apv - h * fp[i];
                        dg[(rv + i, cq)] = -t_period * aqv - h * fq[i];
                    }
                }
                row += w;
            }
        }
        // Boundary conditions: x(1) = x(0), then the null vector's.
        let last = (self.nodes - 1) * w;
        for i in 0..n {
            dg[(row + i, last + i)] += 1.0;
            dg[(row + i, i)] -= 1.0;
        }
        row += n;
        match self.kind {
            CycleCurveKind::FoldCycle | CycleCurveKind::PeriodDoubling => {
                let sign = if self.kind == CycleCurveKind::FoldCycle { 1.0 } else { -1.0 };
                for i in 0..n {
                    dg[(row + i, last + n + i)] += 1.0;
                    dg[(row + i, n + i)] -= sign;
                }
                row += n;
            }
            CycleCurveKind::NeimarkSacker => {
                let (cs, sn) = (parts.theta.cos(), parts.theta.sin());
                let cth = self.index_theta().unwrap();
                let (re0, im0) = (&parts.v[..n], &parts.v_im[..n]);
                for i in 0..n {
                    // v_re(1) - (cos v_re(0) - sin v_im(0))
                    dg[(row + i, last + n + i)] += 1.0;
                    dg[(row + i, n + i)] -= cs;
                    dg[(row + i, 2 * n + i)] += sn;
                    dg[(row + i, cth)] = sn * re0[i] + cs * im0[i];
                    // v_im(1) - (sin v_re(0) + cos v_im(0))
                    dg[(row + n + i, last + 2 * n + i)] += 1.0;
                    dg[(row + n + i, n + i)] -= sn;
                    dg[(row + n + i, 2 * n + i)] -= cs;
                    dg[(row + n + i, cth)] = -(cs * re0[i] - sn * im0[i]);
                }
                row += 2 * n;
            }
        }
        // The phase rows (linear) and the normalisation (quadratic).
        let phase_x = row;
        let second = (self.kind != CycleCurveKind::PeriodDoubling).then_some(row + 1);
        let norm = row + 1 + usize::from(second.is_some());
        let v_ref = self.v_ref.borrow();
        for j in 0..orbit.intervals() {
            for c in 0..orbit.collocation_points() {
                let (lv, _, wq) = orbit.coll_coeffs(j, c);
                let reference = orbit.reference_at(j, c);
                let (vv, _) = orbit.state_at(&parts.v, j, c);
                let vim = self.kind.is_complex().then(|| orbit.state_at(&parts.v_im, j, c).0);
                let refs = v_ref.as_ref().filter(|_| self.kind.is_complex()).map(|(re, im)| (orbit.state_at(re, j, c).0, orbit.state_at(im, j, c).0));
                for (k, &l) in lv.iter().enumerate() {
                    let col = orbit.node_of(j, k) * w;
                    for i in 0..n {
                        if let Some(r) = &reference {
                            dg[(phase_x, col + i)] += wq * l * r[i];
                            if self.kind == CycleCurveKind::FoldCycle {
                                dg[(row + 1, col + n + i)] += wq * l * r[i];
                            }
                        }
                        if let (Some(s), Some((rre, rim))) = (second, &refs) {
                            // d/dv of int <v_im, ref_re> - <v_re, ref_im>.
                            dg[(s, col + n + i)] -= wq * l * rim[i];
                            dg[(s, col + 2 * n + i)] += wq * l * rre[i];
                        }
                        dg[(norm, col + n + i)] += 2.0 * wq * l * vv[i];
                        if let Some(vi) = &vim {
                            dg[(norm, col + 2 * n + i)] += 2.0 * wq * l * vi[i];
                        }
                    }
                }
            }
        }
        if let Some(ch) = ch {
            dg[(norm, ch)] = 2.0 * h;
        }
    }

    fn test_function_count(&self) -> usize {
        self.slots().len()
    }

    /// The strong resonances are the angle itself (an unknown, solved for);
    /// the collisions are products over the multipliers left once the trivial
    /// one and the critical one (or pair) are removed: leaving the critical
    /// one in would make its own collision vanish all along the curve, and an
    /// identically zero test function hangs the engine. A poorly resolved
    /// orbit (trivial multiplier off by more than 1e-4) leaves them at zero,
    /// the safe direction: no crossing is reported. Must not move the phase
    /// references: this runs at every bisection trial too.
    fn test_functions(&self, x: &[f64], _tau: &[f64], psi: &mut [f64]) {
        psi.iter_mut().for_each(|v| *v = 0.0);
        let theta = self.index_theta().map_or(0.0, |i| x[i]);
        let rest = match self.remaining_multipliers(x) {
            Ok((rest, trivial)) if trivial <= TRIVIAL_MULTIPLIER_TOL => Some(rest),
            _ => None,
        };
        let one = cx(1.0, 0.0);
        let product = |f: &dyn Fn(Complex) -> Complex, rest: &[Complex]| {
            if rest.is_empty() {
                return 0.0;
            }
            signed_geometric_mean(rest.iter().fold(one, |p, z| p * f(*z)), rest.len())
        };
        for (i, slot) in self.slots().iter().enumerate() {
            psi[i] = match slot {
                Slot::Angle(target) => theta - target,
                // Delphi's convention for the fold (no pole where h = 0, as
                // b = -a/h has); failing to compute leaves 0, no crossing.
                Slot::Coefficient => self.coefficient(x).map_or(0.0, |c| c.value),
                Slot::AtPlusOne => rest.as_deref().map_or(0.0, |r| product(&|z| z - one, r)),
                Slot::AtMinusOne => rest.as_deref().map_or(0.0, |r| product(&|z| z + one, r)),
                Slot::Pair => rest.as_deref().map_or(0.0, |r| {
                    if r.len() < 2 {
                        return 0.0;
                    }
                    let (mut p, mut k) = (one, 0);
                    for a in 0..r.len() {
                        for b in a + 1..r.len() {
                            p *= r[a] * r[b] - one;
                            k += 1;
                        }
                    }
                    signed_geometric_mean(p, k)
                }),
            };
        }
    }

    fn test_function_kind(&self, i: usize) -> BifurcationKind {
        self.slot_kinds().get(i).copied().unwrap_or(BifurcationKind::None)
    }

    fn process_singularity(&self, i: usize, x: &[f64], _tau: &[f64]) -> Result<BifurcationInfo, String> {
        let (slots, kinds) = (self.slots(), self.slot_kinds());
        let (slot, kind) = match (slots.get(i), kinds.get(i)) {
            (Some(s), Some(k)) => (*s, *k),
            _ => return Err(format!("unknown test function index {i}")),
        };
        let mut info = BifurcationInfo { point: self.decode(x), kind, ..Default::default() };
        info.normal_form.set("period", x[self.index_t()]);
        let name = kind.abbreviation();
        // A resonance needs no confirming from the spectrum: the angle is an
        // unknown, solved for, and its reaching the value IS the event.
        if let Slot::Angle(_) = slot {
            let theta = x[self.index_theta().unwrap()];
            info.confidence = Confidence::Coefficient;
            info.normal_form.set("theta", theta);
            info.detail = format!("{name}: the Neimark-Sacker angle reaches {theta:.10}, where the orbit and the torus born from it are in resonance");
            match kind {
                BifurcationKind::Resonance11 => info.detail.push_str(". The critical pair collides at +1 here, so the Neimark-Sacker system is degenerate and the curve beyond this point means nothing"),
                BifurcationKind::Resonance12 => info.detail.push_str(". The critical pair collides at -1 here, which is a period doubling: the curve should be continued as one beyond this point"),
                _ => {}
            }
            return Ok(info);
        }
        // The coefficient IS the event, so it needs no spectrum; but a sign
        // change through a POLE (the adjoint losing its overlap with the null
        // vector, as at a 1:2 resonance) is not a zero.
        if slot == Slot::Coefficient {
            let coef = self.coefficient(x).map_err(|e| format!("the coefficient could not be computed at the located point: {e}"))?;
            if coef.overlap < COEFFICIENT_OVERLAP_TOL {
                return Err(format!("{name}: the coefficient changed sign through a pole, not a zero (the adjoint overlaps the null vector by {:.3e}): a degeneracy such as a resonance, not a {name}", coef.overlap));
            }
            info.confidence = Confidence::Coefficient;
            info.classification = Classification::Degenerate;
            let parts = self.parts(x);
            if self.kind == CycleCurveKind::NeimarkSacker {
                // At theta = 0 or pi the h20 operator is singular (a strong
                // resonance, reported as R1 or R2): Re d passes through a pole.
                let theta = x[self.index_theta().unwrap()];
                if theta.sin().abs() < 1e-3 {
                    return Err(format!("CH: the coefficient changed sign at the strong resonance theta = {theta:.6} (its h20 operator is singular there), not at a zero"));
                }
                info.normal_form.set("d", coef.value);
                info.normal_form.set("theta", theta);
                info.detail = format!("Chenciner point: the real part of the Neimark-Sacker coefficient passes through zero ({:.3e} here), so the Neimark-Sacker changes between super- and subcritical", coef.value);
                return Ok(info);
            }
            if self.kind == CycleCurveKind::FoldCycle {
                info.normal_form.set("a", coef.value);
                if parts.h.abs() > 1e-8 {
                    info.normal_form.set("b", -coef.value / parts.h);
                }
                info.detail = format!("cusp of cycles: the fold-of-cycles coefficient passes through zero ({:.3e} here), so two folds of cycles meet", coef.value);
            } else {
                let t = x[self.index_t()];
                info.normal_form.set("c", coef.value / (t * t));
                info.detail = format!("generalised period doubling: the period-doubling coefficient passes through zero ({:.3e} here), so the period doubling changes between super- and subcritical and a fold of the doubled cycles emerges", coef.value);
            }
            return Ok(info);
        }
        let (rest, trivial) = self.remaining_multipliers(x).map_err(|e| format!("the multipliers could not be computed here: {e}"))?;
        if trivial > TRIVIAL_MULTIPLIER_TOL {
            return Err(format!("the trivial multiplier is off by {trivial:.3e}, so the orbit is too poorly resolved to classify anything read off the others"));
        }
        // A sign change is necessary, not sufficient: a multiplier must be
        // where the test function says. A pair must be COMPLEX and on the unit
        // circle: a real pair mu, 1/mu zeroes the same product (the cycle
        // analogue of a neutral saddle).
        let one = cx(1.0, 0.0);
        let (nearest, what) = match slot {
            Slot::AtPlusOne => (rest.iter().map(|z| (*z - one).modulus()).fold(f64::INFINITY, f64::min), "a second multiplier at +1"),
            Slot::AtMinusOne => (rest.iter().map(|z| (*z + one).modulus()).fold(f64::INFINITY, f64::min), "a second multiplier at -1"),
            Slot::Pair => {
                let on_circle: Vec<f64> = rest.iter().filter(|z| z.im.abs() > 1e-6).map(|z| (z.modulus() - 1.0).abs()).collect();
                if on_circle.iter().filter(|d| **d < MULTIPLIER_CONFIRM_TOL).count() < 2 {
                    return Err(format!("{name}: the test function changed sign but no complex pair of the remaining multipliers is on the unit circle; a real pair mu, 1/mu does this too and is not a bifurcation"));
                }
                (on_circle.iter().copied().fold(f64::INFINITY, f64::min), "a complex pair on the unit circle")
            }
            Slot::Angle(_) | Slot::Coefficient => unreachable!(),
        };
        if nearest > MULTIPLIER_CONFIRM_TOL {
            return Err(format!("{name}: the test function changed sign but the nearest remaining multiplier is {nearest:.3e} from where it would have to be, so this is not one"));
        }
        info.confidence = Confidence::Spectrum;
        info.normal_form.set("trivialMultiplierError", trivial);
        info.normal_form.set("multiplierDistance", nearest);
        if let Some(it) = self.index_theta() {
            info.normal_form.set("theta", x[it]);
        }
        info.detail = format!("{name}: {what} to {nearest:.3e} while the critical {} is already there", if self.kind.is_complex() { "pair" } else { "multiplier" });
        Ok(info)
    }

    /// The orbit as a cycle branch reports it (u at t = 0, the range of each
    /// state, the period), with both parameters in `lambda`.
    fn decode(&self, x: &[f64]) -> CurvePoint {
        self.sync_lambda(x);
        let (n, w) = (self.n, self.width());
        let mut pt = CurvePoint { u: x[..n].to_vec(), lambda: self.orbit.borrow().lambda().to_vec(), period: x[self.index_t()], ..Default::default() };
        pt.u_min = vec![f64::INFINITY; n];
        pt.u_max = vec![f64::NEG_INFINITY; n];
        for k in 0..self.nodes {
            for i in 0..n {
                pt.u_min[i] = pt.u_min[i].min(x[k * w + i]);
                pt.u_max[i] = pt.u_max[i].max(x[k * w + i]);
            }
        }
        pt
    }

    /// An orbit of dimension 2n or 3n (x and the null blocks per node) with
    /// the border columns.
    fn block_shape(&self) -> Option<BlockShape> {
        let orbit = self.orbit.borrow();
        Some(BlockShape { state_dim: self.width(), intervals: orbit.intervals(), coll_points: orbit.collocation_points(), border_cols: self.border_cols() })
    }

    /// The phase references follow the curve, as on a cycle branch: the
    /// orbit's, and a complex null vector's (it must stay close to the current
    /// vector or its condition stops being a mild one).
    fn point_accepted(&self, x: &[f64]) {
        if self.auto_phase.get() {
            let parts = self.parts(x);
            self.orbit.borrow_mut().set_reference(&parts.orbit);
            if self.kind.is_complex() {
                *self.v_ref.borrow_mut() = Some((parts.v, parts.v_im));
            }
        }
    }
}

/// Start a curve of `kind` in parameters (`p`, `q`) at a bifurcation of that
/// kind located on a cycle branch continued in `p` (`at.raw_x`: node values,
/// T, lambda_p, on the mesh `at.mesh`; `at.lambda`: every parameter). `m`
/// must be the branch's collocation points. No re-solve: the located point
/// already satisfies the orbit system, and at a fold that system is singular
/// by definition (Delphi's bug was to re-solve there). The null vector is the
/// smallest singular vector (its singular value is returned third: near zero
/// at a genuine bifurcation) of
///
/// - a fold of cycles: the orbit Jacobian in (x, T), whose null vector is
///   (v, h);
/// - a period doubling: the same collocation rows in x alone, with the
///   antiperiodic boundary condition v(1) + v(0) = 0 and no phase row;
/// - a Neimark-Sacker: theta FIRST, from the multipliers (the pair nearest
///   the unit circle with a nonzero imaginary part, the one with positive
///   imaginary part), because it appears in the matrix whose null space is
///   wanted: the collocation rows for v_re and v_im, with the boundary
///   condition v(1) = exp(i theta) v(0) split into real and imaginary parts.
///   That null space is two-dimensional (v and i v), and any vector in it
///   will do;
///
/// scaled to int |v|^2 + h^2 = 1.
pub fn start_cycle_curve<P: BifurcationProblem>(
    kind: CycleCurveKind,
    problem: P,
    at: &CurvePoint,
    p: usize,
    q: usize,
    m: usize,
) -> Result<(CycleCurveSystem<P>, Vec<f64>, f64), SolveStatus> {
    let n = problem.state_dim();
    let what = kind.as_str();
    if at.mesh.len() < 2 {
        return Err(SolveStatus::fail(SolveCode::InvalidInput, format!("{what} curve: the located point carries no mesh (it must come from a cycle branch)")));
    }
    let nint = at.mesh.len() - 1;
    let curve = CycleCurveSystem::new(kind, problem, &at.lambda, p, q, nint, m)?;
    curve.orbit_mut().adopt_mesh(&at.mesh);
    let nodes = curve.orbit().node_count();
    let nv = n * nodes;
    if at.raw_x.len() != nv + 2 {
        return Err(SolveStatus::fail(
            SolveCode::InvalidInput,
            format!("{what} curve: the located point has {} unknowns, a cycle branch on this mesh has {}", at.raw_x.len(), nv + 2),
        ));
    }
    let inner = &at.raw_x[..nv + 1];
    curve.orbit_mut().set_reference(inner);
    let seed = seed_null_vector(kind, &curve.orbit(), inner).map_err(|e| SolveStatus::fail(e.code, format!("{what} curve: {}", e.detail)))?;
    let NullSeed { v, v_im, h, theta, sigma } = seed;
    let x0 = if kind.is_complex() {
        curve.pack_complex(&inner[..nv], inner[nv], &v, &v_im, theta, (at.lambda[p], at.lambda[q]))
    } else {
        curve.pack(&inner[..nv], inner[nv], &v, h, at.lambda[p], at.lambda[q])
    };
    Ok((curve, x0, sigma))
}

/// A null vector seeded at a located bifurcation (see [`start_cycle_curve`]).
pub(crate) struct NullSeed {
    pub v: Vec<f64>,
    pub v_im: Vec<f64>,
    pub h: f64,
    pub theta: f64,
    /// The smallest singular value: near zero at a genuine bifurcation.
    pub sigma: f64,
}

/// The null vector of `kind`'s operator at the orbit `inner` (whose phase
/// reference `orbit` must already hold), scaled to int |v|^2 + h^2 = 1.
pub(crate) fn seed_null_vector<P: BifurcationProblem>(kind: CycleCurveKind, orbit: &PeriodicOrbitSystem<P>, inner: &[f64]) -> Result<NullSeed, SolveStatus> {
    let n = orbit.state_dim();
    let nv = n * orbit.node_count();
    let mut jac = Matrix::zeros(nv + 1, nv + 1);
    orbit.jacobian(inner, &mut jac);
    let ncoll = nv - n;
    let mut theta = 0.0;
    let (null, sigma) = match kind {
        CycleCurveKind::FoldCycle => null_vector(&jac)?,
        CycleCurveKind::NeimarkSacker => {
            let (mult, _) = floquet_multipliers(orbit, inner).map_err(|e| SolveStatus::fail(SolveCode::NotConverged, e))?;
            let pair = mult
                .iter()
                .filter(|z| z.im > 1e-6)
                .min_by(|a, b| (a.modulus() - 1.0).abs().total_cmp(&(b.modulus() - 1.0).abs()))
                .ok_or_else(|| SolveStatus::fail(SolveCode::InvalidInput, "no complex pair of multipliers at the located point"))?;
            theta = pair.im.atan2(pair.re);
            let (cs, sn) = (theta.cos(), theta.sin());
            let mut a = Matrix::zeros(2 * nv, 2 * nv);
            for r in 0..ncoll {
                for c in 0..nv {
                    a[(r, c)] = jac[(r, c)];
                    a[(ncoll + r, nv + c)] = jac[(r, c)];
                }
            }
            let (br, bi) = (2 * ncoll, 2 * ncoll + n);
            for i in 0..n {
                // v_re(1) - (cos v_re(0) - sin v_im(0)) = 0
                a[(br + i, nv - n + i)] = 1.0;
                a[(br + i, i)] -= cs;
                a[(br + i, nv + i)] += sn;
                // v_im(1) - (sin v_re(0) + cos v_im(0)) = 0
                a[(bi + i, 2 * nv - n + i)] = 1.0;
                a[(bi + i, i)] -= sn;
                a[(bi + i, nv + i)] -= cs;
            }
            null_vector(&a)?
        }
        CycleCurveKind::PeriodDoubling => {
            // The collocation rows' x columns, then v(1) + v(0) = 0.
            let mut a = Matrix::zeros(nv, nv);
            for r in 0..ncoll {
                for c in 0..nv {
                    a[(r, c)] = jac[(r, c)];
                }
            }
            for i in 0..n {
                a[(ncoll + i, nv - n + i)] = 1.0;
                a[(ncoll + i, i)] += 1.0;
            }
            null_vector(&a)?
        }
    };
    let mut v = null[..nv].to_vec();
    let mut v_im = if kind.is_complex() { null[nv..2 * nv].to_vec() } else { Vec::new() };
    let mut h = if kind.has_h() { null[nv] } else { 0.0 };
    let im_norm = if kind.is_complex() { orbit.integral_inner(&v_im, &v_im) } else { 0.0 };
    let norm = (orbit.integral_inner(&v, &v) + im_norm + h * h).sqrt();
    if norm == 0.0 {
        return Err(SolveStatus::fail(SolveCode::NotConverged, "the null vector came back zero"));
    }
    v.iter_mut().chain(v_im.iter_mut()).for_each(|e| *e /= norm);
    h /= norm;
    Ok(NullSeed { v, v_im, h, theta, sigma })
}

// ---- Normal-form coefficients (step 5) ----------------------------------------

/// A coefficient with the overlap of the adjoint with the null vector it
/// was normalised by, |<w, v>| / (|w| |v|) with both laid out as residuals:
/// near zero at a degeneracy (R2, where a period doubling's critical
/// multiplier becomes double), where the coefficient goes through a POLE,
/// not a zero, and a sign change of it is not a GPD or a CPC.
#[derive(Clone, Copy, Debug)]
pub struct Coefficient {
    pub value: f64,
    pub overlap: f64,
}

/// The left null vector w of a (nearly) singular square `a` whose right null
/// vector `v` is known, by ONE dense LU of the bordered matrix
/// M = [a q; v^T 0] and a transposed solve M^T (w, s) = (0, 1), instead of an
/// SVD (124 ms against a few at 486 unknowns, M7 step 6). M is nonsingular
/// when <w, q> != 0, and q is the coefficient's own denominator vector, so it
/// fails exactly where the coefficient is undefined. Since a^T w = -s v and
/// v spans the kernel, s vanishes to the singularity's accuracy. Returned
/// with unit length (the coefficients pair w twice, so its scale and sign
/// cancel).
fn left_null_vector(a: &Matrix, v: &[f64], q: &[f64]) -> Result<Vec<f64>, String> {
    let n = a.rows();
    let mut m = Matrix::zeros(n + 1, n + 1);
    for j in 0..n {
        m.col_slice_mut(j)[..n].copy_from_slice(a.col_slice(j));
        m[(n, j)] = v[j];
    }
    m.col_slice_mut(n)[..n].copy_from_slice(q);
    let mut e = vec![0.0; n + 1];
    e[n] = 1.0;
    let y = Lu::new(&m).and_then(|lu| lu.solve_transpose(&e)).map_err(|e| format!("the left null vector could not be computed: {}", e.detail))?;
    let mut w = y[..n].to_vec();
    let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return Err("the left null vector came back zero".to_owned());
    }
    w.iter_mut().for_each(|x| *x /= norm);
    Ok(w)
}

/// v at the collocation points, laid out as a residual (zero in the rows
/// that are not collocation rows): the vector a left null vector is paired
/// with, so that the quadrature weights it carries cancel.
fn residual_layout<P: BifurcationProblem>(orbit: &PeriodicOrbitSystem<P>, v: &[f64], len: usize) -> Vec<f64> {
    let n = orbit.state_dim();
    let mut q = vec![0.0; len];
    let mut row = 0;
    for j in 0..orbit.intervals() {
        for c in 0..orbit.collocation_points() {
            let (vv, _) = orbit.state_at(v, j, c);
            q[row..row + n].copy_from_slice(&vv);
            row += n;
        }
    }
    q
}

/// The fold-of-cycles coefficient at an orbit `inner` (node values and T, on
/// `orbit`'s mesh, at its parameters, against its phase reference) whose
/// boundary value problem has the null vector (v, h):
///
/// ```text
/// a = (1/2) <w, -T B(v,v) - 2 h f_x v> / <w, v>
/// ```
///
/// with w the LEFT null vector of the orbit Jacobian, and both vectors laid
/// out as residuals (collocation rows; zero elsewhere). w indexes residual
/// rows and carries the quadrature weights, so pairing it with a residual-
/// shaped v cancels them: pairing it with node values instead made Delphi's
/// first version proportional to NInt^2 (right sign, clean convergence,
/// wrong). B(v,v) is `jacobian_directional_derivative` along v applied to v.
/// Delphi's convention: (v, h) as given (on a curve, int |v|^2 + h^2 = 1);
/// the sign follows v's orientation.
pub fn fold_cycle_coefficient<P: BifurcationProblem>(orbit: &PeriodicOrbitSystem<P>, inner: &[f64], v: &[f64], h: f64) -> Result<Coefficient, String> {
    let n = orbit.state_dim();
    let nv = n * orbit.node_count();
    let mut jac = Matrix::zeros(nv + 1, nv + 1);
    orbit.jacobian(inner, &mut jac);
    let mut vh = v.to_vec();
    vh.push(h);
    let w = left_null_vector(&jac, &vh, &residual_layout(orbit, v, nv + 1))?;
    let t_period = inner[nv];
    let lambda = orbit.lambda().to_vec();
    let problem = orbit.problem();
    let (mut a, mut dav) = (Matrix::zeros(n, n), Matrix::zeros(n, n));
    let (mut num, mut den, mut vv2, mut ww2, mut row) = (0.0, 0.0, 0.0, 0.0, 0);
    for j in 0..orbit.intervals() {
        for c in 0..orbit.collocation_points() {
            let (xv, _) = orbit.state_at(inner, j, c);
            let (vv, _) = orbit.state_at(v, j, c);
            problem.jacobian(&xv, &lambda, &mut a);
            problem.jacobian_directional_derivative(&xv, &lambda, &vv, &mut dav);
            for i in 0..n {
                let bvv: f64 = (0..n).map(|k| dav[(i, k)] * vv[k]).sum();
                let av: f64 = (0..n).map(|k| a[(i, k)] * vv[k]).sum();
                num += w[row] * (-t_period * bvv - 2.0 * h * av);
                den += w[row] * vv[i];
                vv2 += vv[i] * vv[i];
                ww2 += w[row] * w[row];
                row += 1;
            }
        }
    }
    if den.abs() < 1e-12 {
        return Err(format!("the adjoint is nearly orthogonal to the null vector ({den:.3e}), so the fold is degenerate and its coefficient is not defined"));
    }
    Ok(Coefficient { value: 0.5 * num / den, overlap: den.abs() / (vv2 * ww2).sqrt() })
}

/// The period-doubling coefficient at an orbit with the antiperiodic null
/// vector v. Expanding the doubled orbit y = x + e v + e^2 h2 + e^3 h3 with
/// period T + e^2 T2 (even in e: a period doubling has a Z2 symmetry):
///
/// ```text
/// e^2:  h2' - T f_x h2 = (T/2) B(v,v) + T2 f       h2 periodic
/// e^3:  h3' - T f_x h3 = T B(v,h2) + (T/6) C(v,v,v) + T2 f_x v   antiperiodic
/// ```
///
/// The second is the ORBIT Jacobian (its T column is -f and its phase row
/// pins the translation), nonsingular at a period doubling: one solve gives
/// h2 and T2. The coefficient is the obstruction to the third, whose
/// antiperiodic operator is singular: c = <w, rhs3> / <w, v> with w its left
/// null vector, pairing as for the fold. Delphi's derivation and convention.
pub fn period_doubling_coefficient<P: BifurcationProblem>(orbit: &PeriodicOrbitSystem<P>, inner: &[f64], v: &[f64]) -> Result<Coefficient, String> {
    let n = orbit.state_dim();
    let nv = n * orbit.node_count();
    let ncoll = nv - n;
    let mut jac = Matrix::zeros(nv + 1, nv + 1);
    orbit.jacobian(inner, &mut jac);
    let mut anti = Matrix::zeros(nv, nv);
    for r in 0..ncoll {
        for c in 0..nv {
            anti[(r, c)] = jac[(r, c)];
        }
    }
    for i in 0..n {
        anti[(ncoll + i, nv - n + i)] = 1.0;
        anti[(ncoll + i, i)] += 1.0;
    }
    let w = left_null_vector(&anti, v, &residual_layout(orbit, v, nv)).map_err(|e| format!("the antiperiodic adjoint: {e}"))?;
    let t_period = inner[nv];
    let lambda = orbit.lambda().to_vec();
    let problem = orbit.problem();
    let fd = FdDirectional::new(problem);
    let mut dav = Matrix::zeros(n, n);
    // h2 and T2 from the orbit Jacobian.
    let mut rhs = vec![0.0; nv + 1];
    let mut row = 0;
    for j in 0..orbit.intervals() {
        for c in 0..orbit.collocation_points() {
            let (xv, _) = orbit.state_at(inner, j, c);
            let (vv, _) = orbit.state_at(v, j, c);
            problem.jacobian_directional_derivative(&xv, &lambda, &vv, &mut dav);
            for i in 0..n {
                rhs[row] = 0.5 * t_period * (0..n).map(|k| dav[(i, k)] * vv[k]).sum::<f64>();
                row += 1;
            }
        }
    }
    let sol = Lu::new(&jac).and_then(|lu| lu.solve(&rhs)).map_err(|e| format!("the second-order solve failed: {}", e.detail))?;
    let (h2, t2) = (&sol[..nv], sol[nv]);
    let mut a = Matrix::zeros(n, n);
    let (mut num, mut den, mut vv2, mut ww2, mut row) = (0.0, 0.0, 0.0, 0.0, 0);
    for j in 0..orbit.intervals() {
        for c in 0..orbit.collocation_points() {
            let (xv, _) = orbit.state_at(inner, j, c);
            let (vv, _) = orbit.state_at(v, j, c);
            let (h2v, _) = orbit.state_at(h2, j, c);
            problem.jacobian(&xv, &lambda, &mut a);
            problem.jacobian_directional_derivative(&xv, &lambda, &vv, &mut dav);
            let cvvv = fd.d3(&xv, &lambda, &vv);
            for i in 0..n {
                let bvh: f64 = (0..n).map(|k| dav[(i, k)] * h2v[k]).sum();
                let av: f64 = (0..n).map(|k| a[(i, k)] * vv[k]).sum();
                num += w[row] * (t_period * bvh + t_period / 6.0 * cvvv[i] + t2 * av);
                den += w[row] * vv[i];
                vv2 += vv[i] * vv[i];
                ww2 += w[row] * w[row];
                row += 1;
            }
        }
    }
    if den.abs() < 1e-12 {
        return Err(format!("the antiperiodic adjoint is nearly orthogonal to the null vector ({den:.3e}), so the period doubling is degenerate and its coefficient is not defined"));
    }
    Ok(Coefficient { value: num / den, overlap: den.abs() / (vv2 * ww2).sqrt() })
}

/// The fold-of-cycles normal-form coefficient b in Kuznetsov's convention
/// (Kuznetsov, Govaerts, Doedel, Dhooge 2005; MatCont's): the critical normal
/// form d xi/dt = b xi^2 in physical time, with the generalised eigenfunction
/// v' - f_x v = f (that is, our null vector scaled to h = T). From ours,
/// b = -a / h, which is free of v's orientation and scale. Pinned against
/// MatCont's printed values (fast Morris-Lecar -0.2334578, the electronic
/// circuit 0.1788080) to all their digits. Undefined where h = 0 (the
/// period does not change along the family, as on the Bautin form).
pub fn fold_cycle_normal_form<P: BifurcationProblem>(orbit: &PeriodicOrbitSystem<P>, inner: &[f64]) -> Result<f64, String> {
    let seed = seed_null_vector(CycleCurveKind::FoldCycle, orbit, inner).map_err(|e| e.detail)?;
    if seed.h.abs() < 1e-8 {
        return Err(format!("h = {:.3e}: the period does not change along the family, so b is not defined", seed.h));
    }
    Ok(-fold_cycle_coefficient(orbit, inner, &seed.v, seed.h)?.value / seed.h)
}

/// The period-doubling normal-form coefficient c in Kuznetsov's convention:
/// d xi/dt = beta xi + c xi^3 in physical time with int_0^T |v|^2 = 1, which
/// is ours (s in [0, 1], int_0^1 |v|^2 = 1) divided by T^2 (xi^2 = T eps^2
/// for the same doubled orbit, and the exponent is per unit time). Ours is
/// checked against the doubled orbit itself; MatCont's printed values do NOT
/// match this (factors of 7.2 and 1342 on the adaptive control and the
/// electronic circuit, not one convention), and that is unresolved.
/// Negative is supercritical.
pub fn period_doubling_normal_form<P: BifurcationProblem>(orbit: &PeriodicOrbitSystem<P>, inner: &[f64]) -> Result<f64, String> {
    let seed = seed_null_vector(CycleCurveKind::PeriodDoubling, orbit, inner).map_err(|e| e.detail)?;
    let t = inner[inner.len() - 1];
    Ok(period_doubling_coefficient(orbit, inner, &seed.v)?.value / (t * t))
}

/// The real split of the complex collocation operator d/ds - T f_x with the
/// rotated boundary condition G(1) = exp(i phi) G(0), from the orbit
/// Jacobian `jac`: unknowns (re, im), nv each; rows: collocation re, then
/// collocation im, then the boundary condition's re and im parts.
fn rotated_operator(jac: &Matrix, n: usize, nv: usize, phi: f64) -> Matrix {
    let ncoll = nv - n;
    let (cs, sn) = (phi.cos(), phi.sin());
    let mut a = Matrix::zeros(2 * nv, 2 * nv);
    for c in 0..nv {
        let col = jac.col_slice(c);
        a.col_slice_mut(c)[..ncoll].copy_from_slice(&col[..ncoll]);
        a.col_slice_mut(nv + c)[ncoll..2 * ncoll].copy_from_slice(&col[..ncoll]);
    }
    let (br, bi) = (2 * ncoll, 2 * ncoll + n);
    for i in 0..n {
        // re(G(1)) - (cos re(G(0)) - sin im(G(0))) = 0
        a[(br + i, nv - n + i)] = 1.0;
        a[(br + i, i)] -= cs;
        a[(br + i, nv + i)] += sn;
        // im(G(1)) - (sin re(G(0)) + cos im(G(0))) = 0
        a[(bi + i, 2 * nv - n + i)] = 1.0;
        a[(bi + i, i)] -= sn;
        a[(bi + i, nv + i)] -= cs;
    }
    a
}

/// The Neimark-Sacker normal-form coefficient d (complex) in Kuznetsov's
/// convention (Kuznetsov, Govaerts, Doedel, Dhooge 2005; his lecture slides
/// LC2.pdf pp. 17-21): the critical normal form
/// d xi/dt = (i theta / T) xi + d xi |xi|^2 in physical time, the
/// eigenfunction v periodic with
/// v' - f_x v + (i theta/T) v = 0 and int_0^T |v|^2 = 1; Re d < 0 is
/// supercritical (a stable torus). At an orbit `inner` with the Floquet-form
/// null vector w = `w_re` + i `w_im` (w(1) = exp(i theta) w(0), as the curve
/// carries it): v = exp(-i theta s) w / sqrt(T) with s = t/T, and every term
/// of d carries v's phase, so the pairings are phase-free:
///
/// ```text
/// d = [ (1/2T) <u, C(w,w,w~)> + (1/2) <u, 2 B(h11, w) + B(G, w~)> - a <u, f_x w> ] / <u, w> + i a theta / T
/// ```
///
/// with u the complex left null vector of the theta-rotated operator (its
/// adjoint), h11 from the ORBIT Jacobian (h11' - T f_x h11 - sigma f =
/// B(w, w~), which also gives a = -sigma / T: no separate adjoint needed),
/// and G (= exp(2 i theta s) h20) from the 2-theta-rotated operator, singular
/// only at the strong resonances theta = 0, pi. All of h11, G and a carry the
/// 1/T of |v|^2. Pairings over collocation rows, as for the other
/// coefficients, so the quadrature weights cancel. Returns d and the
/// adjoint overlap |<u, w>| / (|u| |w|).
pub fn neimark_sacker_coefficient<P: BifurcationProblem>(orbit: &PeriodicOrbitSystem<P>, inner: &[f64], w_re: &[f64], w_im: &[f64], theta: f64) -> Result<(Complex, f64), String> {
    let n = orbit.state_dim();
    let nv = n * orbit.node_count();
    let ncoll = nv - n;
    let t_period = inner[nv];
    let lambda = orbit.lambda().to_vec();
    let problem = orbit.problem();
    let k2 = 1.0 / t_period;
    let scale = (orbit.integral_inner(w_re, w_re) + orbit.integral_inner(w_im, w_im)).sqrt();
    if scale == 0.0 {
        return Err("the null vector is zero".to_owned());
    }
    let wr: Vec<f64> = w_re.iter().map(|x| x / scale).collect();
    let wi: Vec<f64> = w_im.iter().map(|x| x / scale).collect();
    let mut jac = Matrix::zeros(nv + 1, nv + 1);
    orbit.jacobian(inner, &mut jac);
    // Per collocation point: x, w, f_x, and the Jacobian's derivatives along
    // w's two parts (B(p, q) = (D_p J) q).
    struct Point {
        x: Vec<f64>,
        wr: Vec<f64>,
        wi: Vec<f64>,
        a: Matrix,
        dr: Matrix,
        di: Matrix,
    }
    let mut points = Vec::with_capacity(ncoll / n);
    for j in 0..orbit.intervals() {
        for c in 0..orbit.collocation_points() {
            let (x, _) = orbit.state_at(inner, j, c);
            let (pr, _) = orbit.state_at(&wr, j, c);
            let (pi, _) = orbit.state_at(&wi, j, c);
            let (mut a, mut dr, mut di) = (Matrix::zeros(n, n), Matrix::zeros(n, n), Matrix::zeros(n, n));
            problem.jacobian(&x, &lambda, &mut a);
            problem.jacobian_directional_derivative(&x, &lambda, &pr, &mut dr);
            problem.jacobian_directional_derivative(&x, &lambda, &pi, &mut di);
            points.push(Point { x, wr: pr, wi: pi, a, dr, di });
        }
    }
    // h11 and a, from the orbit Jacobian: rhs T k2 B(w, w~) = T k2 (B(wr,wr) + B(wi,wi)).
    let mut rhs = vec![0.0; nv + 1];
    for (k, pt) in points.iter().enumerate() {
        let b1 = pt.dr.mul_vec(&pt.wr);
        let b2 = pt.di.mul_vec(&pt.wi);
        for i in 0..n {
            rhs[k * n + i] = t_period * k2 * (b1[i] + b2[i]);
        }
    }
    let sol = Lu::new(&jac).and_then(|lu| lu.solve(&rhs)).map_err(|e| format!("the h11 solve failed: {}", e.detail))?;
    let h11 = &sol[..nv];
    let a_coef = -sol[nv] / t_period;
    // G from the 2-theta-rotated operator: rhs T k2 B(w, w) = T k2 (B(wr,wr) - B(wi,wi) + 2 i B(wr,wi)).
    let rot2 = rotated_operator(&jac, n, nv, 2.0 * theta);
    let mut rhs2 = vec![0.0; 2 * nv];
    for (k, pt) in points.iter().enumerate() {
        let (b1, b2, b3) = (pt.dr.mul_vec(&pt.wr), pt.di.mul_vec(&pt.wi), pt.dr.mul_vec(&pt.wi));
        for i in 0..n {
            rhs2[k * n + i] = t_period * k2 * (b1[i] - b2[i]);
            rhs2[ncoll + k * n + i] = t_period * k2 * 2.0 * b3[i];
        }
    }
    let g = Lu::new(&rot2).and_then(|lu| lu.solve(&rhs2)).map_err(|e| format!("the h20 solve failed (a strong resonance?): {}", e.detail))?;
    let (gr, gi) = (&g[..nv], &g[nv..]);
    // u, the adjoint: the left null vector of the theta-rotated operator.
    let rot1 = rotated_operator(&jac, n, nv, theta);
    let mut w_full = wr.clone();
    w_full.extend_from_slice(&wi);
    let mut q = vec![0.0; 2 * nv];
    for (k, pt) in points.iter().enumerate() {
        q[k * n..(k + 1) * n].copy_from_slice(&pt.wr);
        q[ncoll + k * n..ncoll + (k + 1) * n].copy_from_slice(&pt.wi);
    }
    let u = left_null_vector(&rot1, &w_full, &q).map_err(|e| format!("the adjoint eigenfunction: {e}"))?;
    let fd = FdDirectional::new(problem);
    let (mut num, mut den) = (cx(0.0, 0.0), cx(0.0, 0.0));
    let (mut uu, mut ww, mut terms) = (0.0, 0.0, 0.0);
    let mut row = 0;
    for j in 0..orbit.intervals() {
        for c in 0..orbit.collocation_points() {
            let pt = &points[row / n];
            let (h, _) = orbit.state_at(h11, j, c);
            let (gre, _) = orbit.state_at(gr, j, c);
            let (gim, _) = orbit.state_at(gi, j, c);
            // B(h11, w) = (D_wr J) h11 + i (D_wi J) h11.
            let (bh_r, bh_i) = (pt.dr.mul_vec(&h), pt.di.mul_vec(&h));
            // B(G, w~) = B(Gr,wr) + B(Gi,wi) + i (B(Gi,wr) - B(Gr,wi)).
            let (g1, g2, g3, g4) = (pt.dr.mul_vec(&gre), pt.di.mul_vec(&gim), pt.dr.mul_vec(&gim), pt.di.mul_vec(&gre));
            let (aw_r, aw_i) = (pt.a.mul_vec(&pt.wr), pt.a.mul_vec(&pt.wi));
            let wc: Vec<Complex> = pt.wr.iter().zip(&pt.wi).map(|(r, i)| cx(*r, *i)).collect();
            let wb: Vec<Complex> = wc.iter().map(|z| z.conjugate()).collect();
            let cww = fd.c_complex(&pt.x, &lambda, &wc, &wc, &wb);
            for i in 0..n {
                let x = cww[i].scale(0.5 * k2) + cx(bh_r[i], bh_i[i]) + cx(g1[i] + g2[i], g3[i] - g4[i]).scale(0.5) - cx(aw_r[i], aw_i[i]).scale(a_coef);
                let uc = cx(u[row + i], u[ncoll + row + i]).conjugate();
                num += uc * x;
                terms += (uc * x).modulus();
                den += uc * wc[i];
                uu += u[row + i] * u[row + i] + u[ncoll + row + i] * u[ncoll + row + i];
                ww += wc[i].modulus_squared();
            }
            row += n;
        }
    }
    if den.modulus() < 1e-12 {
        return Err(format!("the adjoint is nearly orthogonal to the eigenfunction ({:.3e}): the Neimark-Sacker is degenerate here", den.modulus()));
    }
    // A coefficient that vanishes because EVERY term does (a decoupled
    // transverse block with no cubic part, Delphi's `TNSExact`) is not a
    // Chenciner point: its round-off signs would report CH all along the
    // curve. Measured against the cycle's angular frequency 2 pi / T, the
    // scale d is measured in.
    let magnitude = terms / den.modulus() + (a_coef * theta / t_period).abs();
    if magnitude < 1e-10 * 2.0 * std::f64::consts::PI / t_period {
        return Err(format!("every term of the Neimark-Sacker coefficient vanishes ({magnitude:.3e}): degenerate, d = 0 identically"));
    }
    let d = num / den + cx(0.0, a_coef * theta / t_period);
    Ok((d, den.modulus() / (uu * ww).sqrt()))
}

/// The Neimark-Sacker coefficient at a Neimark-Sacker located on a cycle
/// branch (the null vector seeded there).
pub fn neimark_sacker_normal_form<P: BifurcationProblem>(orbit: &PeriodicOrbitSystem<P>, inner: &[f64]) -> Result<Complex, String> {
    let seed = seed_null_vector(CycleCurveKind::NeimarkSacker, orbit, inner).map_err(|e| e.detail)?;
    Ok(neimark_sacker_coefficient(orbit, inner, &seed.v, &seed.v_im, seed.theta)?.0)
}
