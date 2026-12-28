//! The algebraic branching equation and the switch onto the second branch at a
//! simple branch point (specification §6.4, §6.5; Kuznetsov §10.2.3).
//!
//! At a simple branch point of `G(x) = 0`, `G: ℝᴺ → ℝᴺ⁻¹`, the Jacobian DG
//! drops from rank N−1 to N−2, so its right null space is two-dimensional
//! (φ₁, φ₂) and its left null space one-dimensional (ψ). Any tangent to a
//! branch through the point is `v = aφ₁ + bφ₂`, and differentiating `G(x(s)) = 0`
//! twice shows that (a, b) satisfies
//!
//! ```text
//! c₁₁a² + 2c₁₂ab + c₂₂b² = 0,     cᵢⱼ = ⟨ψ, D²G(φᵢ, φⱼ)⟩
//! ```
//!
//! — a homogeneous quadratic in one ratio, whose two roots are the two
//! branches. D²G differentiates the whole unknown vector x = (u, λ), parameter
//! included, so the stencil of [`crate::derivatives`] is applied to the defining
//! system's own residual. pkt-bif: where the defining system has an exact second
//! derivative ([`DefiningSystem::second_derivative`]; the core's models do) it is
//! used instead (option [`BranchSwitcher::exact`], default true).
//!
//! **The first step off the branch** (§6.5): too small and the corrector falls
//! back onto the original branch, too large and it may find an unrelated
//! solution. The corrector is bordered by the *new* tangent, so the arclength
//! condition pushes along the new branch; and the corrected displacement is
//! checked against the incoming tangent, so a step that fell back is refused
//! rather than returned. Silently continuing the original branch a second time
//! is the failure worth guarding: the diagram looks plausible and is missing a
//! branch.

use crate::continuation::{ContinuationOptions, DefiningSystem, PalcSystem};
use crate::derivatives::{DEFAULT_RELATIVE_STEP, stencil};
use crate::linalg::svd_full;
use crate::matrix::{Matrix, dot, norm2};
use crate::newton::{NewtonOptions, NewtonSolver};

/// The two branch tangents at a branch point, and the branching-equation
/// coefficients (which depend on the SVD's choice of basis; their ratio does not).
#[derive(Clone, Debug, PartialEq)]
pub struct BranchTangents {
    pub t1: Vec<f64>,
    pub t2: Vec<f64>,
    pub c11: f64,
    pub c12: f64,
    pub c22: f64,
    pub discriminant: f64,
    /// The smallest singular value of DG, beyond its structural null
    /// direction: zero at a genuine branch point.
    pub smallest_singular_value: f64,
}

pub struct BranchSwitcher<'a> {
    system: &'a dyn DefiningSystem,
    newton: NewtonSolver,
    pub relative_step: f64,
    /// pkt-bif: use the defining system's exact second derivative where it has one
    /// ([`DefiningSystem::second_derivative`]; default true). False: upstream's stencil always.
    pub exact: bool,
    /// A corrected point whose displacement is more parallel than this
    /// (sine of the angle) to the incoming tangent has fallen back onto the
    /// original branch.
    pub min_separation: f64,
}

fn normalise(v: &mut [f64]) -> f64 {
    let n = norm2(v);
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
    n
}

impl<'a> BranchSwitcher<'a> {
    pub fn new(system: &'a dyn DefiningSystem, options: &ContinuationOptions) -> Self {
        let newton = NewtonSolver::new(NewtonOptions {
            max_iterations: options.max_newton_iterations,
            tol_residual: options.tol_residual,
            tol_step: options.tol_step,
            use_line_search: options.use_line_search,
            ..NewtonOptions::default()
        });
        Self { system, newton, relative_step: DEFAULT_RELATIVE_STEP, exact: true, min_separation: 0.05 }
    }

    /// `D²G(p, q)` by polarisation, with the raw-contraction convention of
    /// [`crate::derivatives`].
    fn bg(&self, x: &[f64], p: &[f64], q: &[f64]) -> Vec<f64> {
        let m = self.system.system_dim() - 1;
        if self.exact {
            let mut out = vec![0.0; m];
            if self.system.second_derivative(x, p, q, &mut out) {
                return out;
            }
        }
        let g = |y: &[f64], r: &mut [f64]| self.system.residual(y, r);
        let sum: Vec<f64> = p.iter().zip(q).map(|(a, b)| a + b).collect();
        let diff: Vec<f64> = p.iter().zip(q).map(|(a, b)| a - b).collect();
        let (plus, _) = stencil(&g, m, x, &sum, self.relative_step);
        let (minus, _) = stencil(&g, m, x, &diff, self.relative_step);
        plus.iter().zip(&minus).map(|(a, b)| 0.25 * (a - b)).collect()
    }

    /// Solve the branching equation at x for both branch tangents.
    pub fn tangents(&self, x: &[f64]) -> Result<BranchTangents, String> {
        let n = self.system.system_dim();
        if n < 2 {
            return Err("a one-dimensional system has no branch points".to_owned());
        }
        let m = n - 1;
        let mut dg = Matrix::zeros(m, n);
        self.system.jacobian(x, &mut dg);
        // The last row of Vᵀ is the structural null direction (DG is m × n);
        // the one before belongs to the smallest singular value, which vanishes
        // at the branch point. ψ is the matching left singular vector.
        let (u, s, vt) = svd_full(&dg).map_err(|e| format!("the SVD of the defining-system Jacobian failed: {}", e.detail))?;
        let phi1 = vt.row(n - 1);
        let phi2 = vt.row(n - 2);
        let psi = u.column(m - 1);
        let smallest = s[m - 1];

        let c11 = dot(&psi, &self.bg(x, &phi1, &phi1));
        let c12 = dot(&psi, &self.bg(x, &phi1, &phi2));
        let c22 = dot(&psi, &self.bg(x, &phi2, &phi2));
        let disc = c12 * c12 - c11 * c22;
        if disc < 0.0 {
            return Err(format!("the branching equation has no real roots (discriminant {disc:.3e}): an isolated solution, not a branch crossing"));
        }
        // Solve for the ratio by whichever coefficient is better conditioned: a
        // pitchfork has c11 = c22 = 0 exactly, so dividing by c11 unconditionally
        // would fail on the commonest branch point there is.
        let root = disc.sqrt();
        let ((a1, b1), (a2, b2)) = if c11.abs() >= c22.abs() {
            if c11.abs() > 1e-14 {
                ((((-c12 + root) / c11), 1.0), (((-c12 - root) / c11), 1.0))
            } else if c12.abs() < 1e-14 {
                return Err("all three branching coefficients vanish: a degenerate branch point, whose tangents are not determined".to_owned());
            } else {
                // c11 = c22 = 0: 2c12·ab = 0, so a = 0 or b = 0.
                ((1.0, 0.0), (0.0, 1.0))
            }
        } else {
            ((1.0, (-c12 + root) / c22), (1.0, (-c12 - root) / c22))
        };
        let combine = |a: f64, b: f64| -> Vec<f64> { phi1.iter().zip(&phi2).map(|(p1, p2)| a * p1 + b * p2).collect() };
        let (mut t1, mut t2) = (combine(a1, b1), combine(a2, b2));
        if normalise(&mut t1) == 0.0 || normalise(&mut t2) == 0.0 {
            return Err("a branching-equation root produced a zero tangent".to_owned());
        }
        // A double root means the branches are tangent: not a simple branch point.
        let overlap = dot(&t1, &t2).abs();
        if overlap > 0.999 {
            return Err(format!("the two branch tangents coincide to within {overlap:.4}: a degenerate (tangential) branch point"));
        }
        Ok(BranchTangents { t1, t2, c11, c12, c22, discriminant: disc, smallest_singular_value: smallest })
    }

    /// The tangent of the branch NOT being followed: whichever root is more
    /// nearly parallel to the incoming tangent is the branch we arrived on.
    /// Oriented into the incoming tangent's half-space, so the first step does
    /// not double back.
    pub fn secondary_tangent(&self, x: &[f64], incoming: &[f64]) -> Result<Vec<f64>, String> {
        let t = self.tangents(x)?;
        let mut v = if dot(&t.t1, incoming).abs() >= dot(&t.t2, incoming).abs() { t.t2 } else { t.t1 };
        if dot(&v, incoming) < 0.0 {
            v.iter_mut().for_each(|c| *c = -*c);
        }
        Ok(v)
    }

    /// Step off the branch point x along the secondary tangent by `step` and
    /// correct: a point on the new branch, or `Err` saying why not (including
    /// a corrector that fell back onto the original branch).
    pub fn switch_from(&self, x: &[f64], incoming: &[f64], step: f64) -> Result<Vec<f64>, String> {
        let v = self.secondary_tangent(x, incoming)?;
        let mut x_new: Vec<f64> = x.iter().zip(&v).map(|(a, b)| a + step * b).collect();
        // Bordered by the NEW tangent: the arclength condition pushes along
        // the new branch instead of holding the corrector on the old one.
        let palc = PalcSystem { system: self.system, x_prev: x, tau: &v, ds: step };
        self.newton.solve(&palc, &mut x_new).map_err(|e| format!("the corrector failed off the branch point: {}", e.detail))?;

        // §6.5: check the new point really left the original branch.
        let displacement: Vec<f64> = x_new.iter().zip(x).map(|(a, b)| a - b).collect();
        let total = norm2(&displacement);
        if total == 0.0 {
            return Err("the corrector returned the branch point itself".to_owned());
        }
        let along = dot(&displacement, incoming);
        let separation = (total * total - along * along).max(0.0).sqrt() / total;
        if separation < self.min_separation {
            return Err(format!(
                "the corrected point lies within {separation:.4} of the original branch's direction (threshold {:.4}): it fell back rather than switching",
                self.min_separation
            ));
        }
        Ok(x_new)
    }
}
