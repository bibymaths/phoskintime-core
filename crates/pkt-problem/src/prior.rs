//! Objective priors (PEtab v1 `objectivePriorType` / `objectivePriorParameters`), as the `petab` 0.11 library
//! defines them (`petab.v1.priors.Prior`, `petab.v1.distributions`): one method, no option (owner decision
//! 2026-12-27, `ACCEPTANCE.md` "Priors, one method").
//!
//! # The density
//!
//! A prior is a distribution of a variable `u` of the parameter's linear value `x` — `u = x` (`Linear`), `u = ln x`
//! (`Ln`) or `u = log10 x` (`Log10`) — truncated to the parameter's bounds `[L, U]` (linear values, so `[u(L),
//! u(U)]` on `u`), and its density is the density **of x** (`Distribution._pdf_untruncated`: the density of u times
//! `|du/dx|`). Its negative logarithm at a parameter's value is, inside the bounds,
//!
//! - normal: `½ ((u - μ) / σ)² + ln(σ √(2π)) + ln Z + J(u)`, `Z = Φ((u(U) - μ) / σ) - Φ((u(L) - μ) / σ)`;
//! - Laplace: `|u - μ| / b + ln(2 b) + ln Z + J(u)`, `Z = F(u(U)) - F(u(L))` (F the Laplace CDF);
//! - uniform: `ln(b' - a') + J(u)` on `[a', b'] = [max(a, u(L)), min(b, u(U))]` (the library clips the interval to
//!   the bounds instead of truncating) and `+∞` outside;
//!
//! with the change-of-variables term `J(u) = -ln |du/dx| = k u + c`: `k = 0, c = 0` (Linear), `k = 1, c = 0` (Ln:
//! `ln x = u`), `k = ln 10, c = ln ln 10` (Log10: `ln(x ln 10)`). Outside the bounds the density is 0 and the term
//! `+∞`. The bounds are tested on the parameter scale, as the optimizer's box is (`[lower, upper]` of
//! [`crate::problem::Param`]), so that a value on a bound is inside whatever the rounding of `exp(ln L)`.
//!
//! The PEtab types and their `(family, u)`: `normal`, `laplace`, `uniform` (Linear); `logNormal`, `logLaplace`
//! (Ln); `parameterScaleNormal`, `parameterScaleLaplace`, `parameterScaleUniform` (u the parameter's own scale:
//! Linear, Ln or Log10 for `lin`, `log`, `log10`). So a `parameterScale*` prior of a log-scaled parameter is the
//! density of the linear value, with its Jacobian (`Uniform(a, b, log=True)` / `Normal(..., log=10)` in the
//! library). `objectivePriorParameters` empty: `parameterScaleUniform` takes the bounds on the parameter scale
//! (`Prior.from_par_dict`); any other type needs its two numbers. No `objectivePriorType`: no prior (the PEtab v1
//! specification: the default `parameterScaleUniform` is "equivalent to no prior"). `initializationPrior*` is not
//! part of the objective. A prior counts only for an estimated parameter (`priors_to_measurements` takes the
//! estimated ones; a fixed parameter's prior is a constant of no fit).
//!
//! Every transcendental here is `libm`'s (owner rule `576b824`): `erfc` for Φ, `exp`, `expm1`, `log`, `log1p`,
//! `pow`. `Z` is computed without cancellation: from the tail on the side of the interval (`Q(α) - Q(β)` with `Q(t)
//! = ½ erfc(t / √2)` when both ends are above the mean), and `ln Z = ln_1p(-(Q(-α) + Q(β)))` when the mean is
//! inside; a prior with no mass inside the bounds (Z rounds to 0) is refused, as is one whose negative log density
//! is unbounded below on the bounds.
//!
//! # As least squares
//!
//! The solver minimises `½ Σ r²`; the rows of a prior are chosen so that `½ r²` is its θ-dependent term plus a
//! constant, so the cost is the negative log-likelihood plus a constant of the problem and `Jᵀ r` its gradient
//! exactly. The constants (`ln(σ√2π)`, `ln Z`, `c`, ...) go to `nll` only.
//!
//! - **Normal family: one square row**, `r = (u - μ') / σ` with `μ' = μ - k σ²`. Completing the square,
//!   `½ ((u - μ) / σ)² + k u = ½ ((u - μ') / σ)² + k μ - ½ k² σ²`: the change-of-variables term moves the mean (the
//!   mode of a log-normal, `exp(μ - σ²)`), the row stays a square. For `k = 0` (`normal`, and `parameterScaleNormal`
//!   of a `lin` parameter: PhosKinTime's priors) the row is `(u - μ) / σ` as before, bit for bit. Gradient
//!   `r u'(θ) / σ`; the Gauss-Newton matrix `(u' / σ)²` is the exact Hessian where u is linear in θ (`u` the
//!   parameter's own scale) and misses `r u'' / σ` otherwise (e.g. `normal` of a log-scaled parameter, as for any
//!   residual).
//! - **Laplace family, and the uniform prior of a log-scaled parameter (`k ≠ 0`): one offset row**
//!   `r = sqrt(2 (t - t_min) + c)`, `t` the term (`|u - μ| / b + k u`, or `k u`), `t_min` its infimum on the
//!   bounds (computed at load; for Laplace, at `μ` clamped into `[u(L), u(U)]` or at `u(L)` when `k b ≥ 1`) and
//!   `c` = [`PRIOR_ROW_OFFSET`] = 1. Then `½ r² = t - t_min + c / 2` exactly (a constant shift), `r ≥ √c > 0`
//!   inside the bounds, and `dr/dθ = t'(θ) / r` is finite everywhere (at Laplace's kink `t'` takes `sign(0) = 0`,
//!   the subgradient's middle), so `Jᵀ r = t'` is the exact gradient. Without the offset (`c = 0`) the row's
//!   derivative `t' / sqrt(2 (t - t_min))` is infinite where t reaches its infimum — at a Laplace prior's mode, the
//!   point it pulls towards — so the offset is needed, and `c = 1` makes the Gauss-Newton curvature at the
//!   mode `t'² / c = (u' / b)²`, a normal of sd b (the Laplace's own scale), decaying as `t'² / (2 (t - t_min) + 1)`
//!   away from it. The true Hessian of these terms is 0 on each linear piece (`t''` = `(sign/b + k) u''` from u
//!   alone): the Gauss-Newton model adds that positive curvature, a damping of the step in that coordinate, and
//!   never changes a stationary point (the gradient is exact). A uniform prior with `k = 0` is a constant: no row.
//!
//! So `nll = data terms + Σ (½ r² of a square row + its constant) + Σ (t + its constant)` and
//! `cost = ½ Σ r² = nll - const`; gradient `Jᵀ r`; Hessian approximation `Jᵀ J`, and the exact Hessian of the prior
//! part (for the Laplace approximation) is `Jᵀ J + Σ r ∇²r` ([`crate::problem::Problem::prior_curvature`]):
//! `r u'' / σ` per square row, `t'' - (dr/dθ)²` per offset row (so their sum is `t''`).

use pkt_model::error::CoreError;

use crate::problem::Scale;

/// The offset `c` of an offset row `sqrt(2 (t - t_min) + c)` (module docs).
pub const PRIOR_ROW_OFFSET: f64 = 1.0;

const LN_10: f64 = std::f64::consts::LN_10;

/// A PEtab v1 objective prior type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriorType {
    /// `normal`: normal of the linear value.
    Normal,
    /// `laplace`: Laplace of the linear value.
    Laplace,
    /// `logNormal`: normal of ln x.
    LogNormal,
    /// `logLaplace`: Laplace of ln x.
    LogLaplace,
    /// `uniform`: uniform of the linear value.
    Uniform,
    /// `parameterScaleNormal`: normal of the value on the parameter's scale.
    ParameterScaleNormal,
    /// `parameterScaleLaplace`: Laplace of the value on the parameter's scale.
    ParameterScaleLaplace,
    /// `parameterScaleUniform`: uniform of the value on the parameter's scale.
    ParameterScaleUniform,
}

impl PriorType {
    /// Every type, in the PEtab specification's order of names here.
    pub const ALL: [PriorType; 8] = [
        PriorType::Normal,
        PriorType::Laplace,
        PriorType::LogNormal,
        PriorType::LogLaplace,
        PriorType::Uniform,
        PriorType::ParameterScaleNormal,
        PriorType::ParameterScaleLaplace,
        PriorType::ParameterScaleUniform,
    ];

    /// The type of a PEtab name (`normal`, `parameterScaleUniform`, ...).
    pub fn from_name(s: &str) -> Option<PriorType> {
        PriorType::ALL.into_iter().find(|t| t.name() == s)
    }

    /// The PEtab name.
    pub fn name(self) -> &'static str {
        match self {
            PriorType::Normal => "normal",
            PriorType::Laplace => "laplace",
            PriorType::LogNormal => "logNormal",
            PriorType::LogLaplace => "logLaplace",
            PriorType::Uniform => "uniform",
            PriorType::ParameterScaleNormal => "parameterScaleNormal",
            PriorType::ParameterScaleLaplace => "parameterScaleLaplace",
            PriorType::ParameterScaleUniform => "parameterScaleUniform",
        }
    }
}

/// The family of a prior's base distribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    /// Normal (location μ, scale σ).
    Normal,
    /// Laplace (location μ, scale b).
    Laplace,
    /// Uniform on an interval.
    Uniform,
}

/// The variable u of a prior's base distribution, a function of the linear value x.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variable {
    /// u = x
    Linear,
    /// u = ln x
    Ln,
    /// u = log10 x
    Log10,
}

impl Variable {
    /// The variable of a parameter scale (`lin` x, `log` ln x, `log10` log10 x).
    pub fn of_scale(s: Scale) -> Variable {
        match s {
            Scale::Lin => Variable::Linear,
            Scale::Log => Variable::Ln,
            Scale::Log10 => Variable::Log10,
        }
    }

    /// `k` of the change-of-variables term `-ln |du/dx| = k u + c`.
    pub fn k(self) -> f64 {
        match self {
            Variable::Linear => 0.0,
            Variable::Ln => 1.0,
            Variable::Log10 => LN_10,
        }
    }

    /// `c` of the change-of-variables term `-ln |du/dx| = k u + c` (`ln ln 10` for Log10).
    pub fn c(self) -> f64 {
        match self {
            Variable::Linear | Variable::Ln => 0.0,
            Variable::Log10 => libm::log(LN_10),
        }
    }

    /// u of a linear value (a bound): −∞ for a log variable at x ≤ 0 (the library's CDF is 0 there).
    pub fn of_linear(self, x: f64) -> f64 {
        match self {
            Variable::Linear => x,
            Variable::Ln | Variable::Log10 if !(x > 0.0) => {
                if x.is_nan() {
                    f64::NAN
                } else {
                    f64::NEG_INFINITY
                }
            }
            Variable::Ln => libm::log(x),
            Variable::Log10 => libm::log10(x),
        }
    }

    /// `(u, du/dθ, d²u/dθ²)` at θ, the value on scale `s`.
    pub fn at(self, s: Scale, t: f64) -> (f64, f64, f64) {
        match (self, s) {
            (Variable::Linear, Scale::Lin) | (Variable::Ln, Scale::Log) | (Variable::Log10, Scale::Log10) => (t, 1.0, 0.0),
            (Variable::Linear, Scale::Log) => {
                let e = libm::exp(t);
                (e, e, e)
            }
            (Variable::Linear, Scale::Log10) => {
                let e = libm::pow(10.0, t);
                (e, e * LN_10, e * LN_10 * LN_10)
            }
            (Variable::Ln, Scale::Lin) => (libm::log(t), 1.0 / t, -1.0 / (t * t)),
            (Variable::Ln, Scale::Log10) => (t * LN_10, LN_10, 0.0),
            (Variable::Log10, Scale::Lin) => (libm::log10(t), 1.0 / (t * LN_10), -1.0 / (t * t * LN_10)),
            (Variable::Log10, Scale::Log) => (t / LN_10, 1.0 / LN_10, 0.0),
        }
    }
}

/// An objective prior of a parameter, compiled at load with the parameter's scale and bounds (module docs).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prior {
    /// The PEtab type as given.
    pub kind: PriorType,
    /// Its family.
    pub family: Family,
    /// Its variable u.
    pub var: Variable,
    /// Normal: μ; Laplace: μ; Uniform: a' (the interval's lower end clipped to the bounds), on u.
    pub loc: f64,
    /// Normal: σ; Laplace: b; Uniform: b' (the upper end clipped to the bounds), on u.
    pub scale: f64,
    /// The truncation interval on u: `[u(L), u(U)]`.
    pub lo: f64,
    /// See `lo`.
    pub hi: f64,
    /// The θ-independent part of the negative log density: `ln(σ√(2π)) + ln Z + c` (normal), `ln(2b) + ln Z + c`
    /// (Laplace), `ln(b' - a') + c` (uniform).
    pub norm: f64,
    /// The infimum on the bounds of the term t of an offset row (Laplace; uniform with k ≠ 0); 0 otherwise.
    pub t_min: f64,
    /// Uniform: the ends tested on u (−∞ / +∞ where the end is the bound, which is tested on the scale).
    pub(crate) ua: f64,
    pub(crate) ub: f64,
}

/// `Q(t) = 1 - Φ(t) = ½ erfc(t / √2)`, accurate in the upper tail.
fn q(t: f64) -> f64 {
    0.5 * libm::erfc(t * std::f64::consts::FRAC_1_SQRT_2)
}

/// `ln(Φ(β) - Φ(α))`, α ≤ β, without cancellation.
pub fn ln_mass_normal(alpha: f64, beta: f64) -> f64 {
    if alpha >= 0.0 {
        libm::log(q(alpha) - q(beta))
    } else if beta <= 0.0 {
        libm::log(q(-beta) - q(-alpha))
    } else {
        libm::log1p(-(q(-alpha) + q(beta)))
    }
}

/// `ln(F(h) - F(l))` of the standard Laplace distribution (`F(v) = ½ e^v` below 0, `1 - ½ e^-v` above), l ≤ h.
pub fn ln_mass_laplace(l: f64, h: f64) -> f64 {
    if l >= 0.0 {
        libm::log(0.5) - l + libm::log(-libm::expm1(-(h - l)))
    } else if h <= 0.0 {
        libm::log(0.5) + h + libm::log(-libm::expm1(-(h - l)))
    } else {
        libm::log1p(-0.5 * (libm::exp(l) + libm::exp(-h)))
    }
}

impl Prior {
    /// Compile the prior `kind` with `parameters` (PEtab's two numbers; empty for `parameterScaleUniform`: the
    /// bounds on the scale) of parameter `id` on scale `s`, linear bounds `[lower_lin, upper_lin]` and the bounds
    /// on its scale `[lower, upper]`.
    ///
    /// # Errors
    ///
    /// [`CoreError::Invalid`] for what the library refuses (not two numbers, σ or b not > 0, an empty uniform
    /// interval or one that is not finite, bounds that are not an interval) and for a prior with no mass inside
    /// the bounds or a negative log density unbounded below on them.
    #[allow(clippy::too_many_arguments)]
    pub fn compile(
        id: &str,
        kind: PriorType,
        parameters: &[f64],
        s: Scale,
        lower_lin: f64,
        upper_lin: f64,
        lower: f64,
        upper: f64,
    ) -> Result<Prior, CoreError> {
        let bad = |why: String| CoreError::Invalid(format!("parameter '{id}': objective prior {}: {why}", kind.name()));
        let own = Variable::of_scale(s);
        let (family, var) = match kind {
            PriorType::Normal => (Family::Normal, Variable::Linear),
            PriorType::Laplace => (Family::Laplace, Variable::Linear),
            PriorType::Uniform => (Family::Uniform, Variable::Linear),
            PriorType::LogNormal => (Family::Normal, Variable::Ln),
            PriorType::LogLaplace => (Family::Laplace, Variable::Ln),
            PriorType::ParameterScaleNormal => (Family::Normal, own),
            PriorType::ParameterScaleLaplace => (Family::Laplace, own),
            PriorType::ParameterScaleUniform => (Family::Uniform, own),
        };
        let (p1, p2) = match (kind, parameters) {
            (_, [a, b]) => (*a, *b),
            (PriorType::ParameterScaleUniform, []) => (lower, upper),
            (_, p) => return Err(bad(format!("{} parameters, expected two", p.len()))),
        };
        // the truncation interval on u: the parameter's own bounds where u is its scale (the optimizer's box)
        let (lo, hi) = if var == own { (lower, upper) } else { (var.of_linear(lower_lin), var.of_linear(upper_lin)) };
        if !(lo < hi) {
            return Err(bad(format!("the bounds [{lower_lin}, {upper_lin}] are not an interval on its variable")));
        }
        let (k, c) = (var.k(), var.c());
        let mut p = Prior {
            kind,
            family,
            var,
            loc: p1,
            scale: p2,
            lo,
            hi,
            norm: 0.0,
            t_min: 0.0,
            ua: f64::NEG_INFINITY,
            ub: f64::INFINITY,
        };
        match family {
            Family::Normal | Family::Laplace => {
                if !p1.is_finite() || !(p2 > 0.0 && p2.is_finite()) {
                    return Err(bad(format!("location {p1}, scale {p2} (a finite location and a scale > 0)")));
                }
                let (l, h) = ((lo - p1) / p2, (hi - p1) / p2);
                let ln_z = if family == Family::Normal { ln_mass_normal(l, h) } else { ln_mass_laplace(l, h) };
                if !ln_z.is_finite() {
                    return Err(bad(format!("no mass inside the bounds [{lower_lin}, {upper_lin}] (ln Z = {ln_z})")));
                }
                p.norm = if family == Family::Normal {
                    libm::log(p2) + 0.5 * libm::log(2.0 * std::f64::consts::PI) + ln_z + c
                } else {
                    libm::log(2.0 * p2) + ln_z + c
                };
                if family == Family::Laplace {
                    let t = |u: f64| (u - p1).abs() / p2 + k * u;
                    let mut t_min = t(p1.clamp(lo, hi));
                    if k > 0.0 {
                        if lo == f64::NEG_INFINITY {
                            if k * p2 > 1.0 {
                                return Err(bad(format!(
                                    "its negative log density is unbounded below on the bounds (scale {p2} > 1/{k} \
                                     and no lower bound on its variable)"
                                )));
                            }
                        } else {
                            t_min = t_min.min(t(lo));
                        }
                    }
                    p.t_min = t_min;
                }
            }
            Family::Uniform => {
                let (a, b) = (p1.max(lo), p2.min(hi));
                if !(a.is_finite() && b.is_finite() && a < b) {
                    return Err(bad(format!(
                        "[{p1}, {p2}] clipped to the bounds is [{a}, {b}], not a finite interval with a < b"
                    )));
                }
                p.loc = a;
                p.scale = b;
                p.ua = if p1 > lo { p1 } else { f64::NEG_INFINITY };
                p.ub = if p2 < hi { p2 } else { f64::INFINITY };
                p.norm = libm::log(b - a) + c;
                p.t_min = k * a;
            }
        }
        Ok(p)
    }

    /// Whether the prior has a residual row: every normal and Laplace prior, and a uniform one with k ≠ 0.
    pub fn has_row(&self) -> bool {
        self.family != Family::Uniform || self.var.k() != 0.0
    }

    /// Whether it has an offset row (Laplace, uniform with k ≠ 0) rather than a square one.
    pub fn is_offset_row(&self) -> bool {
        self.family != Family::Normal && self.has_row()
    }

    /// The mean of the square row of a normal prior, `μ' = μ - k σ²` (μ itself for k = 0).
    pub fn row_mean(&self) -> f64 {
        let k = self.var.k();
        if k == 0.0 { self.loc } else { self.loc - k * self.scale * self.scale }
    }

    /// The constant of a normal prior's negative log density beyond `½ r²` of its square row:
    /// `norm + k μ - ½ k² σ²`.
    pub fn square_constant(&self) -> f64 {
        let k = self.var.k();
        if k == 0.0 { self.norm } else { self.norm + k * self.loc - 0.5 * k * k * self.scale * self.scale }
    }

    /// The θ-dependent term t of a Laplace or uniform prior at u (`|u - μ| / b + k u`, `k u`) and dt/du.
    pub fn term(&self, u: f64) -> (f64, f64) {
        let k = self.var.k();
        match self.family {
            Family::Laplace => {
                let d = u - self.loc;
                let sign = if d > 0.0 {
                    1.0
                } else if d < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                (d.abs() / self.scale + k * u, sign / self.scale + k)
            }
            Family::Uniform => (k * u, k),
            Family::Normal => {
                let z = (u - self.loc) / self.scale;
                (0.5 * z * z + k * u, z / self.scale + k)
            }
        }
    }

    /// Whether the density is 0 at θ (on scale, bounds `[lower, upper]` of the parameter there) with variable u:
    /// θ outside the bounds, or u outside a uniform prior's interval. False for NaN (it stays NaN).
    pub fn outside(&self, t: f64, lower: f64, upper: f64, u: f64) -> bool {
        t < lower || t > upper || u < self.ua || u > self.ub
    }

    /// The negative log density at θ on scale `s` (bounds `[lower, upper]` on the scale): `+∞` outside.
    pub fn neg_log_density(&self, s: Scale, t: f64, lower: f64, upper: f64) -> f64 {
        let (u, _, _) = self.var.at(s, t);
        if self.outside(t, lower, upper, u) {
            return f64::INFINITY;
        }
        let (term, _) = self.term(u);
        term + self.norm
    }

    /// The offset row `sqrt(2 (t - t_min) + c)` at u, and `dr/du` (0 where the row is held at 0; NaN with it).
    pub fn offset_row(&self, u: f64) -> (f64, f64) {
        let (t, dt) = self.term(u);
        let v = 2.0 * (t - self.t_min) + PRIOR_ROW_OFFSET;
        if v < 0.0 {
            (0.0, 0.0)
        } else {
            let r = v.sqrt();
            (r, dt / r)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mass_matches_the_cdf_difference_where_that_is_accurate() {
        let phi = |t: f64| 0.5 * libm::erfc(-t * std::f64::consts::FRAC_1_SQRT_2);
        for &(a, b) in &[(-1.0, 2.0), (0.5, 3.0), (-3.0, -0.2), (f64::NEG_INFINITY, 0.3), (-0.7, f64::INFINITY)] {
            let want = libm::log(phi(b) - phi(a));
            let got = ln_mass_normal(a, b);
            assert!((got - want).abs() <= 1e-14 * want.abs().max(1e-3), "{a} {b}: {got} {want}");
        }
        assert_eq!(ln_mass_normal(f64::NEG_INFINITY, f64::INFINITY), 0.0);
        let f = |v: f64| if v < 0.0 { 0.5 * libm::exp(v) } else { 1.0 - 0.5 * libm::exp(-v) };
        for &(a, b) in &[(-1.0, 2.0), (0.5, 3.0), (-3.0, -0.2), (f64::NEG_INFINITY, 0.3), (-0.7, f64::INFINITY)] {
            let want = libm::log(f(b) - f(a));
            let got = ln_mass_laplace(a, b);
            assert!((got - want).abs() <= 1e-14 * want.abs().max(1e-3), "{a} {b}: {got} {want}");
        }
        assert_eq!(ln_mass_laplace(f64::NEG_INFINITY, f64::INFINITY), 0.0);
        // far in a tail, where 1 - Φ cancels: still finite and accurate (Q(40) = 3.6e-350 underflows: refused)
        let z = ln_mass_normal(10.0, 11.0);
        assert!((z - (-53.231310225583125)).abs() < 1e-12, "{z}");
    }

    #[test]
    fn square_row_carries_the_change_of_variables_term() {
        // logNormal of a lin parameter: ½((ln x - μ)/σ)² + ln x = ½((ln x - μ')/σ)² + kμ - ½k²σ²
        let p = Prior::compile("p", PriorType::LogNormal, &[0.3, 0.7], Scale::Lin, 0.01, 50.0, 0.01, 50.0).unwrap();
        for &x in &[0.05, 0.8, 1.3, 20.0] {
            let u: f64 = libm::log(x);
            let r = (u - p.row_mean()) / p.scale;
            let direct = p.neg_log_density(Scale::Lin, x, 0.01, 50.0);
            let rows = 0.5 * r * r + p.square_constant();
            assert!((direct - rows).abs() <= 1e-14 * direct.abs().max(1.0), "{x}: {direct} {rows}");
        }
    }

    #[test]
    fn offset_row_squares_to_the_term_plus_a_constant() {
        let p = Prior::compile("p", PriorType::ParameterScaleLaplace, &[0.2, 0.5], Scale::Log10, 1e-3, 1e3, -3.0, 3.0).unwrap();
        for &t in &[-2.5, 0.2, 0.7, 2.9] {
            let (r, _) = p.offset_row(t);
            let want = p.neg_log_density(Scale::Log10, t, -3.0, 3.0) - p.norm - p.t_min + 0.5 * PRIOR_ROW_OFFSET;
            assert!((0.5 * r * r - want).abs() <= 1e-14 * want.abs().max(1.0), "{t}");
        }
        // t_min is the infimum on the bounds: the row never falls below sqrt(c) inside
        for i in 0..=600 {
            let t = -3.0 + 0.01 * i as f64;
            assert!(p.offset_row(t).0 >= PRIOR_ROW_OFFSET.sqrt() - 1e-15);
        }
        // k b > 1 without a lower bound on ln x: unbounded below, refused
        assert!(Prior::compile("p", PriorType::LogLaplace, &[0.0, 2.0], Scale::Lin, 0.0, 10.0, 0.0, 10.0).is_err());
        assert!(Prior::compile("p", PriorType::LogLaplace, &[0.0, 0.5], Scale::Lin, 0.0, 10.0, 0.0, 10.0).is_ok());
    }

    #[test]
    fn uniform_is_clipped_and_empty_parameters_take_the_bounds() {
        let p = Prior::compile("p", PriorType::Uniform, &[-1.0, 2.0], Scale::Lin, 0.1, 100.0, 0.1, 100.0).unwrap();
        assert_eq!((p.loc, p.scale), (0.1, 2.0));
        assert_eq!(p.neg_log_density(Scale::Lin, 2.5, 0.1, 100.0), f64::INFINITY);
        assert_eq!(p.neg_log_density(Scale::Lin, 0.1, 0.1, 100.0), libm::log(1.9));
        let lo = libm::log(0.1);
        let hi = libm::log(100.0);
        let q = Prior::compile("p", PriorType::ParameterScaleUniform, &[], Scale::Log, 0.1, 100.0, lo, hi).unwrap();
        assert_eq!((q.loc, q.scale), (lo, hi));
        assert!(q.has_row() && q.is_offset_row());
        assert!(Prior::compile("p", PriorType::Normal, &[], Scale::Lin, 0.1, 100.0, 0.1, 100.0).is_err());
        assert!(Prior::compile("p", PriorType::Uniform, &[200.0, 300.0], Scale::Lin, 0.1, 100.0, 0.1, 100.0).is_err());
    }
}
