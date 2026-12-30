//! Fisher information and the Laplace approximation of the posterior at a point (the MAP of a fit), on the
//! parameter scale of `x` (lin, ln, log10 per parameter, as the optimizer sees it).
//!
//! - Fisher information `F = J_dᵀ J_d`: the Gauss-Newton matrix of the data rows of the residuals (they are
//!   divided by σ, so this is `JᵀJ/σ²`), with `J_d` the exact Jacobian from forward sensitivities.
//! - Noise that varies with x (a noise formula of an estimated parameter or a state; the problem's scale rows,
//!   [`Problem::n_scale_rows`]): such a measurement is a normal of mean `μ = T(h)` and standard deviation `σ(x)`,
//!   whose expected Fisher information is `μ'μ'ᵀ/σ² + 2 σ'σ'ᵀ/σ²` (the cross term has expectation 0). With
//!   [`NoiseFisher::Exact`] (the default) its rows are `m = -T'(h) ∂h / σ` and `ℓ = ∂ ln σ`
//!   ([`pkt_problem::problem::NoiseRows`], forward sensitivities of the noise register), `F += m mᵀ + 2 ℓ ℓᵀ`; the
//!   Gauss-Newton matrix of its data row, `(m - r ℓ)(m - r ℓ)ᵀ`, is not used (it is the observed curvature of the
//!   data row at fixed σ, biased by r), nor are the scale rows (a device of the least-squares fit, whose
//!   Gauss-Newton matrix is `ℓ ℓᵀ / s²`). [`NoiseFisher::Mean`] leaves the variance's term out (`F += m mᵀ`: the
//!   information of the mean alone, σ treated as known). A measurement whose noise does not vary is the row above
//!   in either case, so a problem without scale rows has the same bits with every option.
//! - Precision `P = F + H_prior`, `H_prior` the exact Hessian of the priors' `½ r²`: a normal prior row `r` adds
//!   `r'² + r r''`. `r'' = 0` for a prior on the scaled value; for a prior on the linear value `u(x)` of a ln or log10
//!   parameter, `r'' = u''(x) / sd`. Uniform priors add nothing (constant inside the bounds). `r r''` can make `P`
//!   indefinite (u < μ/2 for a ln parameter).
//!   The method is the textbook Laplace approximation, as in sbmlsim 0.84.0 (MIT) `sbmlsim/fit/posterior.py` and
//!   `fit/fisher.py`; reimplemented (they difference the prior Hessian, here it is exact).
//! - Covariance: `P` is equilibrated, `D P D` with `D = diag(|P_jj|)^-1/2` (1 where `P_jj = 0`), so that the rank
//!   decision does not depend on the parameters' units; `C = D (D P D)⁺ D` over the eigenvalues above
//!   `rank_tolerance × max |λ|`. With full rank this is `P⁻¹`; with a rank deficit it is not the Moore-Penrose
//!   inverse of `P` (that one depends on the units).
//! - A parameter with squared weight above `1e-8` in a dropped eigenvector is `undetermined` (sd +∞: the dropped
//!   direction has no variance in `C`, which would read as perfectly known); one with weight in a negative
//!   eigenvector has `negative_curvature` (sd NaN: x is not a minimum there). Unlike an error on an unconstrained
//!   direction, the other parameters' sd are still reported.
//! - `at_bound`: x within `1e-8 × max(1, |bound|)` of a finite bound (on the parameter scale); the normal
//!   approximation is truncated there.
//! - The free block: at a bounded optimum the second-order conditions hold on the free parameters only (those not
//!   at a bound), the others held at their bounds. `free_*` repeat the rank analysis on the equilibrated precision
//!   restricted to them (the same `D`, a cutoff relative to that block's largest |λ|); [`Laplace::free_determined`]
//!   says whether every free parameter is determined there, the test to pass before using derivative-based results
//!   for them. A direction that only an at-bound parameter leaves undetermined (a product of a free and an
//!   at-bound parameter) makes both `undetermined` but not the free one `free_undetermined`. Without parameters at
//!   a bound the free block is the whole precision.

use pkt_model::error::CoreError;
use pkt_problem::problem::Problem;
use pkt_sim::solver::SimOptions;

/// The Fisher information of a measurement whose noise varies with x (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NoiseFisher {
    /// The mean's and the variance's terms, `m mᵀ + 2 ℓ ℓᵀ` (the default).
    #[default]
    Exact,
    /// The mean's term alone, `m mᵀ` (σ treated as known at x).
    Mean,
}

impl NoiseFisher {
    /// Every value, in the order of [`NoiseFisher::name`].
    pub const ALL: [NoiseFisher; 2] = [NoiseFisher::Exact, NoiseFisher::Mean];

    /// The value's name: `exact` or `mean`.
    pub fn name(self) -> &'static str {
        match self {
            NoiseFisher::Exact => "exact",
            NoiseFisher::Mean => "mean",
        }
    }

    /// The value of a name given by [`NoiseFisher::name`].
    pub fn from_name(name: &str) -> Option<NoiseFisher> {
        NoiseFisher::ALL.into_iter().find(|v| v.name() == name)
    }
}

/// Options of [`laplace_with`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaplaceOptions {
    /// relative eigenvalue cutoff of the pseudo-inverse, in [0, 1) (default [`DEFAULT_RANK_TOLERANCE`])
    pub rank_tolerance: f64,
    /// the Fisher information of noise that varies with x (default [`NoiseFisher::Exact`])
    pub noise: NoiseFisher,
}

impl Default for LaplaceOptions {
    fn default() -> Self {
        LaplaceOptions { rank_tolerance: DEFAULT_RANK_TOLERANCE, noise: NoiseFisher::Exact }
    }
}

/// Default relative eigenvalue cutoff of the pseudo-inverse.
// Own choice: sbmlsim 0.84.0 (MIT) `fit/fisher.py:DEFAULT_RANK_TOLERANCE` is 1e-8, on the precision as it is.
pub const DEFAULT_RANK_TOLERANCE: f64 = 1e-12;
/// A parameter belongs to a dropped (or negative) direction when its squared weight in those eigenvectors of the
/// equilibrated precision is above this.
const WEIGHT_TOL: f64 = 1e-8;

/// The Laplace approximation at a point (see the module docs); `n` is the number of estimated parameters.
#[derive(Debug, Clone)]
pub struct Laplace {
    /// the point (the MAP), on the parameter scale
    pub x: Vec<f64>,
    /// `½ Σ r²` at x (data + priors)
    pub cost: f64,
    /// Fisher information of the data rows (n × n, row-major)
    pub fisher: Vec<f64>,
    /// the precision `fisher + H_prior` (n × n, row-major)
    pub precision: Vec<f64>,
    /// eigenvalues of the equilibrated precision `D P D` (`D = diag(|P_jj|)^-1/2`), ascending
    pub eigenvalues: Vec<f64>,
    /// the number of eigenvalues kept (above `rank_tolerance × max |λ|`)
    pub rank: usize,
    /// the relative eigenvalue cutoff used
    pub rank_tolerance: f64,
    /// the pseudo-inverse of the precision (n × n, row-major)
    pub covariance: Vec<f64>,
    /// a square root of the covariance, `C = F F'` (n × rank, row-major): the kept directions `D u / sqrt(λ)`
    pub factor: Vec<f64>,
    /// standard deviation per parameter (`sqrt(C_jj)`; +∞ where undetermined)
    pub sd: Vec<f64>,
    /// the parameter has weight in a direction the data and priors do not determine
    pub undetermined: Vec<bool>,
    /// the parameter has weight in a direction of negative curvature (x is not a minimum of the Gauss-Newton
    /// objective there); its sd is NaN
    pub negative_curvature: Vec<bool>,
    /// eigenvalues below `-rank_tolerance × max |λ|`
    pub n_negative: usize,
    /// the parameter sits at a finite bound: within `1e-8 × max(1, |bound|)` of it (on the parameter scale)
    pub at_bound: Vec<bool>,
    /// the parameters not at a bound (indices into x)
    pub free: Vec<usize>,
    /// eigenvalues of the equilibrated precision restricted to `free`, ascending
    pub free_eigenvalues: Vec<f64>,
    /// eigenvalues of the free block kept (above `rank_tolerance ×` its largest |λ|)
    pub free_rank: usize,
    /// eigenvalues of the free block below `-rank_tolerance ×` its largest |λ|
    pub free_negative: usize,
    /// per parameter: free, with weight in a dropped or negative direction of the free block
    pub free_undetermined: Vec<bool>,
}

impl Laplace {
    /// Every free parameter is determined with the at-bound ones held: the free block has full rank and no
    /// negative curvature. True when no parameter is free (every one at a bound: nothing to determine).
    pub fn free_determined(&self) -> bool {
        self.free_rank == self.free.len() && self.free_negative == 0
    }
}

/// Eigenvalues (ascending) and eigenvectors (columns, `idx.len()` rows) of the equilibrated precision `D P D`
/// restricted to the rows and columns `idx`.
fn equilibrated_eigen(precision: &[f64], dsc: &[f64], n: usize, idx: &[usize]) -> Result<(Vec<f64>, faer::Mat<f64>), CoreError> {
    let m = idx.len();
    let pm = faer::Mat::<f64>::from_fn(m, m, |a, b| {
        let (a, b) = (idx[a], idx[b]);
        0.5 * (precision[a * n + b] + precision[b * n + a]) * dsc[a] * dsc[b]
    });
    let eig = pm
        .self_adjoint_eigen(faer::Side::Lower)
        .map_err(|e| CoreError::Invalid(format!("eigendecomposition of the precision: {e:?}")))?;
    Ok(((0..m).map(|i| eig.S()[i]).collect(), eig.U().to_owned()))
}

/// The Laplace approximation at `x` with the default [`LaplaceOptions`] but `rank_tolerance`: [`laplace_with`].
pub fn laplace(p: &Problem, x: &[f64], o: &SimOptions, rank_tolerance: f64) -> Result<Laplace, CoreError> {
    laplace_with(p, x, o, &LaplaceOptions { rank_tolerance, ..Default::default() })
}

/// `m += w row rowᵀ` (n × n, row-major), skipping the zero entries of `row`.
fn add_outer(m: &mut [f64], row: &[f64], w: f64) {
    let n = row.len();
    for a in 0..n {
        if row[a] == 0.0 {
            continue;
        }
        let ra = if w == 1.0 { row[a] } else { w * row[a] };
        for b in 0..n {
            m[a * n + b] += ra * row[b];
        }
    }
}

/// The Laplace approximation at `x` (forward sensitivities at the width [`Problem::jacobian_width`] picks). `o` is
/// the simulation of the Jacobian: a Runge-Kutta method, BDF or LSODA (the fit's, e.g. KenCarp5; `SimOptions::default()`
/// is SDIRK4 at 1e-8 / 1e-10). Noise that varies with x: [`LaplaceOptions::noise`] (module docs).
/// Errors: x outside its bounds or not finite, a failed simulation, a non-finite residual or Jacobian entry (or,
/// for noise that varies, a non-finite row of its mean or noise).
pub fn laplace_with(p: &Problem, x: &[f64], o: &SimOptions, opts: &LaplaceOptions) -> Result<Laplace, CoreError> {
    let rank_tolerance = opts.rank_tolerance;
    let n = p.n_x();
    if x.len() != n {
        return Err(CoreError::Input(format!("{} values given, the problem estimates {n}", x.len())));
    }
    if !(rank_tolerance >= 0.0 && rank_tolerance < 1.0) {
        return Err(CoreError::Input(format!("rank_tolerance must be in [0, 1); got {rank_tolerance}")));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::Input("x has a non-finite value".into()));
    }
    let (lo_b, hi_b) = p.bounds();
    if let Some(k) = (0..n).find(|&k| x[k] < lo_b[k] || x[k] > hi_b[k]) {
        return Err(CoreError::Input(format!("x[{k}] = {} is outside its bounds [{}, {}]", x[k], lo_b[k], hi_b[k])));
    }
    let ns = p.n_scale_rows();
    let (ev, jac, noise) = if ns > 0 {
        let (ev, jac, rows) = p.jacobian_noise_auto(x, o)?;
        (ev, jac, Some(rows))
    } else {
        let (ev, jac) = p.jacobian_auto(x, o)?;
        (ev, jac, None)
    };
    // a non-finite residual (an observable at or below 0 under a log transformation, a failed lane) would make
    // every matrix below NaN and read as determined: refuse it
    if let Some(i) = ev.residuals.iter().position(|v| !v.is_finite()) {
        return Err(CoreError::Invalid(format!("residual {i} is not finite at x ({})", ev.residuals[i])));
    }
    if let Some(i) = jac.iter().position(|v| !v.is_finite()) {
        return Err(CoreError::Invalid(format!("Jacobian row {} column {} is not finite at x", i / n, i % n)));
    }
    let nm = p.n_measurements();
    let nr = ev.residuals.len();
    let gram = |rows: std::ops::Range<usize>| {
        let mut m = vec![0.0; n * n];
        for r in rows {
            add_outer(&mut m, &jac[r * n..(r + 1) * n], 1.0);
        }
        m
    };
    let fisher = match &noise {
        None => gram(0..nm),
        Some(rows) => {
            for (what, v) in [("mean", &rows.mean), ("noise", &rows.log_sigma)] {
                if let Some(i) = v.iter().position(|v| !v.is_finite()) {
                    let k = rows.measurements[i / n];
                    return Err(CoreError::Invalid(format!("the {what} row of measurement {k} column {} is not finite at x", i % n)));
                }
            }
            // per measurement in order: its data row, or for a noise that varies its mean row (and the variance's)
            let mut which = vec![None; nm];
            for (j, &k) in rows.measurements.iter().enumerate() {
                which[k] = Some(j);
            }
            let mut m = vec![0.0; n * n];
            for (r, w) in which.iter().enumerate() {
                match *w {
                    None => add_outer(&mut m, &jac[r * n..(r + 1) * n], 1.0),
                    Some(j) => {
                        add_outer(&mut m, &rows.mean[j * n..(j + 1) * n], 1.0);
                        if opts.noise == NoiseFisher::Exact {
                            add_outer(&mut m, &rows.log_sigma[j * n..(j + 1) * n], 2.0);
                        }
                    }
                }
            }
            m
        }
    };
    let mut precision = fisher.clone();
    // the prior rows after the data and the scale rows
    let first_prior = nm + ns;
    let gp = gram(first_prior..nr);
    for (a, v) in gp.iter().enumerate() {
        precision[a] += v;
    }
    // Σ r ∇²r of the prior rows (diagonal: each row's terms are functions of one x_k each), which with their
    // Jᵀ J above makes the prior part of the precision its exact Hessian (Problem::prior_curvature): nonzero for a
    // prior whose variable is not linear in x_k, and for the offset rows of Laplace and log-uniform priors
    debug_assert_eq!(first_prior + p.prior_rows().len(), nr);
    for (k, v) in p.prior_curvature(x, &ev.residuals[first_prior..]).into_iter().enumerate() {
        precision[k * n + k] += v;
    }
    // symmetric eigendecomposition of the equilibrated precision D P D, D = diag(|P_jj|)^-1/2 (1 where P_jj = 0):
    // the cutoff and the eigenvector weights do not depend on the parameters' units; D P D has the same inertia as
    // P (Sylvester), so the signs of the eigenvalues are those of P
    let dsc: Vec<f64> = (0..n)
        .map(|j| {
            let v = precision[j * n + j].abs();
            if v > 0.0 { 1.0 / v.sqrt() } else { 1.0 }
        })
        .collect();
    let all: Vec<usize> = (0..n).collect();
    let (lam, u) = equilibrated_eigen(&precision, &dsc, n, &all)?;
    let lmax = lam.iter().map(|l| l.abs()).fold(0.0f64, f64::max);
    let cut = rank_tolerance * lmax;
    let keep: Vec<bool> = lam.iter().map(|&l| l > cut && l > 0.0).collect();
    let negative: Vec<bool> = lam.iter().map(|&l| l < -cut).collect();
    let mut covariance = vec![0.0; n * n];
    let kept: Vec<usize> = (0..n).filter(|&c| keep[c]).collect();
    let mut factor = vec![0.0; n * kept.len()];
    for (j, &c) in kept.iter().enumerate() {
        let s = 1.0 / lam[c].sqrt();
        for a in 0..n {
            factor[a * kept.len() + j] = u[(a, c)] * dsc[a] * s;
        }
    }
    for (c, &k) in keep.iter().enumerate() {
        if !k {
            continue;
        }
        let il = 1.0 / lam[c];
        for a in 0..n {
            let ua = u[(a, c)] * il * dsc[a];
            for b in 0..n {
                covariance[a * n + b] += ua * u[(b, c)] * dsc[b];
            }
        }
    }
    // exactly symmetric: (C + C')/2, the two triangles differ by the rounding of the sum above
    for a in 0..n {
        for b in 0..a {
            let v = 0.5 * (covariance[a * n + b] + covariance[b * n + a]);
            covariance[a * n + b] = v;
            covariance[b * n + a] = v;
        }
    }
    let weight = |a: usize, sel: &dyn Fn(usize) -> bool| (0..n).filter(|&c| sel(c)).map(|c| u[(a, c)] * u[(a, c)]).sum::<f64>();
    let undetermined: Vec<bool> = (0..n).map(|a| weight(a, &|c| !keep[c] && !negative[c]) > WEIGHT_TOL).collect();
    let negative_curvature: Vec<bool> = (0..n).map(|a| weight(a, &|c| negative[c]) > WEIGHT_TOL).collect();
    let (lo, hi) = (lo_b, hi_b);
    let near = |v: f64, bound: f64| bound.is_finite() && (v - bound).abs() <= 1e-8 * bound.abs().max(1.0);
    let at_bound: Vec<bool> = (0..n).map(|k| near(x[k], lo[k]) || near(x[k], hi[k])).collect();
    // the free block (see the module docs): the whole precision when nothing is at a bound
    let free: Vec<usize> = (0..n).filter(|&k| !at_bound[k]).collect();
    let (free_eigenvalues, free_rank, free_negative, free_undetermined) = if free.len() == n {
        let rank = keep.iter().filter(|&&k| k).count();
        let bad = (0..n).map(|a| undetermined[a] || negative_curvature[a]).collect();
        (lam.clone(), rank, negative.iter().filter(|&&v| v).count(), bad)
    } else {
        let (fl, fu) = equilibrated_eigen(&precision, &dsc, n, &free)?;
        let fcut = rank_tolerance * fl.iter().map(|l| l.abs()).fold(0.0f64, f64::max);
        let fkeep: Vec<bool> = fl.iter().map(|&l| l > fcut && l > 0.0).collect();
        let fneg = fl.iter().filter(|&&l| l < -fcut).count();
        let mut bad = vec![false; n];
        for (a, &k) in free.iter().enumerate() {
            bad[k] = (0..free.len()).filter(|&c| !fkeep[c]).map(|c| fu[(a, c)] * fu[(a, c)]).sum::<f64>() > WEIGHT_TOL;
        }
        (fl, fkeep.iter().filter(|&&k| k).count(), fneg, bad)
    };
    let sd = (0..n)
        .map(|k| {
            if negative_curvature[k] {
                f64::NAN
            } else if undetermined[k] {
                f64::INFINITY
            } else {
                covariance[k * n + k].max(0.0).sqrt()
            }
        })
        .collect();
    Ok(Laplace {
        x: x.to_vec(),
        cost: ev.cost(),
        sd,
        undetermined,
        negative_curvature,
        n_negative: negative.iter().filter(|&&v| v).count(),
        fisher,
        precision,
        rank: keep.iter().filter(|&&k| k).count(),
        eigenvalues: lam,
        rank_tolerance,
        covariance,
        factor,
        at_bound,
        free,
        free_eigenvalues,
        free_rank,
        free_negative,
        free_undetermined,
    })
}
