//! The robust losses of SciPy 1.18.1's `least_squares` (`scipy/optimize/_lsq/least_squares.py`:
//! `construct_loss_function`, `huber`, `soft_l1`, `cauchy`, `arctan`; `common.py`:
//! `scale_for_robust_loss_function`), with its order of operations and NumPy's pairwise summation.
//!
//! The cost is `½ C² Σ rho((f_i / C)²)` with `C` = `f_scale`; TRF then works on a rescaled residual vector and
//! Jacobian whose Gauss-Newton model has the gradient and (approximate) Hessian of that cost.
//!
//! [`Loss::rows`] (not SciPy) restricts the loss to the leading residuals; the others keep the linear loss. With
//! `rows: None` every residual has the loss, as SciPy.

/// Which `rho(z)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LossKind {
    /// `z` for `z <= 1`, else `2 sqrt(z) - 1`
    Huber,
    /// `2 (sqrt(1 + z) - 1)`
    SoftL1,
    /// `ln(1 + z)`
    Cauchy,
    /// `arctan(z)`
    Arctan,
}

impl LossKind {
    /// Every robust loss.
    pub const ALL: [LossKind; 4] = [LossKind::SoftL1, LossKind::Huber, LossKind::Cauchy, LossKind::Arctan];
    /// SciPy's name.
    pub fn name(self) -> &'static str {
        match self {
            LossKind::Huber => "huber",
            LossKind::SoftL1 => "soft_l1",
            LossKind::Cauchy => "cauchy",
            LossKind::Arctan => "arctan",
        }
    }
    /// The loss with the [`LossKind::name`] `s`.
    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|k| k.name() == s)
    }

    #[inline]
    fn rho0(self, z: f64) -> f64 {
        match self {
            LossKind::Huber => {
                if z <= 1.0 {
                    z
                } else {
                    2.0 * z.sqrt() - 1.0
                }
            }
            LossKind::SoftL1 => 2.0 * ((1.0 + z).sqrt() - 1.0),
            LossKind::Cauchy => libm::log1p(z),
            LossKind::Arctan => libm::atan(z),
        }
    }

    /// `(rho'(z), rho''(z))`.
    #[inline]
    fn rho12(self, z: f64) -> (f64, f64) {
        match self {
            LossKind::Huber => {
                if z <= 1.0 {
                    (1.0, 0.0)
                } else {
                    (libm::pow(z, -0.5), -0.5 * libm::pow(z, -1.5))
                }
            }
            LossKind::SoftL1 => {
                let t = 1.0 + z;
                (libm::pow(t, -0.5), -0.5 * libm::pow(t, -1.5))
            }
            LossKind::Cauchy => {
                let t = 1.0 + z;
                (1.0 / t, -1.0 / (t * t))
            }
            LossKind::Arctan => {
                let t = 1.0 + z * z;
                (1.0 / t, -2.0 * z / (t * t))
            }
        }
    }
}

/// A robust loss and its scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Loss {
    /// which `rho`
    pub kind: LossKind,
    /// SciPy's `f_scale`, the residual at which the loss departs from the square; finite and positive
    pub f_scale: f64,
    /// the leading residuals the loss applies to (`None`: all, as SciPy); the others are linear
    pub rows: Option<usize>,
}

impl Loss {
    /// SciPy's loss with `f_scale` on every residual.
    pub fn new(kind: LossKind, f_scale: f64) -> Self {
        Loss { kind, f_scale, rows: None }
    }

    fn split(&self, m: usize) -> usize {
        self.rows.map_or(m, |k| k.min(m))
    }

    /// The cost at residuals `f` (SciPy's `loss_function(f, cost_only=True)`).
    pub fn cost(&self, f: &[f64]) -> f64 {
        let k = self.split(f.len());
        let rho: Vec<f64> = f[..k]
            .iter()
            .map(|&v| {
                let u = v / self.f_scale;
                self.kind.rho0(u * u)
            })
            .collect();
        let robust = 0.5 * (self.f_scale * self.f_scale) * pairwise_sum(&rho);
        if k == f.len() {
            return robust;
        }
        let rest: Vec<f64> = f[k..].iter().map(|&v| v * v).collect();
        robust + 0.5 * pairwise_sum(&rest)
    }

    /// The cost at `f`, then SciPy's `scale_for_robust_loss_function`: `f` and the rows of the row-major `m x n`
    /// Jacobian `j` rescaled in place.
    pub(crate) fn scale(&self, f: &mut [f64], j: &mut [f64], n: usize) -> f64 {
        let k = self.split(f.len());
        let c2 = self.f_scale * self.f_scale;
        let mut rho0 = vec![0.0; f.len()];
        for (i, fi) in f.iter_mut().enumerate() {
            let v = *fi;
            if i >= k {
                rho0[i] = v * v;
                continue;
            }
            let u = v / self.f_scale;
            let z = u * u;
            rho0[i] = self.kind.rho0(z) * c2;
            let (r1, mut r2) = self.kind.rho12(z);
            r2 /= c2;
            let mut s = r1 + 2.0 * r2 * (v * v);
            if s < crate::common::EPS {
                s = crate::common::EPS;
            }
            let s = s.sqrt();
            *fi = v * (r1 / s);
            for e in &mut j[i * n..(i + 1) * n] {
                *e *= s;
            }
        }
        0.5 * pairwise_sum(&rho0)
    }
}

/// NumPy's pairwise summation (`np.sum` of a contiguous float64 array).
fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut s = -0.0;
        for &v in a {
            s += v;
        }
        s
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - n % 8 {
            for k in 0..8 {
                r[k] += a[i + k];
            }
            i += 8;
        }
        let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            s += a[i];
            i += 1;
        }
        s
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}
