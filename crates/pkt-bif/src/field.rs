//! The vector field every algorithm works on: f(u, p) with u the (reduced) state and p the continuation
//! parameters. Phase 0 implements it for compiled models (`view`, exact tape derivatives); the analytic test models
//! implement it by hand, so phases 2 and 3 can be built and tested before phase 0 lands.

/// A smooth vector field `f(u, p)` with exact derivatives. Dense column-major for `jac` / `jac_p`.
pub trait VectorField {
    /// Dimension of the state u.
    fn n(&self) -> usize;
    /// Number of parameters p.
    fn n_params(&self) -> usize;
    /// `out = f(u, p)`.
    fn f(&self, u: &[f64], p: &[f64], out: &mut [f64]);
    /// `out = ∂f/∂u` (n × n, column-major).
    fn jac(&self, u: &[f64], p: &[f64], out: &mut [f64]);
    /// `out = ∂f/∂p` (n × n_params, column-major).
    fn jac_p(&self, u: &[f64], p: &[f64], out: &mut [f64]);
    /// `out = B(v, w) = Σ ∂²f/∂u_j∂u_k v_j w_k` (exact).
    fn d2(&self, u: &[f64], p: &[f64], v: &[f64], w: &[f64], out: &mut [f64]);
    /// `out = C(v, w, z)` (exact third derivative in directions v, w, z).
    fn d3(&self, u: &[f64], p: &[f64], v: &[f64], w: &[f64], z: &[f64], out: &mut [f64]);
}
