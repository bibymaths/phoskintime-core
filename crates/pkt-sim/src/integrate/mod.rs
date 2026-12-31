//! Integrators: explicit, diagonally implicit and IMEX Runge-Kutta methods with a PID step controller (`rk`,
//! tableaux in `tableaux`), Radau5 and BDF (`multistep`), and LSODA (`lsoda`). The default SDIRK4 step is in
//! `solver::sdirk`.

pub mod dense_coeffs;
pub mod lsoda;
pub mod multistep;
pub mod extrapolation;
pub mod patankar;
pub mod rk;
pub mod rodas_coeffs;
pub mod rosenbrock;
pub mod tableaux;
pub mod tableaux_2019;
