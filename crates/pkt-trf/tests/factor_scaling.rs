//! The dense factorisation under uniform scaling of the Jacobian over the whole exponent range: the singular values
//! scale with it (SciPy's `svd`, LAPACK's `gesdd`, rescales such matrices; faer's does not by itself: before the
//! rescaling in `factor` it failed to converge above about `1e154` and returned wrong values near `1e-200`).

use pkt_trf::factor::AugFactor;
use pkt_trf::{least_squares, Options, Problem, Status};

struct Linear {
    a: Vec<f64>,
    y: Vec<f64>,
}

const M: usize = 60;
const N: usize = 6;

/// Invented entries in [-1, 1).
fn linear() -> Linear {
    let mut s = 1u64;
    let mut r = move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    let a = (0..M * N).map(|_| r()).collect();
    let y = (0..M).map(|_| r()).collect();
    Linear { a, y }
}

impl Problem for Linear {
    fn m(&self) -> usize {
        M
    }
    fn n(&self) -> usize {
        N
    }
    fn residual(&mut self, x: &[f64], r: &mut [f64]) -> bool {
        for i in 0..M {
            r[i] = (0..N).map(|j| self.a[i * N + j] * x[j]).sum::<f64>() - self.y[i];
        }
        true
    }
    fn jacobian(&mut self, _: &[f64], j: &mut [f64]) -> bool {
        j.copy_from_slice(&self.a);
        true
    }
}

const SCALES: [f64; 10] = [1e-300, 1e-200, 1e-160, 1e-121, 1e-100, 1e121, 1e154, 1e160, 1e200, 1e300];

#[test]
fn singular_values_scale_with_the_jacobian() {
    let p = linear();
    let mut unit = AugFactor::new(M, N, false);
    unit.factor(&p.a, &[1.0; N], None, &p.y).unwrap();
    for k in SCALES {
        let j: Vec<f64> = p.a.iter().map(|v| v * k).collect();
        let mut f = AugFactor::new(M, N, false);
        f.factor(&j, &[1.0; N], None, &p.y).unwrap_or_else(|e| panic!("{k:e}: {e:?}"));
        for i in 0..N {
            let rel = (f.s()[i] / k - unit.s()[i]).abs() / unit.s()[0];
            assert!(rel < 1e-13, "{k:e}: s[{i}] {:e} ({rel:e})", f.s()[i] / k);
            // uf up to the sign of the singular vector pair
            assert!((f.uf()[i].abs() - unit.uf()[i].abs()).abs() < 1e-11, "{k:e}: uf[{i}]");
        }
    }
}

/// A Jacobian above `sqrt(f64::MAX)` used to end a run with `Status::LinAlg`, where SciPy 1.18.1 ends such a run
/// with a status of its own. Only that is asserted: at these magnitudes squares of `s` and of the steps leave the
/// `f64` range, and the runs are not SciPy's step for step.
#[test]
fn large_jacobians_run() {
    for k in [1e155, 1e160, 1e200, 1e300] {
        let mut p = linear();
        p.a.iter_mut().for_each(|v| *v *= k);
        let inf = [f64::INFINITY; N];
        let neg = [f64::NEG_INFINITY; N];
        let sol = least_squares(&mut p, &[0.5 / k; N], &neg, &inf, &Options::default()).unwrap();
        assert!(!matches!(sol.status, Status::LinAlg(_)), "{k:e}: {:?}", sol.status);
        println!("{k:e}: status {} nfev {} cost {}", sol.status.code(), sol.nfev, sol.cost);
    }
}
