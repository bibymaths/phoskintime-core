//! Geodesic acceleration (`Options::geodesic`, G-05) on invented problems: off is the SciPy port bit for bit; on, a
//! narrow canyon (Rosenbrock's residuals) and a sloppy sum-of-exponentials fit converge, from many starts, at least
//! as often as without.
use pkt_trf::{least_squares, Geodesic, Options, Problem, Structure};

struct Rosen;
impl Problem for Rosen {
    fn m(&self) -> usize {
        2
    }
    fn n(&self) -> usize {
        2
    }
    fn residual(&mut self, x: &[f64], r: &mut [f64]) -> bool {
        r[0] = 10.0 * (x[1] - x[0] * x[0]);
        r[1] = 1.0 - x[0];
        true
    }
    fn jacobian(&mut self, x: &[f64], j: &mut [f64]) -> bool {
        j.copy_from_slice(&[-20.0 * x[0], 10.0, -1.0, 0.0]);
        true
    }
}

/// y(t) = a e^{-k1 t} + b e^{-k2 t} at 30 times, data from a = 1, k1 = 0.3, b = 0.6, k2 = 2.5 (no noise).
struct Exp2 {
    t: Vec<f64>,
    y: Vec<f64>,
}
impl Exp2 {
    fn new() -> Self {
        let t: Vec<f64> = (0..30).map(|i| i as f64 * 0.2).collect();
        let y = t.iter().map(|&t| (-0.3 * t).exp() + 0.6 * (-2.5 * t).exp()).collect();
        Exp2 { t, y }
    }
}
impl Problem for Exp2 {
    fn m(&self) -> usize {
        self.t.len()
    }
    fn n(&self) -> usize {
        4
    }
    fn residual(&mut self, x: &[f64], r: &mut [f64]) -> bool {
        for (i, &t) in self.t.iter().enumerate() {
            r[i] = x[0] * (-x[1] * t).exp() + x[2] * (-x[3] * t).exp() - self.y[i];
        }
        true
    }
    fn jacobian(&mut self, x: &[f64], j: &mut [f64]) -> bool {
        for (i, &t) in self.t.iter().enumerate() {
            let (e1, e2) = ((-x[1] * t).exp(), (-x[3] * t).exp());
            j[i * 4..i * 4 + 4].copy_from_slice(&[e1, -x[0] * t * e1, e2, -x[2] * t * e2]);
        }
        true
    }
}

fn geo() -> Options {
    Options { geodesic: Some(Geodesic::default()), structure: Structure::Dense, ..Options::default() }
}

#[test]
fn off_is_unchanged_and_on_solves_the_canyon() {
    let x0 = [-1.2, 1.0];
    let inf = [f64::INFINITY; 2];
    let ninf = [f64::NEG_INFINITY; 2];
    let a = least_squares(&mut Rosen, &x0, &ninf, &inf, &Options::default()).unwrap();
    let b = least_squares(&mut Rosen, &x0, &ninf, &inf, &Options { geodesic: None, ..Options::default() }).unwrap();
    assert_eq!(a.x, b.x);
    assert_eq!(a.geodesic_steps, 0);
    let g = least_squares(&mut Rosen, &x0, &ninf, &inf, &geo()).unwrap();
    eprintln!("rosenbrock: plain nfev {} iters {}; geodesic nfev {} iters {} accelerated {}", a.nfev, a.iterations, g.nfev, g.iterations, g.geodesic_steps);
    assert!((g.x[0] - 1.0).abs() < 1e-6 && (g.x[1] - 1.0).abs() < 1e-6, "{:?}", g.x);
    assert!(g.geodesic_steps > 0);
    // bounded run (the trf_bounds path)
    let gb = least_squares(&mut Rosen, &x0, &[-5.0, -5.0], &[5.0, 5.0], &geo()).unwrap();
    assert!((gb.x[0] - 1.0).abs() < 1e-6 && (gb.x[1] - 1.0).abs() < 1e-6, "{:?}", gb.x);
}

#[test]
fn sloppy_fit_converges_at_least_as_often() {
    // 200 starts on a log-uniform grid around the truth, bounded positive; converged: cost below 1e-14
    let lb = [1e-3, 1e-3, 1e-3, 1e-3];
    let ub = [10.0, 10.0, 10.0, 10.0];
    let mut s = 12345u64;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut ok_plain, mut ok_geo, mut nfev_plain, mut nfev_geo) = (0, 0, 0, 0);
    for _ in 0..200 {
        let x0: Vec<f64> = (0..4).map(|_| 10f64.powf(-1.5 + 2.5 * rnd())).collect();
        let p = least_squares(&mut Exp2::new(), &x0, &lb, &ub, &Options { structure: Structure::Dense, ..Options::default() }).unwrap();
        let g = least_squares(&mut Exp2::new(), &x0, &lb, &ub, &geo()).unwrap();
        ok_plain += usize::from(p.cost < 1e-14);
        ok_geo += usize::from(g.cost < 1e-14);
        nfev_plain += p.nfev;
        nfev_geo += g.nfev;
    }
    eprintln!("exp2, 200 starts: converged plain {ok_plain}, geodesic {ok_geo}; nfev plain {nfev_plain}, geodesic {nfev_geo}");
    assert!(ok_geo >= ok_plain, "geodesic {ok_geo} < plain {ok_plain}");
}

#[test]
fn refused_with_a_loss_or_secant() {
    let o = Options { secant: 2, ..geo() };
    assert!(least_squares(&mut Rosen, &[-1.2, 1.0], &[-5.0; 2], &[5.0; 2], &o).is_err());
}
