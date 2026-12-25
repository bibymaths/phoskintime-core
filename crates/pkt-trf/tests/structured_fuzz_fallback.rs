//! Fuzz of the structured factorisation's fallbacks on invented degenerate problems: duplicated columns (local and
//! global), zero columns, nearly duplicated columns (the rank certificate must refuse), a block with fewer rows than
//! columns, huge and tiny scaling, non-finite entries, and a column that becomes zero during a run.
//!
//! Where the fallback is expected on every factorisation, the run with [`Structure::Forced`] / [`Structure::Auto`]
//! must report no structured factorisation and equal the [`Structure::Dense`] run bit for bit.

mod structured_cases;
mod structured_compare;

use pkt_trf::block::{Outcome, AUTO_MIN_N};
use pkt_trf::factor::{AugFactor, FactorError};
use pkt_trf::{least_squares, InputError, Options, Problem, Status, Structure};
use std::collections::BTreeMap;
use structured_cases::*;
use structured_compare::*;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Healthy,
    /// two equal columns in one block
    Duplicate,
    /// two equal global columns
    DuplicateGlobal,
    /// a parameter no residual depends on
    Zero,
    /// two columns equal up to a relative `δ` per row
    Near(f64),
    /// every column scaled by `k` (the squared singular values leave the range the Jacobi SVD is used in)
    ScaleAll(f64),
    /// one column scaled by `k`
    ScaleColumn(f64),
    /// a block with fewer rows than columns
    FewRows,
}

impl Kind {
    fn outcomes(self) -> &'static [Outcome] {
        use Outcome::*;
        match self {
            Kind::Healthy => &[Structured],
            Kind::Duplicate | Kind::DuplicateGlobal | Kind::Near(_) => &[RankUncertain, Singular],
            Kind::Zero | Kind::FewRows => &[Singular],
            Kind::ScaleAll(_) => &[NonFinite],
            // a column of tiny norm can also leave the Jacobi rotations without convergence
            Kind::ScaleColumn(_) => &[RankUncertain, Singular, NonFinite, NoConvergence],
        }
    }
}

/// Residuals `exp(0.3 z) + 0.1 z - y` with `z = a · x` per row, and a prior `(x_j - mu_j) w_j` per parameter that
/// is not part of the degeneracy.
#[derive(Clone)]
struct Degen {
    n: usize,
    rows: Vec<(Vec<(usize, f64)>, f64)>,
    priors: Vec<(usize, f64, f64)>,
    x0: Vec<f64>,
    /// (Jacobian evaluation, counted from 1, and the entry's value)
    poison: Option<(usize, f64)>,
    jacobians: usize,
}

impl Degen {
    fn new(seed: u64, kind: Kind, large: bool) -> Degen {
        let mut r = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ 0x51);
        let nb = if large { r.int(9, 12) } else { r.int(3, 6) };
        let (bmin, bmax) = if large { (4, 7) } else { (2, 5) };
        let ng = if kind == Kind::DuplicateGlobal { r.int(2, 3) } else { r.int(0, 3) };
        let sizes: Vec<usize> = (0..nb).map(|_| r.int(bmin, bmax)).collect();
        let n = sizes.iter().sum::<usize>() + ng;
        let mut perm: Vec<usize> = (0..n).collect();
        r.shuffle(&mut perm);
        let (local, global) = perm.split_at(n - ng);
        let victim = &local[..sizes[0]]; // the first block's columns
        let (a, b) = match kind {
            Kind::DuplicateGlobal => (global[0], global[1]),
            _ => (victim[0], victim[1]),
        };
        let mut rows = Vec::new();
        let mut k = 0;
        for (bi, &bs) in sizes.iter().enumerate() {
            let cols = &local[k..k + bs];
            k += bs;
            let nr = if kind == Kind::FewRows && bi == 0 { bs - 1 } else { 3 * bs + r.int(0, 3) };
            for _ in 0..nr {
                let mut row: Vec<(usize, f64)> = cols.iter().map(|&c| (c, r.s())).collect();
                row.extend(global.iter().map(|&g| (g, 0.5 * r.s())));
                rows.push((row, 0.0));
            }
        }
        let jitter = if let Kind::Near(d) = kind { d } else { 0.0 };
        for (row, _) in &mut rows {
            if matches!(kind, Kind::Duplicate | Kind::DuplicateGlobal | Kind::Near(_)) {
                let va = row.iter().find(|e| e.0 == a).map(|e| e.1);
                if let Some(va) = va {
                    let u = r.s();
                    row.iter_mut().find(|e| e.0 == b).unwrap().1 = va * (1.0 + jitter * u);
                }
            }
            if kind == Kind::Zero {
                row.retain(|e| e.0 != a);
            }
        }
        // parameters without a prior: those of the degeneracy
        let free: Vec<usize> = match kind {
            Kind::Duplicate | Kind::DuplicateGlobal | Kind::Near(_) => vec![a, b],
            Kind::Zero => vec![a],
            Kind::FewRows => victim.to_vec(),
            _ => Vec::new(),
        };
        let mut x_true: Vec<f64> = (0..n).map(|_| r.s()).collect();
        let mut priors: Vec<(usize, f64, f64)> =
            (0..n).filter(|j| !free.contains(j)).map(|j| (j, x_true[j] + 0.3 * r.s(), 0.2 + 0.3 * r.u())).collect();
        for (row, y) in &mut rows {
            let z: f64 = row.iter().map(|&(c, v)| v * x_true[c]).sum();
            *y = (0.3 * z).exp() + 0.1 * z + 0.05 * r.s();
        }
        let mut x0: Vec<f64> = x_true.iter().map(|v| v + 0.8 * r.s()).collect();
        // scaling: x -> x / k, coefficients -> coefficients * k (the residuals are unchanged)
        let (scaled, k): (Vec<usize>, f64) = match kind {
            Kind::ScaleAll(k) => ((0..n).collect(), k),
            Kind::ScaleColumn(k) => (vec![a], k),
            _ => (Vec::new(), 1.0),
        };
        for &c in &scaled {
            x0[c] /= k;
            x_true[c] /= k;
        }
        for (row, _) in &mut rows {
            for e in row.iter_mut() {
                if scaled.contains(&e.0) {
                    e.1 *= k;
                }
            }
        }
        for p in &mut priors {
            if scaled.contains(&p.0) {
                p.1 /= k;
                p.2 *= k;
            }
        }
        r.shuffle(&mut rows);
        Degen { n, rows, priors, x0, poison: None, jacobians: 0 }
    }

    /// The problem at `x0` as a [`Linear`] (for the factorisation level).
    fn linear(&self, diag_value: f64) -> Linear {
        let mut p = self.clone();
        let (m, n) = (p.m(), p.n);
        let (mut j, mut f) = (vec![0.0; m * n], vec![0.0; m]);
        p.residual(&self.x0, &mut f);
        p.jacobian(&self.x0, &mut j);
        Linear { m, n, j, f, d: vec![1.0; n], diag: vec![diag_value; n], blocks: Vec::new(), global: Vec::new() }
    }
}

impl Problem for Degen {
    fn m(&self) -> usize {
        self.rows.len() + self.priors.len()
    }
    fn n(&self) -> usize {
        self.n
    }
    fn residual(&mut self, x: &[f64], r: &mut [f64]) -> bool {
        for (i, (row, y)) in self.rows.iter().enumerate() {
            let z: f64 = row.iter().map(|&(c, v)| v * x[c]).sum();
            r[i] = (0.3 * z).exp() + 0.1 * z - y;
        }
        for (i, &(j, mu, w)) in self.priors.iter().enumerate() {
            r[self.rows.len() + i] = (x[j] - mu) * w;
        }
        true
    }
    fn jacobian(&mut self, x: &[f64], jac: &mut [f64]) -> bool {
        let n = self.n;
        jac.iter_mut().for_each(|v| *v = 0.0);
        for (i, (row, _)) in self.rows.iter().enumerate() {
            let z: f64 = row.iter().map(|&(c, v)| v * x[c]).sum();
            let e = 0.3 * (0.3 * z).exp() + 0.1;
            for &(c, v) in row {
                jac[i * n + c] = e * v;
            }
        }
        for (i, &(j, _, w)) in self.priors.iter().enumerate() {
            jac[(self.rows.len() + i) * n + j] = w;
        }
        self.jacobians += 1;
        if let Some((at, v)) = self.poison {
            if at == self.jacobians {
                jac[(at * 7) % jac.len()] = v;
            }
        }
        true
    }
}

const KINDS: [Kind; 14] = [
    Kind::Duplicate,
    Kind::DuplicateGlobal,
    Kind::Zero,
    Kind::Near(1e-15),
    Kind::Near(1e-14),
    Kind::Near(1e-13),
    Kind::ScaleAll(1e150),
    Kind::ScaleAll(1e-150),
    Kind::ScaleAll(1e160),
    Kind::ScaleColumn(1e200),
    Kind::ScaleColumn(1e-200),
    Kind::ScaleColumn(1e16),
    Kind::ScaleColumn(1e-16),
    Kind::FewRows,
];

/// Every factorisation of a degenerate problem falls back, and the run is the dense run bit for bit.
#[test]
fn degenerate_runs_equal_dense_bit_for_bit() {
    let mut outcomes: BTreeMap<String, usize> = BTreeMap::new();
    let (mut fallbacks, mut runs, mut auto_fallbacks, mut bounded_runs) = (0usize, 0usize, 0usize, 0usize);
    for seed in 0..900u64 {
        let kind = KINDS[seed as usize % KINDS.len()];
        let large = seed % 7 == 0;
        let p = Degen::new(seed, kind, large);
        let n = p.n;
        let tag = format!("seed {seed} {kind:?} n {n}");
        // the factorisation at the start
        let c = p.linear(0.0);
        let structure = if large && n >= AUTO_MIN_N { Structure::Auto } else { Structure::Forced };
        let mut fd = AugFactor::with_structure(c.m, c.n, false, Structure::Dense);
        fd.factor(&c.j, &c.d, None, &c.f).unwrap();
        let mut fs = AugFactor::with_structure(c.m, c.n, false, structure);
        fs.factor(&c.j, &c.d, None, &c.f).unwrap();
        let o = fs.outcome().unwrap();
        assert!(kind.outcomes().contains(&o), "{tag}: {o:?}");
        *outcomes.entry(format!("{kind:?} {o:?}")).or_insert(0) += 1;
        same_subproblem_bits(&c, &fd, &fs);
        // the whole run; a zero column stays zero with bounds (g = 0, so no diagonal row), the others may be
        // completed by the Coleman-Li diagonal and are run unbounded only
        let bounded = kind == Kind::Zero && seed % 2 == 0;
        let (lb, ub): (Vec<f64>, Vec<f64>) = if bounded {
            p.x0.iter().map(|&v| (v - 1.0, v + 1.0)).unzip()
        } else {
            (vec![f64::NEG_INFINITY; n], vec![f64::INFINITY; n])
        };
        let mut opt = Options { structure: Structure::Dense, max_nfev: Some(60), ..Options::default() };
        let d = least_squares(&mut p.clone(), &p.x0, &lb, &ub, &opt).unwrap();
        opt.structure = structure;
        let s = least_squares(&mut p.clone(), &p.x0, &lb, &ub, &opt).unwrap();
        assert_eq!(s.structured_factorizations, 0, "{tag}: the fallback was not taken");
        assert_eq!(s.dense_factorizations, d.dense_factorizations, "{tag}");
        same_run_bits(&d, &s, &tag);
        fallbacks += s.dense_factorizations;
        auto_fallbacks += if structure == Structure::Auto { s.dense_factorizations } else { 0 };
        bounded_runs += bounded as usize;
        runs += 1;
    }
    println!(
        "{runs} degenerate runs, {fallbacks} factorisations fell back ({auto_fallbacks} under Auto, {bounded_runs} \
         bounded runs); outcomes at the start {outcomes:?}"
    );
    assert!(fallbacks >= runs && auto_fallbacks > 0 && bounded_runs > 0);
}

/// A non-finite Jacobian entry: refused at the start, `JacobianFailed` later, the same in every structure.
#[test]
fn non_finite_jacobian_entries() {
    let (mut at_start, mut later) = (0, 0);
    for seed in 0..120u64 {
        let v = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY][seed as usize % 3];
        let at = 1 + (seed as usize / 3) % 3;
        let mut p = Degen::new(seed + 2000, Kind::Healthy, seed % 5 == 0);
        p.poison = Some((at, v));
        let n = p.n;
        let (lb, ub) = (vec![f64::NEG_INFINITY; n], vec![f64::INFINITY; n]);
        let mut o = Options { structure: Structure::Dense, ..Options::default() };
        let d = least_squares(&mut p.clone(), &p.x0, &lb, &ub, &o);
        for st in [Structure::Forced, Structure::Auto] {
            o.structure = st;
            let s = least_squares(&mut p.clone(), &p.x0, &lb, &ub, &o);
            let tag = format!("seed {seed} at {at} {v} {st:?}");
            if at == 1 {
                assert_eq!(d.as_ref().unwrap_err(), &InputError::StartJacobian, "{tag}");
                assert_eq!(s.unwrap_err(), InputError::StartJacobian, "{tag}");
                at_start += 1;
            } else {
                let (d, s) = (d.as_ref().unwrap(), s.unwrap());
                if d.status != Status::JacobianFailed {
                    continue; // converged before that evaluation
                }
                assert_eq!(s.status, Status::JacobianFailed, "{tag}");
                assert_eq!((d.nfev, d.njev, d.iterations), (s.nfev, s.njev, s.iterations), "{tag}");
                assert!((s.cost - d.cost).abs() <= 1e-10 * d.cost, "{tag}");
                later += 1;
            }
        }
    }
    println!("non-finite Jacobian: {at_start} refused at the start, {later} runs stopped later");
    assert!(at_start > 50 && later > 100);
}

/// Non-finite residuals, scaling or diagonal given to the factorisation itself (the solver passes none of them).
#[test]
fn non_finite_factorisation_inputs() {
    let mut fallbacks = 0;
    for seed in 0..60u64 {
        let p = Degen::new(seed + 3000, Kind::Healthy, false);
        let v = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY][seed as usize % 3];
        let mut c = p.linear(0.25);
        let row = seed as usize % c.m;
        c.f[row] = v;
        // the residual: the structured attempt refuses, the dense factorisation carries the value through
        for aug in [false, true] {
            let (fd, fs) = factors(&c, aug);
            assert_eq!(fs.outcome(), Some(Outcome::NonFinite), "seed {seed}");
            same_subproblem_bits(&c, &fd, &fs);
            fallbacks += 1;
        }
        c.f[row] = 1.0;
        let col = seed as usize % c.n;
        for which in 0..2 {
            let (mut d, mut diag) = (c.d.clone(), c.diag.clone());
            if which == 0 {
                d[col] = v;
            } else {
                diag[col] = v.abs();
            }
            for st in [Structure::Dense, Structure::Forced] {
                let mut fac = AugFactor::with_structure(c.m, c.n, true, st);
                assert_eq!(fac.factor(&c.j, &d, Some(&diag), &c.f), Err(FactorError::NonFinite), "seed {seed} {st:?}");
            }
        }
    }
    assert_eq!(fallbacks, 120);
}

/// Over a sweep of nearly duplicated columns: whenever the structured path is taken, its rank bounds enclose the
/// dense singular values and the subproblem agrees; below `δ = 1e-13` it is never taken, above `1e-6` always.
#[test]
fn certificate_near_the_threshold() {
    let mut taken: BTreeMap<i32, (usize, usize)> = BTreeMap::new();
    let mut worst = Worst::default();
    for exp in -17..=-3 {
        for seed in 0..25u64 {
            let p = Degen::new(seed + 4000, Kind::Near(10f64.powi(exp)), false);
            let c = p.linear(0.0);
            let (fd, fs) = factors(&c, false);
            let e = taken.entry(exp).or_insert((0, 0));
            e.1 += 1;
            if fs.is_structured() {
                e.0 += 1;
                let s = fd.s();
                let (smax, smin) = (s[0], s[s.len() - 1]);
                let (lo, up) = fs.block().unwrap().bounds;
                // the dense values carry an absolute rounding error of a few eps smax
                assert!(lo <= smin + 64.0 * f64::EPSILON * smax, "1e{exp} seed {seed}: {lo:e} > s_min {smin:e}");
                assert!(up >= smax * (1.0 - 1e-12), "1e{exp} seed {seed}: {up:e} < s_max {smax:e}");
                compare(&c, &fd, &fs, &mut worst);
            } else {
                assert!(Kind::Near(0.0).outcomes().contains(&fs.outcome().unwrap()));
                same_subproblem_bits(&c, &fd, &fs);
            }
        }
    }
    println!("(structured, cases) per log10 δ: {taken:?}; {worst:?}");
    for (&exp, &(yes, all)) in &taken {
        if exp <= -13 {
            assert_eq!(yes, 0, "δ 1e{exp}");
        }
        if exp >= -6 {
            assert_eq!(yes, all, "δ 1e{exp}");
        }
    }
}

/// One workspace taken through healthy and degenerate problems of one shape gives what a fresh workspace gives (the
/// cached global set and the buffers of a failed attempt do not leak into the next).
#[test]
fn reused_workspace_after_fallbacks() {
    let mut fallbacks = 0;
    for seed in 0..40u64 {
        let base = linear(seed + 5000, 5, 2, 8, 3, Special::None);
        let (m, n) = (base.m, base.n);
        let col = base.blocks[0][0];
        let mut zeroed = base.j.clone();
        let mut dup = base.j.clone();
        let mut coupled = base.j.clone();
        for i in 0..m {
            zeroed[i * n + col] = 0.0;
            dup[i * n + base.blocks[1][1]] = dup[i * n + base.blocks[1][0]];
        }
        // couples two blocks: another pattern, another structure
        let row = (0..m).find(|&i| base.j[i * n + col] != 0.0).unwrap();
        coupled[row * n + base.blocks[2][0]] = 0.5;
        let mut reused = AugFactor::with_structure(m, n, false, Structure::Forced);
        for (step, j) in [&base.j, &zeroed, &base.j, &dup, &coupled, &base.j, &base.j].into_iter().enumerate() {
            let mut fresh = AugFactor::with_structure(m, n, false, Structure::Forced);
            reused.factor(j, &base.d, None, &base.f).unwrap();
            fresh.factor(j, &base.d, None, &base.f).unwrap();
            assert_eq!(reused.outcome(), fresh.outcome(), "seed {seed} step {step}");
            fallbacks += !reused.is_structured() as usize;
            let k = reused.k();
            let (mut suf, mut w) = (vec![0.0; k], vec![0.0; k]);
            for delta in [1e-2, 1.0] {
                let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
                let x = pkt_trf::common::solve_lsq_trust_region(n, m, &reused, delta, 0.0, &mut a, &mut suf, &mut w);
                let y = pkt_trf::common::solve_lsq_trust_region(n, m, &fresh, delta, 0.0, &mut b, &mut suf, &mut w);
                assert_eq!(x, y, "seed {seed} step {step}");
                assert!(a.iter().zip(&b).all(|(u, v)| u.to_bits() == v.to_bits()), "seed {seed} step {step}");
            }
        }
    }
    println!("reused workspaces: {fallbacks} fallbacks in between");
    assert!(fallbacks >= 80);
}

/// A column that becomes zero during a run (`max(0, x_k) + 1`): structured first, dense after, the dense run's
/// decisions.
#[test]
fn structure_lost_during_a_run() {
    struct Switch(Degen);
    impl Problem for Switch {
        fn m(&self) -> usize {
            self.0.m() + 1
        }
        fn n(&self) -> usize {
            self.0.n + 1
        }
        fn residual(&mut self, x: &[f64], r: &mut [f64]) -> bool {
            let (n, m) = (self.0.n, self.0.m());
            self.0.residual(&x[..n], &mut r[..m]);
            r[m] = x[n].max(0.0) + 1.0;
            true
        }
        fn jacobian(&mut self, x: &[f64], jac: &mut [f64]) -> bool {
            let (n, m) = (self.0.n, self.0.m());
            let mut inner = vec![0.0; m * n];
            self.0.jacobian(&x[..n], &mut inner);
            jac.iter_mut().for_each(|v| *v = 0.0);
            for i in 0..m {
                jac[i * (n + 1)..i * (n + 1) + n].copy_from_slice(&inner[i * n..(i + 1) * n]);
            }
            jac[m * (n + 1) + n] = if x[n] > 0.0 { 1.0 } else { 0.0 };
            true
        }
    }
    let (mut mixed, mut structured, mut dense, mut worst) = (0, 0, 0, (0.0f64, 0.0f64));
    for seed in 0..100u64 {
        let p = Degen::new(seed + 6000, Kind::Healthy, false);
        let n = p.n + 1;
        let mut x0 = p.x0.clone();
        x0.push(0.05);
        let (lb, ub) = (vec![f64::NEG_INFINITY; n], vec![f64::INFINITY; n]);
        let mut o = Options { structure: Structure::Dense, ..Options::default() };
        let d = least_squares(&mut Switch(p.clone()), &x0, &lb, &ub, &o).unwrap();
        o.structure = Structure::Forced;
        let s = least_squares(&mut Switch(p.clone()), &x0, &lb, &ub, &o).unwrap();
        let w = same_run_close(&d, &s, &format!("seed {seed}"));
        worst = (worst.0.max(w.0), worst.1.max(w.1));
        mixed += (s.structured_factorizations > 0 && s.dense_factorizations > 0) as usize;
        structured += s.structured_factorizations;
        dense += s.dense_factorizations;
    }
    println!(
        "structure lost: {mixed} of 100 runs mixed ({structured} structured, {dense} dense); worst cost rel {:.1e}, \
         x {:.1e} of its tolerance",
        worst.0, worst.1
    );
    assert!(mixed >= 60);
}
