//! All steady states of a polynomial model by homotopy continuation (SOLVER_GAPS G-17, opt-in; pkt-bif's own module,
//! BSD-3-Clause). Methods: the total-degree homotopy with the "gamma trick" ("Numerically Solving Polynomial
//! Systems with Bertini", SIAM 2013, doi:10.1137/1.9781611972702; for reaction networks "Homotopy continuation for
//! the steady states of chemical reaction networks", and the review cited as [S44], [S45] in SOLVER_GAPS).
//!
//! The rates `f(y) = S v(y)` (and rate rules) are read from the model as rational functions in the states:
//! assignments are inlined, constants are numbers, and every subexpression without a state is evaluated; a kinetic
//! law is a quotient `N_r / D_r` of polynomials (mass action: `D_r = 1`; Michaelis-Menten and integer Hill laws: a
//! polynomial denominator). A rate that is not rational in the states (a non-integer power of a state, a function
//! of a state, `time`) is refused. Conservation laws are the left null space of the rates' coefficient matrix
//! (columns: the monomials of the polynomial laws and one per rational law; `l · f ≡ 0`); for each, one rate (a
//! pivot state of the laws in reduced echelon form) is replaced by `l · y = l · y₀` with `y₀` the model's initial
//! states. Each other rate is cleared of its denominators (multiplied by the product of the distinct `D_r` it
//! reads). The square system `F` then has, by Bezout, at most `Π deg F_i` isolated roots; a root where a `D_r`
//! vanishes is no steady state (the clearing's) and is dropped (counted in `spurious`).
//!
//! From the start system `G_i = x_i^{d_i} - 1` (its `Π d_i` roots known) each root is followed along
//! `H(x, t) = (1 - t) γ G(x) + t F(x)` from t = 0 to 1 (γ a random unit complex number, which keeps the paths
//! apart with probability one): an RK4 predictor on `dx/dt = -H_x⁻¹ H_t`, a Newton corrector, an adaptive step. The
//! end points are polished by Newton on F, kept when F vanishes there to rounding, and deduplicated. A path that
//! leaves every bound (its root is at infinity) is counted as diverged, one that cannot be followed as failed: with
//! no failed path every isolated nonsingular root of F is found (with probability one); singular roots (multiple,
//! or on a positive-dimensional set) may be missed or found to lower accuracy. The report gives every count.
//!
//! Real roots (imaginary parts at rounding) are polished by Newton on the real system and labelled with the largest
//! real part of the eigenvalues of the Jacobian on the conservation class (`Pᵀ J P`, P an orthonormal basis of the
//! laws' null space).

use crate::complex::{cx, Complex, ONE, ZERO};
use crate::matrix::Matrix;
use pkt_model::error::CoreError;
use pkt_model::expr::{Expr, Op};
use pkt_model::model::Model;
use std::collections::{BTreeMap, HashMap};

/// Settings of [`all_steady_states`].
#[derive(Debug, Clone)]
pub struct HomotopyOptions {
    /// seed of γ
    pub seed: u64,
    /// the most paths (the Bezout number); above it the call is refused
    pub max_paths: usize,
    /// constants given other values than the model's (by id)
    pub constants: Vec<(String, f64)>,
    /// a path whose point leaves this norm is at infinity
    pub divergence: f64,
}

impl Default for HomotopyOptions {
    fn default() -> Self {
        HomotopyOptions { seed: 1, max_paths: 1 << 16, constants: vec![], divergence: 1e8 }
    }
}

/// A real steady state.
#[derive(Debug, Clone)]
pub struct SteadyState {
    /// the states, in model order
    pub y: Vec<f64>,
    /// the largest of `|f_i|` there
    pub residual: f64,
    /// the largest real part of the eigenvalues of the Jacobian on the conservation class (None: no free direction
    /// or the eigenvalues failed); negative: asymptotically stable
    pub max_real_eigenvalue: Option<f64>,
}

/// What [`all_steady_states`] found.
#[derive(Debug, Clone)]
pub struct AllSteadyStates {
    /// the state ids, in model order
    pub state_ids: Vec<String>,
    /// the conservation laws (rows over the states) and their totals at the initial states
    pub conservation: Vec<Vec<f64>>,
    pub totals: Vec<f64>,
    /// the Bezout number (paths followed)
    pub paths: usize,
    /// distinct finite roots (complex)
    pub finite: usize,
    /// paths that went to infinity
    pub diverged: usize,
    /// paths that could not be followed (none: the set is complete for isolated nonsingular roots)
    pub failed: usize,
    /// finite roots of the cleared system where a law's denominator vanishes (not steady states)
    pub spurious: usize,
    /// the distinct real roots, by the first state
    pub real: Vec<SteadyState>,
}

impl AllSteadyStates {
    /// The real roots with every state at least `-tol (1 + |y|)`.
    pub fn nonnegative(&self, tol: f64) -> Vec<&SteadyState> {
        self.real.iter().filter(|s| s.y.iter().all(|&v| v >= -tol * (1.0 + v.abs()))).collect()
    }
}

type Mono = Vec<u32>;
type Poly = BTreeMap<Mono, f64>;

fn konst(n: usize, c: f64) -> Poly {
    let mut p = Poly::new();
    if c != 0.0 {
        p.insert(vec![0; n], c);
    }
    p
}

fn as_const(p: &Poly) -> Option<f64> {
    match p.len() {
        0 => Some(0.0),
        1 => p.iter().next().and_then(|(m, &c)| m.iter().all(|&e| e == 0).then_some(c)),
        _ => None,
    }
}

fn padd(a: &Poly, b: &Poly, s: f64) -> Poly {
    let mut out = a.clone();
    for (m, &c) in b {
        *out.entry(m.clone()).or_insert(0.0) += s * c;
    }
    out.retain(|_, c| *c != 0.0);
    out
}

fn pmul(a: &Poly, b: &Poly) -> Poly {
    let mut out = Poly::new();
    for (ma, &ca) in a {
        for (mb, &cb) in b {
            let m: Mono = ma.iter().zip(mb).map(|(x, y)| x + y).collect();
            *out.entry(m).or_insert(0.0) += ca * cb;
        }
    }
    out.retain(|_, c| *c != 0.0);
    out
}

struct Reader<'a> {
    n: usize,
    states: HashMap<&'a str, usize>,
    values: HashMap<&'a str, f64>,
    assignments: HashMap<&'a str, &'a Expr>,
    memo: HashMap<String, Rat>,
}

/// A rational function: numerator, denominator.
type Rat = (Poly, Poly);

fn rnorm(n: usize, r: Rat) -> Rat {
    match as_const(&r.1) {
        Some(c) if c != 0.0 && c != 1.0 => (padd(&Poly::new(), &r.0, 1.0 / c), konst(n, 1.0)),
        _ => r,
    }
}

impl Reader<'_> {
    fn rat(&mut self, e: &Expr, depth: usize) -> Result<Rat, CoreError> {
        let n = self.n;
        let one = || konst(n, 1.0);
        let refuse = |what: String| CoreError::unsupported(format!("all steady states of a rate that is not rational in the states ({what})"), "homotopy");
        if depth > 10_000 {
            return Err(CoreError::Invalid("assignments refer to each other in a cycle".into()));
        }
        Ok(match e {
            Expr::Num(c) => (konst(n, *c), one()),
            Expr::Sym(s) => {
                if let Some(&i) = self.states.get(s.as_str()) {
                    let mut m = vec![0; n];
                    m[i] = 1;
                    (Poly::from([(m, 1.0)]), one())
                } else if let Some(&v) = self.values.get(s.as_str()) {
                    (konst(n, v), one())
                } else if let Some(&a) = self.assignments.get(s.as_str()) {
                    if let Some(p) = self.memo.get(s) {
                        return Ok(p.clone());
                    }
                    let p = self.rat(a, depth + 1)?;
                    self.memo.insert(s.clone(), p.clone());
                    p
                } else {
                    return Err(refuse(format!("the symbol {s}")));
                }
            }
            Expr::Op(op, args) => {
                let ps: Vec<Rat> = args.iter().map(|a| self.rat(a, depth + 1)).collect::<Result<_, _>>()?;
                let consts: Option<Vec<f64>> = ps.iter().map(|(a, b)| Some(as_const(a)? / as_const(b)?)).collect();
                let add = |a: &Rat, b: &Rat, sb: f64| -> Rat {
                    if a.1 == b.1 {
                        (padd(&a.0, &b.0, sb), a.1.clone())
                    } else {
                        (padd(&pmul(&a.0, &b.1), &pmul(&b.0, &a.1), sb), pmul(&a.1, &b.1))
                    }
                };
                let r = match op {
                    Op::Add => ps.iter().skip(1).fold(ps[0].clone(), |acc, p| add(&acc, p, 1.0)),
                    Op::Sub => add(&ps[0], &ps[1], -1.0),
                    Op::Neg => (padd(&Poly::new(), &ps[0].0, -1.0), ps[0].1.clone()),
                    Op::Mul => ps.iter().skip(1).fold(ps[0].clone(), |acc, p| (pmul(&acc.0, &p.0), pmul(&acc.1, &p.1))),
                    Op::Div => {
                        if ps[1].0.is_empty() {
                            return Err(refuse("a division by zero".into()));
                        }
                        (pmul(&ps[0].0, &ps[1].1), pmul(&ps[0].1, &ps[1].0))
                    }
                    Op::Pow => match (consts.as_ref().map(|c| (c[0], c[1])), consts_of(&ps[1])) {
                        (Some((a, b)), _) => (konst(n, libm::pow(a, b)), one()),
                        (None, Some(b)) if b.fract() == 0.0 && b.abs() <= 64.0 => {
                            let (mut nu, mut de) = (one(), one());
                            for _ in 0..b.abs() as u32 {
                                nu = pmul(&nu, &ps[0].0);
                                de = pmul(&de, &ps[0].1);
                            }
                            if b < 0.0 {
                                (de, nu)
                            } else {
                                (nu, de)
                            }
                        }
                        _ => return Err(refuse("a power of a state that is not an integer".into())),
                    },
                    _ => {
                        let Some(c) = consts else {
                            return Err(refuse(format!("{op:?} of a state")));
                        };
                        let v = match (op, c.as_slice()) {
                            (Op::Exp, [a]) => libm::exp(*a),
                            (Op::Ln, [a]) => libm::log(*a),
                            (Op::Log10, [a]) => libm::log10(*a),
                            (Op::Sqrt, [a]) => libm::sqrt(*a),
                            (Op::Abs, [a]) => a.abs(),
                            (Op::Sin, [a]) => libm::sin(*a),
                            (Op::Cos, [a]) => libm::cos(*a),
                            (Op::Min, a) => a.iter().copied().fold(f64::INFINITY, f64::min),
                            (Op::Max, a) => a.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                            _ => return Err(refuse(format!("{op:?}"))),
                        };
                        (konst(n, v), one())
                    }
                };
                rnorm(n, r)
            }
        })
    }
}

fn consts_of(r: &Rat) -> Option<f64> {
    Some(as_const(&r.0)? / as_const(&r.1)?)
}

/// A polynomial as monomials (coefficient, exponents), for evaluation.
struct Eq {
    terms: Vec<(f64, Mono)>,
    degree: u32,
}

impl Eq {
    fn of(p: &Poly) -> Eq {
        let terms: Vec<(f64, Mono)> = p.iter().map(|(m, &c)| (c, m.clone())).collect();
        let degree = terms.iter().map(|(_, m)| m.iter().sum::<u32>()).max().unwrap_or(0);
        Eq { terms, degree }
    }
    /// value and gradient at complex x
    fn eval(&self, x: &[Complex], grad: &mut [Complex]) -> Complex {
        grad.iter_mut().for_each(|g| *g = ZERO);
        let mut v = ZERO;
        for (c, m) in &self.terms {
            let pw: Vec<Complex> = m.iter().zip(x).map(|(&e, &xi)| cpow(xi, e)).collect();
            let all = pw.iter().fold(cx(*c, 0.0), |a, &b| a * b);
            v += all;
            for (j, &e) in m.iter().enumerate() {
                if e > 0 {
                    let rest = pw.iter().enumerate().filter(|(k, _)| *k != j).fold(cx(*c * f64::from(e), 0.0), |a, (_, &b)| a * b);
                    grad[j] += rest * cpow(x[j], e - 1);
                }
            }
        }
        v
    }
    /// the sum of the terms' moduli (the scale of rounding in the value)
    fn scale(&self, x: &[Complex]) -> f64 {
        self.terms.iter().map(|(c, m)| c.abs() * m.iter().zip(x).map(|(&e, xi)| libm::pow(xi.modulus(), f64::from(e))).product::<f64>()).sum()
    }
}

fn cpow(z: Complex, e: u32) -> Complex {
    let mut out = ONE;
    for _ in 0..e {
        out = out * z;
    }
    out
}

/// solve `a x = b` (n×n complex, row-major) by partial pivoting; None if singular
fn csolve(n: usize, a: &mut [Complex], b: &mut [Complex]) -> Option<()> {
    for k in 0..n {
        let p = (k..n).max_by(|&i, &j| a[i * n + k].modulus().total_cmp(&a[j * n + k].modulus()))?;
        if a[p * n + k].modulus() == 0.0 || !a[p * n + k].is_finite() {
            return None;
        }
        if p != k {
            for j in 0..n {
                a.swap(k * n + j, p * n + j);
            }
            b.swap(k, p);
        }
        for i in k + 1..n {
            let f = a[i * n + k] / a[k * n + k];
            if f != ZERO {
                for j in k..n {
                    let t = a[k * n + j];
                    a[i * n + j] -= f * t;
                }
                let t = b[k];
                b[i] -= f * t;
            }
        }
    }
    for k in (0..n).rev() {
        let mut s = b[k];
        for j in k + 1..n {
            s -= a[k * n + j] * b[j];
        }
        b[k] = s / a[k * n + k];
    }
    Some(())
}

fn norm(x: &[Complex]) -> f64 {
    x.iter().map(|z| z.modulus()).fold(0.0, f64::max)
}

/// The reduced echelon form of `a` (rows × cols, row-major) in place; the pivot columns.
fn rref(a: &mut [f64], rows: usize, cols: usize, tol: f64) -> Vec<usize> {
    let mut piv = vec![];
    let mut r = 0;
    for c in 0..cols {
        if r == rows {
            break;
        }
        let Some(p) = (r..rows).max_by(|&i, &j| a[i * cols + c].abs().total_cmp(&a[j * cols + c].abs())) else { break };
        if a[p * cols + c].abs() <= tol {
            continue;
        }
        for j in 0..cols {
            a.swap(r * cols + j, p * cols + j);
        }
        let d = a[r * cols + c];
        for j in 0..cols {
            a[r * cols + j] /= d;
        }
        for i in 0..rows {
            if i != r {
                let f = a[i * cols + c];
                if f != 0.0 {
                    for j in 0..cols {
                        a[i * cols + j] -= f * a[r * cols + j];
                    }
                }
            }
        }
        piv.push(c);
        r += 1;
    }
    piv
}

/// SplitMix64, for γ
fn splitmix(s: &mut u64) -> f64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// All steady states of `model` (module docs).
///
/// # Errors
///
/// [`CoreError::Unsupported`] for a model that is not rational, has events, algebraic rules, initial
/// assignments or a Bezout number above `o.max_paths`; [`CoreError::Input`] for an unknown constant.
pub fn all_steady_states(model: &Model, o: &HomotopyOptions) -> Result<AllSteadyStates, CoreError> {
    if !model.events.is_empty() || !model.algebraic_rules.is_empty() || !model.initial_assignments.is_empty() {
        return Err(CoreError::unsupported("all steady states with events, algebraic rules or initial assignments", "homotopy"));
    }
    let n = model.states.len();
    let state_ids: Vec<String> = model.states.iter().map(|s| s.id.clone()).collect();
    let mut values: HashMap<&str, f64> = HashMap::new();
    for c in model.constants.iter().chain(&model.discrete) {
        values.insert(c.id.as_str(), c.value.unwrap_or(f64::NAN));
    }
    for (id, v) in &o.constants {
        match values.get_mut(id.as_str()) {
            Some(x) => *x = *v,
            None => return Err(CoreError::Input(format!("{id} is no constant of the model"))),
        }
    }
    let mut rd = Reader {
        n,
        states: model.states.iter().enumerate().map(|(i, s)| (s.id.as_str(), i)).collect(),
        values,
        assignments: model.assignments.iter().map(|a| (a.target.as_str(), &a.math)).collect(),
        memo: HashMap::new(),
    };
    // f_i = P_i + Σ_r c_ir N_r / D_r: the polynomial part, the distinct rational laws and their coefficients
    let mut f: Vec<Poly> = vec![Poly::new(); n];
    let mut rats: Vec<Rat> = vec![];
    let mut coef: Vec<Vec<(usize, f64)>> = vec![vec![]; n];
    let mut add_rate = |i: usize, v: &Rat, c: f64, f: &mut Vec<Poly>| {
        if as_const(&v.1).is_some() {
            f[i] = padd(&f[i], &v.0, c);
        } else {
            let r = rats.iter().position(|x| x == v).unwrap_or_else(|| {
                rats.push(v.clone());
                rats.len() - 1
            });
            match coef[i].iter_mut().find(|e| e.0 == r) {
                Some(e) => e.1 += c,
                None => coef[i].push((r, c)),
            }
        }
    };
    for r in &model.reactions {
        let v = rd.rat(&r.rate, 0)?;
        for (sp, c) in &r.stoichiometry {
            let i = rd.states.get(sp.as_str()).copied().ok_or_else(|| CoreError::Invalid(format!("{sp} is no state")))?;
            add_rate(i, &v, *c, &mut f);
        }
    }
    for rr in &model.rate_rules {
        let i = rd.states.get(rr.target.as_str()).copied().ok_or_else(|| CoreError::Invalid(format!("{} is no state", rr.target)))?;
        let v = rd.rat(&rr.math, 0)?;
        add_rate(i, &v, 1.0, &mut f);
    }
    for c in &mut coef {
        c.retain(|e| e.1 != 0.0);
    }
    let nr = rats.len();
    let y0: Vec<f64> = model.states.iter().map(|s| s.initial.unwrap_or(f64::NAN)).collect();
    // conservation: the left null space of the coefficient matrix (rows f_i, columns monomials)
    let monos: Vec<Mono> = {
        let mut m: Vec<Mono> = f.iter().flat_map(|p| p.keys().cloned()).collect();
        m.sort();
        m.dedup();
        m
    };
    let nm = monos.len() + nr;
    let mut a = vec![0.0; nm * n];
    let mut big = 0.0f64;
    for (i, p) in f.iter().enumerate() {
        for (k, m) in monos.iter().enumerate() {
            let c = p.get(m).copied().unwrap_or(0.0);
            a[k * n + i] = c;
            big = big.max(c.abs());
        }
        for &(r, c) in &coef[i] {
            a[(monos.len() + r) * n + i] = c;
            big = big.max(c.abs());
        }
    }
    let piv = rref(&mut a, nm, n, 1e-12 * big.max(1.0));
    let free: Vec<usize> = (0..n).filter(|c| !piv.contains(c)).collect();
    let mut laws: Vec<Vec<f64>> = free
        .iter()
        .map(|&fc| {
            let mut l = vec![0.0; n];
            l[fc] = 1.0;
            for (r, &pc) in piv.iter().enumerate() {
                l[pc] = -a[r * n + fc];
            }
            l
        })
        .collect();
    let q = laws.len();
    let mut lr: Vec<f64> = laws.iter().flatten().copied().collect();
    let lpiv = rref(&mut lr, q, n, 1e-12);
    laws = (0..q).map(|j| lr[j * n..(j + 1) * n].to_vec()).collect();
    let totals: Vec<f64> = laws.iter().map(|l| l.iter().zip(&y0).map(|(a, b)| a * b).sum()).collect();
    let mut eqs: Vec<Eq> = vec![];
    for i in 0..n {
        if let Some(j) = lpiv.iter().position(|&p| p == i) {
            let mut p = konst(n, -totals[j]);
            for (k, &c) in laws[j].iter().enumerate() {
                if c != 0.0 {
                    let mut m = vec![0; n];
                    m[k] = 1;
                    p.insert(m, c);
                }
            }
            p.retain(|_, c| *c != 0.0);
            eqs.push(Eq::of(&p));
        } else {
            // cleared: P_i Π D + Σ_r c_ir N_r Π_{D ≠ D_r} D over the distinct denominators D of the laws it reads
            let mut dens: Vec<&Poly> = vec![];
            for &(r, _) in &coef[i] {
                if !dens.contains(&&rats[r].1) {
                    dens.push(&rats[r].1);
                }
            }
            let prod = |skip: Option<&Poly>| {
                let mut out = konst(n, 1.0);
                let mut skipped = false;
                for d in &dens {
                    if !skipped && Some(*d) == skip {
                        skipped = true;
                        continue;
                    }
                    out = pmul(&out, d);
                }
                out
            };
            let mut p = pmul(&f[i], &prod(None));
            for &(r, c) in &coef[i] {
                p = padd(&p, &pmul(&rats[r].0, &prod(Some(&rats[r].1))), c);
            }
            eqs.push(Eq::of(&p));
        }
    }
    let rates: Vec<Eq> = f.iter().map(Eq::of).collect();
    let rat_eqs: Vec<(Eq, Eq)> = rats.iter().map(|(a, b)| (Eq::of(a), Eq::of(b))).collect();
    // f and its Jacobian at x (the rational laws by the quotient rule)
    let rates_at = |x: &[Complex], jac: &mut [Complex]| -> Vec<Complex> {
        let mut g = vec![ZERO; n];
        let (mut gn, mut gd) = (vec![ZERO; n], vec![ZERO; n]);
        let vals: Vec<(Complex, Vec<Complex>)> = rat_eqs
            .iter()
            .map(|(nu, de)| {
                let (a, b) = (nu.eval(x, &mut gn), de.eval(x, &mut gd));
                let grad: Vec<Complex> = (0..n).map(|k| (gn[k] * b - a * gd[k]) / (b * b)).collect();
                (a / b, grad)
            })
            .collect();
        (0..n)
            .map(|i| {
                let mut v = rates[i].eval(x, &mut g);
                jac[i * n..(i + 1) * n].copy_from_slice(&g);
                for &(r, c) in &coef[i] {
                    v += vals[r].0.scale(c);
                    for k in 0..n {
                        jac[i * n + k] += vals[r].1[k].scale(c);
                    }
                }
                v
            })
            .collect()
    };
    let mut out =
        AllSteadyStates { state_ids, conservation: laws.clone(), totals, paths: 0, finite: 0, diverged: 0, failed: 0, spurious: 0, real: vec![] };
    if n == 0 {
        return Ok(out);
    }
    if eqs.iter().any(|e| e.degree == 0) {
        // a nonzero constant equation has no root; an identically zero one: not isolated
        return Err(CoreError::unsupported("all steady states of a system with a constant equation (no isolated roots)", "homotopy"));
    }
    let degs: Vec<u32> = eqs.iter().map(|e| e.degree).collect();
    let bezout = degs.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d as usize)).filter(|&b| b <= o.max_paths);
    let Some(bezout) = bezout else {
        return Err(CoreError::unsupported(format!("all steady states with a Bezout number above {}", o.max_paths), "homotopy"));
    };
    out.paths = bezout;
    let mut seed = o.seed;
    let th = 2.0 * std::f64::consts::PI * splitmix(&mut seed);
    let gamma = cx(libm::cos(th), libm::sin(th));
    let mut ends: Vec<Vec<Complex>> = vec![];
    let mut idx = vec![0u32; n];
    for _ in 0..bezout {
        let x0: Vec<Complex> = idx
            .iter()
            .zip(&degs)
            .map(|(&k, &d)| {
                let a = 2.0 * std::f64::consts::PI * f64::from(k) / f64::from(d);
                cx(libm::cos(a), libm::sin(a))
            })
            .collect();
        match track(&eqs, &degs, gamma, x0, o.divergence) {
            Track::End(x) => ends.push(x),
            Track::Diverged => out.diverged += 1,
            Track::Failed => out.failed += 1,
        }
        for (i, k) in idx.iter_mut().enumerate() {
            *k += 1;
            if *k < degs[i] {
                break;
            }
            *k = 0;
        }
    }
    // polish on F, keep the roots, deduplicate
    let mut roots: Vec<Vec<Complex>> = vec![];
    for x in ends {
        let Some(x) = polish(&eqs, x) else {
            out.failed += 1;
            continue;
        };
        if !roots.iter().any(|r| r.iter().zip(&x).all(|(a, b)| (*a - *b).modulus() <= 1e-7 * (1.0 + a.modulus()))) {
            roots.push(x);
        }
    }
    // a root where a law's denominator vanishes: the clearing's, not a steady state
    let mut gd = vec![ZERO; n];
    let (spurious, roots): (Vec<_>, Vec<_>) =
        roots.into_iter().partition(|x| rat_eqs.iter().any(|(_, de)| de.eval(x, &mut gd).modulus() <= 1e-8 * de.scale(x).max(1e-300)));
    out.spurious = spurious.len();
    out.finite = roots.len();
    for x in roots {
        if x.iter().any(|z| z.im.abs() > 1e-7 * (1.0 + z.re.abs())) {
            continue;
        }
        let xr: Vec<Complex> = x.iter().map(|z| cx(z.re, 0.0)).collect();
        let Some(xr) = polish(&eqs, xr) else { continue };
        let y: Vec<f64> = xr.iter().map(|z| z.re).collect();
        let mut jac = vec![ZERO; n * n];
        let fv = rates_at(&xr, &mut jac);
        let residual = fv.iter().map(|v| v.modulus()).fold(0.0, f64::max);
        let jr: Vec<f64> = jac.iter().map(|z| z.re).collect();
        let max_real_eigenvalue = reduced_max_real(&jr, &laws, n);
        out.real.push(SteadyState { y, residual, max_real_eigenvalue });
    }
    out.real.sort_by(|a, b| a.y.iter().zip(&b.y).map(|(p, q)| p.total_cmp(q)).find(|c| c.is_ne()).unwrap_or(std::cmp::Ordering::Equal));
    Ok(out)
}

enum Track {
    End(Vec<Complex>),
    Diverged,
    Failed,
}

/// H, H_x (row-major) and H_t at (x, t)
fn homotopy(eqs: &[Eq], degs: &[u32], gamma: Complex, x: &[Complex], t: f64, hx: &mut [Complex], hv: &mut [Complex], ht: &mut [Complex]) {
    let n = x.len();
    let mut g = vec![ZERO; n];
    for i in 0..n {
        let fv = eqs[i].eval(x, &mut g);
        let d = degs[i];
        let gv = cpow(x[i], d) - ONE;
        let gd = cpow(x[i], d - 1).scale(f64::from(d));
        hv[i] = (gamma * gv).scale(1.0 - t) + fv.scale(t);
        ht[i] = fv - gamma * gv;
        for j in 0..n {
            hx[i * n + j] = g[j].scale(t);
        }
        hx[i * n + i] += (gamma * gd).scale(1.0 - t);
    }
}

/// dx/dt at (x, t)
fn velocity(eqs: &[Eq], degs: &[u32], gamma: Complex, x: &[Complex], t: f64) -> Option<Vec<Complex>> {
    let n = x.len();
    let (mut hx, mut hv, mut ht) = (vec![ZERO; n * n], vec![ZERO; n], vec![ZERO; n]);
    homotopy(eqs, degs, gamma, x, t, &mut hx, &mut hv, &mut ht);
    let mut b: Vec<Complex> = ht.iter().map(|&v| -v).collect();
    csolve(n, &mut hx, &mut b)?;
    Some(b)
}

fn track(eqs: &[Eq], degs: &[u32], gamma: Complex, mut x: Vec<Complex>, divergence: f64) -> Track {
    let n = x.len();
    let (mut t, mut dt) = (0.0f64, 0.01f64);
    let mut ok_in_row = 0;
    while t < 1.0 {
        if dt < 1e-13 {
            return Track::Failed;
        }
        let h = dt.min(1.0 - t);
        // RK4 predictor
        let step = (|| {
            let k1 = velocity(eqs, degs, gamma, &x, t)?;
            let x2: Vec<Complex> = x.iter().zip(&k1).map(|(a, b)| *a + b.scale(0.5 * h)).collect();
            let k2 = velocity(eqs, degs, gamma, &x2, t + 0.5 * h)?;
            let x3: Vec<Complex> = x.iter().zip(&k2).map(|(a, b)| *a + b.scale(0.5 * h)).collect();
            let k3 = velocity(eqs, degs, gamma, &x3, t + 0.5 * h)?;
            let x4: Vec<Complex> = x.iter().zip(&k3).map(|(a, b)| *a + b.scale(h)).collect();
            let k4 = velocity(eqs, degs, gamma, &x4, t + h)?;
            Some((0..n).map(|i| x[i] + (k1[i] + k2[i].scale(2.0) + k3[i].scale(2.0) + k4[i]).scale(h / 6.0)).collect::<Vec<Complex>>())
        })();
        // Newton corrector at t + h: at most 3 iterations, the last update small
        let corrected = step.and_then(|mut y| {
            let (mut hx, mut hv, mut ht) = (vec![ZERO; n * n], vec![ZERO; n], vec![ZERO; n]);
            for it in 0..3 {
                homotopy(eqs, degs, gamma, &y, t + h, &mut hx, &mut hv, &mut ht);
                let mut b: Vec<Complex> = hv.iter().map(|&v| -v).collect();
                csolve(n, &mut hx, &mut b)?;
                let d = norm(&b);
                y.iter_mut().zip(&b).for_each(|(a, b)| *a += *b);
                if d <= 1e-10 * (1.0 + norm(&y)) {
                    return Some(y);
                }
                // the corrector must contract fast: else a shorter step
                if it == 2 || d > 1e-2 * (1.0 + norm(&y)) {
                    return None;
                }
            }
            None
        });
        match corrected {
            Some(y) => {
                x = y;
                t += h;
                if norm(&x) > divergence {
                    return Track::Diverged;
                }
                ok_in_row += 1;
                if ok_in_row >= 3 {
                    dt = (2.0 * dt).min(0.1);
                    ok_in_row = 0;
                }
            }
            None => {
                dt *= 0.5;
                ok_in_row = 0;
                // a path near t = 1 whose steps keep failing as it grows: going to infinity
                if norm(&x) > 1e4 && 1.0 - t < 1e-3 && dt < 1e-9 {
                    return Track::Diverged;
                }
            }
        }
    }
    Track::End(x)
}

/// Newton on F from x; the root when F vanishes to rounding there
fn polish(eqs: &[Eq], mut x: Vec<Complex>) -> Option<Vec<Complex>> {
    let n = x.len();
    let mut g = vec![ZERO; n];
    for _ in 0..50 {
        let mut a = vec![ZERO; n * n];
        let mut b = vec![ZERO; n];
        for i in 0..n {
            b[i] = -eqs[i].eval(&x, &mut g);
            a[i * n..(i + 1) * n].copy_from_slice(&g);
        }
        if csolve(n, &mut a, &mut b).is_none() {
            break;
        }
        let d = norm(&b);
        x.iter_mut().zip(&b).for_each(|(p, q)| *p += *q);
        if d <= 1e-15 * (1.0 + norm(&x)) {
            break;
        }
    }
    let ok = eqs.iter().all(|e| e.eval(&x, &mut g).modulus() <= 1e-9 * e.scale(&x).max(1e-300) + 1e-14);
    ok.then_some(x)
}

/// the largest real part of the eigenvalues of `Pᵀ J P` (J row-major n×n; P: orthonormal basis of the laws' null space)
fn reduced_max_real(j: &[f64], laws: &[Vec<f64>], n: usize) -> Option<f64> {
    // orthonormal rows: the laws, then the complement
    let mut basis: Vec<Vec<f64>> = vec![];
    let orth = |v: &mut Vec<f64>, basis: &Vec<Vec<f64>>| -> f64 {
        for b in basis {
            let d: f64 = v.iter().zip(b).map(|(p, q)| p * q).sum();
            v.iter_mut().zip(b).for_each(|(p, q)| *p -= d * q);
        }
        libm::sqrt(v.iter().map(|p| p * p).sum::<f64>())
    };
    for l in laws {
        let mut v = l.clone();
        let nv = orth(&mut v, &basis);
        if nv > 1e-12 {
            v.iter_mut().for_each(|p| *p /= nv);
            basis.push(v);
        }
    }
    let nl = basis.len();
    for i in 0..n {
        let mut v = vec![0.0; n];
        v[i] = 1.0;
        let nv = orth(&mut v, &basis);
        if nv > 1e-8 {
            v.iter_mut().for_each(|p| *p /= nv);
            basis.push(v);
        }
    }
    let p = &basis[nl..];
    let m = p.len();
    if m == 0 {
        return None;
    }
    let mut r = Matrix::zeros(m, m);
    for a in 0..m {
        for b in 0..m {
            let mut s = 0.0;
            for i in 0..n {
                let mut jp = 0.0;
                for k in 0..n {
                    jp += j[i * n + k] * p[b][k];
                }
                s += p[a][i] * jp;
            }
            r[(a, b)] = s;
        }
    }
    let ev = crate::linalg::eigenvalues(&r).ok()?;
    ev.iter().map(|z| z.re).reduce(f64::max)
}
