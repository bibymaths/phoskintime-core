//! An independent reference for the rest state of an invented model: the combined system f(y; c(y)) = 0 (`c` the
//! initial assignments to constants and discrete variables) evaluated in double-double arithmetic from the parsed
//! model, without the core's compiler or tapes, and solved by Newton (central-difference Jacobian, dense LU). For
//! models at time 0 without events, rate rules or conservation laws.
use pkt_model::expr::{Expr, Op};
use pkt_model::Model;
use std::collections::HashMap;

/// hi + lo, |lo| <= ulp(hi) / 2
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dd(pub f64, pub f64);

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    (s, (a - (s - v)) + (b - v))
}

fn norm(a: f64, b: f64) -> Dd {
    if !a.is_finite() {
        return Dd(a, 0.0);
    }
    let s = a + b;
    Dd(s, b - (s - a))
}

impl std::ops::Add for Dd {
    type Output = Dd;
    fn add(self, o: Dd) -> Dd {
        let (s, e) = two_sum(self.0, o.0);
        let (t, f) = two_sum(self.1, o.1);
        let a = norm(s, e + t);
        norm(a.0, a.1 + f)
    }
}
impl std::ops::Neg for Dd {
    type Output = Dd;
    fn neg(self) -> Dd {
        Dd(-self.0, -self.1)
    }
}
impl std::ops::Sub for Dd {
    type Output = Dd;
    fn sub(self, o: Dd) -> Dd {
        self + -o
    }
}
impl std::ops::Mul for Dd {
    type Output = Dd;
    fn mul(self, o: Dd) -> Dd {
        let p = self.0 * o.0;
        let e = self.0.mul_add(o.0, -p);
        norm(p, e + (self.0 * o.1 + self.1 * o.0))
    }
}
impl std::ops::Div for Dd {
    type Output = Dd;
    fn div(self, o: Dd) -> Dd {
        let q1 = self.0 / o.0;
        if !q1.is_finite() {
            return Dd(q1, 0.0);
        }
        let r = self - o * Dd::of(q1);
        let q2 = r.0 / o.0;
        let r = r - o * Dd::of(q2);
        norm(q1, q2) + Dd::of(r.0 / o.0)
    }
}

impl Dd {
    pub fn of(a: f64) -> Dd {
        Dd(a, 0.0)
    }
    pub fn abs(self) -> Dd {
        if self.0 < 0.0 {
            -self
        } else {
            self
        }
    }
    fn lt(self, o: Dd) -> bool {
        self.0 < o.0 || (self.0 == o.0 && self.1 < o.1)
    }
    fn sqrt(self) -> Dd {
        if !(self.0 > 0.0) {
            return Dd::of(self.0.sqrt());
        }
        let s = Dd::of(self.0.sqrt());
        s + (self - s * s) / (s + s)
    }
    /// sum of the series whose first term is `term` and term n + 1 is `next(term n, n)`
    fn series(mut term: Dd, mut next: impl FnMut(Dd, u32) -> Dd) -> Dd {
        let mut sum = term;
        for n in 1..40 {
            term = next(term, n);
            sum = sum + term;
            if term.0.abs() <= 1e-34 * sum.0.abs() {
                break;
            }
        }
        sum
    }
    fn exp(self) -> Dd {
        if !(self.0.abs() < 700.0) {
            return Dd::of(self.0.exp());
        }
        const LN2: Dd = Dd(std::f64::consts::LN_2, 2.3190468138462996e-17);
        let k = (self.0 / LN2.0).round();
        let r = (self - LN2 * Dd::of(k)) * Dd::of(1.0 / 512.0);
        let mut s = Dd::series(Dd::of(1.0), |t, n| t * r / Dd::of(f64::from(n)));
        for _ in 0..9 {
            s = s * s;
        }
        let two = 2f64.powi(k as i32);
        Dd(s.0 * two, s.1 * two)
    }
    fn ln(self) -> Dd {
        if !(self.0 > 0.0 && self.0.is_finite()) {
            return Dd::of(self.0.ln());
        }
        let y = Dd::of(self.0.ln());
        y + self * (-y).exp() - Dd::of(1.0)
    }
    fn sin(self) -> Dd {
        const TAU: Dd = Dd(std::f64::consts::TAU, 2.4492935982947064e-16);
        let x = self - TAU * Dd::of((self.0 / TAU.0).round());
        let x2 = x * x;
        Dd::series(x, |t, n| -t * x2 / Dd::of(f64::from(2 * n * (2 * n + 1))))
    }
    fn pow(self, p: Dd) -> Dd {
        if p.1 == 0.0 && p.0.fract() == 0.0 && (0.0..=64.0).contains(&p.0) {
            return (0..p.0 as u32).fold(Dd::of(1.0), |a, _| a * self);
        }
        (p * self.ln()).exp()
    }
}

type Env<'a> = HashMap<&'a str, Dd>;

fn eval(e: &Expr, v: &Env) -> Dd {
    let truth = |b: bool| Dd::of(f64::from(u8::from(b)));
    match e {
        Expr::Num(x) => Dd::of(*x),
        Expr::Sym(s) if s == "time" => Dd::of(0.0),
        Expr::Sym(s) => v[s.as_str()],
        Expr::Op(op, a) => {
            let x: Vec<Dd> = a.iter().map(|a| eval(a, v)).collect();
            match op {
                Op::Add => x.iter().fold(Dd::of(0.0), |s, &x| s + x),
                Op::Mul => x.iter().fold(Dd::of(1.0), |s, &x| s * x),
                Op::Sub => x[0] - x[1],
                Op::Div => x[0] / x[1],
                Op::Neg => -x[0],
                Op::Pow => x[0].pow(x[1]),
                Op::Exp => x[0].exp(),
                Op::Ln => x[0].ln(),
                Op::Sqrt => x[0].sqrt(),
                Op::Abs => x[0].abs(),
                Op::Sin => x[0].sin(),
                Op::Min => x.iter().fold(x[0], |m, &x| if x.lt(m) { x } else { m }),
                Op::Max => x.iter().fold(x[0], |m, &x| if m.lt(x) { x } else { m }),
                Op::Gt => truth(x[1].lt(x[0])),
                Op::Piecewise => {
                    let mut k = 0;
                    loop {
                        if k + 1 >= x.len() {
                            break x.get(k).copied().unwrap_or(Dd::of(f64::NAN));
                        }
                        if x[k + 1].0 != 0.0 {
                            break x[k];
                        }
                        k += 2;
                    }
                }
                other => panic!("operator {other:?} is not in the invented models"),
            }
        }
    }
}

/// The rates dy/dt (state order) at `y`, the initial assignments to constants and discrete variables evaluated from
/// `y` first.
pub fn rates(m: &Model, y: &[Dd]) -> Vec<Dd> {
    assert!(m.rate_rules.is_empty() && m.events.is_empty());
    let mut v: Env = HashMap::new();
    for c in m.constants.iter().chain(&m.discrete) {
        v.insert(&c.id, Dd::of(c.value.unwrap_or(0.0)));
    }
    for (s, y) in m.states.iter().zip(y) {
        v.insert(&s.id, *y);
    }
    // initial assignments to non-states, then the assignments (a lookup of a symbol not yet set panics)
    for a in &m.initial_assignments {
        if !m.states.iter().any(|s| s.id == a.target) {
            let x = eval(&a.math, &v);
            v.insert(&a.target, x);
        }
    }
    for a in &m.assignments {
        let x = eval(&a.math, &v);
        v.insert(&a.target, x);
    }
    let mut f = vec![Dd::of(0.0); m.states.len()];
    let at: HashMap<&str, usize> = m.states.iter().enumerate().map(|(i, s)| (s.id.as_str(), i)).collect();
    for r in &m.reactions {
        let rate = eval(&r.rate, &v);
        for (s, n) in &r.stoichiometry {
            let i = at[s.as_str()];
            f[i] = f[i] + rate * Dd::of(*n);
        }
    }
    f
}

/// Newton on `rates(m, y) = 0` from `start` until the step is at most `1e-15 (1e-3 + |y|)` per state. None: a
/// singular Jacobian, a value that is not finite, or no convergence in 300 steps.
pub fn solve(m: &Model, start: &[f64]) -> Option<Vec<Dd>> {
    let n = start.len();
    let mut y: Vec<Dd> = start.iter().map(|&y| Dd::of(y)).collect();
    for _ in 0..300 {
        let f = rates(m, &y);
        let mut a = vec![Dd::of(0.0); n * n];
        for j in 0..n {
            let h = 1e-12 * y[j].0.abs().max(1e-4);
            let (mut up, mut down) = (y.clone(), y.clone());
            up[j] = up[j] + Dd::of(h);
            down[j] = down[j] - Dd::of(h);
            let width = up[j] - down[j];
            let (fu, fd) = (rates(m, &up), rates(m, &down));
            for i in 0..n {
                a[i * n + j] = (fu[i] - fd[i]) / width;
            }
        }
        let mut d: Vec<Dd> = f.iter().map(|&f| -f).collect();
        for k in 0..n {
            let p = (k..n).max_by(|&i, &j| a[i * n + k].0.abs().total_cmp(&a[j * n + k].0.abs()))?;
            if a[p * n + k].0 == 0.0 {
                return None;
            }
            if p != k {
                for j in 0..n {
                    a.swap(p * n + j, k * n + j);
                }
                d.swap(p, k);
            }
            for i in k + 1..n {
                let l = a[i * n + k] / a[k * n + k];
                if l.0 != 0.0 {
                    for j in k..n {
                        a[i * n + j] = a[i * n + j] - l * a[k * n + j];
                    }
                    d[i] = d[i] - l * d[k];
                }
            }
        }
        for k in (0..n).rev() {
            for j in k + 1..n {
                d[k] = d[k] - a[k * n + j] * d[j];
            }
            d[k] = d[k] / a[k * n + k];
        }
        let mut small = true;
        for (y, d) in y.iter_mut().zip(&d) {
            if !d.0.is_finite() {
                return None;
            }
            *y = *y + *d;
            small &= d.0.abs() <= 1e-15 * (1e-3 + y.0.abs());
        }
        if small {
            return Some(y);
        }
    }
    None
}
