//! The tangent model (SOLVER_GAPS G-10, second-order sensitivities, opt-in): the model augmented with the forward
//! sensitivity of every state, assignment and observable along a direction `v` in the constants, as ordinary
//! states, assignments and constants. Its forward sensitivities with respect to the original constants are then the
//! second derivatives of the original model along `v`: `d s_y / d p_j = ∂²y / ∂p_j ∂v` (forward-over-forward).
//!
//! For a direction `v` (the new constants `<prefix>v__<p>`, one per constant `p`, default 0) and every state `y`,
//! assignment `a` and observable `o` of the model:
//!
//! - state `<prefix><y>`, initial 0 (or the tangent of `y`'s initial assignment), with the rate rule
//!   `d/dt <prefix><y> = Σ_r S_yr ∇v_r · (s, v)` (reactions) or `∇g · (s, v)` (a rate rule `g`);
//! - assignment `<prefix><a> = ∇a · (s, v)`, after the originals, in their order;
//! - assignment `<prefix><o> = ∇o · (s, v)` for each observable's quantity.
//!
//! The derivatives are symbolic and exact: sums, products, quotients, powers, the elementary functions; `abs`,
//! `min`, `max` and `piecewise` take the derivative of the branch they select (one-sided at a switch); `floor`,
//! `ceil`, `factorial` and comparisons have derivative 0. The tangent states are integrated with the model, so their
//! values carry the run's tolerance (they are the continuous sensitivities, not the discretisation's).
//!
//! `delay(x, d)` (SOLVER_GAPS G-11, forward mode): its tangent is `x'(t - d) - ẋ(t - d) d'`, written without a
//! delay inside a delay's argument (assignments inlined, every symbol that varies in time delayed, inner delays'
//! times added: [`shift`]); `ẋ` from the states' rates. Before the run's start the history is constant, so the
//! second term is switched off there: the tangent model of a model with `delay()` has one more constant, `<prefix>t0`
//! (default 0), which must be the run's t0.
//! A delay `d` that varies in time is refused.
//!
//! Refused: events, algebraic rules, a steady-state start, an initial assignment to a constant or a
//! discrete variable, and a symbol that is not a constant, discrete variable, state, assignment or `time` (for
//! example a reaction id).

use crate::error::CoreError;
use crate::expr::{Expr, Op};
use crate::model::{Assign, Model, StateDef, Valued};
use std::collections::HashMap;

/// The tangent model of `model` (module docs), the new names starting with `prefix` (which must not start any
/// existing id).
///
/// # Errors
///
/// [`CoreError::Unsupported`] for a refused construct, [`CoreError::Input`] for a prefix that names an existing id
/// or an unknown symbol.
pub fn tangent_model(model: &Model, prefix: &str) -> Result<Model, CoreError> {
    if !model.events.is_empty() {
        return Err(CoreError::unsupported("the tangent model of a model with events", "tangent"));
    }
    if !model.algebraic_rules.is_empty() {
        return Err(CoreError::unsupported("the tangent model of a model with algebraic rules", "tangent"));
    }
    if model.steady_state.is_some() {
        return Err(CoreError::unsupported("the tangent model of a steady-state start", "tangent"));
    }
    let ids = model
        .constants
        .iter()
        .map(|c| &c.id)
        .chain(model.discrete.iter().map(|c| &c.id))
        .chain(model.states.iter().map(|s| &s.id))
        .chain(model.assignments.iter().map(|a| &a.target))
        .chain(model.reactions.iter().map(|r| &r.id))
        .chain(model.observables.iter().map(|o| &o.id));
    let mut known: HashMap<String, Option<Expr>> = HashMap::new();
    for id in ids {
        if id.starts_with(prefix) {
            return Err(CoreError::Input(format!("the tangent prefix {prefix:?} starts the id {id:?}")));
        }
    }
    let vname = |p: &str| format!("{prefix}v__{p}");
    for c in &model.constants {
        known.insert(c.id.clone(), Some(Expr::Sym(vname(&c.id))));
    }
    for c in &model.discrete {
        known.insert(c.id.clone(), None);
    }
    for s in &model.states {
        known.insert(s.id.clone(), Some(Expr::Sym(format!("{prefix}{}", s.id))));
    }
    for a in &model.assignments {
        known.insert(a.target.clone(), Some(Expr::Sym(format!("{prefix}{}", a.target))));
    }
    known.insert("time".into(), None);
    // delay(): the states' rates (assignments inlined), for the time derivative of a delayed expression
    let assigns: HashMap<&str, &Expr> = model.assignments.iter().map(|a| (a.target.as_str(), &a.math)).collect();
    let mut state_rate: HashMap<&str, Vec<Expr>> = HashMap::new();
    for r in &model.reactions {
        for (sp, c) in &r.stoichiometry {
            if *c != 0.0 {
                state_rate.entry(sp.as_str()).or_default().push(Expr::Op(Op::Mul, vec![Expr::Num(*c), r.rate.clone()]));
            }
        }
    }
    for rr in &model.rate_rules {
        state_rate.entry(rr.target.as_str()).or_default().push(rr.math.clone());
    }
    let mut time_known: HashMap<String, Option<Expr>> = HashMap::new();
    for c in model.constants.iter().chain(&model.discrete) {
        time_known.insert(c.id.clone(), None);
    }
    for st in &model.states {
        let r = state_rate.remove(st.id.as_str()).map(|v| Expr::Op(Op::Add, v)).unwrap_or(Expr::Num(0.0));
        time_known.insert(st.id.clone(), Some(inline(&r, &assigns, 0)?));
    }
    time_known.insert("time".into(), Some(Expr::Num(1.0)));
    let mut constant: std::collections::HashSet<String> =
        model.constants.iter().chain(&model.discrete).map(|c| c.id.clone()).collect();
    constant.extend(model.constants.iter().map(|c| vname(&c.id)));
    let t0name = format!("{prefix}t0");
    constant.insert(t0name.clone());
    let cx = Ctx { param: known, time: time_known, assigns, constant, t0: t0name.clone() };
    let d = |e: &Expr| derivative(e, &cx, false);
    let num = |e: Option<Expr>| e.unwrap_or(Expr::Num(0.0));

    let mut out = model.clone();
    out.constants.extend(model.constants.iter().map(|c| Valued { id: vname(&c.id), value: Some(0.0) }));
    // the run's start time, for the delays' tangents only (a model without delay() keeps its constants)
    if has_delay(model) {
        out.constants.push(Valued { id: t0name, value: Some(0.0) });
    }
    for ia in &model.initial_assignments {
        if !model.states.iter().any(|s| s.id == ia.target) {
            return Err(CoreError::unsupported(
                format!("the tangent model with an initial assignment to {} (not a state)", ia.target),
                "tangent",
            ));
        }
    }
    for s in &model.states {
        out.states.push(StateDef { id: format!("{prefix}{}", s.id), initial: Some(0.0) });
    }
    for ia in &model.initial_assignments {
        if let Some(t) = d(&ia.math)? {
            out.initial_assignments.push(Assign { target: format!("{prefix}{}", ia.target), math: t });
        }
    }
    for a in &model.assignments {
        out.assignments.push(Assign { target: format!("{prefix}{}", a.target), math: num(d(&a.math)?) });
    }
    // the states' rates
    let mut rates: HashMap<&str, Vec<Expr>> = HashMap::new();
    for r in &model.reactions {
        if let Some(dv) = d(&r.rate)? {
            for (sp, c) in &r.stoichiometry {
                if *c != 0.0 {
                    rates.entry(sp.as_str()).or_default().push(Expr::Op(Op::Mul, vec![Expr::Num(*c), dv.clone()]));
                }
            }
        }
    }
    for rr in &model.rate_rules {
        if let Some(dg) = d(&rr.math)? {
            rates.entry(rr.target.as_str()).or_default().push(dg);
        }
    }
    for s in &model.states {
        let math = match rates.remove(s.id.as_str()) {
            None => Expr::Num(0.0),
            Some(mut v) if v.len() == 1 => v.pop().unwrap_or(Expr::Num(0.0)),
            Some(v) => Expr::Op(Op::Add, v),
        };
        out.rate_rules.push(Assign { target: format!("{prefix}{}", s.id), math });
    }
    for o in &model.observables {
        out.assignments.push(Assign { target: format!("{prefix}{}", o.id), math: num(d(&o.math)?) });
    }
    Ok(out)
}

/// What [`derivative`] needs: the tangents of the symbols along the direction (`param`) and along time (`time`:
/// the states' rates, time 1), the assignments (inlined into delayed expressions), the symbols constant in time, and
/// the name of the run's start time.
struct Ctx<'a> {
    param: HashMap<String, Option<Expr>>,
    time: HashMap<String, Option<Expr>>,
    assigns: HashMap<&'a str, &'a Expr>,
    constant: std::collections::HashSet<String>,
    t0: String,
}

/// Whether any expression of `model` holds `delay()`.
fn has_delay(model: &Model) -> bool {
    fn any(e: &Expr) -> bool {
        match e {
            Expr::Op(Op::Delay, _) => true,
            Expr::Op(_, a) => a.iter().any(any),
            _ => false,
        }
    }
    model.assignments.iter().map(|a| &a.math).chain(model.reactions.iter().map(|r| &r.rate))
        .chain(model.rate_rules.iter().map(|r| &r.math)).chain(model.observables.iter().map(|o| &o.math))
        .chain(model.initial_assignments.iter().map(|a| &a.math)).any(any)
}

/// `e` with every assignment replaced by its expression.
fn inline(e: &Expr, assigns: &HashMap<&str, &Expr>, depth: usize) -> Result<Expr, CoreError> {
    if depth > 10_000 {
        return Err(CoreError::Invalid("assignments refer to each other in a cycle".into()));
    }
    Ok(match e {
        Expr::Sym(s) => match assigns.get(s.as_str()) {
            Some(a) => inline(a, assigns, depth + 1)?,
            None => e.clone(),
        },
        Expr::Num(_) => e.clone(),
        Expr::Op(o, a) => Expr::Op(*o, a.iter().map(|x| inline(x, assigns, depth)).collect::<Result<_, _>>()?),
    })
}

/// `e` at `t - d` (assignments inlined before): a symbol that varies in time `delay(s, d)`, `time` `time - d`, an
/// inner `delay(z, d')` `delay(z, d'(t - d) + d)` (no delay inside a delay's argument, which the core evaluates at
/// the current registers).
fn shift(e: &Expr, d: &Expr, cx: &Ctx) -> Expr {
    match e {
        Expr::Num(_) => e.clone(),
        Expr::Sym(s) if s == "time" => Expr::Op(Op::Sub, vec![e.clone(), d.clone()]),
        Expr::Sym(s) if cx.constant.contains(s) => e.clone(),
        Expr::Sym(_) => Expr::Op(Op::Delay, vec![e.clone(), d.clone()]),
        Expr::Op(Op::Delay, a) => Expr::Op(Op::Delay, vec![a[0].clone(), Expr::Op(Op::Add, vec![shift(&a[1], d, cx), d.clone()])]),
        Expr::Op(o, a) => Expr::Op(*o, a.iter().map(|x| shift(x, d, cx)).collect()),
    }
}

/// The derivative of `e` along the direction (`timed` false: the tangents `cx.param`) or along time (`timed`;
/// `cx.time`), symbol → its tangent (None: zero); None: zero.
fn derivative(e: &Expr, cx: &Ctx, timed: bool) -> Result<Option<Expr>, CoreError> {
    use Expr::{Num, Sym};
    let known = if timed { &cx.time } else { &cx.param };
    let go = |x: &Expr| derivative(x, cx, timed);
    let op = |o: Op, a: Vec<Expr>| Expr::Op(o, a);
    let mul = |a: Expr, b: Expr| Expr::Op(Op::Mul, vec![a, b]);
    Ok(match e {
        Num(_) => None,
        Sym(s) => match known.get(s) {
            Some(t) => t.clone(),
            None => return Err(CoreError::Input(format!("the tangent model: {s:?} is no constant, state or assignment"))),
        },
        Expr::Op(o, a) => {
            let da: Vec<Option<Expr>> = match o {
                // no derivative: the arguments' tangents are not needed (and conditions may hold anything)
                Op::Floor | Op::Ceil | Op::Factorial | Op::Lt | Op::Leq | Op::Gt | Op::Geq | Op::Eq | Op::Neq | Op::And | Op::Or | Op::Xor | Op::Not => {
                    return Ok(None)
                }
                Op::Delay => return delay_derivative(&a[0], &a[1], cx, timed),
                Op::Piecewise => vec![],
                _ => a.iter().map(go).collect::<Result<_, _>>()?,
            };
            let x = |i: usize| a[i].clone();
            match o {
                Op::Add => {
                    let t: Vec<Expr> = da.into_iter().flatten().collect();
                    match t.len() {
                        0 => None,
                        1 => t.into_iter().next(),
                        _ => Some(op(Op::Add, t)),
                    }
                }
                Op::Sub => match (da[0].clone(), da[1].clone()) {
                    (None, None) => None,
                    (Some(p), None) => Some(p),
                    (None, Some(q)) => Some(op(Op::Neg, vec![q])),
                    (Some(p), Some(q)) => Some(op(Op::Sub, vec![p, q])),
                },
                Op::Neg => da[0].clone().map(|p| op(Op::Neg, vec![p])),
                Op::Mul => {
                    let mut t = vec![];
                    for (i, di) in da.iter().enumerate() {
                        if let Some(di) = di {
                            let mut f: Vec<Expr> = a.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, v)| v.clone()).collect();
                            f.push(di.clone());
                            t.push(if f.len() == 1 { f.pop().unwrap_or(Num(0.0)) } else { op(Op::Mul, f) });
                        }
                    }
                    match t.len() {
                        0 => None,
                        1 => t.into_iter().next(),
                        _ => Some(op(Op::Add, t)),
                    }
                }
                Op::Div => {
                    // (a/b)' = a'/b - a b' / b²
                    let p = da[0].clone().map(|p| op(Op::Div, vec![p, x(1)]));
                    let q = da[1].clone().map(|q| op(Op::Div, vec![mul(x(0), q), op(Op::Pow, vec![x(1), Num(2.0)])]));
                    match (p, q) {
                        (None, None) => None,
                        (Some(p), None) => Some(p),
                        (None, Some(q)) => Some(op(Op::Neg, vec![q])),
                        (Some(p), Some(q)) => Some(op(Op::Sub, vec![p, q])),
                    }
                }
                Op::Pow => {
                    // a^b: b a^(b-1) a' + a^b ln(a) b'
                    let p = da[0].clone().map(|p| op(Op::Mul, vec![x(1), op(Op::Pow, vec![x(0), op(Op::Sub, vec![x(1), Num(1.0)])]), p]));
                    let q = da[1].clone().map(|q| op(Op::Mul, vec![e.clone(), op(Op::Ln, vec![x(0)]), q]));
                    match (p, q) {
                        (None, None) => None,
                        (Some(p), None) => Some(p),
                        (None, Some(q)) => Some(q),
                        (Some(p), Some(q)) => Some(op(Op::Add, vec![p, q])),
                    }
                }
                Op::Exp => da[0].clone().map(|p| mul(e.clone(), p)),
                Op::Ln => da[0].clone().map(|p| op(Op::Div, vec![p, x(0)])),
                Op::Log10 => da[0].clone().map(|p| op(Op::Div, vec![p, mul(x(0), Num(std::f64::consts::LN_10))])),
                Op::Sqrt => da[0].clone().map(|p| op(Op::Div, vec![p, mul(Num(2.0), e.clone())])),
                Op::Abs => da[0].clone().map(|p| {
                    // sign(a) a' (0 at 0)
                    let sign = op(Op::Piecewise, vec![Num(1.0), op(Op::Gt, vec![x(0), Num(0.0)]), Num(-1.0), op(Op::Lt, vec![x(0), Num(0.0)]), Num(0.0)]);
                    mul(sign, p)
                }),
                Op::Sin => da[0].clone().map(|p| mul(op(Op::Cos, vec![x(0)]), p)),
                Op::Cos => da[0].clone().map(|p| op(Op::Neg, vec![mul(op(Op::Sin, vec![x(0)]), p)])),
                Op::Tan => da[0].clone().map(|p| op(Op::Div, vec![p, op(Op::Pow, vec![op(Op::Cos, vec![x(0)]), Num(2.0)])])),
                Op::Sinh => da[0].clone().map(|p| mul(op(Op::Cosh, vec![x(0)]), p)),
                Op::Cosh => da[0].clone().map(|p| mul(op(Op::Sinh, vec![x(0)]), p)),
                Op::Tanh => da[0].clone().map(|p| op(Op::Div, vec![p, op(Op::Pow, vec![op(Op::Cosh, vec![x(0)]), Num(2.0)])])),
                Op::Asin | Op::Acos => da[0].clone().map(|p| {
                    let r = op(Op::Div, vec![p, op(Op::Sqrt, vec![op(Op::Sub, vec![Num(1.0), op(Op::Pow, vec![x(0), Num(2.0)])])])]);
                    if *o == Op::Acos {
                        op(Op::Neg, vec![r])
                    } else {
                        r
                    }
                }),
                Op::Atan => da[0].clone().map(|p| op(Op::Div, vec![p, op(Op::Add, vec![Num(1.0), op(Op::Pow, vec![x(0), Num(2.0)])])])),
                Op::Min | Op::Max => {
                    if da.iter().all(Option::is_none) {
                        None
                    } else {
                        // the derivative of the first argument that equals the result
                        let mut args = vec![];
                        for (i, di) in da.iter().enumerate() {
                            args.push(di.clone().unwrap_or(Num(0.0)));
                            args.push(op(Op::Eq, vec![x(i), e.clone()]));
                        }
                        Some(op(Op::Piecewise, args))
                    }
                }
                Op::Piecewise => {
                    let n = a.len();
                    let mut args = vec![];
                    let mut any = false;
                    for k in 0..n / 2 {
                        let t = go(&a[2 * k])?;
                        any |= t.is_some();
                        args.push(t.unwrap_or(Num(0.0)));
                        args.push(a[2 * k + 1].clone());
                    }
                    if n % 2 == 1 {
                        let t = go(&a[n - 1])?;
                        any |= t.is_some();
                        args.push(t.unwrap_or(Num(0.0)));
                    }
                    any.then(|| op(Op::Piecewise, args))
                }
                _ => unreachable!("handled above"),
            }
        }
    })
}

/// The derivative of `delay(x, d) = x(t - d)`. Along the direction: `x'(t - d) - ẋ(t - d) d'`, the second term only
/// where `t - d` is after the run's start (`<prefix>t0`; before it the history is the start, constant in time).
/// Along time (inside another delay's time derivative): `ẋ(t - d)` for a `d` constant in time.
fn delay_derivative(x: &Expr, d: &Expr, cx: &Ctx, timed: bool) -> Result<Option<Expr>, CoreError> {
    let xi = inline(x, &cx.assigns, 0)?;
    let xdot = derivative(&xi, cx, true)?;
    let dt = derivative(d, cx, true)?;
    if timed {
        if dt.is_some() {
            return Err(CoreError::unsupported("the tangent model with a delay that varies in time inside a delayed rate", "tangent"));
        }
        return Ok(xdot.map(|v| shift(&v, d, cx)));
    }
    if dt.is_some() {
        return Err(CoreError::unsupported("the tangent model with a delay that varies in time", "tangent"));
    }
    let mut terms = vec![];
    if let Some(dx) = derivative(&xi, cx, false)? {
        terms.push(shift(&dx, d, cx));
    }
    if let (Some(dd), Some(xdot)) = (derivative(d, cx, false)?, xdot) {
        let after = Expr::Op(Op::Gt, vec![Expr::Op(Op::Sub, vec![Expr::Sym("time".into()), d.clone()]), Expr::Sym(cx.t0.clone())]);
        let past = Expr::Op(Op::Piecewise, vec![shift(&xdot, d, cx), after, Expr::Num(0.0)]);
        terms.push(Expr::Op(Op::Neg, vec![Expr::Op(Op::Mul, vec![past, dd])]));
    }
    Ok(match terms.len() {
        0 => None,
        1 => terms.pop(),
        _ => Some(Expr::Op(Op::Add, terms)),
    })
}
