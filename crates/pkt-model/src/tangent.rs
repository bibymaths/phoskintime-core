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
//! Refused: events, algebraic rules, `delay()`, a steady-state start, an initial assignment to a constant or a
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
    let d = |e: &Expr| derivative(e, &known);
    let num = |e: Option<Expr>| e.unwrap_or(Expr::Num(0.0));

    let mut out = model.clone();
    out.constants.extend(model.constants.iter().map(|c| Valued { id: vname(&c.id), value: Some(0.0) }));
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

/// The derivative of `e` along the tangents `known` (symbol → its tangent, None: zero); None: zero.
fn derivative(e: &Expr, known: &HashMap<String, Option<Expr>>) -> Result<Option<Expr>, CoreError> {
    use Expr::{Num, Sym};
    let go = |x: &Expr| derivative(x, known);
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
                Op::Delay => return Err(CoreError::unsupported("the tangent model with delay()", "tangent")),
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
