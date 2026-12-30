//! MathML of data generators, computed changes and ranges, over numbers and vectors.

use std::collections::HashMap;

use pkt_sbml::json::J;

use crate::{invalid, unsupported, Error};

#[derive(Clone, Debug)]
pub(super) enum Value {
    Scalar(f64),
    Vector(Vec<f64>),
}

/// A parsed `<math>`.
pub(super) struct Math(J);

fn truth(b: bool) -> f64 {
    if b { 1.0 } else { 0.0 }
}

impl Math {
    pub fn parse(xml: &str) -> Result<Math, Error> {
        Ok(Math(pkt_sbml::mathml_expr(xml)?))
    }

    pub fn eval(&self, symbols: &HashMap<String, Value>) -> Result<Value, Error> {
        eval(&self.0, symbols)
    }

    pub fn scalar(&self, symbols: &HashMap<String, Value>) -> Result<f64, Error> {
        match self.eval(symbols)? {
            Value::Scalar(x) => Ok(x),
            Value::Vector(_) => Err(invalid("math that gives a vector where a number is needed")),
        }
    }
}

/// `f` elementwise over the arguments, numbers repeated to the vectors' length.
fn map(args: &[Value], f: impl Fn(&[f64]) -> f64) -> Result<Value, Error> {
    let mut len = None;
    for a in args {
        if let Value::Vector(v) = a {
            if len.is_some_and(|n| n != v.len()) {
                return Err(invalid("math over data of different lengths"));
            }
            len = Some(v.len());
        }
    }
    let mut row = vec![0.0; args.len()];
    let mut at = |i: usize| {
        for (x, a) in row.iter_mut().zip(args) {
            *x = match a {
                Value::Scalar(s) => *s,
                Value::Vector(v) => v[i],
            };
        }
        f(&row)
    };
    Ok(match len {
        None => Value::Scalar(at(0)),
        Some(n) => Value::Vector((0..n).map(at).collect()),
    })
}

fn factorial(x: f64) -> f64 {
    if x < 0.0 || x.fract() != 0.0 {
        return f64::NAN;
    }
    (2..=x.min(171.0) as u32).map(f64::from).product()
}

fn eval(e: &J, symbols: &HashMap<String, Value>) -> Result<Value, Error> {
    Ok(match e {
        J::Float(x) => Value::Scalar(*x),
        J::Int(_) => Value::Scalar(e.as_f64().expect("a number")),
        J::Str(s) => symbols.get(s).cloned().ok_or_else(|| invalid(format!("math uses '{s}', which is not defined")))?,
        J::Arr(v) => {
            let op = v.first().and_then(J::as_str).ok_or_else(|| invalid("math without operator"))?;
            let args: Vec<Value> = v[1..].iter().map(|a| eval(a, symbols)).collect::<Result<_, _>>()?;
            // MathML's min and max of one vector are over its elements
            if let ("min" | "max", [Value::Vector(x)]) = (op, args.as_slice()) {
                let pick: fn(f64, f64) -> f64 = if op == "min" { f64::min } else { f64::max };
                return Ok(Value::Scalar(x.iter().copied().reduce(pick).unwrap_or(f64::NAN)));
            }
            let arity = |n: usize| {
                if args.len() == n {
                    Ok(())
                } else {
                    Err(invalid(format!("math operator '{op}' with {} arguments", args.len())))
                }
            };
            match op {
                "+" => map(&args, |a| a.iter().sum())?,
                "*" => map(&args, |a| a.iter().product())?,
                "min" => map(&args, |a| a.iter().copied().fold(f64::INFINITY, f64::min))?,
                "max" => map(&args, |a| a.iter().copied().fold(f64::NEG_INFINITY, f64::max))?,
                "and" => map(&args, |a| truth(a.iter().all(|&x| x != 0.0)))?,
                "or" => map(&args, |a| truth(a.iter().any(|&x| x != 0.0)))?,
                "xor" => map(&args, |a| truth(a.iter().filter(|&&x| x != 0.0).count() % 2 == 1))?,
                "piecewise" => map(&args, |a| {
                    let pieces = a.chunks_exact(2);
                    let otherwise = pieces.remainder().first().copied().unwrap_or(f64::NAN);
                    a.chunks_exact(2).find(|p| p[1] != 0.0).map_or(otherwise, |p| p[0])
                })?,
                "-" | "/" | "pow" | "lt" | "leq" | "gt" | "geq" | "eq" | "neq" => {
                    arity(2)?;
                    let f: fn(f64, f64) -> f64 = match op {
                        "-" => |x, y| x - y,
                        "/" => |x, y| x / y,
                        "pow" => f64::powf,
                        "lt" => |x, y| truth(x < y),
                        "leq" => |x, y| truth(x <= y),
                        "gt" => |x, y| truth(x > y),
                        "geq" => |x, y| truth(x >= y),
                        "eq" => |x, y| truth(x == y),
                        _ => |x, y| truth(x != y),
                    };
                    map(&args, |a| f(a[0], a[1]))?
                }
                _ => {
                    let f: fn(f64) -> f64 = match op {
                        "neg" => |x| -x,
                        "not" => |x| truth(x == 0.0),
                        "exp" => f64::exp,
                        "ln" => f64::ln,
                        "log10" => f64::log10,
                        "sqrt" => f64::sqrt,
                        "abs" => f64::abs,
                        "floor" => f64::floor,
                        "ceil" => f64::ceil,
                        "sin" => f64::sin,
                        "cos" => f64::cos,
                        "tan" => f64::tan,
                        "sinh" => f64::sinh,
                        "cosh" => f64::cosh,
                        "tanh" => f64::tanh,
                        "asin" => f64::asin,
                        "acos" => f64::acos,
                        "atan" => f64::atan,
                        "factorial" => factorial,
                        other => return Err(unsupported(format!("math operator '{other}'"), "math")),
                    };
                    arity(1)?;
                    map(&args, |a| f(a[0]))?
                }
            }
        }
        _ => return Err(invalid("math that cannot be evaluated")),
    })
}
