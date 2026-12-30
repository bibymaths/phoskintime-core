//! Expressions of the format: a number, a symbol, or `[op, arg, ...]`.

use serde::{de, Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

/// Operator of an expression. In the format it is written as the string of [`Op::name`]. A condition is
/// a number: 0 is false and anything else is true; comparisons and logical operators give 0 or 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Op {
    /// `+`: sum of one or more arguments.
    Add,
    /// `*`: product of one or more arguments.
    Mul,
    /// `-`: first argument minus the second.
    Sub,
    /// `/`: first argument divided by the second.
    Div,
    /// `neg`: negation.
    Neg,
    /// `pow`: first argument to the power of the second.
    Pow,
    /// `exp`: exponential.
    Exp,
    /// `ln`: natural logarithm.
    Ln,
    /// `log10`: base-10 logarithm.
    Log10,
    /// `sqrt`: square root.
    Sqrt,
    /// `abs`: absolute value.
    Abs,
    /// `floor`: largest integer not above the argument.
    Floor,
    /// `ceil`: smallest integer not below the argument.
    Ceil,
    /// `sin`: sine (radians).
    Sin,
    /// `cos`: cosine (radians).
    Cos,
    /// `tan`: tangent (radians).
    Tan,
    /// `sinh`: hyperbolic sine.
    Sinh,
    /// `cosh`: hyperbolic cosine.
    Cosh,
    /// `tanh`: hyperbolic tangent.
    Tanh,
    /// `asin`: inverse sine.
    Asin,
    /// `acos`: inverse cosine.
    Acos,
    /// `atan`: inverse tangent.
    Atan,
    /// `factorial`: of the integer part of the argument (NaN below 0).
    Factorial,
    /// `min`: smallest of one or more arguments.
    Min,
    /// `max`: largest of one or more arguments.
    Max,
    /// `piecewise`: arguments `v1, c1, v2, c2, ..., [otherwise]`; the value of the first true condition,
    /// else `otherwise`, else NaN.
    Piecewise,
    /// `lt`: first argument less than the second.
    Lt,
    /// `leq`: first argument less than or equal to the second.
    Leq,
    /// `gt`: first argument greater than the second.
    Gt,
    /// `geq`: first argument greater than or equal to the second.
    Geq,
    /// `eq`: the two arguments are equal (exact floating-point comparison).
    Eq,
    /// `neq`: the two arguments differ (exact floating-point comparison).
    Neq,
    /// `and`: all of one or more arguments are true.
    And,
    /// `or`: at least one of the arguments is true.
    Or,
    /// `xor`: an odd number of the arguments is true.
    Xor,
    /// `not`: logical negation.
    Not,
    /// `delay`: arguments `x, d`; the value of `x` at `time - d` (SBML's `delay` symbol). Only a simulation with
    /// its history can evaluate it.
    Delay,
}

impl Op {
    /// The operator written `s` in the format; None for an unknown name.
    pub fn parse(s: &str) -> Option<Op> {
        use Op::*;
        Some(match s {
            "+" => Add,
            "*" => Mul,
            "-" => Sub,
            "/" => Div,
            "neg" => Neg,
            "pow" => Pow,
            "exp" => Exp,
            "ln" => Ln,
            "log10" => Log10,
            "sqrt" => Sqrt,
            "abs" => Abs,
            "floor" => Floor,
            "ceil" => Ceil,
            "sin" => Sin,
            "cos" => Cos,
            "tan" => Tan,
            "sinh" => Sinh,
            "cosh" => Cosh,
            "tanh" => Tanh,
            "asin" => Asin,
            "acos" => Acos,
            "atan" => Atan,
            "factorial" => Factorial,
            "min" => Min,
            "max" => Max,
            "piecewise" => Piecewise,
            "lt" => Lt,
            "leq" => Leq,
            "gt" => Gt,
            "geq" => Geq,
            "eq" => Eq,
            "neq" => Neq,
            "and" => And,
            "or" => Or,
            "xor" => Xor,
            "not" => Not,
            "delay" => Delay,
            _ => return None,
        })
    }

    /// The string that writes the operator in the format.
    pub fn name(self) -> &'static str {
        use Op::*;
        match self {
            Add => "+",
            Mul => "*",
            Sub => "-",
            Div => "/",
            Neg => "neg",
            Pow => "pow",
            Exp => "exp",
            Ln => "ln",
            Log10 => "log10",
            Sqrt => "sqrt",
            Abs => "abs",
            Floor => "floor",
            Ceil => "ceil",
            Sin => "sin",
            Cos => "cos",
            Tan => "tan",
            Sinh => "sinh",
            Cosh => "cosh",
            Tanh => "tanh",
            Asin => "asin",
            Acos => "acos",
            Atan => "atan",
            Factorial => "factorial",
            Min => "min",
            Max => "max",
            Piecewise => "piecewise",
            Lt => "lt",
            Leq => "leq",
            Gt => "gt",
            Geq => "geq",
            Eq => "eq",
            Neq => "neq",
            And => "and",
            Or => "or",
            Xor => "xor",
            Not => "not",
            Delay => "delay",
        }
    }

    /// (minimum, maximum) number of arguments; `None` maximum: variadic.
    pub fn arity(self) -> (usize, Option<usize>) {
        use Op::*;
        match self {
            Add | Mul | Min | Max | Piecewise | And | Or | Xor => (1, None),
            Sub | Div | Pow | Lt | Leq | Gt | Geq | Eq | Neq | Delay => (2, Some(2)),
            _ => (1, Some(1)),
        }
    }
}

/// A parsed expression. Its JSON form is a number, a symbol name, or an array `[op, arg, ...]`.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// A numeric literal.
    Num(f64),
    /// The id of a model variable, or `time` for the model time.
    Sym(String),
    /// An operator applied to its arguments, in order.
    Op(Op, Vec<Expr>),
}

impl Expr {
    /// Parse the JSON form; a boolean reads as 1 or 0.
    ///
    /// # Errors
    ///
    /// A message for null, an object, a number that has no `f64` value, an operator that is missing or unknown,
    /// or a number of arguments outside [`Op::arity`].
    pub fn from_value(v: &Value) -> Result<Expr, String> {
        match v {
            Value::Number(n) => n.as_f64().map(Expr::Num).ok_or_else(|| format!("bad number {n}")),
            Value::String(s) => Ok(Expr::Sym(s.clone())),
            Value::Array(a) => {
                let name = a.first().and_then(|x| x.as_str()).ok_or("operator must be a string")?;
                let op = Op::parse(name).ok_or_else(|| format!("unknown operator {name:?}"))?;
                let args = a[1..].iter().map(Expr::from_value).collect::<Result<Vec<_>, _>>()?;
                let (lo, hi) = op.arity();
                if args.len() < lo || hi.is_some_and(|h| args.len() > h) {
                    return Err(format!("operator {name:?} with {} argument(s)", args.len()));
                }
                Ok(Expr::Op(op, args))
            }
            Value::Bool(b) => Ok(Expr::Num(if *b { 1.0 } else { 0.0 })),
            Value::Null => Err("null expression".into()),
            Value::Object(_) => Err("object as expression".into()),
        }
    }

    /// The JSON form. A literal that is not finite becomes null, which [`Expr::from_value`] refuses (a `Value`
    /// cannot hold it; [`crate::Model::from_json`] reads the tokens `Infinity`, `-Infinity` and `NaN`).
    pub fn to_value(&self) -> Value {
        match self {
            Expr::Num(x) => serde_json::Number::from_f64(*x).map(Value::Number).unwrap_or(Value::Null),
            Expr::Sym(s) => Value::String(s.clone()),
            Expr::Op(op, args) => {
                let mut v = vec![Value::String(op.name().into())];
                v.extend(args.iter().map(|a| a.to_value()));
                Value::Array(v)
            }
        }
    }

    /// Every symbol the expression reads.
    pub fn symbols<'a>(&'a self, out: &mut Vec<&'a str>) {
        match self {
            Expr::Num(_) => {}
            Expr::Sym(s) => out.push(s),
            Expr::Op(_, a) => a.iter().for_each(|e| e.symbols(out)),
        }
    }

    /// The symbol expression naming `s`.
    pub fn sym(s: &str) -> Expr {
        Expr::Sym(s.to_string())
    }
}

/// [`Expr::from_value`] read from a deserializer.
struct ExprVisitor;

impl<'de> de::Visitor<'de> for ExprVisitor {
    type Value = Expr;

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("an expression")
    }

    fn visit_bool<E>(self, b: bool) -> Result<Expr, E> {
        Ok(Expr::Num(if b { 1.0 } else { 0.0 }))
    }

    fn visit_i64<E>(self, n: i64) -> Result<Expr, E> {
        Ok(Expr::Num(n as f64))
    }

    fn visit_u64<E>(self, n: u64) -> Result<Expr, E> {
        Ok(Expr::Num(n as f64))
    }

    fn visit_f64<E>(self, n: f64) -> Result<Expr, E> {
        Ok(Expr::Num(n))
    }

    fn visit_str<E>(self, s: &str) -> Result<Expr, E> {
        Ok(Expr::Sym(s.to_string()))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Expr, E> {
        Err(E::custom("null expression"))
    }

    fn visit_none<E: de::Error>(self) -> Result<Expr, E> {
        Err(E::custom("null expression"))
    }

    fn visit_map<A: de::MapAccess<'de>>(self, _: A) -> Result<Expr, A::Error> {
        Err(de::Error::custom("object as expression"))
    }

    fn visit_seq<A: de::SeqAccess<'de>>(self, mut a: A) -> Result<Expr, A::Error> {
        let name = match a.next_element::<Value>()? {
            Some(Value::String(s)) => s,
            _ => return Err(de::Error::custom("operator must be a string")),
        };
        let op = Op::parse(&name).ok_or_else(|| de::Error::custom(format!("unknown operator {name:?}")))?;
        let mut args = Vec::new();
        while let Some(x) = a.next_element::<Expr>()? {
            args.push(x);
        }
        let (lo, hi) = op.arity();
        if args.len() < lo || hi.is_some_and(|h| args.len() > h) {
            return Err(de::Error::custom(format!("operator {name:?} with {} argument(s)", args.len())));
        }
        Ok(Expr::Op(op, args))
    }
}

impl<'de> Deserialize<'de> for Expr {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        // not through `Value`, which cannot hold a number that is not finite (see `pyjson`)
        d.deserialize_any(ExprVisitor)
    }
}

impl Serialize for Expr {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.to_value().serialize(s)
    }
}
