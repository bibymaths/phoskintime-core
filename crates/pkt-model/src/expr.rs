//! Expressions of the format: a number, a symbol, or `[op, arg, ...]`.

use serde::{de, Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Op {
    Add,
    Mul,
    Sub,
    Div,
    Neg,
    Pow,
    Exp,
    Ln,
    Log10,
    Sqrt,
    Abs,
    Floor,
    Ceil,
    Sin,
    Cos,
    Tan,
    Sinh,
    Cosh,
    Tanh,
    Min,
    Max,
    Piecewise,
    Lt,
    Leq,
    Gt,
    Geq,
    Eq,
    Neq,
    And,
    Or,
    Xor,
    Not,
}

impl Op {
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
            _ => return None,
        })
    }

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
        }
    }

    /// (minimum, maximum) number of arguments; `None` maximum: variadic.
    pub fn arity(self) -> (usize, Option<usize>) {
        use Op::*;
        match self {
            Add | Mul | Min | Max | Piecewise | And | Or | Xor => (1, None),
            Sub | Div | Pow | Lt | Leq | Gt | Geq | Eq | Neq => (2, Some(2)),
            _ => (1, Some(1)),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Num(f64),
    Sym(String),
    Op(Op, Vec<Expr>),
}

impl Expr {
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

    pub fn sym(s: &str) -> Expr {
        Expr::Sym(s.to_string())
    }
}

impl<'de> Deserialize<'de> for Expr {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let v = Value::deserialize(d)?;
        Expr::from_value(&v).map_err(de::Error::custom)
    }
}

impl Serialize for Expr {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.to_value().serialize(s)
    }
}
