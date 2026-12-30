//! What the model format has no symbol for, written out once the model is read: the id of a reaction in math is its
//! rate, and `rateOf(x)` is the derivative of `x` as the core integrates it.

use std::collections::HashMap;

use crate::expr::RATE_OF;
use crate::json::J;
use crate::{unsupported, Error};

/// The expressions of a model being read that a symbol or `rateOf` stands for.
#[derive(Default)]
pub(crate) struct Rates {
    /// reaction id -> its rate (the kinetic law)
    pub reactions: HashMap<String, J>,
    /// rate rule target -> its math
    pub rules: HashMap<String, J>,
    /// state -> the terms (coefficient, rate) of the core model's reactions
    pub terms: HashMap<String, Vec<(f64, J)>>,
    /// species kept as its amount in a compartment of changing size -> (amount, compartment)
    pub concentrations: HashMap<String, (String, String)>,
    /// constants and discrete variables (their derivative is 0)
    pub fixed: std::collections::HashSet<String>,
    /// states that nothing above moves (derivative 0)
    pub states: std::collections::HashSet<String>,
    /// states an algebraic rule determines
    pub algebraic: std::collections::HashSet<String>,
}

fn reads_rate(e: &J) -> bool {
    match e {
        J::Arr(v) => v.first().and_then(J::as_str) == Some(RATE_OF) || v.iter().skip(1).any(reads_rate),
        _ => false,
    }
}

/// A walk deeper than this is a cycle (a rate that reads itself).
const MAX_DEPTH: usize = 256;

impl Rates {
    /// `e` with reaction ids and `rateOf` written out.
    pub fn write_out(&self, e: &J, at: &str) -> Result<J, Error> {
        self.walk(e, at, 0)
    }

    fn walk(&self, e: &J, at: &str, depth: usize) -> Result<J, Error> {
        if depth > MAX_DEPTH {
            return Err(unsupported("a reaction rate or rateOf() that reads itself", at));
        }
        Ok(match e {
            J::Str(s) => match self.reactions.get(s) {
                Some(r) => self.walk(r, at, depth + 1)?,
                None => e.clone(),
            },
            J::Arr(v) if v.first().and_then(J::as_str) == Some(RATE_OF) => {
                let Some(x) = v.get(1).and_then(J::as_str) else {
                    return Err(unsupported("rateOf() of what is no symbol", at));
                };
                self.derivative(x, at, depth + 1)?
            }
            // SBML's rate of change before the start is 0, the history the engine holds is the value at the start
            J::Arr(v) if v.first().and_then(J::as_str) == Some("delay") && v.get(1).is_some_and(reads_rate) => {
                return Err(unsupported("delay() of a rateOf()", at));
            }
            J::Arr(v) if !v.is_empty() => {
                let mut out = vec![v[0].clone()];
                for x in &v[1..] {
                    out.push(self.walk(x, at, depth + 1)?);
                }
                J::Arr(out)
            }
            _ => e.clone(),
        })
    }

    fn derivative(&self, x: &str, at: &str, depth: usize) -> Result<J, Error> {
        if depth > MAX_DEPTH {
            return Err(unsupported("a reaction rate or rateOf() that reads itself", at));
        }
        let arr = |op: &str, a: J, b: J| J::Arr(vec![J::s(op), a, b]);
        if let Some(r) = self.rules.get(x) {
            return self.walk(r, at, depth + 1);
        }
        if let Some(terms) = self.terms.get(x) {
            let mut sum = vec![J::s("+")];
            for (n, rate) in terms {
                sum.push(arr("*", J::Float(*n), self.walk(rate, at, depth + 1)?));
            }
            return Ok(if sum.len() == 2 { sum.pop().expect("one") } else { J::Arr(sum) });
        }
        if let Some((amount, comp)) = self.concentrations.get(x) {
            let (da, dv) = (self.derivative(amount, at, depth + 1)?, self.derivative(comp, at, depth + 1)?);
            return Ok(arr("/", arr("-", da, arr("*", J::s(x), dv)), J::s(comp)));
        }
        if self.algebraic.contains(x) {
            return Err(unsupported("rateOf() of a variable an algebraic rule determines", at));
        }
        if self.fixed.contains(x) || self.states.contains(x) {
            return Ok(J::Float(0.0));
        }
        Err(unsupported("rateOf() of a variable set by an assignment rule or unknown", at))
    }
}
