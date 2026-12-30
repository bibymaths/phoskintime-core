//! Switch times of `piecewise` conditions that read only constants: `time < E`, `time - E < c`, and the same with
//! the sides swapped. The numbers in them are known at compile time ([`Model::breakpoints`] holds the literal ones);
//! the others take the values of the run's constants, so the solver finds them again for each parameter vector.

use std::collections::HashSet;

use super::Compiled;

use pkt_model::expr::{Expr, Op};
use pkt_model::model::Model;

/// The stops of a switch time `at`: just below and above it. A step that ends at `at` itself would
/// evaluate its last stage on whichever side the comparison puts `at`; between these two no stage sees the other
/// side but in the step between them, of 2e-14 or two ulp, which adds nothing a tolerance can see.
pub(crate) fn around(at: f64) -> [f64; 2] {
    // at least 1e-14 apart from `at`: a step from t0 = 0 to the number next to it (5e-324) is not solvable
    [at.next_down().min(at - 1e-14), at.next_up().max(at + 1e-14)]
}

impl Compiled {
    /// The time a stage at `ts` of a step from `start` evaluates at, in lane `q`: a tableau node beyond the step (c > 1,
    /// as Kvaerno5 has one) does not pass a switch time that the step stops short of. Without switch times, `ts`.
    pub(crate) fn switch_cap<const W: usize>(&self, r: &[[f64; W]], start: f64, ts: f64, q: usize) -> f64 {
        self.switch_regs.iter().fold(ts, |ts, &g| {
            let [below, above] = around(r[g as usize][q]);
            if start <= below && ts > below {
                below
            } else if ts < start && start >= above && ts < above {
                above
            } else {
                ts
            }
        })
    }
}

/// Every switch time of `model` that is not a literal, as an expression of constants.
pub(crate) fn switch_times(model: &Model) -> Vec<Expr> {
    let mut fixed: HashSet<&str> = model.constants.iter().map(|c| c.id.as_str()).collect();
    loop {
        let before = fixed.len();
        for a in &model.assignments {
            if !fixed.contains(a.target.as_str()) && constant(&a.math, &fixed) {
                fixed.insert(&a.target);
            }
        }
        if fixed.len() == before {
            break;
        }
    }
    let mut out = vec![];
    let math = model
        .assignments
        .iter()
        .map(|a| &a.math)
        .chain(model.rate_rules.iter().map(|a| &a.math))
        .chain(model.algebraic_rules.iter().map(|a| &a.math))
        .chain(model.reactions.iter().map(|r| &r.rate));
    for e in math {
        walk(e, &fixed, &mut out);
    }
    out
}

fn constant(e: &Expr, fixed: &HashSet<&str>) -> bool {
    match e {
        Expr::Num(_) => true,
        Expr::Sym(s) => fixed.contains(s.as_str()),
        Expr::Op(_, args) => args.iter().all(|a| constant(a, fixed)),
    }
}

fn walk(e: &Expr, fixed: &HashSet<&str>, out: &mut Vec<Expr>) {
    let Expr::Op(op, args) = e else { return };
    if matches!(op, Op::Lt | Op::Gt | Op::Leq | Op::Geq) && args.len() == 2 {
        let is_time = |a: &Expr| matches!(a, Expr::Sym(s) if s == "time");
        for (a, b) in [(&args[0], &args[1]), (&args[1], &args[0])] {
            if !constant(b, fixed) {
                continue;
            }
            let at = match a {
                // `time` against a literal is one of the model's breakpoints already
                a if is_time(a) => (!matches!(b, Expr::Num(_))).then(|| b.clone()),
                Expr::Op(Op::Sub, d) if d.len() == 2 && is_time(&d[0]) && constant(&d[1], fixed) => {
                    Some(match b {
                        Expr::Num(z) if *z == 0.0 => d[1].clone(),
                        _ => Expr::Op(Op::Add, vec![d[1].clone(), b.clone()]),
                    })
                }
                _ => None,
            };
            if let Some(at) = at {
                if !out.contains(&at) {
                    out.push(at);
                }
            }
        }
    }
    for a in args {
        walk(a, fixed, out);
    }
}
