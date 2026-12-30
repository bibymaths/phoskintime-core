//! The steady state of a model from a start state, as SED-ML means it: a root of the rates that keeps the model's
//! conserved totals.
//!
//! The core's rest search keeps the totals of each block of its decomposition, not totals spanning blocks (in
//! `A -> B` it leaves `B` at its start value). So its root is checked against the totals of the whole
//! stoichiometry; where they moved, the model is integrated towards rest first and the search starts there.

use pktcore::rk::Method;
use pktcore::steady::RestLimits;
use pktcore::{Compiled, Model, SimOptions};

use crate::Error;

/// A basis of the `w` with `w^T N = 0`, `N` the stoichiometry over the states; states with a rate or algebraic rule
/// are in none.
fn conserved(model: &Model, states: &[String]) -> Vec<Vec<f64>> {
    let n = states.len();
    let index = |id: &str| states.iter().position(|s| s == id);
    // N^T: one row per reaction, and one per ruled state
    let mut rows: Vec<Vec<f64>> = model
        .reactions
        .iter()
        .map(|r| {
            let mut row = vec![0.0; n];
            for (id, c) in &r.stoichiometry {
                if let Some(i) = index(id) {
                    row[i] += c;
                }
            }
            row
        })
        .collect();
    for a in model.rate_rules.iter().chain(&model.algebraic_rules) {
        if let Some(i) = index(&a.target) {
            let mut row = vec![0.0; n];
            row[i] = 1.0;
            rows.push(row);
        }
    }
    // reduced row echelon form
    let mut pivots = Vec::new();
    let mut r = 0;
    for col in 0..n {
        let Some(best) = (r..rows.len()).max_by(|&a, &b| rows[a][col].abs().total_cmp(&rows[b][col].abs())) else { break };
        if rows[best][col].abs() < 1e-9 {
            continue;
        }
        rows.swap(r, best);
        let pivot = rows[r][col];
        rows[r].iter_mut().for_each(|x| *x /= pivot);
        let lead = rows[r].clone();
        for (k, row) in rows.iter_mut().enumerate() {
            let f = row[col];
            if k != r && f != 0.0 {
                row.iter_mut().zip(&lead).for_each(|(x, l)| *x -= f * l);
            }
        }
        pivots.push(col);
        r += 1;
    }
    (0..n)
        .filter(|c| !pivots.contains(c))
        .map(|free| {
            let mut w = vec![0.0; n];
            w[free] = 1.0;
            for (k, &p) in pivots.iter().enumerate() {
                w[p] = -rows[k][free];
            }
            w
        })
        .collect()
}

fn kept(laws: &[Vec<f64>], start: &[[f64; 1]], y: &[[f64; 1]]) -> bool {
    laws.iter().all(|w| {
        let (mut change, mut scale) = (0.0, 0.0);
        for ((w, a), b) in w.iter().zip(start).zip(y) {
            change += w * (b[0] - a[0]);
            scale += (w * a[0]).abs() + (w * b[0]).abs();
        }
        change.abs() <= 1e-6 * scale + 1e-9
    })
}

/// The states at the steady state of `compiled` from `start` (`None`: the model's initial state), every
/// `|dy/dt| <= tol`.
pub(super) fn solve(model: &Model, compiled: &Compiled, start: Option<&[[f64; 1]]>, tol: f64) -> Result<Vec<[f64; 1]>, Error> {
    let start = match start {
        Some(y) => y.to_vec(),
        None => compiled.initial_state::<1>(None, 0.0)?,
    };
    let laws = conserved(model, &compiled.state_ids);
    let limits = RestLimits { max_time: None, wall_time: None, max_simulated_time: None, cancel: None };
    let search = |guess: &[[f64; 1]]| compiled.steady_state_at::<1>(None, 0.0, Some(guess), tol, &limits);
    let mut out = search(&start)?;
    let mut why = out.info.reason[0].clone().unwrap_or_default();
    let found = |out: &pktcore::steady::RestOutcome<1>| out.info.rate_ok[0] && out.info.min_state[0] >= -tol.max(1e-9);
    if found(&out) && kept(&laws, &start, &out.y) {
        return Ok(out.y);
    }
    let method = if compiled.has_algebraic_rules() { Method::Bdf } else { Method::Lsoda };
    let options = SimOptions { rtol: 1e-10, atol: 1e-12, method, ..SimOptions::default() };
    for end in [1e2, 1e4, 1e6, 1e8] {
        let regs = compiled.state_regs.clone();
        let run = match compiled.simulate_changes_from::<1>(None, &[], Some(&start), &[end], &regs, &options) {
            Ok(r) if r.lane_errors[0].is_none() => r,
            Ok(r) => {
                why = r.lane_errors[0].clone().unwrap_or_default();
                break;
            }
            Err(e) => {
                why = e.to_string();
                break;
            }
        };
        out = search(&run.values[0])?;
        if found(&out) && kept(&laws, &start, &out.y) {
            return Ok(out.y);
        }
        why = out.info.reason[0].clone().unwrap_or_else(|| "the conserved totals were not kept".into());
    }
    Err(Error::Solve(format!("no steady state found: {why}")))
}
