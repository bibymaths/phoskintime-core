//! Compiling a model: tapes, blocks (strongly connected components), events, sensitivity tapes.

use super::*;
use pkt_linalg::svd::{dot, jacobi_svd, rot};

/// Orthonormal basis of the range of the block's stoichiometry (rows: the block's states, columns: every reaction or
/// rate rule that changes one of them), column-major n x r, its rank r, and an orthonormal basis of the orthogonal
/// complement (the conservation laws of the block: column-major n x (n - r), empty when r = n).
pub(crate) fn range_of(cols: &[Vec<(usize, f64)>], comp: &[usize]) -> (Vec<f64>, usize, Vec<f64>) {
    let n = comp.len();
    let pos: HashMap<usize, usize> = comp.iter().enumerate().map(|(i, &s)| (s, i)).collect();
    let local: Vec<Vec<(usize, f64)>> = cols
        .iter()
        .map(|c| c.iter().filter_map(|&(s, v)| pos.get(&s).map(|&i| (i, v))).collect::<Vec<_>>())
        .filter(|c: &Vec<(usize, f64)>| !c.is_empty())
        .collect();
    if local.is_empty() {
        return (vec![], 0, identity(n));
    }
    let m = local.len();
    // a^T (m x n, column-major): the left singular vectors of the n x m stoichiometry `a` are the right ones of a^T,
    // all n of them, the complement's included. The fixed-order Jacobi SVD gives the same basis on every target (the
    // rest search's bits, ACCEPTANCE B9)
    let mut at = vec![0.0f64; m * n];
    for (j, c) in local.iter().enumerate() {
        for &(i, v) in c {
            at[i * m + j] += v;
        }
    }
    let mut v = vec![0.0; n * n];
    if !jacobi_svd(m, n, &mut at, &mut v, dot, rot) {
        return (identity(n), n, vec![]);
    }
    let sv: Vec<f64> = at.chunks_exact(m).map(|c| dot(c, c).sqrt()).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| sv[b].total_cmp(&sv[a]).then(a.cmp(&b)));
    let smax = sv.iter().fold(0.0f64, |a, &b| a.max(b));
    let tol = smax * (n.max(m) as f64) * f64::EPSILON * 16.0;
    let r = sv.iter().filter(|&&s| s > tol).count();
    if r == n {
        return (identity(n), n, vec![]);
    }
    let mut basis = vec![0.0; n * r];
    for j in 0..r {
        basis[j * n..(j + 1) * n].copy_from_slice(&v[order[j] * n..(order[j] + 1) * n]);
    }
    let mut null = vec![0.0; n * (n - r)];
    for j in r..n {
        null[(j - r) * n..(j - r + 1) * n].copy_from_slice(&v[order[j] * n..(order[j] + 1) * n]);
    }
    let m = n - r;
    // the laws' supports exact: an entry at the rounding of the decomposition (1e-16 on a state outside every law)
    // is set to 0, then the basis orthonormalised again (modified Gram-Schmidt, twice; it keeps the zeros). Without
    // that, W^T y reads states the laws do not hold, and keeping it constant moves the true totals by 1e-16 times
    // the change of those states (3.8e-7 on kinase_complex, whose free substrates reach 1e9)
    for k in 0..m {
        let col = &mut null[k * n..(k + 1) * n];
        let big = col.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        for v in col.iter_mut() {
            if v.abs() <= 1e-12 * big {
                *v = 0.0;
            }
        }
    }
    for _ in 0..2 {
        for k in 0..m {
            for l in 0..k {
                let d: f64 = (0..n).map(|i| null[k * n + i] * null[l * n + i]).sum();
                for i in 0..n {
                    null[k * n + i] -= d * null[l * n + i];
                }
            }
            let nn = (0..n).map(|i| null[k * n + i] * null[k * n + i]).sum::<f64>().sqrt();
            for i in 0..n {
                null[k * n + i] /= nn;
            }
        }
    }
    (basis, r, null)
}

pub(crate) fn identity(n: usize) -> Vec<f64> {
    let mut b = vec![0.0; n * n];
    for i in 0..n {
        b[i * n + i] = 1.0;
    }
    b
}

fn delay_name(k: usize) -> String {
    format!("__delay{k}")
}

/// The model with every distinct `delay(x, d)` replaced by the symbol [`delay_name`] (None without one), and the
/// calls, inner ones first.
fn take_delays(model: &Model) -> (Option<Model>, Vec<(Expr, Expr)>) {
    fn walk(e: &mut Expr, calls: &mut Vec<(Expr, Expr)>) {
        let Expr::Op(op, args) = e else { return };
        args.iter_mut().for_each(|a| walk(a, calls));
        if *op == Op::Delay && args.len() == 2 {
            let call = (args[0].clone(), args[1].clone());
            let k = calls.iter().position(|c| *c == call).unwrap_or_else(|| {
                calls.push(call);
                calls.len() - 1
            });
            *e = Expr::Sym(delay_name(k));
        }
    }
    let mut m = model.clone();
    let mut calls = Vec::new();
    for a in m.assignments.iter_mut().chain(&mut m.initial_assignments).chain(&mut m.rate_rules).chain(&mut m.algebraic_rules) {
        walk(&mut a.math, &mut calls);
    }
    for r in &mut m.reactions {
        walk(&mut r.rate, &mut calls);
    }
    for ev in &mut m.events {
        walk(&mut ev.trigger, &mut calls);
        ev.assignments.iter_mut().for_each(|a| walk(&mut a.math, &mut calls));
        ev.delay.iter_mut().chain(&mut ev.priority).for_each(|e| walk(e, &mut calls));
    }
    ((!calls.is_empty()).then_some(m), calls)
}

/// Whether `e` is affine in the states and `time` with coefficients of constants, discrete variables and numbers:
/// Some(it reads a state or time), None when it is not affine (or reads anything else).
pub(crate) fn affine_in_states(e: &Expr, states: &[String], consts: &[String], discrete: &[String]) -> Option<bool> {
    let go = |x: &Expr| affine_in_states(x, states, consts, discrete);
    match e {
        Expr::Num(_) => Some(false),
        Expr::Sym(s) if s == "time" || states.iter().any(|v| v == s) => Some(true),
        Expr::Sym(s) if consts.iter().any(|v| v == s) || discrete.iter().any(|v| v == s) => Some(false),
        Expr::Sym(_) => None,
        Expr::Op(Op::Add | Op::Sub, a) => a.iter().map(go).try_fold(false, |acc, v| v.map(|v| acc || v)),
        Expr::Op(Op::Neg, a) => go(&a[0]),
        Expr::Op(Op::Mul, a) => {
            let v: Option<Vec<bool>> = a.iter().map(go).collect();
            let v = v?;
            (v.iter().filter(|&&d| d).count() <= 1).then(|| v.iter().any(|&d| d))
        }
        Expr::Op(Op::Div, a) => match (go(&a[0])?, go(&a[1])?) {
            (d, false) => Some(d),
            _ => None,
        },
        _ => None,
    }
}

pub(crate) fn reads(e: &Expr) -> Vec<String> {
    let mut v = Vec::new();
    e.symbols(&mut v);
    v.into_iter().map(|s| s.to_string()).collect()
}

/// Topological order of named items by the names they read (only names in `items` count). Err: a cycle.
pub(crate) fn topo(items: &[(String, Vec<String>)]) -> Result<Vec<usize>, String> {
    let idx: HashMap<&str, usize> = items.iter().enumerate().map(|(i, (n, _))| (n.as_str(), i)).collect();
    let mut state = vec![0u8; items.len()];
    let mut order = Vec::with_capacity(items.len());
    for start in 0..items.len() {
        if state[start] != 0 {
            continue;
        }
        let mut stack: Vec<(usize, usize)> = vec![(start, 0)];
        state[start] = 1;
        while let Some(&mut (v, ref mut pos)) = stack.last_mut() {
            let deps = &items[v].1;
            if *pos < deps.len() {
                let d = &deps[*pos];
                *pos += 1;
                if let Some(&w) = idx.get(d.as_str()) {
                    if w == v {
                        return Err(items[v].0.clone());
                    }
                    match state[w] {
                        0 => {
                            state[w] = 1;
                            stack.push((w, 0));
                        }
                        1 => return Err(format!("{} -> {}", items[v].0, items[w].0)),
                        _ => {}
                    }
                }
            } else {
                state[v] = 2;
                order.push(v);
                stack.pop();
            }
        }
    }
    Ok(order)
}

/// `e` with every `eq(a, b)` as `eq(a, b) or f` and every `neq(a, b)` as `neq(a, b) and not f`, `f` a symbol per
/// comparison (0 except at its instant, see [`Equality`]); the comparisons as `(a - b, f, is neq)` in `out`.
fn take_equalities(e: &Expr, event: usize, out: &mut Vec<(Expr, String, bool)>) -> Expr {
    let Expr::Op(op, args) = e else { return e.clone() };
    let args: Vec<Expr> = args.iter().map(|a| take_equalities(a, event, out)).collect();
    if !matches!(op, Op::Eq | Op::Neq) || args.len() != 2 {
        return Expr::Op(*op, args);
    }
    let neq = *op == Op::Neq;
    let name = format!("__eq{event}_{}", out.len());
    out.push((Expr::Op(Op::Sub, vec![args[0].clone(), args[1].clone()]), name.clone(), neq));
    let f = Expr::Sym(name);
    let cmp = Expr::Op(*op, args);
    if neq {
        Expr::Op(Op::And, vec![cmp, Expr::Op(Op::Not, vec![f])])
    } else {
        Expr::Op(Op::Or, vec![cmp, f])
    }
}

/// Is `e` free of `time` and of every name in `banned`?
pub(crate) fn free_of(e: &Expr, banned: &HashSet<&str>) -> bool {
    reads(e).iter().all(|s| s != "time" && !banned.contains(s.as_str()))
}

/// Whether a reaction rate or a rule has `floor`, `ceil` or `piecewise`, so the right-hand side can jump in the state.
fn rate_jumps(m: &Model) -> bool {
    fn jumps(e: &Expr) -> bool {
        match e {
            Expr::Op(op, args) => matches!(op, Op::Floor | Op::Ceil | Op::Piecewise) || args.iter().any(jumps),
            _ => false,
        }
    }
    m.reactions.iter().map(|r| &r.rate).chain(m.assignments.iter().chain(&m.rate_rules).chain(&m.algebraic_rules).map(|a| &a.math)).any(jumps)
}

impl Compiled {
    /// The smallest step at `t` of the Runge-Kutta methods (below it a failing step ends the run). A rate that jumps
    /// in the state is only passed by a step so short that the jump's size is within the tolerances, so such a model
    /// steps down to the resolution of the time; a smooth one stops earlier, where it has blown up.
    pub(crate) fn hmin(&self, t: f64) -> f64 {
        let floor = if self.rate_jumps { 16.0 * f64::EPSILON } else { 1e-13 };
        floor * t.abs().max(1.0)
    }

    /// Compile a model: registers, blocks and the tapes of rates, Jacobians, events and derivatives. Sets faer's
    /// global parallelism to sequential.
    ///
    /// Errors: `CoreError::Invalid` for an inconsistent model (a name defined twice, an unknown symbol, a wrong
    /// target), `CoreError::unsupported` for what the engine does not handle (a missing value without an initial
    /// assignment, cycles of assignments, a reaction id in math, events other than time triggers).
    pub fn new(model: &Model) -> Result<Compiled, CoreError> {
        // every distinct `delay(x, d)` becomes a symbol that the run's history fills (`delay`)
        let (rewritten, calls) = take_delays(model);
        let model = rewritten.as_ref().unwrap_or(model);
        // switch times that are expressions of constants: assignments of their own, read at the start of each run
        let switches = super::switches::switch_times(model);
        let switch_ids: Vec<String> = (0..switches.len()).map(|k| format!("__switch{k}")).collect();
        let switched = (!switches.is_empty()).then(|| {
            let mut m = model.clone();
            m.assignments.extend(switch_ids.iter().zip(switches).map(|(t, math)| pkt_model::model::Assign { target: t.clone(), math }));
            m
        });
        let model = switched.as_ref().unwrap_or(model);
        // faer runs sequentially inside a solve: parallelism is across batches, so results do not depend on threads
        faer::set_global_parallelism(faer::Par::Seq);
        let mut regs = Regs::default();
        let time = regs.named("time");
        debug_assert_eq!(time, 0);
        let mut defined: HashSet<String> = HashSet::new();
        let mut def = |n: &str, what: &str| -> Result<(), CoreError> {
            if n == "time" || !defined.insert(n.to_string()) {
                return Err(CoreError::Invalid(format!("{what} '{n}' defined twice or reserved")));
            }
            Ok(())
        };
        let ia_targets: HashSet<&str> = model.initial_assignments.iter().map(|a| a.target.as_str()).collect();
        let val = |v: Option<f64>, id: &str| -> Result<f64, CoreError> {
            match v {
                Some(x) => Ok(x),
                None if ia_targets.contains(id) => Ok(f64::NAN),
                None => Err(CoreError::unsupported("value not set and no initial assignment", id)),
            }
        };
        let determined: HashSet<&str> = model.algebraic_rules.iter().map(|a| a.target.as_str()).collect();
        if !determined.is_empty() && model.steady_state.is_some() {
            return Err(CoreError::unsupported("a steady-state start of a model with algebraic rules", "algebraic rules"));
        }
        let mut const_ids = vec![];
        let mut const_regs = vec![];
        let mut const_default = vec![];
        for c in &model.constants {
            def(&c.id, "constant")?;
            const_ids.push(c.id.clone());
            const_regs.push(regs.named(&c.id));
            const_default.push(val(c.value, &c.id)?);
        }
        let (mut discrete_ids, mut discrete_regs, mut discrete_default) = (vec![], vec![], vec![]);
        for c in &model.discrete {
            def(&c.id, "discrete")?;
            discrete_ids.push(c.id.clone());
            discrete_regs.push(regs.named(&c.id));
            discrete_default.push(val(c.value, &c.id)?);
        }
        let (mut state_ids, mut state_regs, mut state_default) = (vec![], vec![], vec![]);
        for s in &model.states {
            def(&s.id, "state")?;
            state_ids.push(s.id.clone());
            state_regs.push(regs.named(&s.id));
            // (an algebraic variable needs no start value: the rules give it)
            state_default.push(match s.initial {
                None if determined.contains(s.id.as_str()) => f64::NAN,
                v => val(v, &s.id)?,
            });
        }
        let ns = state_ids.len();
        let state_index: HashMap<&str, usize> = state_ids.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
        for a in &model.assignments {
            def(&a.target, "assignment")?;
            regs.named(&a.target);
        }
        let delay_syms: Vec<u32> = (0..calls.len()).map(|k| regs.named(&delay_name(k))).collect();
        let assign_ids: Vec<String> = model.assignments.iter().map(|a| a.target.clone()).collect();
        let assign_regs: Vec<u32> = assign_ids.iter().map(|a| regs.get(a).unwrap()).collect();
        // every symbol read must be defined
        let names: HashSet<String> = regs.names.keys().cloned().collect();
        let known = |s: &str| names.contains(s);
        let rx_ids: HashSet<&str> = model.reactions.iter().map(|r| r.id.as_str()).collect();
        let check = |e: &Expr, at: &str| -> Result<(), CoreError> {
            for s in reads(e) {
                if !known(&s) {
                    if rx_ids.contains(s.as_str()) {
                        return Err(CoreError::unsupported(
                            "a reaction id in math (a reaction's rate as a symbol)",
                            format!("{at}: '{s}'"),
                        ));
                    }
                    return Err(CoreError::Invalid(format!("{at}: unknown symbol '{s}'")));
                }
            }
            Ok(())
        };
        for a in &model.assignments {
            check(&a.math, &format!("assignment {}", a.target))?;
        }

        // assignments in dependency order
        let a_items: Vec<(String, Vec<String>)> =
            model.assignments.iter().map(|a| (a.target.clone(), reads(&a.math))).collect();
        let a_order = topo(&a_items).map_err(|c| CoreError::unsupported("cycle of assignment rules", c))?;
        let a_index: HashMap<&str, usize> = assign_ids.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
        // states each assignment reads (transitively)
        let mut a_states: Vec<Vec<usize>> = vec![vec![]; assign_ids.len()];
        for &i in &a_order {
            let mut set: Vec<usize> = Vec::new();
            for s in &a_items[i].1 {
                if let Some(&j) = state_index.get(s.as_str()) {
                    set.push(j);
                } else if let Some(&k) = a_index.get(s.as_str()) {
                    set.extend_from_slice(&a_states[k]);
                }
            }
            set.sort_unstable();
            set.dedup();
            a_states[i] = set;
        }

        // the rate of every state
        let mut terms: Vec<Vec<Expr>> = vec![vec![]; ns];
        for r in &model.reactions {
            check(&r.rate, &format!("reaction {}", r.id))?;
            for (sp, st) in &r.stoichiometry {
                let &j = state_index
                    .get(sp.as_str())
                    .ok_or_else(|| CoreError::Invalid(format!("reaction {}: '{sp}' is no state", r.id)))?;
                if *st == 0.0 {
                    continue;
                }
                let term = if *st == 1.0 {
                    r.rate.clone()
                } else if *st == -1.0 {
                    Expr::Op(Op::Neg, vec![r.rate.clone()])
                } else {
                    Expr::Op(Op::Mul, vec![Expr::Num(*st), r.rate.clone()])
                };
                terms[j].push(term);
            }
        }
        let mut rate_rule_of: Vec<bool> = vec![false; ns];
        for rr in &model.rate_rules {
            check(&rr.math, &format!("rate rule {}", rr.target))?;
            let &j = state_index
                .get(rr.target.as_str())
                .ok_or_else(|| CoreError::Invalid(format!("rate rule of '{}', which is no state", rr.target)))?;
            if rate_rule_of[j] || !terms[j].is_empty() {
                return Err(CoreError::unsupported("state with a rate rule and reactions or two rate rules", &rr.target));
            }
            rate_rule_of[j] = true;
            terms[j].push(rr.math.clone());
        }
        let mut algebraic = vec![false; ns];
        for a in &model.algebraic_rules {
            check(&a.math, &format!("algebraic rule of {}", a.target))?;
            let &j = state_index
                .get(a.target.as_str())
                .ok_or_else(|| CoreError::Invalid(format!("algebraic rule determining '{}', which is no state", a.target)))?;
            if algebraic[j] || rate_rule_of[j] || !terms[j].is_empty() {
                return Err(CoreError::unsupported("state with an algebraic rule and another rule or reactions", &a.target));
            }
            algebraic[j] = true;
            terms[j].push(a.math.clone());
        }
        // stoichiometry columns: one per reaction (its coefficients per state), one per rate rule (a unit column)
        let mut stoich_cols: Vec<Vec<(usize, f64)>> = Vec::new();
        for r in &model.reactions {
            let col: Vec<(usize, f64)> = r
                .stoichiometry
                .iter()
                .filter(|(_, st)| *st != 0.0)
                .filter_map(|(sp, st)| state_index.get(sp.as_str()).map(|&j| (j, *st)))
                .collect();
            if !col.is_empty() {
                stoich_cols.push(col);
            }
        }
        for (j, &rr) in rate_rule_of.iter().enumerate() {
            if rr {
                stoich_cols.push(vec![(j, 1.0)]);
            }
        }
        let rhs: Vec<Expr> = terms
            .into_iter()
            .map(|t| match t.len() {
                0 => Expr::Num(0.0),
                1 => t.into_iter().next().unwrap(),
                _ => Expr::Op(Op::Add, t),
            })
            .collect();
        // state dependency graph
        let mut adj: Vec<Vec<usize>> = vec![vec![]; ns];
        for (i, e) in rhs.iter().enumerate() {
            let mut set = Vec::new();
            for s in reads(e) {
                if let Some(&j) = state_index.get(s.as_str()) {
                    set.push(j);
                } else if let Some(&k) = a_index.get(s.as_str()) {
                    set.extend_from_slice(&a_states[k]);
                }
            }
            set.sort_unstable();
            set.dedup();
            adj[i] = set;
        }
        let comps = sccs(&adj);
        let mut block_of_state = vec![0usize; ns];
        for (b, comp) in comps.iter().enumerate() {
            for &s in comp {
                block_of_state[s] = b;
            }
        }
        // home block of an assignment: the last block among the states it reads (None: no state)
        let home: Vec<Option<usize>> =
            a_states.iter().map(|st| st.iter().map(|&s| block_of_state[s]).max()).collect();

        // constant assignments: read only constants (transitively through other constant assignments), no state, no
        // time, no discrete variable. Their values are set by the init tape at the start and by `refresh` after timed
        // changes and events (the only ways a constant changes), so the per-step time tape leaves them out; the same
        // operations on the same inputs: the same bits.
        let const_names: HashSet<&str> = const_ids.iter().map(|s| s.as_str()).collect();
        let mut const_assign = vec![false; model.assignments.len()];
        for &i in &a_order {
            const_assign[i] = home[i].is_none()
                && reads(&model.assignments[i].math).iter().all(|s| {
                    const_names.contains(s.as_str()) || a_index.get(s.as_str()).is_some_and(|&k| const_assign[k])
                });
        }
        // time tape: assignments that read no state; `time_tape` per step (without the constant ones), `time_tape_full`
        // for the derivative tapes (their tangents and adjoints are built from all of them)
        // `const_tape`: the constant assignments alone, run at the start and at every refresh (its temporaries are
        // read by the tangent tapes, which do not recompute the primal values)
        let mut time_tape = vec![];
        let mut time_tape_full = vec![];
        let mut const_tape = vec![];
        for (kind, tape) in [(0, &mut time_tape), (1, &mut time_tape_full), (2, &mut const_tape)] {
            let mut b = Builder::new(&mut regs);
            for &i in &a_order {
                let take = match kind {
                    0 => home[i].is_none() && !const_assign[i],
                    1 => home[i].is_none(),
                    _ => const_assign[i],
                };
                if take {
                    let r = b.expr(&model.assignments[i].math, &format!("assignment {}", assign_ids[i]))?;
                    b.store(assign_regs[i], r);
                }
            }
            *tape = b.finish();
        }

        // all assignments (outputs, after events)
        let mut b = Builder::new(&mut regs);
        for &i in &a_order {
            let r = b.expr(&model.assignments[i].math, &format!("assignment {}", assign_ids[i]))?;
            b.store(assign_regs[i], r);
        }
        let all_tape = b.finish();

        // the delays' `x` and `d`, which must not read a delayed value
        let mut delays = Vec::with_capacity(calls.len());
        {
            let targets: HashSet<&str> =
                model.events.iter().flat_map(|e| e.assignments.iter().map(|a| a.target.as_str())).collect();
            let discrete: HashSet<&str> = model.discrete.iter().map(|c| c.id.as_str()).collect();
            // every symbol `e` reads, through the assignments too
            let closure = |e: &Expr| -> HashSet<String> {
                let mut seen = HashSet::new();
                let mut stack = reads(e);
                while let Some(s) = stack.pop() {
                    if seen.insert(s.clone()) {
                        if let Some(&k) = a_index.get(s.as_str()) {
                            stack.extend(a_items[k].1.iter().cloned());
                        }
                    }
                }
                seen
            };
            // (name, the delayed values its `d` reads): evaluated in that order
            let mut order: Vec<(String, Vec<String>)> = Vec::new();
            for (k, (x, d)) in calls.iter().enumerate() {
                check(x, "delay")?;
                check(d, "delay")?;
                let (cx, cd) = (closure(x), closure(d));
                if cx.iter().any(|s| s.starts_with("__delay")) {
                    return Err(CoreError::unsupported("a delay() inside the value of a delay()", "delay"));
                }
                let constant_d = !cd.iter().any(|s| {
                    s == "time" || s.starts_with("__delay") || state_index.contains_key(s.as_str())
                        || discrete.contains(s.as_str()) || targets.contains(s.as_str())
                });
                order.push((delay_name(k), cd.iter().filter(|s| s.starts_with("__delay")).cloned().collect()));
                let pure = !cx.iter().any(|s| {
                    state_index.contains_key(s.as_str()) || discrete.contains(s.as_str()) || targets.contains(s.as_str())
                });
                let mut tape_of = |e: &Expr| -> Result<(Tape, u32), CoreError> {
                    let mut b = Builder::new(&mut regs);
                    let v = b.expr(e, "delay")?;
                    let r = b.regs.alloc();
                    b.store(r, v);
                    Ok((b.finish().into(), r))
                };
                let (x, x_reg) = tape_of(x)?;
                let (d, d_reg) = tape_of(d)?;
                delays.push(super::delay::DelaySpec {
                    sym: delay_syms[k],
                    x,
                    x_reg,
                    d,
                    d_reg,
                    pure,
                    constant_d,
                    x_adj: Tape::default(),
                    x_seed: 0,
                    t_adj: 0,
                    d_adj: Tape::default(),
                    d_seed: 0,
                    x_plain: false,
                    x_reads_discrete: false,
                });
            }
            let order = topo(&order).map_err(|c| CoreError::unsupported("delays that depend on each other", c))?;
            delays = order.into_iter().map(|k| delays[k].clone()).collect();
        }

        // derivative registers
        let freg: Vec<u32> = (0..ns).map(|i| regs.named(&format!("__d_{}", state_ids[i]))).collect();

        let mut blocks = Vec::with_capacity(comps.len());
        let mut max_block = 1;
        for (bp, comp) in comps.iter().enumerate() {
            let n = comp.len();
            max_block = max_block.max(n);
            // assignments the block's rates need (transitively) whose home is this block
            let mut need: HashSet<usize> = HashSet::new();
            let mut stack: Vec<usize> = vec![];
            for &s in comp {
                for sym in reads(&rhs[s]) {
                    if let Some(&k) = a_index.get(sym.as_str()) {
                        stack.push(k);
                    }
                }
            }
            while let Some(k) = stack.pop() {
                if home[k] == Some(bp) && need.insert(k) {
                    for sym in &a_items[k].1 {
                        if let Some(&k2) = a_index.get(sym.as_str()) {
                            stack.push(k2);
                        }
                    }
                }
            }
            let sreg: Vec<u32> = comp.iter().map(|&s| state_regs[s]).collect();
            let bfreg: Vec<u32> = comp.iter().map(|&s| freg[s]).collect();
            // values
            let mut b = Builder::new(&mut regs);
            for &i in &a_order {
                if need.contains(&i) {
                    let r = b.expr(&model.assignments[i].math, &assign_ids[i])?;
                    b.store(assign_regs[i], r);
                }
            }
            for (k, &s) in comp.iter().enumerate() {
                let r = b.expr(&rhs[s], &format!("rate of {}", state_ids[s]))?;
                b.store(bfreg[k], r);
            }
            let inner_val = b.finish();
            let deg = degrees(&inner_val, &sreg, &regs);
            let linear = bfreg.iter().all(|r| deg.get(r).copied().unwrap_or(0) <= 1);
            // values and the exact block Jacobian
            let mut b = Builder::new(&mut regs);
            for &i in &a_order {
                if need.contains(&i) {
                    let r = b.expr(&model.assignments[i].math, &assign_ids[i])?;
                    b.store(assign_regs[i], r);
                }
            }
            for (k, &s) in comp.iter().enumerate() {
                let r = b.expr(&rhs[s], &format!("rate of {}", state_ids[s]))?;
                b.store(bfreg[k], r);
            }
            let primal_end = b.ins.len();
            let one = b.lit(1.0);
            let mut jent: Vec<(u32, u32)> = Vec::new();
            let mut jreg: Vec<u32> = Vec::new();
            for (j, &sj) in sreg.iter().enumerate() {
                let seed: HashMap<u32, u32> = [(sj, one)].into_iter().collect();
                let t = b.tangent(0..primal_end, &seed);
                for (i, &fi) in bfreg.iter().enumerate() {
                    if let Some(&src) = t.get(&fi) {
                        // an entry that folded to the literal 0 is structurally zero
                        if b.regs.literal_value(src) == Some(0.0) {
                            continue;
                        }
                        let dst = b.regs.alloc();
                        b.store(dst, src);
                        jent.push((i as u32, j as u32));
                        jreg.push(dst);
                    }
                }
            }
            let inner_jac = b.finish();
            let mut vars: Vec<u32> = vec![0];
            vars.extend_from_slice(&state_regs);
            vars.extend_from_slice(&assign_regs);
            let jdeg = degrees(&inner_jac, &vars, &regs);
            let jac_const = jreg.iter().all(|r| jdeg.get(r).copied().unwrap_or(0) == 0);
            let sparse = if n > DENSE_MAX { Some(SparseBlock::new(n, &jent)?) } else { None };
            let (range_basis, range_rank, null_basis) = range_of(&stoich_cols, comp);
            // the bordered matrix of the rest search on a block with conservation laws (see `steady.rs`)
            let bordered = match (&sparse, range_rank < n) {
                (Some(_), true) => Some(SparseBlock::bordered(n, n - range_rank, &jent)?),
                _ => None,
            };
            // post: every assignment whose home is this block, at the block's final values
            let mut b = Builder::new(&mut regs);
            for &i in &a_order {
                if home[i] == Some(bp) {
                    let r = b.expr(&model.assignments[i].math, &assign_ids[i])?;
                    b.store(assign_regs[i], r);
                }
            }
            let post = b.finish();
            blocks.push(Block {
                states: comp.clone(),
                linear,
                jac_const,
                sreg,
                freg: bfreg,
                jent,
                jreg,
                inner_jac: inner_jac.into(),
                inner_val: inner_val.into(),
                post: post.into(),
                sparse,
                range_basis,
                range_rank,
                null_basis,
                bordered,
                val_adj: Tape::default(),
                post_adj: Tape::default(),
                val_jvp: Tape::default(),
                post_jvp: Tape::default(),
            });
        }

        // initial values: initial assignments and assignment rules at t0, in their joint dependency order
        let mut items: Vec<(String, Vec<String>)> = Vec::new();
        let mut item_expr: Vec<(u32, Expr)> = Vec::new();
        let mut ia_seen = HashSet::new();
        for ia in &model.initial_assignments {
            check(&ia.math, &format!("initial assignment {}", ia.target))?;
            let reg = regs
                .get(&ia.target)
                .filter(|_| !a_index.contains_key(ia.target.as_str()))
                .ok_or_else(|| CoreError::Invalid(format!("initial assignment to '{}'", ia.target)))?;
            if !ia_seen.insert(ia.target.clone()) {
                return Err(CoreError::Invalid(format!("two initial assignments to '{}'", ia.target)));
            }
            items.push((ia.target.clone(), reads(&ia.math)));
            item_expr.push((reg, ia.math.clone()));
        }
        for (i, a) in model.assignments.iter().enumerate() {
            items.push((a.target.clone(), a_items[i].1.clone()));
            item_expr.push((assign_regs[i], a.math.clone()));
        }
        let order = topo(&items).map_err(|c| CoreError::unsupported("cycle of initial assignments and rules", c))?;
        let mut b = Builder::new(&mut regs);
        for &k in &order {
            let (reg, e) = &item_expr[k];
            let r = b.expr(e, &items[k].0)?;
            b.store(*reg, r);
        }
        let init_tape = b.finish();
        // the initial assignments to constants evaluated again from the current states, which keep their values (the
        // rest-state iteration of a steady-state start, `steady.rs`): the start's order without the initial
        // assignments to states; empty when no initial assignment sets a constant
        let state_set: HashSet<u32> = state_regs.iter().copied().collect();
        let const_set_all: HashSet<u32> = const_regs.iter().copied().collect();
        // the targets of initial assignments other than states: constants and discrete variables (start order)
        let mut ia_target_regs: Vec<u32> = Vec::new();
        for &k in &order {
            if k < model.initial_assignments.len() && !state_set.contains(&item_expr[k].0) {
                ia_target_regs.push(item_expr[k].0);
            }
        }
        let ia_const_regs: Vec<u32> = ia_target_regs.iter().copied().filter(|r| const_set_all.contains(r)).collect();
        let rest_ia_tape = if ia_target_regs.is_empty() {
            vec![]
        } else {
            let mut b = Builder::new(&mut regs);
            for &k in &order {
                let (reg, e) = &item_expr[k];
                if k < model.initial_assignments.len() && state_set.contains(reg) {
                    continue;
                }
                let r = b.expr(e, &items[k].0)?;
                b.store(*reg, r);
            }
            b.finish()
        };

        // events: triggers that compare time with an expression of constants (time events)
        // what varies during a run: states, every variable an event assigns, and every assignment that reads time or
        // one of those (transitively); an event time or trigger condition must read none of them
        let state_names: HashSet<&str> = state_ids.iter().map(|s| s.as_str()).collect();
        let mut banned: HashSet<&str> = state_names.clone();
        for ev in &model.events {
            for a in &ev.assignments {
                banned.insert(a.target.as_str());
            }
        }
        for &i in &a_order {
            if !a_states[i].is_empty() || a_items[i].1.iter().any(|s| s == "time" || banned.contains(s.as_str())) {
                banned.insert(assign_ids[i].as_str());
            }
        }
        let delay_names: Vec<String> = (0..calls.len()).map(delay_name).collect();
        banned.extend(delay_names.iter().map(String::as_str));
        for &i in &a_order {
            if a_items[i].1.iter().any(|s| s.starts_with("__delay") || banned.contains(s.as_str())) {
                banned.insert(assign_ids[i].as_str());
            }
        }
        let mut events = Vec::new();
        let mut ev_reads: Vec<Vec<String>> = Vec::new();
        for ev in &model.events {
            check(&ev.trigger, &format!("event {}", ev.id))?;
            // a time event: a comparison of time with an expression that does not change during a run, alone or in
            // an `and` with conditions that do not either; the conditions gate the event time: T where they hold,
            // and a time never reached where they do not (+inf rising, -inf falling). Every other trigger is a
            // state event, located during the run (`stevent`)
            let time_form = || -> Option<(TriggerKind, Expr, Option<Expr>)> {
                let (time_cmp, gate) = match &ev.trigger {
                    Expr::Op(Op::And, args) if args.len() >= 2 => {
                        let is_time = |a: &Expr| matches!(a, Expr::Op(Op::Geq | Op::Gt | Op::Lt | Op::Leq, x) if x.len() == 2 && x.iter().any(|y| matches!(y, Expr::Sym(s) if s == "time")));
                        let k: Vec<usize> = (0..args.len()).filter(|&i| is_time(&args[i])).collect();
                        if k.len() != 1 {
                            return None;
                        }
                        let rest: Vec<Expr> = (0..args.len()).filter(|&i| i != k[0]).map(|i| args[i].clone()).collect();
                        let g = if rest.len() == 1 { rest[0].clone() } else { Expr::Op(Op::And, rest) };
                        if !free_of(&g, &banned) {
                            return None;
                        }
                        (&args[k[0]], Some(g))
                    }
                    t => (t, None),
                };
                let (kind, texpr) = match time_cmp {
                    Expr::Op(op @ (Op::Geq | Op::Gt | Op::Lt | Op::Leq), args) if args.len() == 2 => {
                        let (l, r) = (&args[0], &args[1]);
                        let lt = matches!(l, Expr::Sym(s) if s == "time");
                        let rt = matches!(r, Expr::Sym(s) if s == "time");
                        match (lt, rt, op) {
                            (true, false, Op::Geq | Op::Gt) => (TriggerKind::Rising, r.clone()),
                            (true, false, Op::Lt | Op::Leq) => (TriggerKind::Falling, r.clone()),
                            (false, true, Op::Leq | Op::Lt) => (TriggerKind::Rising, l.clone()),
                            (false, true, Op::Geq | Op::Gt) => (TriggerKind::Falling, l.clone()),
                            _ => return None,
                        }
                    }
                    _ => return None,
                };
                if !free_of(&texpr, &banned) {
                    return None;
                }
                Some((kind, texpr, gate))
            };
            let (kind, texpr, state) = match time_form() {
                Some((kind, texpr, gate)) => {
                    let texpr = match gate {
                        None => texpr,
                        Some(g) => {
                            let never = if kind == TriggerKind::Rising { f64::INFINITY } else { f64::NEG_INFINITY };
                            Expr::Op(Op::Piecewise, vec![texpr, g, Expr::Num(never)])
                        }
                    };
                    (kind, texpr, StateTrigger { use_values_at_trigger: ev.use_values_from_trigger_time, persistent: ev.persistent, ..Default::default() })
                }
                None => {
                    let mut atoms = Vec::new();
                    let trigger = take_equalities(&ev.trigger, events.len(), &mut atoms);
                    let forced: Vec<u32> = atoms.iter().map(|a| regs.named(&a.1)).collect();
                    let mut b = Builder::new(&mut regs);
                    let v = b.expr(&trigger, &ev.id)?;
                    let reg = b.regs.alloc();
                    b.store(reg, v);
                    let mut equalities = Vec::new();
                    for ((diff, _, neq), forced) in atoms.iter().zip(forced) {
                        let v = b.expr(diff, &ev.id)?;
                        let margin = b.regs.alloc();
                        b.store(margin, v);
                        equalities.push(Equality { margin, forced, neq: *neq });
                    }
                    let mut margin_affine = false;
                    let margin_reg = match &ev.trigger {
                        Expr::Op(op @ (Op::Geq | Op::Gt | Op::Lt | Op::Leq), args) if args.len() == 2 => {
                            let (hi, lo) = if matches!(op, Op::Geq | Op::Gt) { (0, 1) } else { (1, 0) };
                            let m = Expr::Op(Op::Sub, vec![args[hi].clone(), args[lo].clone()]);
                            margin_affine = affine_in_states(&m, &state_ids, &const_ids, &discrete_ids).is_some();
                            let v = b.expr(&m, &ev.id)?;
                            let r = b.regs.alloc();
                            b.store(r, v);
                            Some(r)
                        }
                        _ => None,
                    };
                    let st = StateTrigger {
                        tape: b.finish().into(),
                        reg,
                        margin_reg,
                        margin_affine,
                        persistent: ev.persistent,
                        use_values_at_trigger: ev.use_values_from_trigger_time,
                        equalities,
                    };
                    (TriggerKind::State, Expr::Num(f64::INFINITY), st)
                }
            };
            ev_reads.push(reads(&texpr));
            let mut b = Builder::new(&mut regs);
            let tr = b.expr(&texpr, &ev.id)?;
            let time_reg = b.regs.alloc();
            b.store(time_reg, tr);
            let time_tape = b.finish();
            let mut b = Builder::new(&mut regs);
            let mut assign = Vec::new();
            for a in &ev.assignments {
                check(&a.math, &format!("event {}", ev.id))?;
                let target = b
                    .regs
                    .get(&a.target)
                    .filter(|_| !a_index.contains_key(a.target.as_str()))
                    .ok_or_else(|| CoreError::Invalid(format!("event {} assigns '{}'", ev.id, a.target)))?;
                let v = b.expr(&a.math, &ev.id)?;
                let keep = b.regs.alloc();
                b.store(keep, v);
                assign.push((target, keep));
            }
            let value_tape = b.finish();
            let mut extra = |e: &Option<Expr>, what: &str| -> Result<Option<(Tape, u32)>, CoreError> {
                let Some(e) = e else { return Ok(None) };
                check(e, &format!("event {} {what}", ev.id))?;
                let mut b = Builder::new(&mut regs);
                let v = b.expr(e, &ev.id)?;
                let r = b.regs.alloc();
                b.store(r, v);
                Ok(Some((b.finish().into(), r)))
            };
            let delay = extra(&ev.delay, "delay")?;
            let priority = extra(&ev.priority, "priority")?;
            events.push(TimeEvent {
                delay,
                priority,
                id: ev.id.clone(),
                kind,
                time_tape: time_tape.into(),
                time_reg,
                initial_value: ev.initial_value,
                value_tape: value_tape.into(),
                assign,
                value_jvp: Tape::default(),
                adj_value: Tape::default(),
                adj_value_seeds: vec![],
                adj_trig: Tape::default(),
                adj_trig_seed: 0,
                reads_delay: false,
                consts: vec![],
                state,
            });
        }

        // which blocks a constant reaches (it is read by the rates of a block, or by an assignment they read), and
        // whether it changes the initial values
        let nc = const_ids.len();
        let const_index: HashMap<&str, usize> = const_ids.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
        let mut a_consts: Vec<Vec<usize>> = vec![vec![]; assign_ids.len()];
        for &i in &a_order {
            let mut set = Vec::new();
            for s in &a_items[i].1 {
                if let Some(&c) = const_index.get(s.as_str()) {
                    set.push(c);
                } else if let Some(&k) = a_index.get(s.as_str()) {
                    set.extend_from_slice(&a_consts[k]);
                }
            }
            set.sort_unstable();
            set.dedup();
            a_consts[i] = set;
        }
        // the constants each event time reads (directly or through assignments)
        for (ev, rd) in events.iter_mut().zip(&ev_reads) {
            let mut set = Vec::new();
            for s in rd {
                if let Some(&c) = const_index.get(s.as_str()) {
                    set.push(c);
                } else if let Some(&k) = a_index.get(s.as_str()) {
                    set.extend_from_slice(&a_consts[k]);
                }
            }
            set.sort_unstable();
            set.dedup();
            ev.consts = set;
        }
        let mut const_reads_blocks: Vec<Vec<usize>> = vec![vec![]; nc];
        for (bp, blk) in blocks.iter().enumerate() {
            let mut set: HashSet<usize> = HashSet::new();
            for &s in &blk.states {
                for sym in reads(&rhs[s]) {
                    if let Some(&c) = const_index.get(sym.as_str()) {
                        set.insert(c);
                    } else if let Some(&k) = a_index.get(sym.as_str()) {
                        set.extend(a_consts[k].iter().copied());
                    }
                }
            }
            for c in set {
                const_reads_blocks[c].push(bp);
            }
        }
        let mut const_reads_init = vec![false; nc];
        for ia in &model.initial_assignments {
            for sym in reads(&ia.math) {
                if let Some(&c) = const_index.get(sym.as_str()) {
                    const_reads_init[c] = true;
                } else if let Some(&k) = a_index.get(sym.as_str()) {
                    for &c in &a_consts[k] {
                        const_reads_init[c] = true;
                    }
                }
            }
        }
        for ev in &model.events {
            for e in std::iter::once(&ev.trigger).chain(ev.assignments.iter().map(|a| &a.math)) {
                for sym in reads(e) {
                    if let Some(&c) = const_index.get(sym.as_str()) {
                        const_reads_init[c] = true; // conservative: an event's constants change the run from t0
                    }
                }
            }
        }

        // reverse-mode tapes (vector-Jacobian products over the blocks, for the adjoints)
        let mut adj_of: HashMap<u32, u32> = HashMap::new();
        let mut adj_regs = vec![];
        // (the delays' registers too: the adjoint of a model with delay() reads their adjoints)
        // (and time's, with delay(): the discrete adjoint moves the steps' times with the delays' stops)
        let time_reg: Vec<u32> = if delay_syms.is_empty() { vec![] } else { vec![0] };
        for &r in state_regs.iter().chain(&assign_regs).chain(&const_regs).chain(&freg).chain(&discrete_regs).chain(&delay_syms).chain(&time_reg) {
            let a = regs.named(&format!("__adj{r}"));
            adj_of.insert(r, a);
            adj_regs.push(a);
        }
        let const_set: HashSet<u32> = const_regs.iter().copied().collect();
        let time_assign: Vec<u32> = a_order.iter().filter(|&&i| home[i].is_none()).map(|&i| assign_regs[i]).collect();
        for (bp, blk) in blocks.iter_mut().enumerate() {
            let own: HashSet<u32> = blk.sreg.iter().copied().collect();
            let mut b = Builder::new(&mut regs);
            b.ins = blk.inner_val.to_vec();
            let n = b.ins.len();
            let seeds: Vec<(u32, u32)> = blk.freg.iter().map(|&f| (f, adj_of[&f])).collect();
            b.adjoint(0..n, &seeds, &|r| if own.contains(&r) { None } else { adj_of.get(&r).copied() });
            blk.val_adj = b.finish().into();
            let mut b = Builder::new(&mut regs);
            b.ins = blk.post.to_vec();
            let n = b.ins.len();
            let seeds: Vec<(u32, u32)> = a_order
                .iter()
                .filter(|&&i| home[i] == Some(bp))
                .map(|&i| (assign_regs[i], adj_of[&assign_regs[i]]))
                .collect();
            b.adjoint(0..n, &seeds, &|r| adj_of.get(&r).copied());
            blk.post_adj = b.finish().into();
        }
        let mut b = Builder::new(&mut regs);
        b.ins = time_tape_full.clone();
        let n = b.ins.len();
        let seeds: Vec<(u32, u32)> = time_assign.iter().map(|&r| (r, adj_of[&r])).collect();
        b.adjoint(0..n, &seeds, &|r| adj_of.get(&r).copied());
        let time_adj = b.finish();
        let mut b = Builder::new(&mut regs);
        b.ins = init_tape.clone();
        let n = b.ins.len();
        // seeds: the states' adjoints and those of the constants an initial assignment sets (what the run read of
        // them), accumulated into the constants the initial values read
        let seeds: Vec<(u32, u32)> = state_regs.iter().chain(&ia_const_regs).map(|&r| (r, adj_of[&r])).collect();
        b.adjoint(0..n, &seeds, &|r| if const_set.contains(&r) { adj_of.get(&r).copied() } else { None });
        let init_adj = b.finish();

        // the delays' reverse tapes (the adjoint through delay(), G-11): x into time, states, constants and discrete
        // variables; d into the constants
        for dl in delays.iter_mut() {
            let inputs: HashSet<u32> =
                std::iter::once(0u32).chain(state_regs.iter().copied()).chain(const_regs.iter().copied()).chain(discrete_regs.iter().copied()).collect();
            let mut defined: HashSet<u32> = HashSet::new();
            let mut plain = true;
            for i in dl.x.iter() {
                for r in [i.a, i.b, i.c] {
                    if !(defined.contains(&r) || inputs.contains(&r) || regs.literal_value(r).is_some()) {
                        plain = false;
                    }
                }
                defined.insert(i.d);
            }
            dl.x_plain = plain;
            dl.x_reads_discrete = dl.x.iter().any(|i| [i.a, i.b, i.c].iter().any(|r| discrete_regs.contains(r)));
            let t_adj = regs.alloc();
            let mut b = Builder::new(&mut regs);
            b.ins = dl.x.to_vec();
            let n = b.ins.len();
            let seed = b.regs.alloc();
            b.adjoint(0..n, &[(dl.x_reg, seed)], &|r| if r == 0 { Some(t_adj) } else if inputs.contains(&r) { adj_of.get(&r).copied() } else { None });
            dl.x_adj = b.finish().into();
            dl.x_seed = seed;
            dl.t_adj = t_adj;
            let mut b = Builder::new(&mut regs);
            b.ins = dl.d.to_vec();
            let n = b.ins.len();
            let seed = b.regs.alloc();
            b.adjoint(0..n, &[(dl.d_reg, seed)], &|r| if const_set.contains(&r) { adj_of.get(&r).copied() } else { None });
            dl.d_adj = b.finish().into();
            dl.d_seed = seed;
        }

        // the events' reverse tapes: each through the whole assignment chain (constant, time and block assignments)
        // to the inputs time, states, constants and discrete variables, in adjoint registers of their own
        let mut event_adj: Vec<(u32, u32)> = vec![];
        if !events.is_empty() {
            for &r in std::iter::once(&0u32).chain(&state_regs).chain(&const_regs).chain(&discrete_regs) {
                event_adj.push((r, regs.named(&format!("__eadj{r}"))));
            }
            let acc: HashMap<u32, u32> = event_adj.iter().copied().collect();
            let chain: Vec<Ins> = const_tape
                .iter()
                .chain(&time_tape)
                .chain(blocks.iter().flat_map(|b| b.inner_val.iter().chain(b.post.iter())))
                .copied()
                .collect();
            let reverse = |regs: &mut Regs, tape: &[Ins], outs: &[u32]| -> (Tape, Vec<u32>) {
                let mut b = Builder::new(regs);
                let seeds: Vec<(u32, u32)> = outs.iter().map(|&o| (o, b.regs.alloc())).collect();
                b.ins = chain.iter().chain(tape).copied().collect();
                let n = b.ins.len();
                b.adjoint(0..n, &seeds, &|r| acc.get(&r).copied());
                b.ins.drain(0..n);
                (b.finish().into(), seeds.into_iter().map(|s| s.1).collect())
            };
            // what reads a delayed value, through the chain
            let syms: HashSet<u32> = delays.iter().map(|dl| dl.sym).collect();
            let tainted = |tape: &[Ins]| -> HashSet<u32> {
                let mut t = syms.clone();
                for i in chain.iter().chain(tape) {
                    if [i.a, i.b, i.c].iter().any(|r| t.contains(r)) {
                        t.insert(i.d);
                    }
                }
                t
            };
            for ev in events.iter_mut() {
                let outs: Vec<u32> = ev.assign.iter().map(|&(_, v)| v).collect();
                if !syms.is_empty() {
                    let tv = tainted(&ev.value_tape);
                    let (trig, out): (&[Ins], Option<u32>) = match ev.kind {
                        TriggerKind::State => (&ev.state.tape, ev.state.margin_reg),
                        _ => (&ev.time_tape, Some(ev.time_reg)),
                    };
                    let tt = tainted(trig);
                    ev.reads_delay = outs.iter().any(|o| tv.contains(o)) || out.is_some_and(|o| tt.contains(&o));
                }
                (ev.adj_value, ev.adj_value_seeds) = reverse(&mut regs, &ev.value_tape, &outs);
                let (trigger, out): (&[Ins], Option<u32>) = match ev.kind {
                    TriggerKind::State => (&ev.state.tape, ev.state.margin_reg),
                    _ => (&ev.time_tape, Some(ev.time_reg)),
                };
                if let Some(out) = out {
                    let (t, s) = reverse(&mut regs, trigger, &[out]);
                    (ev.adj_trig, ev.adj_trig_seed) = (t, s[0]);
                }
            }
        }

        // forward-mode tapes (Jacobian-vector products, for the forward sensitivities)
        let mut tan_of: HashMap<u32, u32> = HashMap::new();
        let mut tan_regs = vec![];
        let event_values: Vec<u32> = events.iter().flat_map(|e| e.assign.iter().map(|&(_, v)| v)).collect();
        for &r in state_regs.iter().chain(&assign_regs).chain(&const_regs).chain(&freg).chain(&discrete_regs).chain(&event_values) {
            let a = regs.named(&format!("__tan{r}"));
            tan_of.insert(r, a);
            tan_regs.push(a);
        }
        let inputs: Vec<u32> =
            state_regs.iter().chain(&assign_regs).chain(&const_regs).chain(&discrete_regs).copied().collect();
        // forward-mode tapes: the tangent instructions only (the primal tape they differentiate is not repeated: every
        // caller has evaluated it at the same registers first, see `sens.rs`)
        // Each is a tape with private temporaries (`Tape::with_private`): the tangent work's temporaries are fresh
        // registers of its builder, read by nothing but that tape (its outputs are stored into tangent registers)
        // the seeds of a tangent pass over `tape`: the inputs' tangents (not `skip`), only for the registers the
        // pass looks up (the tape's operands and `outs`); `Builder::tangent` reads its seed map at nothing else, so
        // the tape it emits is the one a seed of every input gives (which made the setup quadratic in the size)
        let input_set: HashSet<u32> = inputs.iter().copied().collect();
        let seed_of = |tape: &[Ins], outs: &[u32], skip: &HashSet<u32>| -> HashMap<u32, u32> {
            let mut seed: HashMap<u32, u32> = HashMap::new();
            for r in tape.iter().flat_map(|i| [i.a, i.b, i.c]).chain(outs.iter().copied()) {
                if input_set.contains(&r) && !skip.contains(&r) {
                    seed.entry(r).or_insert_with(|| tan_of[&r]);
                }
            }
            seed
        };
        let jvp = |regs: &mut Regs, tape: &[Ins], skip: &HashSet<u32>, outs: &[u32]| -> Tape {
            let mut b = Builder::new(regs);
            b.ins = tape.to_vec();
            let n = b.ins.len();
            let seed = seed_of(tape, outs, skip);
            let t = b.tangent(0..n, &seed);
            let zero = b.lit(0.0);
            for &o in outs {
                let src = t.get(&o).copied().unwrap_or(zero);
                b.store(tan_of[&o], src);
            }
            b.ins.drain(0..n);
            b.finish_private()
        };
        for (bp, blk) in blocks.iter_mut().enumerate() {
            let own: HashSet<u32> = blk.sreg.iter().copied().collect();
            blk.val_jvp = jvp(&mut regs, &blk.inner_val, &own, &blk.freg);
            let homed: Vec<u32> = a_order.iter().filter(|&&i| home[i] == Some(bp)).map(|&i| assign_regs[i]).collect();
            blk.post_jvp = jvp(&mut regs, &blk.post, &HashSet::new(), &homed);
        }
        let time_primal: Vec<Ins> = const_tape.iter().chain(&time_tape).copied().collect();
        let time_jvp = jvp(&mut regs, &time_primal, &HashSet::new(), &time_assign);
        // the same tangents in two parts, for the forward sensitivities' stage loop: the constant assignments' (they
        // read only constants, so per direction they are fixed for a run: computed once, `const_jvp`) and the
        // time-varying assignments' with those as inputs (`time_var_jvp`, per stage). A constant assignment whose
        // tangent is structurally zero (a comparison, a literal, a step function) has no tangent in `time_jvp`, so
        // the terms that read it are left out there; `time_var_jvp` must not seed it either (a seeded zero would give
        // 0 * primal, NaN where the primal is infinite): it is skipped. Then both compute the same operations.
        let const_assign_regs: Vec<u32> = a_order.iter().filter(|&&i| const_assign[i]).map(|&i| assign_regs[i]).collect();
        let time_var_assign: Vec<u32> =
            a_order.iter().filter(|&&i| home[i].is_none() && !const_assign[i]).map(|&i| assign_regs[i]).collect();
        let (const_jvp, const_zero_tan) = {
            let mut b = Builder::new(&mut regs);
            b.ins = const_tape.to_vec();
            let n = b.ins.len();
            let seed = seed_of(&const_tape, &const_assign_regs, &HashSet::new());
            let t = b.tangent(0..n, &seed);
            let zero = b.lit(0.0);
            let mut zeros: HashSet<u32> = HashSet::new();
            for &o in &const_assign_regs {
                let src = t.get(&o).copied().unwrap_or_else(|| {
                    zeros.insert(o);
                    zero
                });
                b.store(tan_of[&o], src);
            }
            b.ins.drain(0..n);
            (b.finish_private(), zeros)
        };
        let time_var_jvp = jvp(&mut regs, &time_tape, &const_zero_tan, &time_var_assign);
        let const_tan_regs: Vec<u32> = const_assign_regs.iter().map(|r| tan_of[r]).collect();
        for ev in events.iter_mut() {
            let outs: Vec<u32> = ev.assign.iter().map(|&(_, v)| v).collect();
            ev.value_jvp = jvp(&mut regs, &ev.value_tape, &HashSet::new(), &outs);
        }
        // initial values: only the constants carry tangents (states and rules read here are the t0 values)
        let not_const: HashSet<u32> = state_regs.iter().chain(&assign_regs).chain(&discrete_regs).copied().collect();
        let ia_states: Vec<u32> = {
            let written: HashSet<u32> = init_tape.iter().map(|i| i.d).collect();
            state_regs.iter().copied().filter(|r| written.contains(r)).collect()
        };
        // the tangents of the states and of the constants and discrete variables the initial assignments set
        let init_outs: Vec<u32> = ia_states.iter().chain(&ia_target_regs).copied().collect();
        let init_jvp = jvp(&mut regs, &init_tape, &not_const, &init_outs);
        // the tangents of the constants the initial assignments set, from the states' tangents (the rest iteration)
        let rest_ia_jvp = if rest_ia_tape.is_empty() {
            Tape::default()
        } else {
            let skip: HashSet<u32> = assign_regs.iter().chain(&discrete_regs).copied().collect();
            jvp(&mut regs, &rest_ia_tape, &skip, &ia_target_regs)
        };

        // reaction rates as outputs: one register per reaction, named by its id, written by `flux_tape` only when an
        // output asks for one (never during a step: the rates are inlined in the right-hand sides). Built last, so
        // the registers of every other tape are those of a model compiled without it.
        let reaction_ids: Vec<String> = model.reactions.iter().map(|r| r.id.clone()).collect();
        if let Some(id) = reaction_ids.iter().find(|id| regs.get(id).is_some()) {
            return Err(CoreError::Invalid(format!("reaction id '{id}' is also the name of another symbol")));
        }
        let mut seen = HashSet::new();
        if let Some(id) = reaction_ids.iter().find(|id| !seen.insert(id.as_str())) {
            return Err(CoreError::Invalid(format!("reaction id '{id}' is used twice")));
        }
        // distinct new names: consecutive registers (`is_flux` is a range check)
        let flux_regs: Vec<u32> = reaction_ids.iter().map(|id| regs.named(id)).collect();
        debug_assert!(flux_regs.windows(2).all(|p| p[1] == p[0] + 1));
        let mut b = Builder::new(&mut regs);
        for (r, &reg) in model.reactions.iter().zip(&flux_regs) {
            let v = b.expr(&r.rate, &format!("reaction {}", r.id))?;
            b.store(reg, v);
        }
        let flux_tape = b.finish();
        // net coefficient per (reaction, state): a catalyst listed as reactant and product is no term
        let stoich: Vec<Vec<(usize, f64)>> = model
            .reactions
            .iter()
            .map(|r| {
                let mut net: Vec<(usize, f64)> = vec![];
                for (sp, c) in &r.stoichiometry {
                    let i = state_index[sp.as_str()];
                    match net.iter_mut().find(|e| e.0 == i) {
                        Some(e) => e.1 += *c,
                        None => net.push((i, *c)),
                    }
                }
                net.retain(|e| e.1 != 0.0);
                net
            })
            .collect();

        // every register index of every tape is inside the register file (the lane kernels rely on it)
        let nreg = regs.n;
        let mut tan = vec![NO_TAN; regs.n as usize];
        for (&r, &a) in &tan_of {
            tan[r as usize] = a;
        }
        // the tangent registers the forward sensitivities' stage (time_var_jvp, then per block: val_jvp, the rates'
        // tangents read, the states' tangents written, post_jvp) reads before it writes them: the only ones a stage
        // must zero before seeding. The others are written first, so what they held does not matter there.
        let stage_tan_zero: Vec<u32> = {
            let is_tan: HashSet<u32> = tan_regs.iter().copied().collect();
            let mut written: HashSet<u32> = HashSet::new();
            let mut first: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
            let mut read = |r: u32, written: &HashSet<u32>| {
                if is_tan.contains(&r) && !written.contains(&r) {
                    first.insert(r);
                }
            };
            let run = |tape: &[Ins], written: &mut HashSet<u32>, read: &mut dyn FnMut(u32, &HashSet<u32>)| {
                for i in tape {
                    for r in [i.a, i.b, i.c] {
                        read(r, written);
                    }
                    written.insert(i.d);
                }
            };
            run(&time_var_jvp, &mut written, &mut read);
            for blk in &blocks {
                run(&blk.val_jvp, &mut written, &mut read);
                for f in &blk.freg {
                    read(tan_of[f], &written);
                }
                written.extend(blk.sreg.iter().map(|s| tan_of[s]));
                run(&blk.post_jvp, &mut written, &mut read);
            }
            first.into_iter().collect()
        };
        // of the constant assignments' tangents (cached per direction), the ones a stage reads before it writes them:
        // the only ones a stage must restore; the stage zeroes the rest
        let stage_const_tan: Vec<u32> = {
            let first: HashSet<u32> = stage_tan_zero.iter().copied().collect();
            const_tan_regs.iter().copied().filter(|r| first.contains(r)).collect()
        };
        let stage_tan_zero: Vec<u32> = {
            let restored: HashSet<u32> = stage_const_tan.iter().copied().collect();
            stage_tan_zero.into_iter().filter(|r| !restored.contains(r)).collect()
        };
        let tapes_ok = [&init_tape, &const_tape, &time_tape, &all_tape, &flux_tape].iter().all(|t| lanes::check_tape(t, nreg))
            && blocks.iter().all(|b| {
                lanes::check_tape(&b.inner_jac, nreg)
                    && lanes::check_tape(&b.inner_val, nreg)
                    && lanes::check_tape(&b.post, nreg)
                    && lanes::check_tape(&b.val_adj, nreg)
                    && lanes::check_tape(&b.post_adj, nreg)
                    && lanes::check_tape(&b.val_jvp, nreg)
                    && lanes::check_tape(&b.post_jvp, nreg)
            })
            && lanes::check_tape(&time_jvp, nreg)
            && lanes::check_tape(&const_jvp, nreg)
            && lanes::check_tape(&time_var_jvp, nreg)
            && events.iter().all(|e| lanes::check_tape(&e.value_jvp, nreg))
            && lanes::check_tape(&init_jvp, nreg)
            && lanes::check_tape(&rest_ia_tape, nreg)
            && lanes::check_tape(&rest_ia_jvp, nreg)
            && lanes::check_tape(&time_adj, nreg)
            && lanes::check_tape(&init_adj, nreg)
            && events.iter().all(|e| lanes::check_tape(&e.time_tape, nreg) && lanes::check_tape(&e.value_tape, nreg))
            && events.iter().all(|e| lanes::check_tape(&e.adj_value, nreg) && lanes::check_tape(&e.adj_trig, nreg));
        if !tapes_ok {
            return Err(CoreError::Invalid("internal: a tape register is outside the register file".into()));
        }
        let mut breakpoints = model.breakpoints.clone();
        breakpoints.sort_by(|a, b| a.partial_cmp(b).unwrap());
        breakpoints.dedup();
        // constants set by initial assignments, and the constants their values read (through other initial
        // assignments and rules; the target itself included)
        let ia_const_deps: Vec<(usize, Vec<usize>)> = {
            let ci: HashMap<&str, usize> = const_ids.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
            let item_of: HashMap<&str, usize> = items.iter().enumerate().map(|(k, (n, _))| (n.as_str(), k)).collect();
            let nia = model.initial_assignments.len();
            let mut out = vec![];
            for (k, (name, _)) in items.iter().enumerate().take(nia) {
                let Some(&target) = ci.get(name.as_str()) else { continue };
                let mut seen = HashSet::new();
                let mut stack = vec![k];
                let mut deps = vec![target];
                while let Some(j) = stack.pop() {
                    if !seen.insert(j) {
                        continue;
                    }
                    for r in &items[j].1 {
                        if let Some(&c) = ci.get(r.as_str()) {
                            deps.push(c);
                        }
                        if let Some(&m) = item_of.get(r.as_str()) {
                            stack.push(m);
                        }
                    }
                }
                deps.sort_unstable();
                deps.dedup();
                out.push((target, deps));
            }
            out
        };
        // the time tape and every block's value and post tapes in order, as one tape (`Compiled::eval_at`)
        let eval_tape: Vec<_> =
            time_tape.iter().chain(blocks.iter().flat_map(|b| b.inner_val.iter().chain(b.post.iter()))).copied().collect();
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let mut held_regs = discrete_regs.clone();
        for ev in &events {
            held_regs.extend(ev.assign.iter().map(|a| a.0).filter(|r| !state_regs.contains(r) && !discrete_regs.contains(r)));
        }
        held_regs.sort_unstable();
        held_regs.dedup();
        // the switch times are read by the solver, not selections of the model
        let mut switch_regs = vec![];
        let (assign_ids, assign_regs): (Vec<_>, Vec<_>) = assign_ids
            .into_iter()
            .zip(assign_regs)
            .filter(|(id, r)| {
                let switch = switch_ids.contains(id);
                if switch {
                    switch_regs.push(*r);
                }
                !switch
            })
            .unzip();
        let mut c = Compiled {
            switch_regs,
            delays,
            held_regs,
            id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            supports: std::sync::OnceLock::new(),
            lane_plans: Default::default(),
            pool: WorkPool::default(),
            ia_const_deps,
            regs,
            const_ids,
            const_regs,
            const_default,
            discrete_ids,
            discrete_regs,
            discrete_default,
            state_ids,
            state_regs,
            state_default,
            assign_ids,
            assign_regs,
            init_tape: init_tape.into(),
            const_tape: const_tape.into(),
            time_tape: time_tape.into(),
            all_tape: all_tape.into(),
            eval_tape: eval_tape.into(),
            reaction_ids,
            flux_regs,
            flux_tape: flux_tape.into(),
            stoich,
            has_rate_rules: !model.rate_rules.is_empty(),
            blocks,
            events,
            event_adj,
            breakpoints,
            rate_jumps: rate_jumps(model),
            algebraic,
            steady: model.steady_state.clone(),
            adj_of,
            adj_regs,
            time_adj: time_adj.into(),
            init_adj: init_adj.into(),
            tan,
            tan_regs,
            time_jvp,
            const_jvp,
            time_var_jvp,
            const_tan_regs,
            stage_tan_zero,
            stage_const_tan,
            tangent_reads: Vec::new(),
            tangent_reads_stage: Vec::new(),
            stage_tan_not_copied: Vec::new(),
            init_jvp,
            ia_const_regs,
            ia_target_regs,
            rest_ia_tape: rest_ia_tape.into(),
            rest_ia_jvp,
            max_block,
            time_in_rates: false,
            block_of_state,
            const_reads_blocks,
            const_reads_init,
            jit: None,
            jit_wide: None,
        };
        c.time_in_rates = c.reads_time();
        c.tangent_reads = c.tangent_reads();
        (c.tangent_reads_stage, c.stage_tan_not_copied) = c.tangent_reads_stage();
        if pkt_kernels::jit::enabled() {
            // a failure leaves every tape to the interpreter (the reference); it is reported by `jit_stats`
            let _ = c.jit_compile();
        }
        Ok(c)
    }

}
