//! Models compiled by the core as bifurcata problems (pkt-bif's own code, BSD-3-Clause).
//!
//! [`CoreModel`] implements [`BifurcationProblem`] for a model in the core format (`phoskintime-core-model/1`, from
//! JSON or from SBML through `pkt-sbml`), compiled by `pkt-sim`:
//!
//! - **Exact derivatives** ([`Derivatives::Exact`], the default): the model's one-lane evaluation (initial and
//!   constant assignments, the states stored, every assignment and rate; [`pkt_sim::solver::Compiled::eval_instructions`])
//!   is differentiated by nested [`pkt_kernels::tape::Builder::tangent`]: one level gives `J v` and `F_λ`, two give
//!   `B(x, y) = D²F[x, y]`, `D(F_u)[v]` and `dF_u/dλ`, three give `C(x, y, z)`. The states' and the parameters'
//!   directions are seeded together, so mixed state-parameter derivatives come from the same tapes. No finite
//!   differences. [`Derivatives::FiniteDifference`] keeps bifurcata's finite differences for everything but the
//!   Jacobian (an option for comparison).
//! - **Conservation reduction** ([`CoreModelOptions::conservation`], default on): the compiled stoichiometry's
//!   conservation laws `Wᵀ y = c` ([`pkt_sim::solver::Compiled::conservation_laws`]) are eliminated: for each law a
//!   dependent species is chosen by complete pivoting on `Wᵀ` (largest pivot first), the dependent species follow
//!   from the independent ones and the totals, `y = A ũ + B c`, and the problem's state is `ũ`. The totals are
//!   parameters, named `total:<k>` (the law's species: [`CoreModel::law_species`]), with their values at the model's
//!   initial state.
//! - **Parameters by id**: the problem's parameters are the model's constants (SBML ids, `const_ids` order) and then
//!   the totals; [`CoreModelOptions::parameters`] restricts them to a list of ids. Constants set by an initial
//!   assignment are not parameters (a value given for them is overwritten at the start).
//! - **Time** is held at [`CoreModelOptions::t_hold`] (default 0) in rates that read it.
//! - **Events** are handled by [`crate::events`] (per-regime equilibria, trigger crossings, hybrid cycles); the
//!   compiled model here has its events removed and evaluates one regime: the discrete variables' and the
//!   event-set constants' values of [`CoreModel::set_regime`].

use std::cell::RefCell;
use std::collections::HashMap;

use pkt_kernels::lanes;
use pkt_kernels::tape::{Builder, Ins, Regs, Tape};
use pkt_model::model::Model;
use pkt_sim::solver::Compiled;

use crate::matrix::Matrix;
use crate::problem::{
    BifurcationProblem, fd_jacobian_directional_derivative, fd_jacobian_parameter_derivative,
};

/// How the derivatives beyond the Jacobian are computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Derivatives {
    /// Nested forward-mode tangents of the model's tapes (default): exact.
    #[default]
    Exact,
    /// bifurcata's finite differences (five-point stencils of F, central differences of J); the Jacobian stays exact.
    FiniteDifference,
}

/// Options of [`CoreModel`]. Every field has a documented default ([`Default`]).
#[derive(Debug, Clone)]
pub struct CoreModelOptions {
    /// The parameters, by id (constants, or `total:<k>` for a conserved total). None (default): every constant
    /// that is not set by an initial assignment, then every total.
    pub parameters: Option<Vec<String>>,
    /// Eliminate the conservation laws (default true). False: the full state; its Jacobian is singular wherever
    /// the model has a law, which every bifurcation test then reports.
    pub conservation: bool,
    /// Exact derivatives (default) or finite differences.
    pub derivatives: Derivatives,
    /// The time at which rates that read time are evaluated (default 0).
    pub t_hold: f64,
    /// Constant values replacing the model's (by id; default none).
    pub constants: Vec<(String, f64)>,
}

impl Default for CoreModelOptions {
    fn default() -> Self {
        CoreModelOptions { parameters: None, conservation: true, derivatives: Derivatives::Exact, t_hold: 0.0, constants: Vec::new() }
    }
}

/// What a parameter of the problem is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamKind {
    /// The constant of this index (`const_ids`).
    Constant(usize),
    /// The total of this conservation law.
    Total(usize),
}

/// Registers of one level of directions: per full state and per constant.
#[derive(Debug, Clone, Default)]
struct DirRegs {
    y: Vec<u32>,
    p: Vec<u32>,
}

/// A model compiled by the core, as a bifurcata problem. See the module documentation.
pub struct CoreModel {
    compiled: Compiled,
    /// the model as given (events included), for [`crate::events`]
    model: Model,
    options: CoreModelOptions,
    nregs: usize,
    literals: Vec<(u32, f64)>,
    /// value tape (level 0) and tangent tapes (levels 1-3, None with finite differences)
    tapes: [Option<Tape>; 4],
    u_in: Vec<u32>,
    disc_in: Vec<u32>,
    dirs: [DirRegs; 3],
    /// per full state, the register of its rate at each level (None: identically zero)
    rate: [Vec<Option<u32>>; 4],
    /// independent states (indices into the full state) and the reduction y = A ũ + B c
    keep: Vec<usize>,
    a: Vec<f64>,
    b: Vec<f64>,
    laws: Vec<Vec<f64>>,
    totals0: Vec<f64>,
    /// the constants' values (the model's, with `options.constants` applied)
    consts: Vec<f64>,
    param_ids: Vec<String>,
    params: Vec<ParamKind>,
    /// the discrete variables' values of the current regime (`discrete_ids` order)
    discrete: RefCell<Vec<f64>>,
    /// constants an event sets: their values in the current regime (index into `consts`, value)
    regime_consts: RefCell<Vec<(usize, f64)>>,
    y0: Vec<f64>,
    work: RefCell<Vec<[f64; 1]>>,
}

fn core_err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

impl CoreModel {
    /// From core-model JSON.
    pub fn from_json(text: &str, options: CoreModelOptions) -> Result<CoreModel, String> {
        let model = Model::from_json(text).map_err(core_err)?;
        CoreModel::new(model, options)
    }

    /// From SBML text, through `pkt-sbml`.
    pub fn from_sbml(text: &str, options: CoreModelOptions) -> Result<CoreModel, String> {
        let doc = pkt_sbml::from_sbml(text).map_err(|e| match e {
            pkt_sbml::Error::Unsupported { feature, at } => format!("unsupported SBML: {feature} ({at})"),
            pkt_sbml::Error::Invalid(m) => format!("invalid SBML: {m}"),
            e @ pkt_sbml::Error::NotValid { .. } => e.to_string(),
        })?;
        CoreModel::from_json(&pkt_sbml::json::dumps(&doc), options)
    }

    /// From a model. Its events are not compiled (the core compiles time events only); they are kept for
    /// [`crate::events`].
    pub fn new(model: Model, options: CoreModelOptions) -> Result<CoreModel, String> {
        if model.events.iter().any(|e| e.delay.is_some() || e.priority.is_some()) {
            return Err("continuation of a model with event delays or priorities is not supported".into());
        }
        let mut stripped = model.clone();
        stripped.events.clear();
        stripped.steady_state = None;
        let compiled = Compiled::new(&stripped).map_err(core_err)?;
        if compiled.has_algebraic_rules() {
            return Err(core_err(pkt_model::error::CoreError::unsupported(
                "continuation of a model with algebraic rules",
                "algebraic rules",
            )));
        }
        if compiled.has_delays() {
            return Err("continuation of a model with delay() is not supported".into());
        }
        let ns = compiled.n_states();
        let nc = compiled.const_ids.len();
        // constants
        let mut consts = compiled.const_default.clone();
        for (id, v) in &options.constants {
            let k = compiled.const_ids.iter().position(|c| c == id).ok_or_else(|| format!("no constant {id:?} in the model"))?;
            consts[k] = *v;
        }
        let ia_targets: Vec<usize> = compiled.initial_assignment_constants().iter().map(|(t, _)| *t).collect();
        // initial state at the given constants
        let cl: Vec<[f64; 1]> = consts.iter().map(|&v| [v]).collect();
        let y0: Vec<f64> = compiled.initial_state::<1>(Some(&cl), options.t_hold).map_err(core_err)?.iter().map(|v| v[0]).collect();
        for (i, v) in y0.iter().enumerate() {
            if !v.is_finite() {
                return Err(format!("the initial value of state {} is not finite ({v})", compiled.state_ids[i]));
            }
        }
        for (k, v) in consts.iter().enumerate() {
            if !v.is_finite() && !ia_targets.contains(&k) {
                return Err(format!("constant {} has no value", compiled.const_ids[k]));
            }
        }

        // conservation reduction
        let laws = if options.conservation { compiled.conservation_laws() } else { Vec::new() };
        let m = laws.len();
        let (keep, a, b) = reduction(ns, &laws)?;
        let totals0: Vec<f64> = laws.iter().map(|w| w.iter().zip(&y0).map(|(p, q)| p * q).sum()).collect();

        // parameters
        let total_name = |j: usize| format!("total:{j}");
        let (param_ids, params): (Vec<String>, Vec<ParamKind>) = match &options.parameters {
            None => (0..nc)
                .filter(|k| !ia_targets.contains(k))
                .map(|k| (compiled.const_ids[k].clone(), ParamKind::Constant(k)))
                .chain((0..m).map(|j| (total_name(j), ParamKind::Total(j))))
                .unzip(),
            Some(ids) => {
                let mut out = (Vec::new(), Vec::new());
                for id in ids {
                    let kind = if let Some(j) = id.strip_prefix("total:").and_then(|s| s.parse::<usize>().ok()) {
                        if j >= m {
                            return Err(format!("{id}: the model has {m} conservation law(s)"));
                        }
                        ParamKind::Total(j)
                    } else {
                        let k = compiled.const_ids.iter().position(|c| c == id).ok_or_else(|| format!("no constant {id:?} in the model"))?;
                        if ia_targets.contains(&k) {
                            return Err(format!("constant {id:?} is set by an initial assignment, so it cannot be a parameter"));
                        }
                        ParamKind::Constant(k)
                    };
                    out.0.push(id.clone());
                    out.1.push(kind);
                }
                out
            }
        };

        // the tapes
        let ev = compiled.eval_instructions();
        let mut regs: Regs = compiled.regs.clone();
        let mut bld = Builder::new(&mut regs);
        bld.ins.extend_from_slice(ev.init);
        bld.ins.extend_from_slice(ev.consts);
        let u_in: Vec<u32> = (0..ns).map(|_| bld.regs.alloc()).collect();
        let disc_in: Vec<u32> = (0..ev.discrete_regs.len()).map(|_| bld.regs.alloc()).collect();
        for (i, &sr) in compiled.state_regs.iter().enumerate() {
            bld.store(sr, u_in[i]);
        }
        for (k, &dr) in ev.discrete_regs.iter().enumerate() {
            bld.store(dr, disc_in[k]);
        }
        bld.ins.extend_from_slice(ev.eval);
        let rate_regs = ev.rate_regs.clone();
        let discrete0 = ev.discrete_default.to_vec();
        let mut ends = vec![bld.ins.len()];
        let mut dirs: [DirRegs; 3] = Default::default();
        let mut rate: [Vec<Option<u32>>; 4] = Default::default();
        rate[0] = rate_regs.iter().map(|&r| Some(r)).collect();
        let levels = if options.derivatives == Derivatives::Exact { 3 } else { 1 };
        for lvl in 0..levels {
            let d = DirRegs { y: (0..ns).map(|_| bld.regs.alloc()).collect(), p: (0..nc).map(|_| bld.regs.alloc()).collect() };
            let mut seed: HashMap<u32, u32> = HashMap::new();
            for i in 0..ns {
                seed.insert(u_in[i], d.y[i]);
            }
            for k in 0..nc {
                seed.insert(compiled.const_regs[k], d.p[k]);
            }
            let end = *ends.last().unwrap();
            let t = bld.tangent(0..end, &seed);
            rate[lvl + 1] = rate[lvl].iter().map(|r| r.and_then(|r| t.get(&r).copied())).collect();
            dirs[lvl] = d;
            ends.push(bld.ins.len());
        }
        let ins: Vec<Ins> = std::mem::take(&mut bld.ins);
        drop(bld);
        let mut tapes: [Option<Tape>; 4] = Default::default();
        for (lvl, &end) in ends.iter().enumerate() {
            tapes[lvl] = Some(Tape::new(ins[..end].to_vec()));
        }
        let nregs = regs.n as usize;
        let literals = regs.literals.clone();
        let consts_now = consts.clone();
        let cm = CoreModel {
            compiled,
            model,
            options,
            nregs,
            literals,
            tapes,
            u_in,
            disc_in,
            dirs,
            rate,
            keep,
            a,
            b,
            laws,
            totals0,
            consts: consts_now,
            param_ids,
            params,
            discrete: RefCell::new(discrete0),
            regime_consts: RefCell::new(Vec::new()),
            y0,
            work: RefCell::new(Vec::new()),
        };
        Ok(cm)
    }

    /// The compiled model (events removed).
    pub fn compiled(&self) -> &Compiled {
        &self.compiled
    }

    /// The model as given (events included).
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The options.
    pub fn options(&self) -> &CoreModelOptions {
        &self.options
    }

    /// Full-state dimension.
    pub fn full_dim(&self) -> usize {
        self.compiled.n_states()
    }

    /// The independent states (indices into the full state, `state_ids` order).
    pub fn independent(&self) -> &[usize] {
        &self.keep
    }

    /// The conservation laws (per law, a vector over the full state).
    pub fn laws(&self) -> &[Vec<f64>] {
        &self.laws
    }

    /// The species of conservation law `j` (ids of the states with a nonzero coefficient).
    pub fn law_species(&self, j: usize) -> Vec<String> {
        self.laws[j].iter().enumerate().filter(|(_, w)| w.abs() > 1e-12).map(|(i, _)| self.compiled.state_ids[i].clone()).collect()
    }

    /// The parameters' ids, in problem order.
    pub fn parameter_ids(&self) -> &[String] {
        &self.param_ids
    }

    /// What each parameter is.
    pub fn parameter_kinds(&self) -> &[ParamKind] {
        &self.params
    }

    /// The index of parameter `id`.
    pub fn parameter_index(&self, id: &str) -> Option<usize> {
        self.param_ids.iter().position(|p| p == id)
    }

    /// The parameters' values at the model's values (constants as given, totals at the initial state).
    pub fn parameter_values(&self) -> Vec<f64> {
        self.params
            .iter()
            .map(|k| match *k {
                ParamKind::Constant(c) => self.consts[c],
                ParamKind::Total(j) => self.totals0[j],
            })
            .collect()
    }

    /// The model's initial state (full) at the given constants.
    pub fn initial_full_state(&self) -> &[f64] {
        &self.y0
    }

    /// The reduced coordinates of a full state.
    pub fn reduce(&self, y: &[f64]) -> Vec<f64> {
        self.keep.iter().map(|&i| y[i]).collect()
    }

    /// The full state of the reduced state `u` at parameters `lambda` (the totals from `lambda` where they are
    /// parameters, else at their initial values).
    pub fn full_state(&self, u: &[f64], lambda: &[f64]) -> Vec<f64> {
        let ns = self.full_dim();
        let nr = self.keep.len();
        let m = self.laws.len();
        let c = self.totals(lambda);
        let mut y = vec![0.0; ns];
        for i in 0..ns {
            let mut s = 0.0;
            for j in 0..nr {
                s += self.a[j * ns + i] * u[j];
            }
            for j in 0..m {
                s += self.b[j * ns + i] * c[j];
            }
            y[i] = s;
        }
        y
    }

    /// The totals at `lambda`.
    pub fn totals(&self, lambda: &[f64]) -> Vec<f64> {
        let mut c = self.totals0.clone();
        for (k, kind) in self.params.iter().enumerate() {
            if let ParamKind::Total(j) = *kind {
                c[j] = lambda[k];
            }
        }
        c
    }

    /// The discrete variables' ids (`discrete_ids` order).
    pub fn discrete_ids(&self) -> &[String] {
        &self.compiled.discrete_ids
    }

    /// The current regime's discrete values.
    pub fn regime(&self) -> (Vec<f64>, Vec<(usize, f64)>) {
        (self.discrete.borrow().clone(), self.regime_consts.borrow().clone())
    }

    /// Set the regime: the discrete variables' values and the values of constants set by events (index into
    /// `const_ids`, value; they replace the model's and a parameter's value).
    pub fn set_regime(&self, discrete: &[f64], consts: &[(usize, f64)]) {
        assert_eq!(discrete.len(), self.disc_in.len(), "set_regime: one value per discrete variable");
        *self.discrete.borrow_mut() = discrete.to_vec();
        *self.regime_consts.borrow_mut() = consts.to_vec();
    }

    /// The register of a named model symbol in the compiled model (for event expressions).
    pub fn reg_of(&self, id: &str) -> Option<u32> {
        self.compiled.reg_of(id)
    }

    /// The constants' values at `lambda` (regime constants applied last).
    pub fn constants_at(&self, lambda: &[f64]) -> Vec<f64> {
        let mut c = self.consts.clone();
        for (k, kind) in self.params.iter().enumerate() {
            if let ParamKind::Constant(i) = *kind {
                c[i] = lambda[k];
            }
        }
        for &(i, v) in self.regime_consts.borrow().iter() {
            c[i] = v;
        }
        c
    }

    /// Fill the register file for a point: literals, time, constants, discrete values, the full state (also as the
    /// states' default before the initial assignments run), directions zero.
    fn load(&self, r: &mut Vec<[f64; 1]>, y: &[f64], lambda: &[f64]) {
        self.load_layout(r, self.nregs, &self.literals, &self.u_in, &self.disc_in, y, lambda);
    }

    #[allow(clippy::too_many_arguments)]
    fn load_layout(&self, r: &mut Vec<[f64; 1]>, nregs: usize, literals: &[(u32, f64)], u_in: &[u32], disc_in: &[u32], y: &[f64], lambda: &[f64]) {
        if r.len() != nregs {
            *r = vec![[0.0; 1]; nregs];
        } else {
            r.fill([0.0]);
        }
        for &(reg, v) in literals {
            r[reg as usize] = [v];
        }
        r[0] = [self.options.t_hold];
        let c = self.constants_at(lambda);
        for (k, &reg) in self.compiled.const_regs.iter().enumerate() {
            r[reg as usize] = [c[k]];
        }
        let ev = self.compiled.eval_instructions();
        let disc = self.discrete.borrow();
        for (k, &reg) in ev.discrete_regs.iter().enumerate() {
            r[reg as usize] = [disc[k]];
            r[disc_in[k] as usize] = [disc[k]];
        }
        for (i, &reg) in self.compiled.state_regs.iter().enumerate() {
            r[reg as usize] = [self.y0[i]];
            r[u_in[i] as usize] = [y[i]];
        }
    }

    /// The direction over (full state, constants) of the problem's state direction `x` (reduced): `(A x, 0)`.
    pub fn state_dir(&self, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let ns = self.full_dim();
        let nr = self.keep.len();
        let mut dy = vec![0.0; ns];
        for j in 0..nr {
            if x[j] != 0.0 {
                for i in 0..ns {
                    dy[i] += self.a[j * ns + i] * x[j];
                }
            }
        }
        (dy, vec![0.0; self.compiled.const_ids.len()])
    }

    /// The direction over (full state, constants) of the problem's parameter `k` (a constant's unit vector, or
    /// a total's column of B).
    pub fn param_dir(&self, k: usize) -> (Vec<f64>, Vec<f64>) {
        let ns = self.full_dim();
        let mut dy = vec![0.0; ns];
        let mut dp = vec![0.0; self.compiled.const_ids.len()];
        match self.params[k] {
            ParamKind::Constant(c) => {
                // a constant an event sets in this regime does not move with the parameter
                if !self.regime_consts.borrow().iter().any(|&(i, _)| i == c) {
                    dp[c] = 1.0;
                }
            }
            ParamKind::Total(j) => {
                for i in 0..ns {
                    dy[i] = self.b[j * ns + i];
                }
            }
        }
        (dy, dp)
    }

    /// Evaluate level `lvl` with the given directions (one per level below it); returns the rates of the kept
    /// states at that level.
    fn eval_level(&self, u: &[f64], lambda: &[f64], lvl: usize, dirs: &[(Vec<f64>, Vec<f64>)], out: &mut [f64]) {
        let tape = self.tapes[lvl].as_ref().expect("this derivative level is not built (finite-difference mode)");
        let y = self.full_state(u, lambda);
        let mut r = self.work.borrow_mut();
        self.load(&mut r, &y, lambda);
        for (l, (dy, dp)) in dirs.iter().enumerate() {
            for (i, &reg) in self.dirs[l].y.iter().enumerate() {
                r[reg as usize] = [dy[i]];
            }
            for (k, &reg) in self.dirs[l].p.iter().enumerate() {
                r[reg as usize] = [dp[k]];
            }
        }
        lanes::run::<1>(tape, &mut r);
        for (o, &i) in out.iter_mut().zip(&self.keep) {
            *o = match self.rate[lvl][i] {
                Some(reg) => r[reg as usize][0],
                None => 0.0,
            };
        }
    }

    /// The full-state rates `f(y)` at a full state (not reduced), for the event layer.
    pub fn full_rates(&self, y: &[f64], lambda: &[f64]) -> Vec<f64> {
        let mut r = self.work.borrow_mut();
        self.load(&mut r, y, lambda);
        lanes::run::<1>(self.tapes[0].as_ref().unwrap(), &mut r);
        self.rate[0].iter().map(|reg| reg.map_or(0.0, |g| r[g as usize][0])).collect()
    }

    /// Compile expressions over the model's symbols (states, assignments, constants, discrete variables, time) into
    /// tapes evaluated at a full state, with their exact first derivatives with respect to the full state and the
    /// constants (one forward-mode tangent of the model's evaluation and the expressions). For event triggers and
    /// assignments ([`crate::events`]). `at` names each expression in error messages.
    pub fn compile_exprs(&self, exprs: &[(pkt_model::expr::Expr, String)]) -> Result<ExprTapes, String> {
        let ns = self.full_dim();
        let nc = self.compiled.const_ids.len();
        let ev = self.compiled.eval_instructions();
        let mut regs: Regs = self.compiled.regs.clone();
        let mut bld = Builder::new(&mut regs);
        bld.ins.extend_from_slice(ev.init);
        bld.ins.extend_from_slice(ev.consts);
        let u_in: Vec<u32> = (0..ns).map(|_| bld.regs.alloc()).collect();
        let disc_in: Vec<u32> = (0..ev.discrete_regs.len()).map(|_| bld.regs.alloc()).collect();
        for (i, &sr) in self.compiled.state_regs.iter().enumerate() {
            bld.store(sr, u_in[i]);
        }
        for (k, &dr) in ev.discrete_regs.iter().enumerate() {
            bld.store(dr, disc_in[k]);
        }
        bld.ins.extend_from_slice(ev.eval);
        let mut outs = Vec::with_capacity(exprs.len());
        for (e, at) in exprs {
            let r = bld.expr(e, at).map_err(|e| e.to_string())?;
            // a copy into a fresh register, so a later instruction cannot overwrite the value
            let keep = bld.regs.alloc();
            bld.store(keep, r);
            outs.push(keep);
        }
        let nval = bld.ins.len();
        let dy: Vec<u32> = (0..ns).map(|_| bld.regs.alloc()).collect();
        let dp: Vec<u32> = (0..nc).map(|_| bld.regs.alloc()).collect();
        let mut seed: HashMap<u32, u32> = HashMap::new();
        for i in 0..ns {
            seed.insert(u_in[i], dy[i]);
        }
        for k in 0..nc {
            seed.insert(self.compiled.const_regs[k], dp[k]);
        }
        let t = bld.tangent(0..nval, &seed);
        let touts: Vec<Option<u32>> = outs.iter().map(|o| t.get(o).copied()).collect();
        let ins: Vec<Ins> = std::mem::take(&mut bld.ins);
        drop(bld);
        Ok(ExprTapes {
            value: Tape::new(ins[..nval].to_vec()),
            tangent: Tape::new(ins),
            outs,
            touts,
            dy,
            dp,
            u_in,
            disc_in,
            nregs: regs.n as usize,
            literals: regs.literals.clone(),
            work: RefCell::new(Vec::new()),
        })
    }

    /// The values of compiled expressions at a full state.
    pub fn eval_exprs(&self, t: &ExprTapes, y: &[f64], lambda: &[f64]) -> Vec<f64> {
        let mut r = t.work.borrow_mut();
        self.load_layout(&mut r, t.nregs, &t.literals, &t.u_in, &t.disc_in, y, lambda);
        lanes::run::<1>(&t.value, &mut r);
        t.outs.iter().map(|&g| r[g as usize][0]).collect()
    }

    /// The directional derivatives of compiled expressions at a full state, in the direction (full state,
    /// constants) `(dy, dp)`.
    pub fn dir_exprs(&self, t: &ExprTapes, y: &[f64], lambda: &[f64], dy: &[f64], dp: &[f64]) -> Vec<f64> {
        let mut r = t.work.borrow_mut();
        self.load_layout(&mut r, t.nregs, &t.literals, &t.u_in, &t.disc_in, y, lambda);
        for (i, &g) in t.dy.iter().enumerate() {
            r[g as usize] = [dy[i]];
        }
        for (k, &g) in t.dp.iter().enumerate() {
            r[g as usize] = [dp[k]];
        }
        lanes::run::<1>(&t.tangent, &mut r);
        t.touts.iter().map(|g| g.map_or(0.0, |g| r[g as usize][0])).collect()
    }
}

/// Expressions compiled over a model's registers ([`CoreModel::compile_exprs`]).
pub struct ExprTapes {
    value: Tape,
    tangent: Tape,
    outs: Vec<u32>,
    touts: Vec<Option<u32>>,
    dy: Vec<u32>,
    dp: Vec<u32>,
    u_in: Vec<u32>,
    disc_in: Vec<u32>,
    nregs: usize,
    literals: Vec<(u32, f64)>,
    work: RefCell<Vec<[f64; 1]>>,
}

impl ExprTapes {
    /// Number of expressions.
    pub fn len(&self) -> usize {
        self.outs.len()
    }

    /// No expressions.
    pub fn is_empty(&self) -> bool {
        self.outs.is_empty()
    }
}

/// The elimination of conservation laws: dependent species by complete pivoting on `Wᵀ`; `y = A ũ + B c` with A
/// `n × (n - m)` and B `n × m`, column-major.
fn reduction(n: usize, laws: &[Vec<f64>]) -> Result<(Vec<usize>, Vec<f64>, Vec<f64>), String> {
    let m = laws.len();
    if m == 0 {
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            a[i * n + i] = 1.0;
        }
        return Ok(((0..n).collect(), a, Vec::new()));
    }
    // complete pivoting on a copy of Wᵀ (m × n) to choose the dependent columns
    let mut w: Vec<Vec<f64>> = laws.to_vec();
    let mut dep = Vec::with_capacity(m);
    let mut rows: Vec<usize> = (0..m).collect();
    for _ in 0..m {
        let mut best = (0usize, 0usize, 0.0f64);
        for &r in &rows {
            for c in 0..n {
                if !dep.contains(&c) && w[r][c].abs() > best.2 {
                    best = (r, c, w[r][c].abs());
                }
            }
        }
        if best.2 <= 1e-12 {
            return Err("the conservation laws are not independent".into());
        }
        let (pr, pc, _) = best;
        dep.push(pc);
        rows.retain(|&r| r != pr);
        let piv = w[pr].clone();
        for &r in &rows {
            let f = w[r][pc] / piv[pc];
            for c in 0..n {
                w[r][c] -= f * piv[c];
            }
        }
    }
    let keep: Vec<usize> = (0..n).filter(|i| !dep.contains(i)).collect();
    // G = W_depᵀ (m × m): G[l][d] = laws[l][dep[d]]
    let g = Matrix::from_fn(m, m, |l, d| laws[l][dep[d]]);
    let lu = crate::linalg::Lu::new(&g).map_err(|e| format!("conservation reduction: {}", e.detail))?;
    let nr = keep.len();
    let mut a = vec![0.0; n * nr];
    let mut b = vec![0.0; n * m];
    for (j, &k) in keep.iter().enumerate() {
        a[j * n + k] = 1.0;
        // y_dep = G⁻¹ (c - W_keepᵀ y_keep): column of A for kept j is -G⁻¹ W[:, k]
        let rhs: Vec<f64> = (0..m).map(|l| -laws[l][k]).collect();
        let x = lu.solve(&rhs).map_err(|e| format!("conservation reduction: {}", e.detail))?;
        for (d, &di) in dep.iter().enumerate() {
            a[j * n + di] = x[d];
        }
    }
    for j in 0..m {
        let mut rhs = vec![0.0; m];
        rhs[j] = 1.0;
        let x = lu.solve(&rhs).map_err(|e| format!("conservation reduction: {}", e.detail))?;
        for (d, &di) in dep.iter().enumerate() {
            b[j * n + di] = x[d];
        }
    }
    Ok((keep, a, b))
}

impl BifurcationProblem for CoreModel {
    fn state_dim(&self) -> usize {
        self.keep.len()
    }

    fn parameter_count(&self) -> usize {
        self.params.len()
    }

    fn residual(&self, u: &[f64], lambda: &[f64], r: &mut [f64]) {
        self.eval_level(u, lambda, 0, &[], r);
    }

    fn jacobian(&self, u: &[f64], lambda: &[f64], j: &mut Matrix) {
        let n = self.keep.len();
        j.resize_zeroed(n, n);
        let mut e = vec![0.0; n];
        let mut col = vec![0.0; n];
        for c in 0..n {
            e[c] = 1.0;
            let d = self.state_dir(&e);
            e[c] = 0.0;
            self.eval_level(u, lambda, 1, &[d], &mut col);
            for i in 0..n {
                j[(i, c)] = col[i];
            }
        }
    }

    fn parameter_derivative(&self, u: &[f64], lambda: &[f64], k: usize, out: &mut [f64]) {
        let d = self.param_dir(k);
        self.eval_level(u, lambda, 1, &[d], out);
    }

    fn jacobian_directional_derivative(&self, u: &[f64], lambda: &[f64], v: &[f64], out: &mut Matrix) {
        if self.options.derivatives != Derivatives::Exact {
            return fd_jacobian_directional_derivative(self, u, lambda, v, out);
        }
        let n = self.keep.len();
        out.resize_zeroed(n, n);
        let dv = self.state_dir(v);
        let mut e = vec![0.0; n];
        let mut col = vec![0.0; n];
        for p in 0..n {
            e[p] = 1.0;
            let d = self.state_dir(&e);
            e[p] = 0.0;
            self.eval_level(u, lambda, 2, &[d, dv.clone()], &mut col);
            for i in 0..n {
                out[(i, p)] = col[i];
            }
        }
    }

    fn jacobian_parameter_derivative(&self, u: &[f64], lambda: &[f64], k: usize, out: &mut Matrix) {
        if self.options.derivatives != Derivatives::Exact {
            return fd_jacobian_parameter_derivative(self, u, lambda, k, out);
        }
        let n = self.keep.len();
        out.resize_zeroed(n, n);
        let dk = self.param_dir(k);
        let mut e = vec![0.0; n];
        let mut col = vec![0.0; n];
        for p in 0..n {
            e[p] = 1.0;
            let d = self.state_dir(&e);
            e[p] = 0.0;
            self.eval_level(u, lambda, 2, &[d, dk.clone()], &mut col);
            for i in 0..n {
                out[(i, p)] = col[i];
            }
        }
    }

    fn exact_derivatives(&self) -> bool {
        self.options.derivatives == Derivatives::Exact
    }

    fn second_derivative(&self, u: &[f64], lambda: &[f64], x: &[f64], y: &[f64], out: &mut [f64]) -> bool {
        if self.options.derivatives != Derivatives::Exact {
            return false;
        }
        self.eval_level(u, lambda, 2, &[self.state_dir(x), self.state_dir(y)], out);
        true
    }

    fn third_derivative(&self, u: &[f64], lambda: &[f64], x: &[f64], y: &[f64], z: &[f64], out: &mut [f64]) -> bool {
        if self.options.derivatives != Derivatives::Exact {
            return false;
        }
        self.eval_level(u, lambda, 3, &[self.state_dir(x), self.state_dir(y), self.state_dir(z)], out);
        true
    }

    fn second_derivative_with_parameters(&self, u: &[f64], lambda: &[f64], x: &[f64], xl: &[f64], y: &[f64], yl: &[f64], out: &mut [f64]) -> bool {
        if self.options.derivatives != Derivatives::Exact {
            return false;
        }
        let combine = |v: &[f64], vl: &[f64]| {
            let (mut dy, mut dp) = self.state_dir(v);
            for (k, &c) in vl.iter().enumerate() {
                if c != 0.0 {
                    let (ky, kp) = self.param_dir(k);
                    dy.iter_mut().zip(&ky).for_each(|(a, b)| *a += c * b);
                    dp.iter_mut().zip(&kp).for_each(|(a, b)| *a += c * b);
                }
            }
            (dy, dp)
        };
        self.eval_level(u, lambda, 2, &[combine(x, xl), combine(y, yl)], out);
        true
    }

    fn state_name(&self, i: usize) -> String {
        self.compiled.state_ids[self.keep[i]].clone()
    }

    fn parameter_name(&self, k: usize) -> String {
        self.param_ids[k].clone()
    }
}
