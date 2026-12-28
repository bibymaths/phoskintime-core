//! An equilibrium run as the console harness's `run` command does it (§10.1):
//! continue from a start point in one or both directions, each into its own
//! branch, and summarise the outcome as an exit code and a message.

use crate::branch_switch::BranchSwitcher;
use crate::codim2::{FoldCurveSystem, HopfCurveSystem, can_switch_at, start_fold_curve_at, start_hopf_curve_at};
use crate::collocation::{PeriodicOrbitCurve, seed_cycle_from_trajectory, start_cycle_branch_at_hopf};
use crate::newton::{NewtonOptions, NewtonSolver};
use crate::continuation::{ContinuationEngine, ContinuationOptions, Declined, DefiningSystem};
use crate::cycle_codim2::{CycleCurveKind, start_cycle_curve};
use crate::diagram::{Diagram, DiagramOptions, DiagramStatus};
use crate::equilibrium::EquilibriumCurve;
use crate::problem::BifurcationProblem;
use crate::serialise::RunMetadata;
use crate::types::*;

/// Exit codes of the console harness (§10.1).
pub const EXIT_OK: i32 = 0;
pub const EXIT_BOUND: i32 = 1;
pub const EXIT_CONTINUATION: i32 = 2;
pub const EXIT_NO_START: i32 = 3;
pub const EXIT_MODEL_LOAD: i32 = 4;
pub const EXIT_COMPARE_MISMATCH: i32 = 5;
pub const EXIT_USAGE: i32 = 64;

pub struct EquilibriumRun<'a> {
    pub problem: &'a dyn BifurcationProblem,
    pub model_name: String,
    pub model_source: String,
    /// Every parameter's value; the active one's is the starting value.
    pub lambda0: Vec<f64>,
    pub active: usize,
    /// The starting equilibrium (independent states).
    pub u0: Vec<f64>,
    /// +1, −1, or 0 for both.
    pub direction: i32,
    pub options: ContinuationOptions,
}

/// The branches and the metadata that describes them, or a failure to start.
pub struct RunResult {
    pub branches: Vec<Branch>,
    pub meta: RunMetadata,
    /// Located zeros the defining system declined, with its reasons.
    pub declined: Vec<Declined>,
    /// Branch points where a switch was attempted and failed, with the reason.
    pub switch_failures: Vec<String>,
}

fn direction_name(d: i32) -> &'static str {
    if d > 0 { "+" } else { "-" }
}

/// Fold one direction's outcome into the run's exit code and message: the run
/// as a whole is only as good as its worst direction.
fn summarise_direction(meta: &mut RunMetadata, branch: &Branch, dir: i32, max_points: usize) {
    match branch.termination {
        TerminationReason::ParameterBound | TerminationReason::StateBound => {
            if meta.exit_code == EXIT_OK {
                meta.exit_code = EXIT_BOUND;
                meta.message = format!("completed at {}", branch.termination.as_str());
            }
        }
        TerminationReason::StepTooSmall | TerminationReason::CorrectorFailed => {
            meta.exit_code = EXIT_CONTINUATION;
            meta.message = format!("continuation failed (direction {}): {}", direction_name(dir), branch.termination_detail);
        }
        TerminationReason::MaxPoints => {
            // Not a failure, but truncated rather than finished.
            meta.message = format!(
                "stopped at the {max_points}-point limit (direction {}); the curve is truncated, not finished - raise maxPoints or --max-points",
                direction_name(dir)
            );
        }
        _ => {
            if meta.message.is_empty() {
                meta.message = format!("completed ({})", branch.termination.as_str());
            }
        }
    }
}

impl EquilibriumRun<'_> {
    /// The branches through the start point, in each requested direction.
    pub fn run(&self) -> Result<RunResult, SolveStatus> {
        self.run_inner(false)
    }

    /// As [`run`](Self::run), then switch at every branch point on those
    /// branches and continue the other branch both ways, each as a child
    /// branch (`parent_id`, `origin_bifurcation_id`). One level deep: branch
    /// points on the children are reported, not switched at — recursive
    /// exploration is the automatic diagram of §8, with budgets of its own.
    /// Switches that fail are listed in `RunResult::switch_failures`.
    pub fn run_switching(&self) -> Result<RunResult, SolveStatus> {
        self.run_inner(true)
    }

    fn run_inner(&self, switch: bool) -> Result<RunResult, SolveStatus> {
        let p = self.problem;
        let curve = EquilibriumCurve::new(p, &self.lambda0, self.active, &self.options)?;
        let start = self.lambda0[self.active];
        let x0 = curve.pack(&self.u0, start);

        let mut meta = RunMetadata {
            model_name: self.model_name.clone(),
            model_source: self.model_source.clone(),
            state_names: (0..p.state_dim()).map(|i| p.state_name(i)).collect(),
            independent_count: p.state_dim(),
            active_parameter_names: vec![p.parameter_name(self.active)],
            active_parameter_indices: vec![self.active],
            range_lo: self.options.parameter_min,
            range_hi: self.options.parameter_max,
            direction: self.direction,
            exit_code: EXIT_OK,
            message: String::new(),
        };

        // Both directions by default: a branch with folds has features on both
        // sides of wherever the run starts, and one direction shows only one
        // side. Reporting half is not a partial answer, it is a wrong one.
        let directions: Vec<i32> = if self.direction == 0 { vec![1, -1] } else { vec![self.direction.signum()] };
        let mut branches = Vec::new();
        let declined = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        for (d, &dir) in directions.iter().enumerate() {
            let mut engine = ContinuationEngine::with_branch(&curve, self.options.clone(), Branch::new(d));
            let sink = std::rc::Rc::clone(&declined);
            engine.on_declined(move |x| sink.borrow_mut().push(x.clone()));
            engine.initialise(&x0, dir).map_err(|e| SolveStatus {
                code: e.code,
                detail: format!("the starting point could not be corrected onto the curve (direction {}): {}", direction_name(dir), e.detail),
                ..e
            })?;
            engine.run();
            let mut branch = engine.into_branch();
            branch.state_names = meta.state_names.clone();
            branch.parameter_names = (0..p.parameter_count()).map(|k| p.parameter_name(k)).collect();

            summarise_direction(&mut meta, &branch, dir, self.options.max_points);
            branches.push(branch);
        }
        let mut switch_failures = Vec::new();
        if switch {
            let primary = branches.len();
            for d in 0..primary {
                let points: Vec<(BifurcationInfo, usize)> =
                    branches[d].bifurcations.iter().filter(|b| b.kind == BifurcationKind::BranchPoint && !b.point.tangent.is_empty()).map(|b| (b.clone(), branches[d].id)).collect();
                for (info, parent) in points {
                    let x = curve.pack(&info.point.u, info.point.lambda[self.active]);
                    // The first step off the branch point is the continuation's
                    // own initial step: small enough to stay near it, large
                    // enough not to fall back (which the switcher checks).
                    let start = match BranchSwitcher::new(&curve, &self.options).switch_from(&x, &info.point.tangent, self.options.initial_step) {
                        Ok(x) => x,
                        Err(e) => {
                            switch_failures.push(format!("{} = {:.10}: {e}", meta.active_parameter_names[0], info.point.lambda[self.active]));
                            continue;
                        }
                    };
                    for dir in [1, -1] {
                        let mut child = Branch::new(branches.len());
                        child.parent_id = Some(parent);
                        child.origin_bifurcation_id = Some(info.id);
                        let mut engine = ContinuationEngine::with_branch(&curve, self.options.clone(), child);
                        let sink = std::rc::Rc::clone(&declined);
                        engine.on_declined(move |x| sink.borrow_mut().push(x.clone()));
                        if engine.initialise(&start, dir).is_err() {
                            continue;
                        }
                        engine.run();
                        let mut branch = engine.into_branch();
                        branch.state_names = meta.state_names.clone();
                        branch.parameter_names = (0..p.parameter_count()).map(|k| p.parameter_name(k)).collect();
                        branches.push(branch);
                    }
                }
            }
        }
        let declined = declined.borrow().clone();
        Ok(RunResult { branches, meta, declined, switch_failures })
    }
}

// ---- Codimension-2 curves (section 6.6) ------------------------------------------

/// Which codim-2 curve a [`CurveRun`] continues.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurveKind {
    Fold,
    Hopf,
}

impl CurveKind {
    /// The codimension-1 point a curve of this kind starts from.
    pub fn seed_kind(self) -> BifurcationKind {
        match self {
            CurveKind::Fold => BifurcationKind::Fold,
            CurveKind::Hopf => BifurcationKind::Hopf,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            CurveKind::Fold => "fold",
            CurveKind::Hopf => "Hopf",
        }
    }
}

/// A codimension-2 run as the harness's `curve` command does it: continue the
/// equilibrium branch in the first parameter (both ways from the start) until
/// a fold or Hopf point turns up, then follow that point through the plane of
/// both parameters, both ways. With `switch`, start the curve of the OTHER
/// kind at every zero-Hopf and Bogdanov-Takens point on the primary curves,
/// as child branches - the picture that makes codim-2 worth computing, both
/// curves meeting where they actually meet. One level: points on the
/// children are reported, not switched at (that would recurse without end).
///
/// The output is the `bifurcata/1` schema with TWO active parameters, which
/// is how a reader tells a codim-2 file from an equilibrium run; every point
/// on a codim-2 curve is itself a bifurcation, and both parameters vary.
/// The parameter bounds of `options` apply to the first parameter, for the
/// seed run and the curve alike.
pub struct CurveRun<'a> {
    pub problem: &'a dyn BifurcationProblem,
    pub model_name: String,
    pub model_source: String,
    /// Every parameter's value at the start.
    pub lambda0: Vec<f64>,
    /// The first (primary) parameter: the seed run's, and the curve's bounds.
    pub active: usize,
    /// The second parameter, free along the curve.
    pub second: usize,
    /// The starting equilibrium at `lambda0`.
    pub u0: Vec<f64>,
    /// +1, -1, or 0 for both (the curve's directions; the seed search always
    /// looks both ways).
    pub direction: i32,
    pub kind: CurveKind,
    pub switch: bool,
    pub options: ContinuationOptions,
}

/// A curve system, either kind, so one loop can run them.
enum AnyCurve<'a> {
    Fold(FoldCurveSystem<&'a dyn BifurcationProblem>),
    Hopf(HopfCurveSystem<&'a dyn BifurcationProblem>),
}

impl AnyCurve<'_> {
    fn system(&self) -> &dyn DefiningSystem {
        match self {
            AnyCurve::Fold(s) => s,
            AnyCurve::Hopf(s) => s,
        }
    }
}

impl<'a> CurveRun<'a> {
    fn start(&self, kind: CurveKind, point: &CurvePoint) -> Result<(AnyCurve<'a>, Vec<f64>), SolveStatus> {
        Ok(match kind {
            CurveKind::Fold => {
                let (s, x) = start_fold_curve_at(self.problem, point, self.active, self.second, &self.options)?;
                (AnyCurve::Fold(s), x)
            }
            CurveKind::Hopf => {
                let (s, x) = start_hopf_curve_at(self.problem, point, self.active, self.second, &self.options)?;
                (AnyCurve::Hopf(s), x)
            }
        })
    }

    /// The first point of the seed kind on the equilibrium branch in the
    /// first parameter: the + direction first, then the -. `Err` when there
    /// is none in range, which is a "no starting point" failure.
    pub fn find_seed(&self) -> Result<BifurcationInfo, SolveStatus> {
        find_first_on_branch(self.problem, &self.lambda0, self.active, &self.u0, &self.options, self.kind.seed_kind()).map_err(|e| {
            SolveStatus::fail(e.code, format!("{}, so there is nothing to continue in two parameters", e.detail))
        })
    }

    /// Seed, then the curve in each requested direction, then (with
    /// `switch`) the other curve's children.
    pub fn run(&self) -> Result<RunResult, SolveStatus> {
        self.run_from(&self.find_seed()?)
    }

    /// As [`run`](Self::run), from a seed already found (by
    /// [`find_seed`](Self::find_seed), or a point a front end picked): a
    /// fold for a fold curve, a Hopf point for a Hopf curve, or a codim-2
    /// point on either.
    pub fn run_from(&self, seed: &BifurcationInfo) -> Result<RunResult, SolveStatus> {
        let p = self.problem;
        if self.active == self.second {
            return Err(SolveStatus::fail(SolveCode::InvalidInput, "the two parameters must differ: a codimension-2 curve needs two independent parameters to unfold in"));
        }
        let (primary, x0) = self.start(self.kind, &seed.point)?;

        let mut meta = RunMetadata {
            model_name: self.model_name.clone(),
            model_source: self.model_source.clone(),
            state_names: (0..p.state_dim()).map(|i| p.state_name(i)).collect(),
            independent_count: p.state_dim(),
            active_parameter_names: vec![p.parameter_name(self.active), p.parameter_name(self.second)],
            active_parameter_indices: vec![self.active, self.second],
            range_lo: self.options.parameter_min,
            range_hi: self.options.parameter_max,
            direction: self.direction,
            exit_code: EXIT_OK,
            message: String::new(),
        };
        let parameter_names: Vec<String> = (0..p.parameter_count()).map(|k| p.parameter_name(k)).collect();
        let declined = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let run_one = |system: &dyn DefiningSystem, x0: &[f64], dir: i32, branch: Branch| -> Result<Branch, SolveStatus> {
            let mut engine = ContinuationEngine::with_branch(system, self.options.clone(), branch);
            let sink = std::rc::Rc::clone(&declined);
            engine.on_declined(move |x| sink.borrow_mut().push(x.clone()));
            engine.initialise(x0, dir)?;
            engine.run();
            let mut branch = engine.into_branch();
            branch.state_names = meta_state_names(p);
            branch.parameter_names = parameter_names.clone();
            Ok(branch)
        };

        let directions: Vec<i32> = if self.direction == 0 { vec![1, -1] } else { vec![self.direction.signum()] };
        let mut branches = Vec::new();
        for (d, &dir) in directions.iter().enumerate() {
            let branch = run_one(primary.system(), &x0, dir, Branch::new(d)).map_err(|e| SolveStatus {
                code: e.code,
                detail: format!("the {} curve could not be started (direction {}): {}", self.kind.as_str(), direction_name(dir), e.detail),
                ..e
            })?;
            summarise_direction(&mut meta, &branch, dir, self.options.max_points);
            branches.push(branch);
        }

        let mut switch_failures = Vec::new();
        if self.switch {
            let other = match self.kind {
                CurveKind::Fold => CurveKind::Hopf,
                CurveKind::Hopf => CurveKind::Fold,
            };
            let primary_count = branches.len();
            for d in 0..primary_count {
                let points: Vec<BifurcationInfo> = branches[d].bifurcations.iter().filter(|b| can_switch_at(b.kind)).cloned().collect();
                let parent = branches[d].id;
                for info in points {
                    let (child_system, cx0) = match self.start(other, &info.point) {
                        Ok(s) => s,
                        Err(e) => {
                            switch_failures.push(format!("{} at {} = {:.10}: {}", info.kind.abbreviation(), meta.active_parameter_names[0], info.point.lambda[self.active], e.detail));
                            continue;
                        }
                    };
                    for dir in [1, -1] {
                        let mut child = Branch::new(branches.len());
                        child.parent_id = Some(parent);
                        child.origin_bifurcation_id = Some(info.id);
                        if let Ok(branch) = run_one(child_system.system(), &cx0, dir, child) {
                            branches.push(branch);
                        }
                    }
                }
            }
        }
        let declined = declined.borrow().clone();
        Ok(RunResult { branches, meta, declined, switch_failures })
    }
}

fn meta_state_names(p: &dyn BifurcationProblem) -> Vec<String> {
    (0..p.state_dim()).map(|i| p.state_name(i)).collect()
}

// ---- Cycle branches (section 7) --------------------------------------------------

/// How a [`CycleRun`] gets its first cycle.
#[derive(Clone, Debug, PartialEq)]
pub enum CycleSeed {
    /// Grow a small orbit out of the first Hopf point on the equilibrium
    /// branch through `u0` (the default route).
    Hopf,
    /// Integrate onto an attracting cycle (fixed-step RK4) at `at` (default:
    /// the active parameter's value in `lambda0`), from `start` (default: the
    /// run's `u0`, which for a model should be its initial condition, not its
    /// steady state: an integration from an equilibrium stays there). For a
    /// degenerate Hopf (van der Pol) or a cycle with no Hopf to grow from
    /// (Rossler). Stable cycles only.
    Trajectory { at: Option<f64>, start: Option<Vec<f64>>, settle: f64, search: f64, step: f64 },
}

impl CycleSeed {
    /// Delphi's harness defaults: 400 time units of transient, 60 to find a
    /// period, a step of 1e-3.
    pub fn trajectory() -> Self {
        CycleSeed::Trajectory { at: None, start: None, settle: 400.0, search: 60.0, step: 1e-3 }
    }
}

/// A cycle branch as the harness's `cycles` command does it. From a Hopf
/// point there is one branch: a Hopf point is the END of a cycle branch, and
/// it is started there, at the constant orbit with the predicted circle as
/// its tangent (AUTO's way, not Delphi's corrected circle with a growth probe
/// for the direction: that start could land beside the family of constant
/// orbits, and the catalytic oscillator's branch then never moved). From a
/// trajectory the seed is in the MIDDLE of a branch, and `direction`
/// means what it does for an equilibrium run (0: both).
///
/// Each direction gets a fresh system: in-loop re-meshing and the moving
/// phase reference make a curve unusable for a second run (Delphi measured
/// a second direction on Rossler landing nowhere near the seed).
///
/// `options` bound the Hopf search and the branch alike, except `max_points`:
/// `cycle_max_points` (if given) applies to the cycle branch only - a limit
/// small enough to keep a baseline short makes the Hopf search give up
/// (Delphi: 120 on Selkov reported "no Hopf was found").
pub struct CycleRun<'a> {
    pub problem: &'a dyn BifurcationProblem,
    pub model_name: String,
    pub model_source: String,
    pub lambda0: Vec<f64>,
    pub active: usize,
    /// The equilibrium at `lambda0` (Hopf route), or the trajectory's start.
    pub u0: Vec<f64>,
    pub direction: i32,
    pub seed: CycleSeed,
    /// Mesh intervals and collocation points per interval (Delphi: 20, 4).
    pub intervals: usize,
    pub coll_points: usize,
    pub options: ContinuationOptions,
    pub cycle_max_points: Option<usize>,
}

impl<'a> CycleRun<'a> {
    /// A fresh curve, its starting x, and (from a Hopf point) the known
    /// initial tangent.
    #[allow(clippy::type_complexity)]
    fn seeded(&self) -> Result<(PeriodicOrbitCurve<&'a dyn BifurcationProblem>, Vec<f64>, Option<Vec<f64>>), SolveStatus> {
        match &self.seed {
            CycleSeed::Hopf => {
                let hopf = find_first_on_branch(self.problem, &self.lambda0, self.active, &self.u0, &self.options, BifurcationKind::Hopf)?;
                // AUTO's start: the constant orbit AT the Hopf point, with the
                // predicted circle as the tangent (see start_cycle_branch_at_hopf
                // and ContinuationEngine::initialise_with_tangent for why not
                // Delphi's corrected circle).
                let (curve, x0, tau) = start_cycle_branch_at_hopf(self.problem, &hopf.point, self.active, self.intervals, self.coll_points)
                    .map_err(|e| SolveStatus::fail(e.code, format!("the cycle predictor failed: {}", e.detail)))?;
                Ok((curve, x0, Some(tau)))
            }
            CycleSeed::Trajectory { at, start, settle, search, step } => {
                let mut lambda = self.lambda0.clone();
                if let Some(v) = at {
                    lambda[self.active] = *v;
                }
                let start = start.clone().unwrap_or_else(|| self.u0.clone());
                let curve = PeriodicOrbitCurve::new(self.problem, &lambda, self.active, self.intervals, self.coll_points)?;
                let (mut x, _) = seed_cycle_from_trajectory(&mut curve.orbit_mut(), &lambda, &start, *settle, *search, *step)
                    .map_err(|e| SolveStatus::fail(SolveCode::NotConverged, format!("the trajectory seed failed: {e}")))?;
                // The sampled trajectory is not a collocation solution: solve it
                // onto one first, or the first corrector starts from the
                // sampling error.
                NewtonSolver::new(NewtonOptions::default())
                    .solve(&*curve.orbit(), &mut x)
                    .map_err(|e| SolveStatus::fail(e.code, format!("the sampled orbit would not solve onto the collocation mesh: {}", e.detail)))?;
                x.push(lambda[self.active]);
                Ok((curve, x, None))
            }
        }
    }

    pub fn run(&self) -> Result<RunResult, SolveStatus> {
        let p = self.problem;
        let mut options = self.options.clone();
        if let Some(m) = self.cycle_max_points {
            options.max_points = m;
        }
        let parameter_names: Vec<String> = (0..p.parameter_count()).map(|k| p.parameter_name(k)).collect();
        let declined = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        // One direction traced to completion.
        let trace = |dir: i32, id: usize| -> Result<Option<Branch>, SolveStatus> {
            let (curve, x0, tau) = self.seeded()?;
            let mut engine = ContinuationEngine::with_branch(&curve, options.clone(), Branch::new(id));
            let sink = std::rc::Rc::clone(&declined);
            engine.on_declined(move |x| sink.borrow_mut().push(x.clone()));
            let started = match &tau {
                Some(tau) => engine.initialise_with_tangent(&x0, tau),
                None => engine.initialise(&x0, dir),
            };
            if started.is_err() {
                return Ok(None);
            }
            engine.run();
            let mut branch = engine.into_branch();
            branch.state_names = (0..p.state_dim()).map(|i| p.state_name(i)).collect();
            branch.parameter_names = parameter_names.clone();
            Ok(Some(branch))
        };

        let mut branches = Vec::new();
        let mut used_dir = 1;
        match self.seed {
            CycleSeed::Hopf => {
                // A Hopf point is the END of a cycle branch, and the known
                // tangent points into it: one branch.
                if let Some(b) = trace(1, 0)? {
                    branches.push(b);
                }
            }
            CycleSeed::Trajectory { .. } => {
                let dirs: Vec<i32> = if self.direction == 0 { vec![1, -1] } else { vec![self.direction.signum()] };
                for (d, &dir) in dirs.iter().enumerate() {
                    if let Some(b) = trace(dir, d)? {
                        branches.push(b);
                        used_dir = dir;
                    }
                }
            }
        }
        if branches.is_empty() {
            return Err(SolveStatus::fail(SolveCode::NotConverged, "the cycle branch would not start in either direction"));
        }

        let mut meta = RunMetadata {
            model_name: self.model_name.clone(),
            model_source: self.model_source.clone(),
            state_names: (0..p.state_dim()).map(|i| p.state_name(i)).collect(),
            independent_count: p.state_dim(),
            active_parameter_names: vec![p.parameter_name(self.active)],
            active_parameter_indices: vec![self.active],
            range_lo: options.parameter_min,
            range_hi: options.parameter_max,
            direction: if branches.len() > 1 { 0 } else { used_dir },
            exit_code: EXIT_OK,
            message: String::new(),
        };
        for b in &branches {
            summarise_direction(&mut meta, b, used_dir, options.max_points);
        }
        let declined = declined.borrow().clone();
        Ok(RunResult { branches, meta, declined, switch_failures: Vec::new() })
    }
}

/// The first bifurcation of `kind` on the equilibrium branch through `u0` in
/// parameter `active`: the + direction first, then the -.
pub fn find_first_on_branch(
    problem: &dyn BifurcationProblem,
    lambda0: &[f64],
    active: usize,
    u0: &[f64],
    options: &ContinuationOptions,
    kind: BifurcationKind,
) -> Result<BifurcationInfo, SolveStatus> {
    let curve = EquilibriumCurve::new(problem, lambda0, active, options)?;
    let x0 = curve.pack(u0, lambda0[active]);
    for dir in [1, -1] {
        let mut engine = ContinuationEngine::new(&curve, options.clone());
        if engine.initialise(&x0, dir).is_err() {
            continue;
        }
        engine.run();
        if let Some(b) = engine.into_branch().bifurcations.into_iter().find(|b| b.kind == kind) {
            return Ok(b);
        }
    }
    Err(SolveStatus::fail(
        SolveCode::InvalidInput,
        format!(
            "no {} was found on the equilibrium branch in {} over [{}, {}]",
            kind.as_str(),
            problem.parameter_name(active),
            options.parameter_min,
            options.parameter_max
        ),
    ))
}

// ---- Bifurcations of cycles in two parameters (M7) ------------------------------

/// A bifurcation of cycles followed in two parameters, as the harness's
/// `curve --type lpc|pd|ns` does it: the cycle branch of `cycles` (seeded at
/// a Hopf point or from a trajectory, in `cycles.active`), the first
/// bifurcation of the requested kind on it, and that point continued in
/// (`cycles.active`, `second`) with the extended system of
/// [`crate::cycle_codim2`], each direction on a fresh system (the phase
/// references move with a curve, as on a cycle branch).
///
/// `cycles.options` (with `cycles.cycle_max_points`) bound the search;
/// `options` bound the curve: its range is the first parameter's, its
/// `max_points` its own (Delphi: `--max-points` the cycle branch, the
/// settings file the curve).
pub struct CycleCurveRun<'a> {
    pub cycles: CycleRun<'a>,
    /// The second parameter, free along the curve.
    pub second: usize,
    pub kind: CycleCurveKind,
    /// +1, -1, or 0 for both.
    pub direction: i32,
    pub options: ContinuationOptions,
}

impl<'a> CycleCurveRun<'a> {
    /// The bifurcation kind on a cycle branch that seeds this curve.
    pub fn seed_kind(&self) -> BifurcationKind {
        match self.kind {
            CycleCurveKind::FoldCycle => BifurcationKind::FoldCycle,
            CycleCurveKind::PeriodDoubling => BifurcationKind::PeriodDoubling,
            CycleCurveKind::NeimarkSacker => BifurcationKind::NeimarkSacker,
        }
    }

    /// The cycle branch, then the first bifurcation of the right kind on it
    /// (first branch first).
    pub fn find_seed(&self) -> Result<BifurcationInfo, SolveStatus> {
        let p = self.cycles.problem;
        let run = self.cycles.run().map_err(|e| SolveStatus::fail(e.code, format!("the cycle branch: {}", e.detail)))?;
        let wanted = self.seed_kind();
        run.branches.iter().flat_map(|b| b.bifurcations.iter()).find(|b| b.kind == wanted).cloned().ok_or_else(|| {
            SolveStatus::fail(
                SolveCode::InvalidInput,
                format!(
                    "no {} was found on the cycle branch in {} over [{}, {}], so there is nothing to continue in two parameters",
                    wanted.as_str(),
                    p.parameter_name(self.cycles.active),
                    self.cycles.options.parameter_min,
                    self.cycles.options.parameter_max
                ),
            )
        })
    }

    pub fn run(&self) -> Result<RunResult, SolveStatus> {
        self.run_from(&self.find_seed()?)
    }

    /// As [`run`](Self::run), from a bifurcation already located on a cycle
    /// branch (it must carry `raw_x` and `mesh`, as located points do).
    pub fn run_from(&self, seed: &BifurcationInfo) -> Result<RunResult, SolveStatus> {
        let p = self.cycles.problem;
        let (active, second) = (self.cycles.active, self.second);
        if active == second {
            return Err(SolveStatus::fail(SolveCode::InvalidInput, "the two parameters must differ: a codimension-2 curve needs two independent parameters to unfold in"));
        }
        let mut meta = RunMetadata {
            model_name: self.cycles.model_name.clone(),
            model_source: self.cycles.model_source.clone(),
            state_names: meta_state_names(p),
            independent_count: p.state_dim(),
            active_parameter_names: vec![p.parameter_name(active), p.parameter_name(second)],
            active_parameter_indices: vec![active, second],
            range_lo: self.options.parameter_min,
            range_hi: self.options.parameter_max,
            direction: self.direction,
            exit_code: EXIT_OK,
            message: String::new(),
        };
        let parameter_names: Vec<String> = (0..p.parameter_count()).map(|k| p.parameter_name(k)).collect();
        let declined = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let directions: Vec<i32> = if self.direction == 0 { vec![1, -1] } else { vec![self.direction.signum()] };
        let mut branches = Vec::new();
        for (d, &dir) in directions.iter().enumerate() {
            let (curve, x0, _) = start_cycle_curve(self.kind, p, &seed.point, active, second, self.cycles.coll_points)
                .map_err(|e| SolveStatus::fail(e.code, format!("the {} curve could not be started: {}", self.kind.as_str(), e.detail)))?;
            let mut engine = ContinuationEngine::with_branch(&curve, self.options.clone(), Branch::new(d));
            let sink = std::rc::Rc::clone(&declined);
            engine.on_declined(move |x| sink.borrow_mut().push(x.clone()));
            engine.initialise(&x0, dir).map_err(|e| SolveStatus {
                code: e.code,
                detail: format!("the {} curve could not be started (direction {}): {}", self.kind.as_str(), direction_name(dir), e.detail),
                ..e
            })?;
            engine.run();
            let mut branch = engine.into_branch();
            branch.state_names = meta_state_names(p);
            branch.parameter_names = parameter_names.clone();
            summarise_direction(&mut meta, &branch, dir, self.options.max_points);
            branches.push(branch);
        }
        let declined = declined.borrow().clone();
        Ok(RunResult { branches, meta, declined, switch_failures: Vec::new() })
    }
}

/// An automatic bifurcation diagram (M8, `crate::diagram`) as the harness
/// runs it: the diagram from `u0` both ways, packaged as a `RunResult` like
/// the other runs (the tree in each branch's `parent_id` and
/// `origin_bifurcation_id`). Detection is always on: a diagram without it
/// is a curve.
///
/// Exit codes as Delphi's: 0 when the diagram closed or stopped at the depth
/// asked for (the depth is the question, as a range is); 1 when a budget
/// or the caller stopped it (partial, not an error); a diagram that would
/// not start at all is an error (no start).
pub struct DiagramRun<'a> {
    pub problem: &'a dyn BifurcationProblem,
    pub model_name: String,
    pub model_source: String,
    /// Every parameter's value; the active one's is the starting value.
    pub lambda0: Vec<f64>,
    pub active: usize,
    /// The starting equilibrium (independent states).
    pub u0: Vec<f64>,
    pub options: ContinuationOptions,
    pub diagram: DiagramOptions,
}

impl<'a> DiagramRun<'a> {
    /// The diagram, not yet stepped: for a caller that steps it itself (to
    /// draw it as it grows), then hands it to [`finish`](Self::finish).
    pub fn start(&self) -> Result<Diagram<'a>, SolveStatus> {
        let mut options = self.options.clone();
        options.detect_bifurcations = true;
        Diagram::new(self.problem, &self.lambda0, self.active, &self.u0, options, self.diagram.clone())
    }

    /// The whole diagram, within its budgets.
    pub fn run(&self) -> Result<RunResult, SolveStatus> {
        self.run_until(|_| false)
    }

    /// The diagram, asking `stop` before every step; when it says yes the
    /// diagram is interrupted (the branch being traced kept). A time limit
    /// is a `stop` that reads a clock: the library reads none.
    pub fn run_until(&self, mut stop: impl FnMut(&Diagram<'a>) -> bool) -> Result<RunResult, SolveStatus> {
        let mut diagram = self.start()?;
        while diagram.status() == DiagramStatus::Running {
            if stop(&diagram) {
                diagram.interrupt();
                break;
            }
            diagram.step();
        }
        self.finish(diagram)
    }

    /// A stopped diagram as a `RunResult`. Cycle branches that would not
    /// start are reported among the switch failures ("no cycle: ...").
    pub fn finish(&self, diagram: Diagram<'a>) -> Result<RunResult, SolveStatus> {
        let status = diagram.status();
        if status == DiagramStatus::Failed {
            return Err(SolveStatus::fail(SolveCode::NotConverged, format!("the diagram would not start: {}", diagram.detail())));
        }
        let p = self.problem;
        let meta = RunMetadata {
            model_name: self.model_name.clone(),
            model_source: self.model_source.clone(),
            state_names: (0..p.state_dim()).map(|i| p.state_name(i)).collect(),
            independent_count: p.state_dim(),
            active_parameter_names: vec![p.parameter_name(self.active)],
            active_parameter_indices: vec![self.active],
            range_lo: self.options.parameter_min,
            range_hi: self.options.parameter_max,
            direction: 0,
            exit_code: if matches!(status, DiagramStatus::Complete | DiagramStatus::DepthReached) { EXIT_OK } else { EXIT_BOUND },
            message: format!("{}: {}", status.as_str(), diagram.detail()),
        };
        let mut switch_failures = diagram.switch_failures().to_vec();
        switch_failures.extend(diagram.cycle_failures().iter().map(|f| format!("no cycle: {f}")));
        let declined = diagram.declined();
        Ok(RunResult { branches: diagram.into_branches(), meta, declined, switch_failures })
    }
}
