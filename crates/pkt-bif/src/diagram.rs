//! Automatic bifurcation diagrams (specification section 8, Stage 6; M8).
//! Delphi: `Bifurcata.Diagram`.
//!
//! Continue a branch; at every simple branch point on it, switch and continue
//! the emanating branch both ways; repeat to a bounded depth. The result is a
//! TREE of branches, each child recording its parent (`parent_id`) and the
//! bifurcation it came from (`origin_bifurcation_id`), ids unique across the
//! whole diagram.
//!
//! **Duplicate detection is the whole difficulty.** A branch point found
//! walking curve A is found again walking curve B, because they cross there
//! (PP2's at p1 = 0.6 is located at 0.600000002, 0.6000001 and 0.5999978 from
//! three directions). Without detection the same pair of branches is grown
//! over and over until a budget stops it (Delphi measured 14 branches and
//! 1702 points, never closing, against 6 branches and 306 points, closed).
//! A branch point within a relative, componentwise tolerance (default 1e-4,
//! deliberately loose: the question is "have I been here") of one already
//! switched at is skipped.
//!
//! **Curves reached twice.** Point detection cannot see one curve reached
//! from two DIFFERENT branch points: with two decoupled transcriticals
//! (u' = (lambda - a) u - u^2, v' likewise with b) the curve u = lambda - a,
//! v = lambda - b crosses each child at its own branch point, both are
//! switched at before either grandchild is traced, and Delphi's diagram
//! traces that curve twice. So a branch about to start from a branch point
//! B is skipped if a branch already traced has LOCATED B too, arriving along
//! the curve this branch would trace: its tangent at B closer to this
//! branch's way off B than to the parent's tangent there (two curves cross
//! at a simple branch point; the parent is one, so a trace through B that
//! is not along the parent is along the other). Located tangents are exact,
//! so this holds on curved branches at any step size and at any crossing
//! angle; a geometric test against the traced points (tried first) failed
//! on both, chords sagging past any tolerance that does not also swallow a
//! shallow crossing. A trace that passed B without locating it costs a
//! second trace, as in Delphi. A deviation from Delphi, found by an
//! independent check (`tests/diagram.rs`); PP2's diagram is unchanged by it.
//!
//! **Cycles, opt-in** (`follow_cycles`): the branch of periodic orbits from
//! every Hopf point on an equilibrium branch, started AT the Hopf point
//! (M6's `start_cycle_branch_at_hopf`, one branch, no direction probe; Delphi
//! probed six steps to pick a direction). Cycle branches are LEAVES: their
//! folds, period doublings and Neimark-Sacker points are recorded, nothing is
//! grown from them. They are a different size of thing (a collocation system
//! of n (N m + 1) + 2 unknowns against n + 1), so they have their OWN
//! budgets, and the equilibrium budgets count equilibria only (Delphi's
//! point budget counted both, so one cycle branch could use it all up). A
//! Hopf point is deduplicated like a branch point, on the equilibrium point.
//!
//! **Interruptible**: [`Diagram::step`] advances ONE continuation step of the
//! branch being traced (or starts the next), so a front end can draw the
//! diagram as it grows ([`Diagram::current_branch`]) and stop between any two
//! steps. The work waits in an explicit queue, BREADTH first: with budgets
//! that can stop a run at any moment, every branch at depth 1 is traced
//! before any at depth 2, instead of the whole budget going down one arm.
//!
//! **Budgets are counts** (depth, branches, points). The branch budgets are
//! checked between branches: a branch once started runs to its own end
//! (`max_points` bounds it). The point budgets are exact: the diagram never
//! holds more points than they allow, so the branch that reaches one is cut
//! there and kept (Delphi counted finished branches only, so the branch being
//! traced could overshoot by up to `max_points`). An equilibrium budget stops
//! the equilibria; cycle branches already queued still run, on their own
//! budgets. Time is the caller's, who steps the diagram and can stop when it
//! likes, or call [`Diagram::interrupt`] to keep the branch being traced: the
//! library reads no clock (wasm has none it can use).

use std::collections::VecDeque;
use std::rc::Rc;

use crate::branch_switch::BranchSwitcher;
use crate::collocation::start_cycle_branch_at_hopf;
use crate::continuation::{ContinuationEngine, ContinuationOptions, Declined, DefiningSystem};
use crate::equilibrium::EquilibriumCurve;
use crate::problem::BifurcationProblem;
use crate::types::{BifurcationKind, Branch, SolveStatus, StepResult, TerminationReason};

/// The diagram's own limits; the continuation's are in `ContinuationOptions`
/// (`max_points` bounds each equilibrium branch). A count budget of `None` is
/// no limit; `Some(0)` is none at all.
#[derive(Clone, Debug, PartialEq)]
pub struct DiagramOptions {
    /// Levels below the root branches (0: the roots only). A cycle branch is
    /// one level below the branch carrying its Hopf point.
    pub max_depth: usize,
    /// Equilibrium branches.
    pub max_branches: Option<usize>,
    /// Points on equilibrium branches over the whole diagram.
    pub max_total_points: Option<usize>,
    /// Two points are the same place if every component agrees to this,
    /// relatively (scaled by the larger magnitude, at least 1).
    pub duplicate_tolerance: f64,
    /// The step off a branch point along the other branch; 0 uses the
    /// continuation's `initial_step`.
    pub switch_step: f64,
    /// Skip a branch whose start lies on a curve already traced, reached
    /// from another branch point (see "Curves reached twice"). Not Delphi's;
    /// off traces such a curve once per route, as Delphi did.
    pub skip_retraced: bool,
    /// Grow the branch of periodic orbits from every Hopf point.
    pub follow_cycles: bool,
    /// Cycle branches (counted when queued, so a branch with several Hopf
    /// points cannot exceed it).
    pub max_cycle_branches: Option<usize>,
    /// Points on cycle branches over the whole diagram.
    pub max_cycle_points: Option<usize>,
    /// Points on each cycle branch (in place of `max_points`).
    pub cycle_max_points_per_branch: usize,
    /// The largest step on a cycle branch; 0 uses the continuation's
    /// `max_step`. A front end that shortens the equilibrium step for a
    /// smoother curve leaves the cycles alone with this.
    pub cycle_max_step: f64,
    /// The collocation mesh: intervals and points per interval.
    pub cycle_intervals: usize,
    pub cycle_coll_points: usize,
}

impl Default for DiagramOptions {
    /// Delphi's defaults.
    fn default() -> Self {
        Self {
            max_depth: 3,
            max_branches: Some(32),
            max_total_points: Some(20000),
            duplicate_tolerance: 1e-4,
            switch_step: 0.0,
            skip_retraced: true,
            follow_cycles: false,
            max_cycle_branches: Some(4),
            max_cycle_points: Some(4000),
            cycle_max_points_per_branch: 200,
            cycle_max_step: 0.0,
            cycle_intervals: 20,
            cycle_coll_points: 4,
        }
    }
}

/// Where a diagram stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiagramStatus {
    /// More to do: call [`Diagram::step`] again.
    Running,
    /// The queue emptied: nothing further emanates from the diagram.
    Complete,
    /// Stopped only by `max_depth` (there was more to follow below it).
    DepthReached,
    BranchBudget,
    PointBudget,
    /// The equilibria closed, but a cycle budget left a Hopf point unfollowed
    /// or cut a cycle branch short.
    CycleBudget,
    /// The caller stopped it ([`Diagram::interrupt`]), for a time limit, say.
    Interrupted,
    /// The root branch would not start in either direction.
    Failed,
}

impl DiagramStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            DiagramStatus::Running => "running",
            DiagramStatus::Complete => "complete",
            DiagramStatus::DepthReached => "depthReached",
            DiagramStatus::BranchBudget => "branchBudget",
            DiagramStatus::PointBudget => "pointBudget",
            DiagramStatus::CycleBudget => "cycleBudget",
            DiagramStatus::Interrupted => "interrupted",
            DiagramStatus::Failed => "failed",
        }
    }

    /// A budget, the depth limit or the caller stopped it: the diagram is
    /// partial (the harness's exit 1, a bound, not an error).
    pub fn is_partial(self) -> bool {
        matches!(
            self,
            DiagramStatus::DepthReached
                | DiagramStatus::BranchBudget
                | DiagramStatus::PointBudget
                | DiagramStatus::CycleBudget
                | DiagramStatus::Interrupted
        )
    }
}

/// One piece of pending work: where to start, which way, and where from.
struct Task<'a> {
    x0: Vec<f64>,
    /// An equilibrium branch's direction.
    direction: i32,
    /// A cycle branch's initial tangent (it starts AT its Hopf point, in the
    /// direction the predicted circle gives); `None` for an equilibrium.
    tangent: Option<Vec<f64>>,
    /// An equilibrium branch from a branch point: where it left from, for
    /// recognising a curve already traced.
    heading: Option<Heading>,
    parent: Option<usize>,
    origin: Option<usize>,
    depth: usize,
    system: Rc<dyn DefiningSystem + 'a>,
}

/// How a branch left its branch point: the point B (raw), the unit
/// direction from B to its start, and the parent's unit tangent at B.
#[derive(Clone)]
struct Heading {
    at: Vec<f64>,
    along: Vec<f64>,
    parent: Vec<f64>,
}

/// `v / |v|`, or `None` for a zero vector.
fn unit(v: Vec<f64>) -> Option<Vec<f64>> {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    (norm > 0.0).then(|| v.into_iter().map(|x| x / norm).collect())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The branch being traced.
struct Current<'a> {
    engine: ContinuationEngine<Rc<dyn DefiningSystem + 'a>>,
    depth: usize,
    cycle: bool,
}

/// An automatic bifurcation diagram of a problem in one parameter. Step it
/// ([`step`](Self::step)) or run it ([`run`](Self::run)); the branches are
/// owned plain data ([`branches`](Self::branches)).
pub struct Diagram<'a> {
    problem: &'a dyn BifurcationProblem,
    curve: Rc<EquilibriumCurve<&'a dyn BifurcationProblem>>,
    options: ContinuationOptions,
    dopts: DiagramOptions,
    queue: VecDeque<Task<'a>>,
    current: Option<Current<'a>>,
    branches: Vec<Branch>,
    /// Branch points switched at and Hopf points grown from, as raw unknown
    /// vectors of the equilibrium system.
    visited: Vec<Vec<f64>>,
    declined: Rc<std::cell::RefCell<Vec<Declined>>>,
    switch_failures: Vec<String>,
    cycle_failures: Vec<String>,
    /// Why the last root task would not start.
    root_failure: Option<String>,
    next_bifurcation_id: usize,
    equilibrium_branches: usize,
    total_points: usize,
    cycle_ids: Vec<usize>,
    cycles_queued: usize,
    cycle_points: usize,
    deepest: usize,
    depth_cut: bool,
    /// The equilibrium point budget cut a branch short.
    point_cut: bool,
    /// A cycle budget left a Hopf point unfollowed or cut a cycle branch.
    cycle_cut: bool,
    duplicates_skipped: usize,
    retraced_skipped: usize,
    status: DiagramStatus,
    detail: String,
}

impl<'a> Diagram<'a> {
    /// A diagram of `problem` in parameter `active`, the others at `lambda0`,
    /// started at the equilibrium `u0` in both directions (the two roots).
    pub fn new(
        problem: &'a dyn BifurcationProblem,
        lambda0: &[f64],
        active: usize,
        u0: &[f64],
        options: ContinuationOptions,
        dopts: DiagramOptions,
    ) -> Result<Self, SolveStatus> {
        let curve = Rc::new(EquilibriumCurve::new(problem, lambda0, active, &options)?);
        let x0 = curve.pack(u0, lambda0[active]);
        let system: Rc<dyn DefiningSystem + 'a> = curve.clone();
        let mut queue = VecDeque::new();
        // Both directions from the start: a branch with folds has features on
        // both sides of wherever the run begins.
        for direction in [1, -1] {
            queue.push_back(Task { x0: x0.clone(), direction, tangent: None, heading: None, parent: None, origin: None, depth: 0, system: system.clone() });
        }
        Ok(Self {
            problem,
            curve,
            options,
            dopts,
            queue,
            current: None,
            branches: Vec::new(),
            visited: Vec::new(),
            declined: Rc::new(std::cell::RefCell::new(Vec::new())),
            switch_failures: Vec::new(),
            cycle_failures: Vec::new(),
            root_failure: None,
            next_bifurcation_id: 0,
            equilibrium_branches: 0,
            total_points: 0,
            cycle_ids: Vec::new(),
            cycles_queued: 0,
            cycle_points: 0,
            deepest: 0,
            depth_cut: false,
            point_cut: false,
            cycle_cut: false,
            duplicates_skipped: 0,
            retraced_skipped: 0,
            status: DiagramStatus::Running,
            detail: String::new(),
        })
    }

    /// ONE continuation step of the branch being traced, or the start of the
    /// next one. `Running` while there is more to do.
    pub fn step(&mut self) -> DiagramStatus {
        if self.status != DiagramStatus::Running {
            return self.status;
        }
        let Some(current) = self.current.as_ref() else {
            self.start_next_task();
            return self.status;
        };
        // Checked before stepping, so the branch that reaches a point budget
        // (its first point included) stops exactly there.
        let held = current.engine.branch().points.len();
        let over = if current.cycle {
            self.dopts.max_cycle_points.is_some_and(|max| self.cycle_points + held >= max)
        } else {
            self.dopts.max_total_points.is_some_and(|max| self.total_points + held >= max)
        };
        if over {
            if current.cycle {
                self.cycle_cut = true;
            } else {
                self.point_cut = true;
            }
            self.finish_current_branch();
            return self.status;
        }
        let current = self.current.as_mut().unwrap();
        if current.engine.step() != StepResult::Ok {
            self.finish_current_branch();
        }
        self.status
    }

    /// Stop now, keeping the branch being traced as far as it got (a time
    /// limit is the caller's: step, look at the clock, interrupt). Nothing
    /// more is started; the status is `Interrupted` unless the diagram had
    /// already stopped.
    pub fn interrupt(&mut self) {
        if self.status != DiagramStatus::Running {
            return;
        }
        self.finish_current_branch();
        self.status = DiagramStatus::Interrupted;
        self.detail = "the caller stopped it".to_owned();
    }

    /// Step to the end.
    pub fn run(&mut self) -> DiagramStatus {
        while self.step() == DiagramStatus::Running {}
        self.status
    }

    /// The finished branches in the order they were traced (roots first,
    /// then depth 1, and so on), equilibria and cycles together.
    pub fn branches(&self) -> &[Branch] {
        &self.branches
    }

    /// The ids of the branches of periodic orbits among them.
    pub fn cycle_branch_ids(&self) -> &[usize] {
        &self.cycle_ids
    }

    /// The branch being traced now, if any: a front end drawing the diagram
    /// as it grows plots its newest point after each step.
    pub fn current_branch(&self) -> Option<&Branch> {
        self.current.as_ref().map(|c| c.engine.branch())
    }

    /// Whether the branch being traced is one of periodic orbits.
    pub fn current_is_cycle(&self) -> bool {
        self.current.as_ref().is_some_and(|c| c.cycle)
    }

    pub fn status(&self) -> DiagramStatus {
        self.status
    }

    /// Why it stopped, in words.
    pub fn detail(&self) -> &str {
        &self.detail
    }

    /// Points on the finished equilibrium branches.
    pub fn total_points(&self) -> usize {
        self.total_points
    }

    /// Points on the finished cycle branches.
    pub fn cycle_points(&self) -> usize {
        self.cycle_points
    }

    /// Branches waiting to be traced (two per branch point switched at,
    /// one per direction; one per Hopf point).
    pub fn queued(&self) -> usize {
        self.queue.len()
    }

    pub fn deepest_reached(&self) -> usize {
        self.deepest
    }

    pub fn duplicates_skipped(&self) -> usize {
        self.duplicates_skipped
    }

    /// Branches not started because their start lay on a curve already
    /// traced (reached from another branch point).
    pub fn retraced_skipped(&self) -> usize {
        self.retraced_skipped
    }

    pub fn switch_failures(&self) -> &[String] {
        &self.switch_failures
    }

    /// Hopf points where no cycle branch could be started, with the reason.
    pub fn cycle_failures(&self) -> &[String] {
        &self.cycle_failures
    }

    /// Located zeros the systems declined, with their reasons.
    pub fn declined(&self) -> Vec<Declined> {
        self.declined.borrow().clone()
    }

    /// The finished branches, owned (the diagram is consumed).
    pub fn into_branches(self) -> Vec<Branch> {
        self.branches
    }

    /// The equilibrium budget that stops another equilibrium branch, if one
    /// does.
    fn equilibrium_budget(&self) -> Option<(DiagramStatus, String)> {
        if let Some(max) = self.dopts.max_branches
            && self.equilibrium_branches >= max
        {
            return Some((DiagramStatus::BranchBudget, format!("the branch budget of {max} was reached")));
        }
        if let Some(max) = self.dopts.max_total_points
            && self.total_points >= max
        {
            return Some((DiagramStatus::PointBudget, format!("the point budget of {max} was reached")));
        }
        None
    }

    /// Starts the first task that can run (a direction that will not start
    /// is normal: at a fold, or where the other branch exists on one side
    /// only), or sets the final status. Equilibrium tasks an equilibrium
    /// budget stops stay queued; cycle tasks run on their own budgets.
    fn start_next_task(&mut self) {
        loop {
            let open = self.equilibrium_budget().is_none();
            let Some(i) = self.queue.iter().position(|t| open || t.tangent.is_some()) else { break };
            let task = self.queue.remove(i).unwrap();
            let cycle = task.tangent.is_some();
            if let Some(heading) = &task.heading
                && self.dopts.skip_retraced
                && self.already_traced(heading, task.origin)
            {
                self.retraced_skipped += 1;
                continue;
            }
            if cycle
                && let Some(max) = self.dopts.max_cycle_points
                && self.cycle_points >= max
            {
                self.cycle_cut = true;
                continue;
            }
            // Ids in the order traced (no branch is current while a task starts).
            let mut branch = Branch::new(self.branches.len());
            branch.parent_id = task.parent;
            branch.origin_bifurcation_id = task.origin;
            let mut options = self.options.clone();
            if cycle {
                options.max_points = self.dopts.cycle_max_points_per_branch;
                if self.dopts.cycle_max_step > 0.0 {
                    options.max_step = self.dopts.cycle_max_step;
                }
            }
            let mut engine = ContinuationEngine::with_branch(task.system.clone(), options, branch);
            engine.set_next_bifurcation_id(self.next_bifurcation_id);
            let sink = Rc::clone(&self.declined);
            engine.on_declined(move |d| sink.borrow_mut().push(d.clone()));
            let started = match &task.tangent {
                Some(tau) => engine.initialise_with_tangent(&task.x0, tau),
                None => engine.initialise(&task.x0, task.direction),
            };
            if let Err(e) = started {
                if cycle {
                    self.cycle_failures.push(format!("the cycle branch from the Hopf point on branch {} would not start: {e}", task.parent.unwrap_or(0)));
                } else if task.parent.is_none() {
                    // Kept for the Failed detail, should no root start.
                    self.root_failure = Some(e.detail.clone());
                }
                continue;
            }
            self.deepest = self.deepest.max(task.depth);
            self.current = Some(Current { engine, depth: task.depth, cycle });
            return;
        }
        let (status, detail) = if let Some(stop) = self.equilibrium_budget().filter(|_| !self.queue.is_empty() || self.point_cut) {
            // Equilibria left waiting (or one cut short) by an equilibrium budget.
            stop
        } else if self.branches.is_empty() {
            let why = self.root_failure.as_ref().map(|f| format!(": {f}")).unwrap_or_default();
            (DiagramStatus::Failed, format!("the starting point could not be continued in either direction{why}"))
        } else if self.depth_cut {
            (DiagramStatus::DepthReached, format!("every branch was followed to the depth limit of {}", self.dopts.max_depth))
        } else if self.cycle_cut {
            (DiagramStatus::CycleBudget, "the equilibria are closed, but a cycle budget left a Hopf point unfollowed or a cycle branch cut short".to_owned())
        } else {
            (DiagramStatus::Complete, "the diagram is closed: nothing further emanates from it".to_owned())
        };
        self.status = status;
        self.detail = detail;
    }

    /// The branch is done: file it, and queue what emanates from it (nothing
    /// from a cycle branch, a leaf).
    fn finish_current_branch(&mut self) {
        let Some(current) = self.current.take() else { return };
        self.next_bifurcation_id = current.engine.next_bifurcation_id();
        let mut branch = current.engine.into_branch();
        // Cut short by the diagram (a point budget, or the caller), not ended
        // by the continuation: say so rather than leave it "running".
        if branch.termination == TerminationReason::Running {
            branch.termination = TerminationReason::UserAborted;
            branch.termination_detail = "cut short by the diagram: a point budget, or the caller stopping it".to_owned();
        }
        let p = self.problem;
        branch.state_names = (0..p.state_dim()).map(|i| p.state_name(i)).collect();
        branch.parameter_names = (0..p.parameter_count()).map(|k| p.parameter_name(k)).collect();
        if current.cycle {
            self.cycle_points += branch.points.len();
            self.cycle_ids.push(branch.id);
        } else {
            self.equilibrium_branches += 1;
            self.total_points += branch.points.len();
            self.harvest(&branch, current.depth);
        }
        self.branches.push(branch);
    }

    /// Whether the diagram grows a branch from a bifurcation of `kind`.
    fn followed(&self, kind: BifurcationKind) -> bool {
        kind == BifurcationKind::BranchPoint || (self.dopts.follow_cycles && kind == BifurcationKind::Hopf)
    }

    /// Switch at every branch point on `branch` not already explored, and
    /// queue the other branch both ways, one level deeper; with cycles on,
    /// queue the cycle branch from every Hopf point not already grown from.
    fn harvest(&mut self, branch: &Branch, depth: usize) {
        let points: Vec<_> = branch.bifurcations.iter().filter(|b| self.followed(b.kind) && !b.point.raw_x.is_empty()).collect();
        if depth >= self.dopts.max_depth {
            // Noted only where there was something NEW to follow: a branch
            // point already explored (the transcritical's children find the
            // origin again) leaves the diagram closed, not cut short. Delphi
            // counted any branch point here.
            if points.iter().any(|i| !self.already_visited(&i.point.raw_x)) {
                self.depth_cut = true;
            }
            return;
        }
        let step = if self.dopts.switch_step > 0.0 { self.dopts.switch_step } else { self.options.initial_step };
        let system: Rc<dyn DefiningSystem + 'a> = self.curve.clone();
        let active = self.curve.active_parameter();
        for info in points {
            // The switch works from the raw point and the tangent the branch
            // arrived on; the engine records both on located bifurcations.
            if info.kind == BifurcationKind::BranchPoint && info.point.tangent.is_empty() {
                continue;
            }
            if self.already_visited(&info.point.raw_x) {
                self.duplicates_skipped += 1;
                continue;
            }
            self.visited.push(info.point.raw_x.clone());
            if info.kind == BifurcationKind::Hopf {
                if self.dopts.max_cycle_branches.is_some_and(|max| self.cycles_queued >= max) {
                    self.cycle_cut = true;
                    continue;
                }
                match start_cycle_branch_at_hopf(self.problem, &info.point, active, self.dopts.cycle_intervals, self.dopts.cycle_coll_points) {
                    Ok((curve, x0, tau)) => {
                        let cycles: Rc<dyn DefiningSystem + 'a> = Rc::new(curve);
                        self.queue.push_back(Task { x0, direction: 1, tangent: Some(tau), heading: None, parent: Some(branch.id), origin: Some(info.id), depth: depth + 1, system: cycles });
                        self.cycles_queued += 1;
                    }
                    Err(e) => self.cycle_failures.push(format!("the Hopf point on branch {} at {:.10}: {e}", branch.id, info.point.lambda[active])),
                }
                continue;
            }
            let start = match BranchSwitcher::new(&*self.curve, &self.options).switch_from(&info.point.raw_x, &info.point.tangent, step) {
                Ok(x) => x,
                Err(e) => {
                    self.switch_failures.push(format!("the branch point on branch {} at {:.10}: {e}", branch.id, info.point.lambda[active]));
                    continue;
                }
            };
            let heading = match (unit(start.iter().zip(&info.point.raw_x).map(|(a, b)| a - b).collect()), unit(info.point.tangent.clone())) {
                (Some(along), Some(parent)) => Some(Heading { at: info.point.raw_x.clone(), along, parent }),
                _ => None,
            };
            for direction in [1, -1] {
                self.queue.push_back(Task {
                    x0: start.clone(),
                    direction,
                    tangent: None,
                    heading: heading.clone(),
                    parent: Some(branch.id),
                    origin: Some(info.id),
                    depth: depth + 1,
                    system: system.clone(),
                });
            }
        }
    }

    /// Whether a traced equilibrium branch has located the branch point a
    /// branch is about to leave, arriving along the curve that branch would
    /// trace: a branch point there (within a tenth of the switch step) whose
    /// tangent is closer to `heading.along` than to the parent's tangent.
    /// Not its sibling (the other direction from the same branch point,
    /// `origin`), which passes back through B along that same curve.
    fn already_traced(&self, heading: &Heading, origin: Option<usize>) -> bool {
        let step = if self.dopts.switch_step > 0.0 { self.dopts.switch_step } else { self.options.initial_step };
        let near = 0.1 * step;
        self.branches
            .iter()
            .filter(|b| !self.cycle_ids.contains(&b.id) && b.origin_bifurcation_id != origin)
            .flat_map(|b| b.bifurcations.iter())
            .filter(|i| i.kind == BifurcationKind::BranchPoint && i.point.raw_x.len() == heading.at.len())
            .filter(|i| i.point.raw_x.iter().zip(&heading.at).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt() <= near)
            .filter_map(|i| unit(i.point.tangent.clone()))
            .any(|t| dot(&t, &heading.along).abs() > dot(&t, &heading.parent).abs())
    }

    /// Componentwise and RELATIVE: the state and the parameter are in
    /// different units.
    fn already_visited(&self, x: &[f64]) -> bool {
        let tol = self.dopts.duplicate_tolerance;
        self.visited.iter().any(|v| v.len() == x.len() && v.iter().zip(x).all(|(a, b)| (a - b).abs() <= tol * a.abs().max(b.abs()).max(1.0)))
    }
}
