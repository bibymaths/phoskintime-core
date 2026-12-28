//! Automatic bifurcation diagrams (specification section 8, Stage 6; M8),
//! ported check by check from the Delphi `Bifurcata.Tests.Diagram`.
//!
//! The transcritical is the right first test because its ENTIRE diagram is
//! known: du/dt = lambda u - u^2 has exactly two branches of equilibria,
//! u = 0 and u = lambda, crossing at the origin and nowhere else. A diagram
//! started on u = 0 must contain FOUR branches (two directions along each)
//! and then CLOSE: fewer means the switch failed, more means a branch was
//! traced twice (duplicate detection failed), and not closing means only a
//! budget stopped it. Duplicate detection is asserted by BREAKING it: with a
//! zero tolerance the same diagram must grow MORE branches, or a detector
//! that never fires would pass.

use pkt_bif::continuation::ContinuationOptions;
use pkt_bif::diagram::{Diagram, DiagramOptions, DiagramStatus};
use pkt_bif::matrix::Matrix;
use pkt_bif::problem::BifurcationProblem;
use pkt_bif::run::{DiagramRun, EXIT_BOUND, EXIT_OK};
use pkt_bif::test_problems::{Brusselator, TranscriticalProblem};
use pkt_bif::types::{BifurcationKind, Branch, TerminationReason};

/// du/dt = lambda u - u^3: branches u = 0 and lambda = u^2 (Delphi's
/// `TPitchforkProblem2`). c11 = c22 = 0 at its branch point.
struct Pitchfork;

impl BifurcationProblem for Pitchfork {
    fn state_dim(&self) -> usize {
        1
    }
    fn parameter_count(&self) -> usize {
        1
    }
    fn residual(&self, u: &[f64], l: &[f64], r: &mut [f64]) {
        r[0] = l[0] * u[0] - u[0].powi(3);
    }
    fn jacobian(&self, u: &[f64], l: &[f64], j: &mut Matrix) {
        *j = Matrix::from_row_major(1, 1, &[l[0] - 3.0 * u[0] * u[0]]);
    }
}

fn options() -> ContinuationOptions {
    ContinuationOptions { parameter_min: -1.0, parameter_max: 1.0, max_points: 400, ..ContinuationOptions::default() }
}

/// A diagram started at u = 0, lambda = -0.5, run to the end.
fn diagram<'a>(problem: &'a dyn BifurcationProblem, dopts: DiagramOptions) -> Diagram<'a> {
    let mut d = Diagram::new(problem, &[-0.5], 0, &[0.0], options(), dopts).unwrap();
    d.run();
    d
}

/// The worst |residual of the closed form| over every child branch's points,
/// except a point within 1e-5 of a branch point located on its branch: ON a
/// crossing the residual is quadratic, so a step that lands there (accepted
/// through the engine's branch-point rule) satisfies the equations to
/// tolerance while lying up to about that distance off either curve.
fn worst_on_children(branches: &[Branch], f: impl Fn(f64, f64) -> f64) -> f64 {
    branches
        .iter()
        .filter(|b| b.parent_id.is_some())
        .flat_map(|b| {
            let crossings: Vec<(f64, f64)> = b.bifurcations.iter().filter(|i| i.kind == BifurcationKind::BranchPoint).map(|i| (i.point.u[0], i.point.lambda[0])).collect();
            b.points.iter().filter(move |p| !crossings.iter().any(|&(u, l)| (p.u[0] - u).abs().max((p.lambda[0] - l).abs()) < 1e-5))
        })
        .map(|p| f(p.u[0], p.lambda[0]).abs())
        .fold(0.0, f64::max)
}

#[test]
fn the_transcritical_whose_whole_tree_is_known() {
    let d = diagram(&TranscriticalProblem, DiagramOptions::default());
    assert_eq!(d.status(), DiagramStatus::Complete, "the diagram CLOSES rather than running out of budget ({})", d.detail());
    let bs = d.branches();
    assert_eq!(bs.len(), 4, "exactly four branches: two directions along u = 0 and two along u = lambda");
    assert_eq!(bs.iter().filter(|b| b.parent_id.is_none()).count(), 2, "two are roots");
    assert_eq!(bs.iter().filter(|b| b.parent_id.is_some()).count(), 2, "and two are children of a branch point");
    // The children lie ON u = lambda: the whole content of the switch having
    // worked, checked against the closed form, not against the parent.
    let worst = worst_on_children(bs, |u, l| u - l);
    assert!(worst < 1e-8, "every point of both children satisfies u = lambda to {worst:.2e}");
    assert!(d.duplicates_skipped() > 0, "the branch point at the origin is rediscovered from a child and skipped ({} skipped)", d.duplicates_skipped());
    assert_eq!(d.deepest_reached(), 1);
}

#[test]
fn duplicate_detection_is_load_bearing() {
    // With the tolerance at zero nothing is ever recognised as visited: the
    // origin is switched at again from each child, and from their children,
    // until the depth limit stops it. If this came out at four as well, the
    // detector would not be what produced four above. The check for curves
    // already traced (M8 step 5) also stops it (a switch at the rediscovered
    // origin starts on the trivial branch, traced), so it is off here.
    let broken = DiagramOptions { duplicate_tolerance: 0.0, skip_retraced: false, ..DiagramOptions::default() };
    let d = diagram(&TranscriticalProblem, broken);
    assert!(d.branches().len() > 4, "with the tolerance at zero the diagram grows to {} branches instead of 4", d.branches().len());
    assert_eq!(d.duplicates_skipped(), 0, "and nothing is skipped");
    assert_eq!(d.status(), DiagramStatus::DepthReached, "and only the depth limit stops it ({})", d.detail());
    // Either check alone closes this diagram.
    let points_only = diagram(&TranscriticalProblem, DiagramOptions { skip_retraced: false, ..DiagramOptions::default() });
    assert_eq!((points_only.branches().len(), points_only.status()), (4, DiagramStatus::Complete));
    let curves_only = diagram(&TranscriticalProblem, DiagramOptions { duplicate_tolerance: 0.0, ..DiagramOptions::default() });
    assert_eq!((curves_only.branches().len(), curves_only.status()), (4, DiagramStatus::Complete), "{}", curves_only.detail());
    assert!(curves_only.retraced_skipped() > 0 && curves_only.duplicates_skipped() == 0);
}

#[test]
fn the_pitchfork_where_c11_and_c22_vanish() {
    let d = diagram(&Pitchfork, DiagramOptions::default());
    let bs = d.branches();
    assert!(bs.len() >= 3, "the diagram finds the parabola off the trivial branch ({} branches)", bs.len());
    let worst = worst_on_children(bs, |u, l| l - u * u);
    assert!(worst < 1e-8, "every child point satisfies lambda = u^2 to {worst:.2e}");
    assert_eq!(d.status(), DiagramStatus::Complete, "{}", d.detail());
}

#[test]
fn the_tree_links_resolve() {
    // Branch and bifurcation ids are unique across the diagram, and every
    // child's parent exists and holds the bifurcation it came from (the
    // engine numbers bifurcations per engine; the diagram continues the
    // count from one to the next).
    let d = diagram(&TranscriticalProblem, DiagramOptions::default());
    let bs = d.branches();
    let ids: Vec<usize> = bs.iter().map(|b| b.id).collect();
    assert_eq!(ids, (0..bs.len()).collect::<Vec<_>>(), "branch ids are 0, 1, 2, ... in the order traced");
    let mut bif_ids: Vec<usize> = bs.iter().flat_map(|b| b.bifurcations.iter().map(|i| i.id)).collect();
    let count = bif_ids.len();
    bif_ids.sort();
    bif_ids.dedup();
    assert_eq!(bif_ids.len(), count, "bifurcation ids are unique across the diagram");
    for b in bs.iter().filter(|b| b.parent_id.is_some()) {
        let parent = &bs[b.parent_id.unwrap()];
        let origin = parent.bifurcations.iter().find(|i| Some(i.id) == b.origin_bifurcation_id).expect("the origin bifurcation is on the parent");
        assert_eq!(origin.kind, BifurcationKind::BranchPoint);
        assert_eq!(origin.branch_id, parent.id);
    }
}

#[test]
fn stepping_gives_the_same_tree_as_running() {
    // Interruptibility must not change the result: step by step, looking at
    // the branch being traced after each step as a front end drawing it
    // would, the same tree as run().
    let run = diagram(&TranscriticalProblem, DiagramOptions::default());
    let problem = TranscriticalProblem;
    let mut stepped = Diagram::new(&problem, &[-0.5], 0, &[0.0], options(), DiagramOptions::default()).unwrap();
    let (mut steps, mut seen) = (0, 0);
    while stepped.step() == DiagramStatus::Running {
        steps += 1;
        if let Some(b) = stepped.current_branch() {
            seen = seen.max(b.points.len());
        }
    }
    assert!(steps > 10 && seen > 1, "it advanced a step at a time ({steps} steps, a branch seen growing to {seen} points)");
    assert_eq!(stepped.status(), run.status());
    assert_eq!(stepped.branches().len(), run.branches().len());
    for (a, b) in stepped.branches().iter().zip(run.branches()) {
        assert_eq!(a.points.len(), b.points.len());
        assert_eq!((a.parent_id, a.origin_bifurcation_id), (b.parent_id, b.origin_bifurcation_id));
        assert!(a.points.iter().zip(&b.points).all(|(p, q)| p.u == q.u && p.lambda == q.lambda), "branch {}: the same points", a.id);
    }
}

#[test]
fn the_depth_limit_is_exact() {
    // Depth 0 is the roots only, and says it stopped at the limit (there was
    // a branch point to follow); depth 1 is the transcritical's whole tree.
    let d = diagram(&TranscriticalProblem, DiagramOptions { max_depth: 0, ..DiagramOptions::default() });
    assert_eq!(d.branches().len(), 2, "depth 0 gives the root branches only");
    assert_eq!(d.status(), DiagramStatus::DepthReached, "and reports the depth limit, not a closed diagram ({})", d.detail());
    let d = diagram(&TranscriticalProblem, DiagramOptions { max_depth: 1, ..DiagramOptions::default() });
    assert_eq!((d.branches().len(), d.status()), (4, DiagramStatus::Complete), "depth 1 reaches the children, and the diagram closes");
}

/// Every branch of `a` equals the same branch of `b` point for point, over
/// `a`'s points (a branch cut short is a prefix of the whole one).
fn is_prefix_of(a: &[Branch], b: &[Branch]) {
    assert!(a.len() <= b.len());
    for (x, y) in a.iter().zip(b) {
        assert!(x.points.len() <= y.points.len(), "branch {}: {} points against {}", x.id, x.points.len(), y.points.len());
        assert_eq!((x.parent_id, x.origin_bifurcation_id), (y.parent_id, y.origin_bifurcation_id));
        assert!(x.points.iter().zip(&y.points).all(|(p, q)| p.u == q.u && p.lambda == q.lambda), "branch {}: the same points as far as it went", x.id);
    }
}

#[test]
fn the_branch_budget_is_enforced() {
    // Delphi's suite 4: a budget of 3 stops the transcritical's tree of four
    // and says so. Ours is exact (Delphi checked "at most 3").
    let whole = diagram(&TranscriticalProblem, DiagramOptions::default());
    let d = diagram(&TranscriticalProblem, DiagramOptions { max_branches: Some(3), ..DiagramOptions::default() });
    assert_eq!(d.status(), DiagramStatus::BranchBudget, "a branch budget of 3 stops the run and says so ({})", d.detail());
    assert!(d.status().is_partial());
    assert_eq!(d.branches().len(), 3, "and it is honoured exactly");
    assert_eq!(d.queued(), 1, "the fourth branch is left waiting");
    is_prefix_of(d.branches(), whole.branches());
    assert_eq!(d.branches()[2].points.len(), whole.branches()[2].points.len(), "the last branch allowed runs to its own end");
    // A budget the tree fits in is not reported as reached.
    let d = diagram(&TranscriticalProblem, DiagramOptions { max_branches: Some(4), ..DiagramOptions::default() });
    assert_eq!((d.branches().len(), d.status()), (4, DiagramStatus::Complete), "{}", d.detail());
    // Zero is none at all: not a failure to start.
    let d = diagram(&TranscriticalProblem, DiagramOptions { max_branches: Some(0), ..DiagramOptions::default() });
    assert_eq!((d.branches().len(), d.status()), (0, DiagramStatus::BranchBudget), "{}", d.detail());
}

#[test]
fn the_point_budget_is_exact() {
    // The diagram never holds more points than the budget: the branch that
    // reaches it is cut there, kept, and is the start of the whole branch.
    let whole = diagram(&TranscriticalProblem, DiagramOptions::default());
    let first = whole.branches()[0].points.len();
    let all = whole.total_points();
    assert_eq!(all, whole.branches().iter().map(|b| b.points.len()).sum::<usize>());
    assert!(first > 10 && all > first + 10, "{first} points on the first branch, {all} in all");
    for budget in [1, 5, first, first + 1, first + 7, all - 1] {
        let d = diagram(&TranscriticalProblem, DiagramOptions { max_total_points: Some(budget), ..DiagramOptions::default() });
        assert_eq!(d.status(), DiagramStatus::PointBudget, "a budget of {budget}: {}", d.detail());
        let held: usize = d.branches().iter().map(|b| b.points.len()).sum();
        assert_eq!(held, budget, "a budget of {budget} points holds exactly that many");
        assert_eq!(d.total_points(), held);
        // The branch the budget cut is marked so; one that ended exactly at
        // the budget (the first branch's own length) keeps its own reason.
        let (last, same) = (d.branches().last().unwrap(), &whole.branches()[d.branches().len() - 1]);
        let expected = if last.points.len() < same.points.len() { TerminationReason::UserAborted } else { same.termination };
        assert_eq!(last.termination, expected, "a budget of {budget}: the last branch's termination");
        is_prefix_of(d.branches(), whole.branches());
    }
    // A budget the diagram fits in, with a point to spare.
    let d = diagram(&TranscriticalProblem, DiagramOptions { max_total_points: Some(all + 1), ..DiagramOptions::default() });
    assert_eq!((d.status(), d.total_points()), (DiagramStatus::Complete, all), "{}", d.detail());
    let d = diagram(&TranscriticalProblem, DiagramOptions { max_total_points: Some(0), ..DiagramOptions::default() });
    assert_eq!((d.branches().len(), d.status()), (0, DiagramStatus::PointBudget), "{}", d.detail());
}

#[test]
fn no_budget_at_all() {
    // None is no limit: with duplicate detection off only the depth stops
    // it, at the same tree as Delphi's generous defaults give.
    let broken = DiagramOptions { duplicate_tolerance: 0.0, skip_retraced: false, ..DiagramOptions::default() };
    let d = diagram(&TranscriticalProblem, DiagramOptions { max_branches: None, max_total_points: None, ..broken.clone() });
    let defaults = diagram(&TranscriticalProblem, broken);
    assert_eq!(d.status(), DiagramStatus::DepthReached, "{}", d.detail());
    assert_eq!(d.branches().len(), defaults.branches().len());
    assert_eq!(d.deepest_reached(), 3);
}

#[test]
fn interrupting_keeps_the_branch_being_traced() {
    // A caller with a time limit steps, looks at its clock and interrupts:
    // the branch being traced is kept as far as it got, nothing more starts.
    let whole = diagram(&TranscriticalProblem, DiagramOptions::default());
    let problem = TranscriticalProblem;
    let mut d = Diagram::new(&problem, &[-0.5], 0, &[0.0], options(), DiagramOptions::default()).unwrap();
    let target = whole.branches()[0].points.len() + 6;
    while d.branches().is_empty() || d.current_branch().map_or(0, |b| b.points.len()) < 6 {
        assert_eq!(d.step(), DiagramStatus::Running);
    }
    let seen = d.current_branch().unwrap().points.len();
    d.interrupt();
    assert_eq!(d.status(), DiagramStatus::Interrupted);
    assert!(d.status().is_partial());
    assert!(d.current_branch().is_none());
    assert_eq!(d.branches().len(), 2, "the finished root and the one being traced");
    assert_eq!(d.branches()[1].points.len(), seen, "kept as far as it got");
    assert_eq!(d.branches()[1].termination, TerminationReason::UserAborted, "and marked as cut short, not left running");
    assert_eq!(d.branches()[0].termination, whole.branches()[0].termination);
    assert_eq!(d.total_points(), target);
    is_prefix_of(d.branches(), whole.branches());
    assert_eq!(d.step(), DiagramStatus::Interrupted, "and stepping does nothing more");
    assert_eq!(d.branches().len(), 2);
    // Interrupting a diagram that has stopped leaves its status alone.
    let mut done = diagram(&TranscriticalProblem, DiagramOptions::default());
    done.interrupt();
    assert_eq!(done.status(), DiagramStatus::Complete);
    assert_eq!(done.branches().len(), 4);
}

// ---- Cycles grown from Hopf points (Delphi's suites 5-7) ----
//
// The Brusselator is the right case: its Hopf point is at B = 1 + A^2
// exactly, its determinant A^2 > 0 everywhere means no fold and no branch
// point, the period at the Hopf is 2 pi / A, and l1 = -1/2 (supercritical:
// the cycles exist for B ABOVE the Hopf). So the whole diagram is one
// equilibrium curve (two roots) and one cycle branch, all known in advance.

fn brusselator_options() -> ContinuationOptions {
    ContinuationOptions { parameter_min: 1.0, parameter_max: 3.5, max_points: 300, ..ContinuationOptions::default() }
}

fn with_cycles() -> DiagramOptions {
    DiagramOptions { max_depth: 2, follow_cycles: true, cycle_max_points_per_branch: 40, ..DiagramOptions::default() }
}

fn brusselator_diagram(dopts: DiagramOptions) -> Diagram<'static> {
    static PROBLEM: Brusselator = Brusselator;
    let mut d = Diagram::new(&PROBLEM, &[1.0, 1.5], 1, &Brusselator::equilibrium(1.0, 1.5), brusselator_options(), dopts).unwrap();
    d.run();
    d
}

/// The Brusselator's vector field at A = 1.
fn brusselator_field(b: f64, x: [f64; 2]) -> [f64; 2] {
    [1.0 - (b + 1.0) * x[0] + x[0] * x[0] * x[1], b * x[0] - x[0] * x[0] * x[1]]
}

/// Integrates from `x0` for time `t` by classical RK4; returns the end and
/// the largest distance from `x0` on the way.
fn integrate(b: f64, x0: [f64; 2], t: f64, steps: usize) -> ([f64; 2], f64) {
    let h = t / steps as f64;
    let (mut x, mut far) = (x0, 0.0f64);
    let add = |x: [f64; 2], k: [f64; 2], s: f64| [x[0] + s * k[0], x[1] + s * k[1]];
    for _ in 0..steps {
        let k1 = brusselator_field(b, x);
        let k2 = brusselator_field(b, add(x, k1, h / 2.0));
        let k3 = brusselator_field(b, add(x, k2, h / 2.0));
        let k4 = brusselator_field(b, add(x, k3, h));
        x = [x[0] + h / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]), x[1] + h / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])];
        far = far.max(((x[0] - x0[0]).powi(2) + (x[1] - x0[1]).powi(2)).sqrt());
    }
    (x, far)
}

#[test]
fn the_cycle_branch_a_hopf_point_spawns() {
    let d = brusselator_diagram(with_cycles());
    assert_eq!(d.status(), DiagramStatus::Complete, "{}", d.detail());
    assert!(d.cycle_failures().is_empty(), "{:?}", d.cycle_failures());
    assert_eq!(d.cycle_branch_ids().len(), 1, "exactly one branch of periodic orbits is grown");
    let bs = d.branches();
    assert_eq!(bs.len(), 3, "two equilibrium roots and the cycle branch");
    let cyc = &bs[d.cycle_branch_ids()[0]];
    // It hangs off the equilibrium branch that carried the Hopf point, and
    // records the Hopf point it came from.
    let parent = &bs[cyc.parent_id.expect("the cycle branch has a parent")];
    let hopf = parent.bifurcations.iter().find(|i| Some(i.id) == cyc.origin_bifurcation_id).expect("its origin is on the parent");
    assert_eq!(hopf.kind, BifurcationKind::Hopf);
    assert!((hopf.point.lambda[1] - Brusselator::hopf_b(1.0)).abs() < 1e-6, "the Hopf point at B = 2: {}", hopf.point.lambda[1]);
    // Started AT the Hopf point: the period there is 2 pi / omega, omega = A
    // = 1, to the accuracy of the located Hopf point (Delphi, starting off
    // it, checked 1e-3).
    let first = &cyc.points[0];
    assert!((first.period - 2.0 * std::f64::consts::PI).abs() < 1e-8, "the first orbit's period {:.12} against 2 pi", first.period);
    assert_eq!(cyc.points.len(), 40, "the cycle branch's own point cap");
    // Supercritical: every orbit lies above the Hopf point, and the branch
    // moves away from it.
    assert!(cyc.points.iter().all(|p| p.lambda[1] > 2.0 - 1e-8), "every orbit at B >= 2");
    assert!(cyc.points.last().unwrap().lambda[1] > 2.05, "the branch runs out to B = {}", cyc.points.last().unwrap().lambda[1]);
    // Independently of the collocation: each orbit integrated by RK4 over its
    // period comes back to where it started, and is not a point.
    for p in cyc.points.iter().skip(5).step_by(7) {
        let (end, far) = integrate(p.lambda[1], [p.u[0], p.u[1]], p.period, 4000);
        let miss = ((end[0] - p.u[0]).powi(2) + (end[1] - p.u[1]).powi(2)).sqrt();
        assert!(miss < 1e-6 * far.max(1.0) && far > 1e-3, "at B = {:.6}: the orbit closes to {miss:.2e} with an excursion of {far:.3e}", p.lambda[1]);
    }
}

#[test]
fn cycles_not_asked_for() {
    // Delphi's suite 6 ("asked for but not supplied") cannot happen here: the
    // diagram holds the problem. Not asked for: the same equilibria, no cycles.
    let with = brusselator_diagram(with_cycles());
    let without = brusselator_diagram(DiagramOptions { follow_cycles: false, ..with_cycles() });
    assert_eq!(without.status(), DiagramStatus::Complete, "{}", without.detail());
    assert!(without.cycle_branch_ids().is_empty());
    assert_eq!(without.branches().len(), 2);
    for (a, b) in without.branches().iter().zip(with.branches()) {
        assert_eq!(a.points.len(), b.points.len(), "the equilibria do not depend on the cycles");
    }
    // At the depth limit a Hopf point is something new left unfollowed.
    let d = brusselator_diagram(DiagramOptions { max_depth: 0, ..with_cycles() });
    assert!(d.cycle_branch_ids().is_empty());
    assert_eq!(d.status(), DiagramStatus::DepthReached, "{}", d.detail());
}

#[test]
fn cycles_are_budgeted_apart_from_equilibria() {
    let whole = brusselator_diagram(with_cycles());
    let eq = |d: &Diagram| d.branches().iter().filter(|b| !d.cycle_branch_ids().contains(&b.id)).map(|b| b.points.len()).collect::<Vec<_>>();
    // Delphi's suite 7: a cycle-branch budget of zero grows none and leaves
    // the equilibria alone, and the diagram says a cycle budget stopped it.
    let d = brusselator_diagram(DiagramOptions { max_cycle_branches: Some(0), ..with_cycles() });
    assert!(d.cycle_branch_ids().is_empty(), "a cycle-branch budget of zero suppresses them");
    assert_eq!(eq(&d), eq(&whole), "while the equilibrium branches are unaffected");
    assert_eq!(d.status(), DiagramStatus::CycleBudget, "{}", d.detail());
    assert!(d.status().is_partial());
    // The cycle point budget is exact, like the equilibria's.
    let cyc = &whole.branches()[whole.cycle_branch_ids()[0]];
    let d = brusselator_diagram(DiagramOptions { max_cycle_points: Some(10), ..with_cycles() });
    assert_eq!(d.status(), DiagramStatus::CycleBudget, "{}", d.detail());
    assert_eq!(d.cycle_points(), 10);
    let cut = &d.branches()[d.cycle_branch_ids()[0]];
    assert_eq!(cut.points.len(), 10);
    assert!(cut.points.iter().zip(&cyc.points).all(|(p, q)| p.u == q.u && p.period == q.period), "the start of the whole cycle branch");
    assert_eq!(eq(&d), eq(&whole));
    let d = brusselator_diagram(DiagramOptions { max_cycle_points: Some(0), ..with_cycles() });
    assert!(d.cycle_branch_ids().is_empty());
    assert_eq!(d.status(), DiagramStatus::CycleBudget, "{}", d.detail());
    // The equilibrium budgets count equilibria only: a point budget the
    // equilibria fit in, which the cycle branch alone would exceed, is not
    // reached.
    let eq_points = whole.total_points();
    assert_eq!(eq_points, eq(&whole).iter().sum::<usize>());
    let d = brusselator_diagram(DiagramOptions { max_total_points: Some(eq_points + 1), ..with_cycles() });
    assert_eq!(d.status(), DiagramStatus::Complete, "{}", d.detail());
    assert!(eq_points + 1 < eq_points + cyc.points.len());
    assert_eq!(d.cycle_points(), cyc.points.len());
}

#[test]
fn an_equilibrium_budget_leaves_queued_cycles_to_run() {
    // A branch budget of 1 stops the equilibria after the first root, which
    // carries the Hopf point: the cycle branch queued from it still runs, on
    // its own budget, and the status names the equilibrium budget.
    let whole = brusselator_diagram(with_cycles());
    assert!(whole.branches()[0].bifurcations.iter().any(|i| i.kind == BifurcationKind::Hopf), "the first root carries the Hopf point");
    let d = brusselator_diagram(DiagramOptions { max_branches: Some(1), ..with_cycles() });
    assert_eq!(d.status(), DiagramStatus::BranchBudget, "{}", d.detail());
    assert_eq!(d.cycle_branch_ids(), &[1]);
    assert_eq!(d.branches().len(), 2);
    assert_eq!(d.queued(), 1, "the second root waits");
    assert_eq!(d.branches()[1].parent_id, Some(0));
}

#[test]
fn ids_stay_unique_with_cycles() {
    let d = brusselator_diagram(with_cycles());
    let bs = d.branches();
    assert_eq!(bs.iter().map(|b| b.id).collect::<Vec<_>>(), (0..bs.len()).collect::<Vec<_>>());
    let mut ids: Vec<usize> = bs.iter().flat_map(|b| b.bifurcations.iter().map(|i| i.id)).collect();
    let n = ids.len();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), n);
}

/// The Brusselator (A = 1, B the parameter) with a decoupled transcritical
/// w' = (B - 2.5) w - w^2: the root branch w = 0 carries the Hopf point at
/// B = 2 and a branch point at B = 2.5; the child w = B - 2.5 carries its own
/// Hopf point at B = 2 (the w block's eigenvalue there, -(B - 2.5) = 0.5, is
/// real, so the imaginary pair is the Brusselator's alone). A cycle grown
/// from the child's Hopf point keeps w = B - 2.5 along every orbit: w is
/// decoupled and sits at its equilibrium.
struct BrusselatorWithExchange;

impl BifurcationProblem for BrusselatorWithExchange {
    fn state_dim(&self) -> usize {
        3
    }
    fn parameter_count(&self) -> usize {
        1
    }
    fn residual(&self, u: &[f64], l: &[f64], r: &mut [f64]) {
        let (x, y, w, b) = (u[0], u[1], u[2], l[0]);
        r[0] = 1.0 - (b + 1.0) * x + x * x * y;
        r[1] = b * x - x * x * y;
        r[2] = (b - 2.5) * w - w * w;
    }
    fn jacobian(&self, u: &[f64], l: &[f64], j: &mut Matrix) {
        let (x, y, w, b) = (u[0], u[1], u[2], l[0]);
        *j = Matrix::from_row_major(3, 3, &[-(b + 1.0) + 2.0 * x * y, x * x, 0.0, b - 2.0 * x * y, -x * x, 0.0, 0.0, 0.0, b - 2.5 - 2.0 * w]);
    }
}

fn exchange_diagram(dopts: DiagramOptions) -> Diagram<'static> {
    static PROBLEM: BrusselatorWithExchange = BrusselatorWithExchange;
    let mut d = Diagram::new(&PROBLEM, &[1.5], 0, &[1.0, 1.5, 0.0], brusselator_options(), dopts).unwrap();
    d.run();
    d
}

#[test]
fn cycles_from_hopf_points_on_child_branches() {
    let d = exchange_diagram(with_cycles());
    assert_eq!(d.status(), DiagramStatus::Complete, "{}", d.detail());
    let bs = d.branches();
    let ids = d.cycle_branch_ids();
    assert_eq!(ids.len(), 2, "one cycle branch from the root's Hopf point, one from the child's");
    assert_eq!(bs.len() - ids.len(), 4, "two roots, two children of the branch point at B = 2.5");
    let depth_of = |b: &Branch| {
        let (mut k, mut at) = (0, b.parent_id);
        while let Some(p) = at {
            at = bs[p].parent_id;
            k += 1;
        }
        k
    };
    let mut depths: Vec<usize> = ids.iter().map(|&i| depth_of(&bs[i])).collect();
    depths.sort();
    assert_eq!(depths, [1, 2], "a cycle branch is one level below the branch carrying its Hopf point");
    for &i in ids {
        let c = &bs[i];
        let w = if depth_of(c) == 1 { |_: f64| 0.0 } else { |b: f64| b - 2.5 };
        let worst = c.points.iter().map(|p| (p.u[2] - w(p.lambda[0])).abs()).fold(0.0, f64::max);
        assert!(worst < 1e-8, "cycle branch {i}: w on its closed form to {worst:.2e}");
        assert!((c.points[0].period - 2.0 * std::f64::consts::PI).abs() < 1e-8, "cycle branch {i} starts at period 2 pi: {}", c.points[0].period);
        assert!(c.points.iter().all(|p| p.lambda[0] > 2.0 - 1e-8));
    }
    // The children lie on w = B - 2.5.
    let worst = bs.iter().filter(|b| b.parent_id.is_some() && !ids.contains(&b.id)).flat_map(|b| b.points.iter()).map(|p| (p.u[2] - (p.lambda[0] - 2.5)).abs()).fold(0.0, f64::max);
    assert!(worst < 1e-8, "the children on w = B - 2.5 to {worst:.2e}");
}

#[test]
fn the_depth_limit_outranks_a_cycle_budget() {
    // Depth 1 with no cycles allowed: the root's Hopf point is refused by the
    // cycle budget, and the child's (new, at depth 1 = the limit) by the depth
    // limit. The depth limit is the one reported: what it cut is the larger
    // part of what is missing (whole equilibrium subtrees could be).
    let d = exchange_diagram(DiagramOptions { max_depth: 1, max_cycle_branches: Some(0), ..with_cycles() });
    assert!(d.cycle_branch_ids().is_empty());
    assert_eq!(d.branches().len(), 4);
    assert_eq!(d.status(), DiagramStatus::DepthReached, "{}", d.detail());
    // At depth 2 only the cycle budget is left to report.
    let d = exchange_diagram(DiagramOptions { max_depth: 2, max_cycle_branches: Some(0), ..with_cycles() });
    assert_eq!(d.status(), DiagramStatus::CycleBudget, "{}", d.detail());
}

// ---- DiagramRun: the diagram as a run, for the harness and the C API ----

fn transcritical_run(dopts: DiagramOptions) -> DiagramRun<'static> {
    static PROBLEM: TranscriticalProblem = TranscriticalProblem;
    DiagramRun {
        problem: &PROBLEM,
        model_name: "transcritical".to_owned(),
        model_source: "test".to_owned(),
        lambda0: vec![-0.5],
        active: 0,
        u0: vec![0.0],
        options: options(),
        diagram: dopts,
    }
}

#[test]
fn a_diagram_run_reports_how_it_stopped() {
    // Delphi's exit codes: closed or at the depth asked for is 0; a budget is
    // 1 (partial, not an error); the message names the status first.
    let r = transcritical_run(DiagramOptions::default()).run().unwrap();
    assert_eq!((r.branches.len(), r.meta.exit_code), (4, EXIT_OK));
    assert!(r.meta.message.starts_with("complete:"), "{}", r.meta.message);
    assert_eq!(r.meta.direction, 0);
    assert_eq!(r.branches[2].parent_id, Some(0), "the tree is in the branches");
    let r = transcritical_run(DiagramOptions { max_depth: 0, ..DiagramOptions::default() }).run().unwrap();
    assert_eq!(r.meta.exit_code, EXIT_OK, "the depth asked for is the question, not a budget: {}", r.meta.message);
    assert!(r.meta.message.starts_with("depthReached:"));
    let r = transcritical_run(DiagramOptions { max_branches: Some(3), ..DiagramOptions::default() }).run().unwrap();
    assert_eq!((r.branches.len(), r.meta.exit_code), (3, EXIT_BOUND));
    assert!(r.meta.message.starts_with("branchBudget:"), "{}", r.meta.message);
    // Detection is on even if the options say otherwise: a diagram without
    // it is a curve.
    let mut run = transcritical_run(DiagramOptions::default());
    run.options.detect_bifurcations = false;
    assert_eq!(run.run().unwrap().branches.len(), 4);
}

#[test]
fn a_diagram_run_stops_when_asked() {
    // The caller's stop (a clock, in the harness) is asked before every
    // step; the branch being traced is kept.
    let whole = transcritical_run(DiagramOptions::default()).run().unwrap();
    let mut asked = 0;
    let r = transcritical_run(DiagramOptions::default())
        .run_until(|d| {
            asked += 1;
            d.branches().len() == 1 && d.current_branch().is_some_and(|b| b.points.len() >= 4)
        })
        .unwrap();
    assert!(asked > 4);
    assert_eq!(r.meta.exit_code, EXIT_BOUND);
    assert!(r.meta.message.starts_with("interrupted:"), "{}", r.meta.message);
    assert_eq!(r.branches.len(), 2);
    assert_eq!(r.branches[1].points.len(), 4, "the branch being traced, as far as it got");
    assert_eq!(r.branches[0].points.len(), whole.branches[0].points.len());
}

/// du/dt = 1 + u^2 + lambda^2: no equilibrium anywhere.
struct NoEquilibrium;

impl BifurcationProblem for NoEquilibrium {
    fn state_dim(&self) -> usize {
        1
    }
    fn parameter_count(&self) -> usize {
        1
    }
    fn residual(&self, u: &[f64], l: &[f64], r: &mut [f64]) {
        r[0] = 1.0 + u[0] * u[0] + l[0] * l[0];
    }
    fn jacobian(&self, u: &[f64], _l: &[f64], j: &mut Matrix) {
        *j = Matrix::from_row_major(1, 1, &[2.0 * u[0]]);
    }
}

#[test]
fn a_diagram_that_cannot_start_is_an_error() {
    let problem = NoEquilibrium;
    let run = DiagramRun {
        problem: &problem,
        model_name: "none".to_owned(),
        model_source: "test".to_owned(),
        lambda0: vec![0.0],
        active: 0,
        u0: vec![0.0],
        options: options(),
        diagram: DiagramOptions::default(),
    };
    let r = run.run();
    let e = r.err().expect("no equilibrium, no diagram");
    assert!(e.detail.contains("would not start"), "{}", e.detail);
    // With the engine's reason: its initialise refuses a start it cannot
    // correct onto the curve (until the M8 follow-up it judged a start by
    // its tangent alone, and each root "started" at a point that is not an
    // equilibrium).
    assert!(e.detail.contains("could not be corrected onto the curve"), "{}", e.detail);
    let mut d = run.start().unwrap();
    assert_eq!(d.run(), DiagramStatus::Failed);
    assert!(d.branches().is_empty());
}

// ---- Independent checks (M8 step 5): every branch on a known curve ----

/// A curve of equilibria as a residual in (u, lambda) that vanishes on it.
type Curve<'c> = &'c dyn Fn(&[f64], f64) -> f64;

/// The curves of `point`'s (u, lambda) among `curves`, within `tol`.
fn on_curves(curves: &[Curve], u: &[f64], l: f64, tol: f64) -> Vec<usize> {
    (0..curves.len()).filter(|&k| curves[k](u, l).abs() < tol).collect()
}

/// For each equilibrium branch, the one curve every point lies on (a
/// branch point lies on two; any point that lies on none fails). A point
/// within 1e-5 of a branch point located on its branch is exempt: ON a
/// crossing the residual is a product of the two curves' factors, so a
/// converged point there can sit 1e-6 off either (PP2's branch 3).
fn assign_curves(d: &Diagram, curves: &[Curve], tol: f64) -> Vec<usize> {
    d.branches()
        .iter()
        .filter(|b| !d.cycle_branch_ids().contains(&b.id))
        .map(|b| {
            let mut common: Vec<usize> = (0..curves.len()).collect();
            let crossings: Vec<(&[f64], f64)> = b.bifurcations.iter().filter(|i| i.kind == BifurcationKind::BranchPoint).map(|i| (i.point.u.as_slice(), i.point.lambda[0])).collect();
            for p in &b.points {
                let gap = |&(u, l): &(&[f64], f64)| u.iter().zip(&p.u).map(|(a, b)| (a - b).abs()).fold((l - p.lambda[0]).abs(), f64::max);
                if crossings.iter().any(|c| gap(c) < 1e-5) {
                    continue;
                }
                let here = on_curves(curves, &p.u, p.lambda[0], tol);
                assert!(!here.is_empty(), "branch {}: the point at u = {:?}, lambda = {} lies on no known curve", b.id, p.u, p.lambda[0]);
                common.retain(|k| here.contains(k));
            }
            assert_eq!(common.len(), 1, "branch {}: on one curve throughout, not {common:?}", b.id);
            common[0]
        })
        .collect()
}

/// u' = (lambda - 0.2) u - u^2, v' = (lambda - 0.6) v - v^2: four curves of
/// equilibria, (0, 0), (lambda - 0.2, 0), (0, lambda - 0.6) and
/// (lambda - 0.2, lambda - 0.6), meeting pairwise at branch points at
/// lambda = 0.2 and 0.6. Three levels deep from (0, 0), and the last curve
/// is reached from BOTH children (at lambda = 0.6 on one, 0.2 on the
/// other): point detection cannot see that, so Delphi traced it twice.
struct TwoTranscriticals;

impl BifurcationProblem for TwoTranscriticals {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        1
    }
    fn residual(&self, u: &[f64], l: &[f64], r: &mut [f64]) {
        r[0] = (l[0] - 0.2) * u[0] - u[0] * u[0];
        r[1] = (l[0] - 0.6) * u[1] - u[1] * u[1];
    }
    fn jacobian(&self, u: &[f64], l: &[f64], j: &mut Matrix) {
        *j = Matrix::from_row_major(2, 2, &[l[0] - 0.2 - 2.0 * u[0], 0.0, 0.0, l[0] - 0.6 - 2.0 * u[1]]);
    }
}

#[test]
fn a_curve_reached_from_two_branch_points_is_traced_once() {
    let o = ContinuationOptions { parameter_min: -1.0, parameter_max: 1.5, max_points: 400, ..ContinuationOptions::default() };
    let mut d = Diagram::new(&TwoTranscriticals, &[-0.5], 0, &[0.0, 0.0], o, DiagramOptions::default()).unwrap();
    assert_eq!(d.run(), DiagramStatus::Complete, "{}", d.detail());
    let (a, b) = (0.2, 0.6);
    let trivial = |u: &[f64], _: f64| u[0].abs().max(u[1].abs());
    let first = |u: &[f64], l: f64| (u[0] - (l - a)).abs().max(u[1].abs());
    let second = |u: &[f64], l: f64| u[0].abs().max((u[1] - (l - b)).abs());
    let both = |u: &[f64], l: f64| (u[0] - (l - a)).abs().max((u[1] - (l - b)).abs());
    let curves: [Curve; 4] = [&trivial, &first, &second, &both];
    let assigned = assign_curves(&d, &curves, 1e-8);
    for k in 0..4 {
        assert_eq!(assigned.iter().filter(|&&c| c == k).count(), 2, "curve {k} traced both ways, once: {assigned:?}");
    }
    assert_eq!(d.branches().len(), 8);
    assert_eq!(d.retraced_skipped(), 2, "the second route onto (lambda - a, lambda - b), both directions, not taken");
    assert_eq!(d.deepest_reached(), 2);
    // Without the curve check (Delphi's diagram) the last curve is traced
    // once per route: 10 branches, two of them repeats.
    let o = ContinuationOptions { parameter_min: -1.0, parameter_max: 1.5, max_points: 400, ..ContinuationOptions::default() };
    let mut delphi = Diagram::new(&TwoTranscriticals, &[-0.5], 0, &[0.0, 0.0], o, DiagramOptions { skip_retraced: false, ..DiagramOptions::default() }).unwrap();
    assert_eq!(delphi.run(), DiagramStatus::Complete);
    assert_eq!((delphi.branches().len(), delphi.retraced_skipped()), (10, 0));
    // Every branch point at a closed-form place: lambda = a or b.
    for br in d.branches() {
        for i in br.bifurcations.iter().filter(|i| i.kind == BifurcationKind::BranchPoint) {
            let l = i.point.lambda[0];
            assert!((l - a).abs().min((l - b).abs()) < 1e-7, "branch {}: a branch point at {l}", br.id);
        }
    }
}

/// PP2 (AUTO's demo, `tests/pp2.rs`), hand-coded here so the check needs no
/// Antimony adapter: fish' = p2 f (1 - f) - f s - p1 (1 - exp(-p3 f)),
/// sharks' = -s + p4 f s, p = (p1, 3, 5, 3).
struct Pp2;

const P2: f64 = 3.0;
const P3: f64 = 5.0;
const P4: f64 = 3.0;

impl BifurcationProblem for Pp2 {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        1
    }
    fn residual(&self, u: &[f64], l: &[f64], r: &mut [f64]) {
        let (f, s, p1) = (u[0], u[1], l[0]);
        r[0] = P2 * f * (1.0 - f) - f * s - p1 * (1.0 - (-P3 * f).exp());
        r[1] = -s + P4 * f * s;
    }
    fn jacobian(&self, u: &[f64], l: &[f64], j: &mut Matrix) {
        let (f, s, p1) = (u[0], u[1], l[0]);
        *j = Matrix::from_row_major(2, 2, &[P2 * (1.0 - 2.0 * f) - s - p1 * P3 * (-P3 * f).exp(), -f, P4 * s, -1.0 + P4 * f]);
    }
}

/// p1 on the fish-only curve (sharks = 0) at fish f; its limit p2/p3 at
/// f = 0 (where the formula is 0/0, and a NaN would vanish silently into
/// `f64::max`).
fn fish_only_p1(f: f64) -> f64 {
    if f == 0.0 { P2 / P3 } else { -P2 * f * (1.0 - f) / (-P3 * f).exp_m1() }
}

/// Sharks on the coexistence curve (fish = 1/p4) at p1.
fn coexistence_sharks(p1: f64) -> f64 {
    let f = 1.0 / P4;
    P2 * (1.0 - f) + p1 * (-P3 * f).exp_m1() / f
}

#[test]
fn pp2_every_branch_and_bifurcation_on_its_closed_form() {
    // The closed forms, derived here rather than copied:
    // - trivial: fish = sharks = 0; BP where p2 = p1 p3 (0.6), the neutral
    //   saddle where the trace p2 - p1 p3 - 1 vanishes (0.4);
    // - fish-only: sharks = 0, p1 = fish_only_p1(f); its BP with the
    //   coexistence branch at f = 1/p4; its fold at the maximum of p1(f);
    // - coexistence: fish = 1/p4 (so J22 = 0), sharks from the fish
    //   equation; Hopf where J11 = p2 (1 - 2 f) - s - p1 p3 e^(-p3 f)
    //   vanishes, which is linear in p1; omega^2 = det = f p4 s = s.
    let e = (-P3 / P4).exp();
    let bp_cross = P2 / P3;
    let ns = (P2 - 1.0) / P3;
    let bp_coexist = fish_only_p1(1.0 / P4);
    let (mut lo, mut hi) = (0.3, 0.6);
    let slope = |f: f64| fish_only_p1(f + 1e-6) - fish_only_p1(f - 1e-6);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if slope(mid) > 0.0 { lo = mid } else { hi = mid }
    }
    let fold = fish_only_p1(0.5 * (lo + hi));
    // J11 = p2 (1 - 2/3) - s - p1 p3 e with s = p2 (2/3) - 3 p1 (1 - e):
    // 1 - 2 + 3 p1 (1 - e) - 5 p1 e = 0 (p2 = 3, p3 = 5).
    let hopf = 1.0 / (3.0 * (1.0 - e) - P3 * e);
    let omega = coexistence_sharks(hopf).sqrt();
    assert!((bp_coexist - 0.821904345374).abs() < 1e-11 && (fold - 0.832929322234).abs() < 1e-9 && (hopf - 0.671593847479).abs() < 1e-11);
    assert!((omega - 0.604782221942).abs() < 1e-11, "and they agree with tests/pp2.rs's constants");

    static PROBLEM: Pp2 = Pp2;
    let o = ContinuationOptions { parameter_min: 0.0, parameter_max: 1.0, initial_step: 0.01, max_step: 0.02, max_points: 600, ..ContinuationOptions::default() };
    let mut d = Diagram::new(&PROBLEM, &[0.0], 0, &[0.0, 0.0], o, DiagramOptions { follow_cycles: true, ..DiagramOptions::default() }).unwrap();
    assert_eq!(d.run(), DiagramStatus::Complete, "{}", d.detail());

    let trivial = |u: &[f64], _: f64| u[0].abs().max(u[1].abs());
    // Off the crossing with the trivial branch (fish ~ 0) the fish-only
    // residual in p1 is well conditioned; on it a point is on both curves.
    let fish_only = |u: &[f64], l: f64| {
        if u[0].abs() < 1e-5 && (l - bp_cross).abs() < 1e-5 { u[1].abs() } else { u[1].abs().max((l - fish_only_p1(u[0])).abs()) }
    };
    let coexistence = |u: &[f64], l: f64| (u[0] - 1.0 / P4).abs().max((u[1] - coexistence_sharks(l)).abs());
    let curves: [Curve; 3] = [&trivial, &fish_only, &coexistence];
    let assigned = assign_curves(&d, &curves, 1e-8);
    for k in 0..3 {
        assert_eq!(assigned.iter().filter(|&&c| c == k).count(), 2, "curve {k} traced both ways, once: {assigned:?}");
    }

    // Every bifurcation found, at its closed-form place and on its curve.
    let mut seen = Vec::new();
    for br in d.branches().iter().filter(|b| !d.cycle_branch_ids().contains(&b.id)) {
        let curve = assigned[br.id];
        for i in &br.bifurcations {
            let l = i.point.lambda[0];
            let expected = match (curve, i.kind) {
                (0, BifurcationKind::BranchPoint) | (1, BifurcationKind::BranchPoint) if (l - bp_cross).abs() < 1e-3 => bp_cross,
                (1, BifurcationKind::BranchPoint) | (2, BifurcationKind::BranchPoint) => bp_coexist,
                (0, BifurcationKind::NeutralSaddle) => ns,
                (1, BifurcationKind::Fold) => fold,
                (1, BifurcationKind::NeutralSaddle) => {
                    // The trace of the Jacobian vanishes there (sharks = 0:
                    // J11 + J22 = p2 (1 - 2 f) - p1 p3 e^(-p3 f) - 1 + p4 f).
                    let f = i.point.u[0];
                    let trace = P2 * (1.0 - 2.0 * f) - l * P3 * (-P3 * f).exp() - 1.0 + P4 * f;
                    assert!(trace.abs() < 1e-6, "branch {}: a neutral saddle at {l} where the trace is {trace:.2e}", br.id);
                    l
                }
                (2, BifurcationKind::Hopf) => {
                    let w = i.normal_form.get_or("omega", 0.0);
                    assert!((w - omega).abs() < 1e-7, "omega at the Hopf point {w} against {omega}");
                    hopf
                }
                other => panic!("branch {}: an unexpected {:?} at {l} on curve {}", br.id, other.1, other.0),
            };
            assert!((l - expected).abs() < 5e-8, "branch {}: {} at {l:.12}, the closed form {expected:.12}", br.id, i.kind.abbreviation());
            seen.push((curve, i.kind.abbreviation()));
        }
    }
    for want in [(0, "BP"), (0, "NS0"), (1, "BP"), (1, "LP"), (1, "NS0"), (2, "BP"), (2, "H")] {
        assert!(seen.iter().any(|&(c, k)| (c, k) == want), "{want:?} found: {seen:?}");
    }

    // The cycle branch from the Hopf point starts at period 2 pi / omega.
    let ids = d.cycle_branch_ids();
    assert_eq!(ids.len(), 1);
    let cyc = &d.branches()[ids[0]];
    assert_eq!(assigned[cyc.parent_id.unwrap()], 2, "it hangs off the coexistence branch");
    let t0 = cyc.points[0].period;
    assert!((t0 - 2.0 * std::f64::consts::PI / omega).abs() < 1e-6, "the first orbit's period {t0} against 2 pi / omega");
}

/// As `TwoTranscriticals`, but v' = (lambda^2 - 0.36) v - v^2: the curve
/// v = lambda^2 - 0.36 is a parabola, met from the trivial branch at BOTH
/// lambda = -0.6 and 0.6 (a curve reached twice one level down already), and
/// the last curve (lambda - 0.2, lambda^2 - 0.36) is curved and reached
/// three ways. On curved branches the chords of a branch sag below it, which
/// defeated a first, geometric version of the check.
struct CurvedTranscriticals;

impl BifurcationProblem for CurvedTranscriticals {
    fn state_dim(&self) -> usize {
        2
    }
    fn parameter_count(&self) -> usize {
        1
    }
    fn residual(&self, u: &[f64], l: &[f64], r: &mut [f64]) {
        r[0] = (l[0] - 0.2) * u[0] - u[0] * u[0];
        r[1] = (l[0] * l[0] - 0.36) * u[1] - u[1] * u[1];
    }
    fn jacobian(&self, u: &[f64], l: &[f64], j: &mut Matrix) {
        *j = Matrix::from_row_major(2, 2, &[l[0] - 0.2 - 2.0 * u[0], 0.0, 0.0, l[0] * l[0] - 0.36 - 2.0 * u[1]]);
    }
}

#[test]
fn curved_curves_reached_several_ways_are_traced_once() {
    let o = ContinuationOptions { parameter_min: -1.0, parameter_max: 1.5, max_points: 400, ..ContinuationOptions::default() };
    let mut d = Diagram::new(&CurvedTranscriticals, &[-0.5], 0, &[0.0, 0.0], o.clone(), DiagramOptions::default()).unwrap();
    assert_eq!(d.run(), DiagramStatus::Complete, "{}", d.detail());
    let trivial = |u: &[f64], _: f64| u[0].abs().max(u[1].abs());
    let first = |u: &[f64], l: f64| (u[0] - (l - 0.2)).abs().max(u[1].abs());
    let parabola = |u: &[f64], l: f64| u[0].abs().max((u[1] - (l * l - 0.36)).abs());
    let both = |u: &[f64], l: f64| (u[0] - (l - 0.2)).abs().max((u[1] - (l * l - 0.36)).abs());
    let curves: [Curve; 4] = [&trivial, &first, &parabola, &both];
    let assigned = assign_curves(&d, &curves, 1e-8);
    for k in 0..4 {
        assert_eq!(assigned.iter().filter(|&&c| c == k).count(), 2, "curve {k} traced both ways, once: {assigned:?}");
    }
    assert!(d.retraced_skipped() > 0);
    // Copies of a branch point located from different branches agree only
    // to the location's accuracy (PP2's at 0.6: 2e-6 apart); here they agree
    // to 1e-10, so the match is loosened on purpose (bisection to 1e-4) and
    // must still hold.
    let coarse = ContinuationOptions { bisection_tolerance: 1e-4, ..o.clone() };
    let mut d = Diagram::new(&CurvedTranscriticals, &[-0.5], 0, &[0.0, 0.0], coarse, DiagramOptions::default()).unwrap();
    d.run();
    let spread = d.branches().iter().flat_map(|b| b.bifurcations.iter()).filter(|i| i.kind == BifurcationKind::BranchPoint && (i.point.lambda[0] - 0.2).abs() < 0.01).map(|i| (i.point.lambda[0] - 0.2).abs()).fold(0.0, f64::max);
    assert!(spread > 1e-7, "the branch point at 0.2 located no better than {spread:.1e}");
    assert_eq!(d.branches().len(), 8, "and each curve still traced once ({} branches)", d.branches().len());
    // Delphi's diagram traces the parabola and the last curve once per route.
    let mut delphi = Diagram::new(&CurvedTranscriticals, &[-0.5], 0, &[0.0, 0.0], o, DiagramOptions { skip_retraced: false, ..DiagramOptions::default() }).unwrap();
    delphi.run();
    assert!(delphi.branches().len() > 10, "{} branches without the check", delphi.branches().len());
}

/// u' = u (k lambda - u): u = 0 and u = k lambda cross at atan(k) (16.7
/// degrees at k = 0.3). A shallow crossing must not be taken for the same
/// curve: the child leaves the origin heading only 16.7 degrees off the
/// trivial branch. (In M8 the child continued down through the origin
/// jumped onto the trivial branch; first put down to the angle, it was the
/// engine's branch-point rule never firing for one state, and never below a
/// 10-degree turn; see `steps_through_a_shallow_crossing_stay_on_their_branch`.)
struct ShallowCrossing;

impl BifurcationProblem for ShallowCrossing {
    fn state_dim(&self) -> usize {
        1
    }
    fn parameter_count(&self) -> usize {
        1
    }
    fn residual(&self, u: &[f64], l: &[f64], r: &mut [f64]) {
        r[0] = u[0] * (0.3 * l[0] - u[0]);
    }
    fn jacobian(&self, u: &[f64], l: &[f64], j: &mut Matrix) {
        *j = Matrix::from_row_major(1, 1, &[0.3 * l[0] - 2.0 * u[0]]);
    }
}

#[test]
fn a_shallow_crossing_is_not_the_same_curve() {
    let o = ContinuationOptions { parameter_min: -1.0, parameter_max: 1.5, max_points: 400, ..ContinuationOptions::default() };
    let mut d = Diagram::new(&ShallowCrossing, &[-0.5], 0, &[0.0], o, DiagramOptions::default()).unwrap();
    assert_eq!(d.run(), DiagramStatus::Complete, "{}", d.detail());
    let trivial = |u: &[f64], _: f64| u[0].abs();
    let line = |u: &[f64], l: f64| (u[0] - 0.3 * l).abs();
    let curves: [Curve; 2] = [&trivial, &line];
    let assigned = assign_curves(&d, &curves, 1e-8);
    assert_eq!(assigned, [0, 0, 1, 1], "both curves, both ways");
    assert_eq!(d.retraced_skipped(), 0);
}
