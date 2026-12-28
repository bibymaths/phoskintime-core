//! Bifurcation analysis of ODE models (design: `docs/BIFURCATION_DESIGN.md`; checks: `ACCEPTANCE.md`, bifurcation
//! bullet of 2026-12-28).
//!
//! Module ownership while the phases are built in parallel (one worker per group; others do not edit these files):
//! - phase 0/1: [`field`] (the trait below is shared: change it only by agreement), `view`, `deriv`, `bordered`,
//!   `cont`, `detect`, `normal1`, `events` (equilibria across event regimes), `branch` (output types);
//! - phase 2: `curves2` (fold/Hopf curves), `codim2`, `deflation`, `crnt` (structural pre-check), `maps`;
//! - phase 3: `po` (collocation), `floquet`, `cycles` (cycle bifurcations and curves), `hybrid` (cycles through
//!   events), `diagram` (automatic diagrams);
//! - gates: `tests/analytic/` (closed-form models implementing [`field::VectorField`]), `gates/bif_*.py`.
//!
//! The generic crates never depend on PhosKinTime; every algorithmic choice is an option with a documented default.

pub mod field;
