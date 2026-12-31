//! # pkt-bif
//!
//! Bifurcation analysis of ODE models for phoskintime-core (design: `docs/BIFURCATION_DESIGN.md`; checks:
//! `ACCEPTANCE.md`, bifurcation bullets of 2026-12-28).
//!
//! **Derived code.** The modules below, except [`core_model`] (and the pkt-bif modules listed after the upstream
//! documentation), are vendored from bifurcata-rs
//! (<https://github.com/sys-bio/bifurcata-rs>, commit `b30aa09`, MIT licence, notice in `LICENSE-bifurcata`), with
//! its module layout kept; changes for the core are listed in `docs/LICENCES.md` and marked `pkt-bif:` in the source.
//! bifurcata-rs is not on crates.io (git only), so it cannot be a dependency.
//!
//! **pkt-bif's own modules** (BSD-3-Clause): [`core_model`] (models compiled by the core as bifurcata problems:
//! exact nested-tangent derivatives, conservation reduction with totals as parameters, parameters by SBML id),
//! [`events`] (equilibria per event regime, trigger crossings located and fired), [`homotopy`] (all steady states of a
//! polynomial model by total-degree homotopy continuation, SOLVER_GAPS G-17), [`hybrid`] (cycles through events
//! as multi-segment collocation problems, Floquet multipliers with saltation matrices).
//!
//! **Changes to the vendored code** (each marked `pkt-bif:`): no process-wide
//! `faer::set_global_parallelism`, the parallelism is passed to faer's routines ([`linalg::PAR`]); the problem trait
//! gains `exact_derivatives`, `second_derivative` and `third_derivative` (defaults: upstream's finite differences,
//! unchanged), used by [`derivatives::FdDirectional`] (option `exact`, default true) and by the fold and Hopf curve
//! gradients in [`codim2`], and (through `DefiningSystem::second_derivative` and
//! `second_derivative_with_parameters`) by branch switching's branching equation (option
//! `branch_switch::BranchSwitcher::exact`, default true); the Antimony reader is not vendored; serde_json without
//! `preserve_order` (the `bifurcata/1` JSON's object keys come out sorted).
//!
//! # In the workspace
//!
//! Uses `pkt-model`, `pkt-linalg`, `pkt-kernels`, `pkt-sim` and `pkt-sbml`. Used by `pkt-cli` (the `bif` command) and
//! `pkt-capi` (its `bif` functions, which call the JSON API in [`api`]). The facade `phoskintime-core` does not
//! re-export it.
//!
//! The upstream crate documentation follows.
//!
//! # bifurcata
//!
//! Numerical bifurcation analysis of parameterised ODE systems
//! `du/dt = F(u, λ)`: continuation of equilibria, detection and classification
//! of local bifurcations, and branch switching.
//!
//! A pure-Rust rewrite of the Delphi library Bifurcata, written from its
//! specification (`BifurcationSpec.md` in the Delphi project, the authority on
//! what the library does) and checked against its tests and baselines. Pure
//! Rust, so that it runs in the browser as well as on the desktop.
//!
//! Milestones M1–M4: the foundations (types, complex arithmetic, dense linear
//! algebra, the bordered solver, the problem contract, test problems), then
//! Newton, pseudo-arclength continuation of equilibria with fold, branch-point
//! and Hopf detection, the `bifurcata/1` output schema and its comparator, and
//! (feature `antimony`) Antimony models through websim's model crate; normal
//! forms and branch switching (M3); and two-parameter fold and Hopf curves
//! with their codimension-2 points, cusp and Bogdanov-Takens normal forms, and
//! switching between the curves ([`codim2`], [`run::CurveRun`]; M4).

pub mod api;
pub mod bialternate;
pub mod bordered;
pub mod branch_switch;
pub mod codim2;
pub mod collocation;
pub mod complex;
pub mod condensation;
pub mod continuation;
pub mod core_model;
pub mod cycle_codim2;
pub mod derivatives;
pub mod diagram;
pub mod equilibrium;
pub mod events;
pub mod homotopy;
pub mod hybrid;
pub mod linalg;
pub mod matrix;
pub mod models;
pub mod newton;
pub mod normal_forms;
pub mod problem;
pub mod run;
pub mod runspec;
pub mod serialise;
pub mod test_problems;
pub mod types;

/// The README's Rust code, compiled and run as doctests, so what it shows
/// cannot drift from the library. Exists only under `cargo test`.
#[cfg(doctest)]
#[doc = include_str!("../README-bifurcata.md")]
pub struct ReadmeDoctests;
