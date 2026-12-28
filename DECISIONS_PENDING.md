# Decisions pending owner confirmation

Rule (owner, 2026-12-28, away ~8 h from 06:20): decisions are split by risk.

- **Provisional (taken by the coordinator, recommended option):** protocol or case fixes found on a trial run
  (tolerance unchanged, written before the full run), and scope choices inside a work item's brief. Each is listed
  here and labelled *provisional* in ACCEPTANCE.md / GATES.md until confirmed; a rejected one is undone and its
  gate rerun.
- **Stacked (waiting for the owner; the item pauses, other work continues):** loosening a tolerance; changing
  equations, objective, likelihood, priors, bounds or orderings; marking a gate passed under a new rule; exceptions
  to "refuse, never lose content"; anything in PhosKinTime or another repository; anything irreversible (push,
  tag, publish, deletion of unmerged work).

## Provisional

- 2026-12-28 `libm` (merge `8dffbd0`): `hypot` was also routed through `libm` and banned by the lint test,
  though not on the ACCEPTANCE list (it is not exactly rounded, so its bits differ by platform; same intent as the
  bullet). `crates/pkt-sbml/src/mathml.rs` keeps std `powf` for number parsing (pkt-sbml is outside the bullet's
  crate list).

## Stacked

- 2026-12-28 B4 design rows (checks N2, E3, N6): even with rows from states positive at t = 0, many row
  outputs do not depend on most parameters (often constant outputs). The core gives exactly 0; the FD of the ln fold
  change picks up step-control noise (up to ~2e-4) that never converges, so those columns are "not converged" = fail.
  Proposed (agent): a column the core gives as exactly 0 passes when the parameter is structurally absent from the
  rows' outputs (proved from the tapes) or the FD successive changes show noise only. This is a new pass condition,
  so it waits for the owner. Until then N2/E3/N6 stay not run; check 1 is recorded by its rule (one FD-noise column on
  dirichlet_tf_weights = fail), bands are judged as written.
