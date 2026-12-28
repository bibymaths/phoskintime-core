# B2 (steady state): acceptance proposal

Proposal only, written before any B2 measurement. The owner approves it (and moves it to `ACCEPTANCE.md`) before the
gate is run. No existing tolerance changes.

## Delivered

- Rust: `Compiled::steady_state_at` (rest state from a guess, with limits) and `Compiled::rest_report`.
- Python: `Model.steady_state(t0, guess=None, *, constants=None, tol=1e-8, max_time=None, wall_time=None, cancel=None)`
  and `Model.rest_report(t, y, *, constants=None)`.
- Method: the existing rest search (pseudo-transient continuation, ROS2 fallback, `rest_settle` "newton"), unchanged.
  With no limit and no cancel the states are those of the model's steady-state start, bit for bit.
- Limits, tested between iterations (the call stops within one iteration of a limit):
  - `max_time`: on the accepted **pseudo-time** of the search (the sum of its accepted steps), not a simulated time.
    PhosKinTime's limit is on simulated minutes; the two do not correspond one to one.
  - `wall_time`: seconds, one budget for the search and the stability check (past it the check is skipped and
    reported, as PhosKinTime does).
  - `cancel`: raises `Cancelled`; no result.
- `status`: `converged` (every rate within its bound), `max_time`, `wall_time`, `failed`. `accepted` is separate:
  converged, no state below `-tol`, and every checked eigenvalue negative. `y` is None unless accepted.
- The acceptance's rounding floor is reported (`rounding_floor`).
- `rest_report`: `max_abs_rate`, `min_state`, `max_real_eigenvalue` (conservation-reduced; None where skipped),
  `eigenvalues` (which system, or why skipped). Initial assignments that set constants are evaluated from `y`, as the
  rest search's acceptance does.

## Checks

Reference: PhosKinTime v0.7.4 (read-only) with libroadrunner, in `.ref-env-074`. sbmlsim has no part in
PhosKinTime's steady state.

| Check | Cases | Pass (proposed) |
|---|---|---|
| B2-1 G1 `steady_state_all` | as `ACCEPTANCE.md` (25 mechanisms, start + 100 draws, `simulation+newton`) | unchanged: `max_t \|core - ref\| <= 1e-6 max_t \|ref\| + 1e-10` |
| B2-2 one-point rest states | the same mechanisms and draws: `Model.steady_state` from PhosKinTime's data-built state against PhosKinTime's rest state | same rule, per state; reference draws without an accepted rest state excluded and counted |
| B2-3 status mapping | invented closed-form models: relaxing; slow with `max_time` far below the relaxation; `wall_time` far below the solve; no rest state; unstable rest state | status and `accepted` as expected, exactly; `max_time` / `wall_time` also the status PhosKinTime gives on the same model |
| B2-4 `rest_report` | the gate mechanisms at the data-built state and at the reference's rest state | `max_abs_rate`, `min_state`: `\|core - ref\| <= 1e-6 \|ref\| + 1e-10`; `max_real_eigenvalue`: `\|core - ref\| <= 1e-5 \|ref\| + 1e-10` |

The eigenvalue tolerance is the Jacobian rule's 1e-5: PhosKinTime's Jacobian is a central difference of step 1e-6,
so 1e-6 would test its differencing error.

## Open questions for the owner

1. `max_time` as pseudo-time: acceptable, or should the limit refer to a real integration (a method change)?
2. PhosKinTime records `rejected` for a converged but refused state; the B2 text has four statuses, so that case is
   `converged` with `accepted = False`. Keep?
3. B2-4's eigenvalue tolerance (1e-5).
4. `rest_report` for models whose initial assignments set constants: PhosKinTime evaluates the rates with whatever its
   instance holds; the core evaluates the assignments from `y`.
