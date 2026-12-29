# Engine gaps: state-dependent event triggers and non-finite numbers

Scoping (2026-12-28, at commit 57e5431). **Implemented 2026-12-29**: state events (Runge-Kutta methods and BDF,
`crates/pkt-sim/src/solver/stevent.rs`, ACCEPTANCE "State events") and non-finite numbers (the reader's Python JSON
tokens are read; no tagged encoding). Reader gate N: nothing left not run. Event delays, priorities and `delay()` followed the same day (`solver/delay.rs`, ACCEPTANCE "Event delays, priorities and `delay()`"). Still open: those in BDF, state events in Radau5 and LSODA, their gradients, `delay()` in the Python importer (refused there). The text below is the scoping as written.

## 1. Counts

Source: `n_not_passed` with `n: not_run` in `gates/results/sbml_l{1,2,3}_reader.json`. Files are case/version pairs.

| Level | Not run, files | Event trigger refused | Non-finite number |
|---|---|---|---|
| L1 | 1 | 0 | 1 (1 case: 01811) |
| L2 | 522 | 509 (103 cases) | 13 (3 cases: 00950, 01811, 01813) |
| L3 | 237 | 231 (116 cases) | 6 (3 cases: 00950, 01811, 01813) |
| Total | 760 | 740 (116 distinct cases) | 20 (3 distinct cases) |

All 740 trigger refusals carry one message, "event trigger other than a comparison of time with a constant
expression" (ids `event1`, `E0`, `Qinc`, ...). All 20 non-finite ones appear as `invalid model: JSON: expected
value at line 1 column N`; that a non-finite literal or value is the cause is inferred from the code (section 2), not
checked file by file.

Trigger-refused cases, L2: 00026, 00041, 00074, 00172, 00348-00361, 00363-00364, 00366-00367, 00369-00387,
00389-00390, 00392-00393, 00395-00404, 00619-00621, 00634-00636, 00646-00648, 00652-00654, 00679-00681, 00689,
00699-00700, 00707, 00723, 00736, 00743-00756, 00789-00791, 00845-00847, 00883-00885, 00944, 01045-01047.
L3 adds 00953, 00995-00996, 01284, 01596, 01693-01700.

**Test Suite tags: not determined.** The result files hold no tags and the suite folder was not found on this
machine in the time available. So it is not known how many of the 116 cases also need delay, priority,
persistent=false or initialValue=false. First work item: tabulate `componentTags` / `testTags` of these ids from
their `-model.m` files.

Outside the 760: files the **reader** refuses, never reaching the engine: `event delay` L2 682, L3 368;
`event priority` L3 83 (`refused_files_by_feature`; a file is counted under one feature).

## 2. Current code

| What | Where |
|---|---|
| Triggers accepted: `time` compared with a constant expression, optionally `and` constant conditions | `crates/pkt-sim/src/solver/compile.rs:553-628` (refusals 581-623) |
| `TriggerKind` (Rising / Falling), `TimeEvent` | `crates/pkt-sim/src/solver/mod.rs:272-292` |
| Event times computed once, added to the stops (shared step) | `crates/pkt-sim/src/solver/run.rs:379-396`, 455-470 |
| Firing at a stop (`at_stop`, `events_at_lanes`) | `crates/pkt-sim/src/solver/run.rs:683-750` |
| Per-lane stops | `crates/pkt-sim/src/solver/perlane.rs:797-808` |
| Forward sensitivities: event times must not depend on a differentiated constant or differ by lane | `crates/pkt-sim/src/grad/sens.rs:1927-1965` |
| Adjoint: any event refused | `crates/pkt-sim/src/grad/adjoint.rs:298` |
| Pre-equilibration: trigger true at t0 refused | `crates/pkt-sim/src/solver/run.rs:357-372` |
| Model format: no delay, no priority | `crates/pkt-model/src/model.rs:54-70`; reader refuses them, `crates/pkt-sbml/src/sbml.rs:285-289` |
| Non-finite literal serialises as `null`, which is refused on read | `crates/pkt-model/src/expr.rs:206-209` |
| Non-finite values: reader parses `INF`/`NaN` (`sbml.rs:72-74`), writes NaN as `null` and infinity as `Infinity` (`sbml.rs:122-129`), which `serde_json` rejects (`model.rs:155`) | as listed |
| Output: a non-finite value becomes JSON `null`; the gate reads it as NaN | `crates/pkt-cli/src/run_cmd.rs:75`, `gates/sbml_reader.py:180` |

Two things to fix or confirm along the way:

- `compile.rs:634` says `useValuesFromTriggerTime` makes no difference without delays. `events_at_lanes`
  (`run.rs:726`) computes all due events' values before assigning any, which is the `true` behaviour. With `false`
  and simultaneous events, a later event should see the earlier one's assignments.
- The Runge-Kutta paths have no dense output (no interpolant found in `integrate/rk.rs` or `tableaux.rs`; steps are
  cut at outputs). BDF and Radau have interpolants (`integrate/multistep.rs:86`).

## 3. State-dependent triggers

### Trigger functions
Compile each relational trigger to a margin `g(t, y)` (`lhs - rhs`, sign set so true means `g >= 0` or `g > 0`;
keep strictness). `and` / `or` / `not` / `xor` are evaluated as booleans from their leaves' signs; each leaf is
root-found. `eq` / `neq` and discontinuous operands (`piecewise`, `floor`) need a bisection on the boolean itself.
Time-only triggers keep today's exact stops, so existing models stay bit-identical.

### Location
1. After an accepted step, evaluate the leaves at the step end. A changed truth value brackets a transition.
2. Locate on an interpolant: the method's own for BDF / Radau (and LSODA's history); cubic Hermite from the two end
   states and rates for the RK and SDIRK methods. Illinois on `g`, falling back to bisection.
3. Correct: retake the step from its start with `h = t* - t`, and iterate (secant on `g` of the retaken state). This
   keeps the method's order, which Hermite (order 3) alone would not.
4. Stop at the right side of the root (trigger true), apply events, drop factors and multistep history (as at any
   discontinuity today), restart.

Limits to document: two sign changes inside one step are missed. Check a few interpolant points per step and cap
`h` after an event. Chattering needs a maximum event count per run, ending in `SolveFailed`.

### SBML semantics
| Feature | Rule |
|---|---|
| Firing | on a false-to-true transition only; each trigger keeps its last truth value (replaces `fired`) |
| `initialValue` | value before t0; false and true at t0 fires at t0. L2 has none: true |
| `persistent=false` | a pending execution (delayed, or queued behind another at the same time) is cancelled when the trigger turns false; requires root-finding the false transition too |
| `delay` | evaluated at the trigger time, >= 0 (negative is an error); execution time goes into a per-lane queue, a dynamic stop |
| `useValuesFromTriggerTime` | true: values computed and stored at trigger time; false: at execution |
| `priority` | among events due at one time, run the highest first, one at a time; after each, re-evaluate triggers, persistence, priorities, and add newly triggered events |
| equal or no priority | SBML leaves the order open (random for equal priorities); use declaration order, and expect Test Suite cases that test randomness to need separate judging |
| t0 | events at t0 run through the same cascade before the first output |

Cascades need an iteration cap. Delay and priority need new fields in the model format, `schema/`, reader and writer.

### Batches and lanes
- Stage 1: a model with a state-dependent trigger runs under `StepControl::PerLane` (each lane its own stops,
  history and queue). A shared-step request is refused or switched with a reported reason. Note that shared is the
  current default, so this needs an owner decision.
- Stage 2, if wanted: shared stepping cuts the step at the earliest root of any lane and applies by mask. It adds
  stops to every lane, so it needs its own measurement.
- Also to decide: LSODA, steady-state and pre-equilibration paths (keep the refusal at first), and gradients.
  Derivatives need the jump term `dt*/dp = -(dg/dy S + dg/dp) / (dg/dt)`; keep refusing state events in
  forward and adjoint until a gate for it exists.

### Wasm parity
Root finding uses only tape evaluation and basic arithmetic. No host `libm` calls, a fixed iteration rule and no
FMA-dependent branches in the locator. Add state-event models to the B9 / A2 parity jobs; event counts and times
must match, values as the existing rules require.

## 4. Non-finite numbers

SBML allows `INF`, `-INF`, `NaN` as attributes and `<infinity/>`, `<notanumber/>` in MathML, and libroadrunner
carries them as IEEE doubles. The Test Suite's expected results for these cases were not inspected (suite not found).

- **Model JSON** (additive, `schema/` updated): encode a non-finite literal or value as a tagged form, e.g. the
  expression `["nonfinite", "inf" | "-inf" | "nan"]` parsed back into `Expr::Num`, and the same object for constant
  values and initials. Bare strings would collide with symbol names. `null` keeps its meaning (set by an initial
  assignment).
- **Run output**: write non-finite values as `"INF"`, `"-INF"`, `"NaN"` instead of `null`, and decode them in the
  gate and the bindings. Today infinity is turned into NaN.
- **Comparison**: unchanged. `compare` (`x1_sbml_writer.py:123-128`) already takes NaN against NaN and equal
  infinities as equal, takes the limit from finite values only, and fails any other mismatch. `judge`, which the
  reader gate calls (`sbml_writer_levels.py:70-85`), does the same.
- **Solver**: constants and assignment results may be non-finite. A non-finite state or stage still ends in the
  present failure; no change to the error norm. If one of the three cases has a non-finite state, decide then how a
  component is left out of the norm; do not skip it silently.
- Python input checks that reject non-finite user inputs stay.

## 5. Work breakdown

Rough guesses in agent working time, not measured.

| # | Item | Estimate |
|---|---|---|
| 0 | Obtain suite path; tag table for the 116 + 3 cases | 0.25 h |
| 1 | Non-finite: encoding, reader, core, output, gate, tests | 1-1.5 h |
| 2 | Trigger functions, Hermite / own interpolants, location, per-lane firing; KenCarp5 first | 3-4 h |
| 3 | Other methods (RK, SDIRK, BDF, Radau, LSODA) | 1.5-2 h |
| 4 | persistent, initialValue, simultaneous events, useValuesFromTriggerTime | 1 h |
| 5 | delay and priority (format, reader, writer, engine) | 2-3 h |
| 6 | Wasm parity jobs, gate reruns, GATES.md | 1-2 h |
| | Total | about 10-14 h |

Items 0, 1, 2 and 4 cover the gate's path (KenCarp5, one lane). Item 5 is needed only for the reader-refused files,
unless the tag table shows otherwise.

Before item 2, fix the tolerances and rules for event models in `ACCEPTANCE.md`. A trajectory sampled next to an
event time can differ from libroadrunner by the whole jump; any such failure is reported, not excused.

### Gate rows affected (`GATES.md`)
- SBML reader L1: clears its 1 "not run"; the row stays not run while 13 libSBML cases are `reference_failed`.
- SBML reader L2 (522 not run) and L3 (237 not run): pass only if every newly run file passes.
- SBML writer, all levels: rerun (engine and model format change).
- B9 and A2 wasm parity: rerun with event models added.
- G1-G5: models without state-dependent events must be bit-identical; show it, do not assume it.
