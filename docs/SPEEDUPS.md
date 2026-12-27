# Speed-up candidates

State at `fb9dc14` (2026-12-26). G4 on `tgfb_net_small_tf`: **3.85×** (core 14.08 s vs baseline 54.26 s, one
pinned CPU per side, 5 rounds; `gates/results/g4_tf.json`; earlier 3.57× at `fbc0658`, 2.74× at `44311de`). The
contract floor is 2×, the stretch 10×.

A change is kept only if it saves ≥ 2% of pinned whole-fit wall time between forced-alignment builds, with identical
results (owner rule, PROGRESS.md). Figures marked *predicted* are estimates; the others are measured (commands and
files in PROGRESS.md, experiment files under `runs/exp/`, not committed).

## Where the time goes

`tgfb_net_small_tf`, start 0, callgrind at `f0537ee`, 3,195M instructions:

| Part | Share of a fit |
|---|---|
| Jacobian sweep (forward sensitivities) | ~64% |
| Forward runs (residuals), mostly the Newton iterations of the implicit stages | ~26% |
| Trust-region solver (pkt-trf) | ~1.5% |
| Setup (parse, compile, JIT), once per process | ~0.5% of a 20-start process |
| PEtab import in G4 (Python, 0.6 s; 0.38 s of it loading libsbml) | ~4% of the G4 core time |

Cache simulation at `42b700f` (cachegrind): D1 miss rate 14.2%, last-level misses ~0 (the working set fits in L2).
JIT code is 23% of the instructions, 34% of the read misses and 60% of the write misses: the 8-lane JIT stores every
result. The register file is 7,624 registers (488 KB at 8 lanes); a stage touches 604 of them (39 KB, a little over
the 32 KB L1).

## Same fitted results

| # | Idea | Predicted | Measured |
|---|---|---|---|
| 1+2 | Skipped blocks zero only the registers later blocks read; stage sums and S updates over the reached states | 2-4% | **−7.6%**, kept (`42b700f`) |
| 3a | Register file 64-byte aligned (it sat at 32 mod 64: every 8-lane register spanned two lines) | 3-8% (as 3) | −1.5%; with the stage buffers −1.1%: not kept |
| 3b | Block tangent tapes' temporaries renumbered by linear-scan slot reuse (stage registers 604 -> 501) | 3-8% (as 3) | none: not kept |
| 4 | Rust PEtab + SBML import (the SBML reader, issue #1) instead of the Python import | −0.55 s, ~4% of G4 | **done** (`e601ce9`, crate `pkt-sbml`, the same problem bytes): tf import 0.62 -> 0.03 s, 91 -> 6.4 MB; G4 with it: see PROGRESS.md (`G4_IMPORT=native`) |

The register-layout line stopped after 3a and 3b (two misses in a row). A remaining same-results idea there: the wide
JIT keeping values in vector registers and not storing a tape's temporaries (predicted: part of the 60% write misses;
uncertain, as 3a and 3b were).

## Changed fitted results (owner decisions, gate reruns)

Experiments (owner 2026-12-26: they change no default and make no gate claim), tf, 20 starts, one pinned CPU:

| # | Idea | Measured | Not measured |
|---|---|---|---|
| 5 | Newton tolerance (`--newton-tol`; default 1e-3) | 3e-2: 13.44 -> 12.81 s (−4.7%); 1e-2 and 1e-1 less; 20/20 converged, best equal to 1e-8 rel | G1, G2 at the looser tolerance |
| 6 | ftol = xtol = gtol on both sides (`G4_EXP_TOL`) | ratio 3.81-4.03 at 1e-12, 3.88 at 1e-10, 2.58-2.65 at 1e-8 (the baseline stops early, best 1.4% worse): looser settings do not raise the ratio | — |
| 7 | Secant (Schubert sparse Broyden) Jacobian updates in ptrf (`--ptrf-secant k`) | tf k=2: 13.59 -> 11.85 s (−12.8%); k1s10 k=1: 7.81 -> 6.57 s (−15.9%); 20/20 converged, best equal to ~1e-12 rel | G2, G3 with the option |
| 8 | f32 tangents in the sweep (with an f64 finish) | — | predicted −20-30%; G2 margin and TRF termination at 1e-12 unknown |
| 9 | Forward runs of several starts in lanes, per-lane step control (masked: same bits as one start) | — | predicted −13-16%; 1-2 weeks |
| 10 | Hierarchical observation parameters | — | 1 of tf's 59 ids looks like one; not checked |

## What the research reports changed

Two literature reports (owner-supplied, 2026-12-26), checked against the code:
- Their top same-results idea, one Jacobian and block factor per stage shared by all sweeps, is already how the
  sweep works (`sens.rs`, stage-outer loop); caching the forward run's factors does not fit (it reuses factors
  across steps, so it has none at the converged stages).
- The rate-based Newton stop they recommend is in `rk.rs`, as is a stage predictor; only the tolerance is open (5).
- Colouring is at its bound (one residual row depends on 20 parameters; tf has 20 colours).
- Adjoint rows do not pay at these sizes (175-608 residual rows against 7-20 colours); adjoint gradients with a
  quasi-Newton optimizer are the 1500-parameter mode.
- Their Broyden suggestion is experiment 7, the largest measured gain that changes results.

## On 10×

At one thread and the run's own settings, the same-results path measured so far gives 3.85×. Adding the secant
updates (−13%) and the Newton tolerance (−5%) would give roughly 4.6× (*predicted*, from the measured parts;
gates not rerun). 10× at one thread would need f32 tangents and batched forward runs on top, or the G4 protocol's
thread count changed: both owner decisions, written into ACCEPTANCE.md before any measurement.

## Tried and not kept

- 8 lanes up to 16 colours (the θ_start timing said faster; inside the fit no change).
- 4 lanes on tf (5 sweeps, 20 slots): 23.9 s vs 16.0 s at 8 lanes.
- 3a and 3b above.
- Earlier (PROGRESS.md): the sweep's dr loop interchange at W = 8; a one-pass lane Jacobian with the not-own mask;
  `lanes::Runner` per block in the sweep.
