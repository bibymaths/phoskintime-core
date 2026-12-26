# Speed-up candidates

State at `f793bdf` (2026-12-26). G4 on `tgfb_net_small_tf`: **3.57×** (core 15.13 s vs baseline 53.97 s, one
pinned CPU per side, 5 rounds; `gates/results/g4_tf.json`). The contract floor is 2×, the stretch 10×.

The predictions below are estimates from the profile, **none is measured**. A change is kept only if it saves ≥ 2%
of pinned whole-fit wall time between forced-alignment builds (owner rule, PROGRESS.md).

## Where the time goes

`tgfb_net_small_tf`, start 0, callgrind, 3,195M instructions:

| Part | Share of a fit |
|---|---|
| Jacobian sweep (forward sensitivities) | ~64% |
| Forward runs (residuals), mostly the Newton iterations of the implicit stages | ~26% |
| Trust-region solver (pkt-trf) | ~1.5% |
| Setup (parse, compile, JIT), once per process | ~0.5% of a 20-start process |
| PEtab import in G4 (Python, 0.6 s; 0.38 s of it loading libsbml) | ~4% of the G4 core time |

Inside the sweep: the 8-lane tangent tapes ~9.5%, the per-stage primal re-evaluation and block factors ~6-8%, the
zeroing of skipped blocks ~1.9%, the stage sums `dr` ~1.6%, the seeding ~0.9%.

## Same fitted results

| # | Idea | Predicted gain |
|---|---|---|
| 1 | Zero only those registers of the skipped blocks that later executed work reads | 1-2% |
| 2 | Stage sums, S updates and seeding over the states a direction reaches only | 1-2% |
| 3 | Compact register layout of the 8-lane tangent tapes (hot registers contiguous, the file stays in cache) | 3-8%, uncertain |
| 4 | Rust PEtab + SBML import (the SBML reader, issue #1) instead of the Python import | −0.55 s, ~4% |

Together: about **3.8-4.1×**.

## Changed fitted results (owner decisions, gate reruns)

| # | Idea | Predicted gain | Cost |
|---|---|---|---|
| 5 | Newton tolerance as SciPy / CVODE scale it (now `newton_tol = 1e-3` on the scaled correction) | forward −20-30%, fit −5-8% | G1, G2, G3 reruns |
| 6 | f32 tangents in the sweep (16 lanes per two AVX2 registers) | fit −20-28% | G2 Jacobian margin (1e-5) unknown; G3 rerun |
| 7 | Forward runs of 8 starts in one SIMD batch | fit −13-16% | each start's result depends on its batch (G5 batch composition) |
| 8 | Jacobian reuse in TRF (e.g. Broyden updates on short or rejected steps) | fewer sweeps | changes the optimizer's path; G3 rate at risk |

With 5 and 6: about **5-5.5×**.

## On 10×

Not reachable at one thread with this design. G4 times both sides to the end of their 20 fits. The core does about
83 Jacobians per start against the baseline's 65, because it converges 3.3e-5 further. Timing "to the baseline's
objective" (the G4 text's wording) instead would be a protocol change: an owner decision, written into ACCEPTANCE.md
before any measurement.

## Tried and not kept

- 8 lanes up to 16 colours (the θ_start timing said faster; inside the fit no change).
- 4 lanes on tf (5 sweeps, 20 slots): 23.9 s vs 16.0 s at 8 lanes.
- Earlier (PROGRESS.md): the sweep's dr loop interchange at W = 8; a one-pass lane Jacobian with the not-own mask;
  `lanes::Runner` per block in the sweep.
