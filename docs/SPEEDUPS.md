# Speed-up candidates

State at `9c95a50` (2026-12-29). G4 on `tgfb_net_small_tf`, committed gate result (`gates/results/g4_tf_libm.json`,
`a9a1306`, CPU 40, 5 rounds): **4.38×** (core 12.25 s vs baseline 53.64 s). A later run of the same protocol on
`9c95a50` (arthur, CPU 13, load about 15, not a gate claim): **5.65×** (core 10.45 s vs 59.00 s; run outputs not kept). The contract floor is 2×, the stretch 10×.

A change is kept only if it gives at least 2% of end-to-end wall time on G4, with identical results (owner rule,
ACCEPTANCE.md G4 protocol). Every figure below is measured unless it says *unmeasured*; experiment files are under
`runs/` (not committed), commands in PROGRESS.md.

## Where the time goes

`tgfb_net_small_tf`, start 0:

| Measurement | Value |
|---|---|
| Instructions, one-start fit (cachegrind, `9c95a50`) | 3,018M |
| D1 miss rate / last-level data misses (same run) | 12.2% / ~0 (116k of 1,469M references) |
| Share of a fit: Jacobian sweep / forward runs / trust region (callgrind, `f0537ee`, old; not remeasured) | ~64% / ~26% / ~1.5% |
| Setup (parse, compile, JIT), once per process (`f0537ee`, old) | ~0.5% of a 20-start process |
| Core PEtab import in G4 (native, `9c95a50`) | 0.01-0.03 s of the core side's ~10.5 s |

## Same fitted results

| Idea | Measured | Verdict |
|---|---|---|
| Skipped blocks zero only the registers later blocks read; stage sums and S updates over the reached states | −7.6% fit wall | kept (`42b700f`) |
| Register file 64-byte aligned | −1.5%; with the stage buffers −1.1% | not kept |
| Block tangent tapes' temporaries renumbered by linear-scan slot reuse (stage registers 604 -> 501) | no gain | not kept |
| Rust PEtab + SBML import instead of the Python import | import 0.62 -> 0.03 s, 91 -> 6.4 MB (at `e601ce9`) | done (`pkt-sbml`) |
| Wide JIT value cache in ymm registers; tangent tapes' private temporaries not stored | −6.9% and −6.4% fit wall (two sessions); cache alone −2.8% | kept (`363ee1c`) |
| Wide JIT: also leave the block tapes' temporaries (value, Jacobian, post) unstored unless another tape reads them | G4 2026-12-29: core 10.45 -> 10.46 s (5 rounds), ratio 5.65× -> 5.63×; interleaved core runs, 10 each: median 10.455 -> 10.465 s; one-start cachegrind: instructions +0.05%, D writes −0.16%, D1 misses +0.65% | **dropped** (no gain) |

The last row's measurement: binaries sha256 `7300493e…` (without) and `821c30dd…` (with), default release profile,
`G4_WORK=... PKTCORE_FIT=... gates/g4_speed.sh <run> tgfb_net_small_tf 5 13`, every start's x, cost and counts
identical; the run outputs were not kept. The JIT was active in these runs (pkt-cli default `jit`; each run's
`core.json` records jit=true, portable=false, on an AVX2 host). JIT on vs off in the same binary (without the change,
`PKTCORE_JIT=0`): 10.46 s vs 39.09 s, one run each (single samples, not a gate claim). The tests passed with it
(`cargo test --workspace --release`, jit on, LTO off).

## Changed fitted results (owner decisions, gate reruns)

| Idea | Measured | State |
|---|---|---|
| Newton tolerance (`--newton-tol`) | 1e-3 -> 3e-2: 13.44 -> 12.81 s (−4.7%), best equal to 1e-8 rel | default 1e-3 (3e-2 tried as default, reverted 2026-12-27) |
| ftol = xtol = gtol on both sides (`G4_EXP_TOL`) | ratio 3.81-4.03 at 1e-12, 3.88 at 1e-10, 2.58-2.65 at 1e-8 (the baseline stops early) | looser settings do not raise the ratio |
| Secant (Schubert sparse Broyden) Jacobian updates (`--ptrf-secant k`) | tf k=2: −12.8%; k1s10 k=1: −15.9%; best equal to ~1e-12 rel | option, off by default |
| f32 tangents in the sweep | a real 8-lane f32 register file was 1.13× (k1s10) / 1.24× (tf) slower per Jacobian than the f64 JIT; an f32 JIT could save at most 7% / 11% (bound from the stage tapes' share) | not pursued |
| Forward runs of several starts in lanes, per-lane step control | 1.04-1.25× over 8 solo runs, ~0% of a fit | not built (a ≤12-18% bound for 28-40 h of work is *unmeasured*) |
| Hierarchical observation parameters | none of tf's 59 estimated parameters is one | does not apply |

## From the code, not timed

Two literature reports (owner-supplied, 2026-12-26), checked against the code: one Jacobian and block factor per
stage shared by all sweeps is how the sweep works (`sens.rs`); the rate-based Newton stop and a stage predictor are
in `rk.rs`; colouring is at its bound (tf needs 20 colours, one residual row depends on 20 parameters). That adjoint
rows do not pay at these sizes (175-608 residual rows against 7-20 colours) is *unmeasured*.

## On 10×

No path to 10× at one thread has been measured. The earlier estimates (secant plus Newton tolerance ~4.6×, f32 and
batched forward runs on top) are withdrawn: f32 and batching did not measure out, and the G4 protocol's thread count
is an owner decision that would have to be written into ACCEPTANCE.md before any measurement.

## Tried and not kept

- 8 lanes up to 16 colours (the θ_start timing said faster; inside the fit no change).
- 4 lanes on tf (5 sweeps, 20 slots): 23.9 s vs 16.0 s at 8 lanes.
- The 64-byte alignment, the slot reuse and the block-temporary store elimination above.
- Earlier (PROGRESS.md): the sweep's dr loop interchange at W = 8; a one-pass lane Jacobian with the not-own mask;
  `lanes::Runner` per block in the sweep.
