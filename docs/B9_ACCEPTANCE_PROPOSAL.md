# B9 browser engine: proposed acceptance checks (for ACCEPTANCE.md)

Status: **approved by the owner and moved into `ACCEPTANCE.md` (B9, 2026-12-28)**; kept as written. Was: **proposal**, written 2026-12-28 before any B9 code and before any B9 measurement. Only the coordinator moves
it into `ACCEPTANCE.md`, after the owner approves; until then nothing here is a gate. No tolerance of G1-G5 or of the
A2 text is changed. Spec: `docs/PHOSKINTIME_REPLACEMENT.md` "#### B9.". APIs under test: `crates/pkt-wasm`
(`simulate`, `scan`, `quantiles`, `steadyState`) and the JavaScript host `web/host` (`createRuntime`, `instantiate`,
`simulate`, `scan`, `steadyState`, `cancel`).

## Reference

The native core built from the same commit, through the Python bindings (`Model.simulate`, `Model.scan`,
`Model.steady_state`), so that the reference does not pass through pkt-wasm's own request layer. Native runs both the
default (SIMD) and `PKTCORE_PORTABLE=1` builds. Node (version recorded) runs the wasm builds `simd128` and `scalar`.

Cases: the G1 conformance jobs and the G1 default-start draws (as A2), plus scans over invented and G1 models with
common and per-sample timed changes, a failing sample, every reduction and pooled value, and quantiles; steady states
at default and perturbed constants, with a guess, and a case that is not accepted. Lanes 2, 4 and 8. No data in git.

## Checks and proposed tolerances

- **E1 wasm = native, per sample**: trajectories, reductions, pooled values, quantiles, the failed set and, for
  steady states, `y`, `accepted`, `status`, `max_abs_rate`, `steps`: **bit for bit** against native portable, for both
  wasm builds (the rule of the 2026-12-27 libm decision, extended to the B9 calls). Failure *messages* are compared as
  "failed or not", not as text. NaN equals NaN.
- **E2 workers**: `web/host` with 1, 2, 4 and 8 workers, and the in-thread fallback, gives the same bits, per-lane
  step control. Shared step control is compared at a fixed lane count only.
- **E3 chunking**: a scan's bits do not depend on the chunk size (multiples of the lane count).
- **E4 cancel and progress**: `progress(done, total)` has strictly increasing `done` ending at `total`; a cancel (from
  `progress`, from an `AbortSignal`, and `cancel()` while a chunk runs) rejects with `AbortError`, delivers no result,
  and the next call on the same runtime gives the bits of an uncancelled one.
- **E5 isolation**: the static server sends COOP `same-origin`, COEP `require-corp`, CORP `same-origin`; in a
  headless browser `crossOriginIsolated` is true, the pool runs, the OPFS store returns the bytes written, and a
  server without the headers takes the in-thread fallback with the same bits. **Not runnable yet** (no browser harness
  in this repository; a test-only browser driver is an owner question).
- **N** (A2, unchanged): against native default builds, G1's rule.
- **Speed**: wall time of one scan (size fixed in the gate script) against native, per worker count: reported as
  measured, no threshold.

## Not covered

Fit in the browser (not part of the B9 API), the bundle contract (A1), panels and plots (A3).
