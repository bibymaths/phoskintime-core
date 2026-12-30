//! Command-line tools of phoskintime-core. The library holds the commands, the binaries only call them:
//!
//! - `pktcore run [job.json]`: simulation jobs from a file or stdin (the G1 harness), [`run_cmd::main`];
//! - `pktcore <eval|fit|jaccheck|timing> <problem.json> [options]`: on a `phoskintime-core-problem/1`, the
//!   objective, fits from given starts, the Jacobian against central differences, and timings per method,
//!   [`fit_cmd::main`];
//! - `pktcore bif continue|hybrid <model> <request.json> [-o out.json]`: bifurcation analysis (pkt-bif),
//!   [`bif_cmd::main`].
//!
//! - `pktcore sedml run <file.omex|file.sedml> [-o dir]` and `pktcore omex list|extract|pack` (pkt-standards),
//!   [`standards_cmd`].
//!
//! The binaries `pktcore-run` and `pktcore-fit` are the same commands under their earlier names. Input and output
//! are JSON, described in [`run_cmd`] and [`fit_cmd`].
//!
//! # In the workspace
//!
//! Uses the facade `phoskintime-core` (library `pktcore`), `pkt-bif`, `pkt-sbml` and `serde_json`. No workspace crate uses it.
//!
//! # Cargo features
//!
//! - `jit` (on by default): `phoskintime-core/jit`, native code for the tapes on x86-64. `PKTCORE_JIT=0` switches it
//!   off at run time; `--no-default-features` builds without it.

pub mod bif_cmd;
pub mod fit_cmd;
pub mod run_cmd;
pub mod standards_cmd;
