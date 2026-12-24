//! Command-line tools of phoskintime-core: `pktcore run` (simulation jobs, the G1 harness) and
//! `pktcore eval | fit | jaccheck | ...` (objective, fits and Jacobian checks of a problem). The binaries
//! `pktcore-run` and `pktcore-fit` are the same commands under their earlier names.

pub mod fit_cmd;
pub mod run_cmd;
