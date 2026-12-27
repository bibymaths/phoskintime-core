# CLAUDE.md — phoskintime-core

Rust block solver + optimizer for PhosKinTime models. Contract: PhosKinTime issue #110
(also #109 G4 baseline, #111 64-site overflow, #112 no time zero). `PROGRESS.md` says where work stands.

## Rules (short form)

1. Never change phoskintime-vis, phoskintime-models, sbmlsim, sbmlsim-core, ptmweave, ptmlink, KinOpt, TFOpt,
   chronosptm. PhosKinTime: changes only on its working branch `core-replacement` (from `4dca548`, the tip of
   `feat/tf-drive`, which contains `main` `48e01af`; pushed, no PR), kept in sync with this repository and agreed with
   the owner step by step; no PR, no change to `main`, no tag until phoskintime-core is finished and released (owner
   2026-12-27). The gate reference v0.7.4 (`aed9450`) stays read-only. Rule 3 (no data) holds on that branch too.
   Needs → `docs/INTEGRATION.md`.
2. Never push, tag, publish or deploy unless the owner asks. Work on `develop` (from `main`; `build/v0.1` was
   fast-forwarded into it and removed, owner 2026-12-24), commit often.
3. **No data in git.** Nothing from `data/` is committed, packaged, copied into `tests/fixtures/` or uploaded.
   Fixtures are small and invented. `python3 tools/check_no_data.py --staged` before every commit (also CI).
4. Do not change equations, objective, likelihood, priors, bounds, state/parameter/observable order.
5. Never weaken a tolerance, skip a case or mark a gate passed to progress. Gate = `pass` / `fail` / `not run`,
   each with command and result file. Tolerances are fixed in `ACCEPTANCE.md` before measuring.
6. No timing claim without a measurement; nothing invented. Unit tests passing ≠ validation.
7. BSD-3-Clause; no GPL / source-available deps. `cargo deny check licenses`; list in `docs/LICENCES.md`.
8. Hard stops: irreversible actions, changes to another repo, a gate whose reference cannot be run.
9. Long runs in `tmux`, output to files under `runs/` (ignored). Keep `PROGRESS.md` current.

## Where things are

- `data/real/` — archives + `unpacked/<name>/` (ignored). `data/README.local.md` — study-check results.
- `.ref-env/` — reference environment: PhosKinTime v0.7.3 from git + pinned sbmlsim stack (ignored).
- `bench/` — G4 baseline (`baseline_scipy.py`) and benchmarks. `runs/` — long-run outputs (ignored).
- `schema/` — `phoskintime-core-model/1` JSON Schema. `python/` — Python package (exporter, bindings).
- `crates/` — Rust workspace. `wasm/` — wasm harness. `gates/` — gate scripts; results in `gates/results/`.
- `ACCEPTANCE.md` (tolerances), `GATES.md` (gate status), `docs/` (INTEGRATION, LICENCES, BENCHMARKS).

## Commands

| Task | Command |
|---|---|
| Data check | `python3 tools/check_no_data.py --staged` |
| Reference Python | `.ref-env/bin/python` |
| Rust tests | `cargo test --workspace --release` |
| Licences | `cargo deny check licenses` |
