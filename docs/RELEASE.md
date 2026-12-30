# Release checklist

Nothing here is run until the owner asks for a release (CLAUDE.md rule 2). Prepared 2026-12-30 (decision 42).

## Before the release

1. **Final gate rerun** on the final develop (decision 42, last item), every gate `pass`, owner-accepted, or recorded
   `fail` with the owner's decision; GATES.md and `gates/results/` current. Then the high-effort review.
2. **Licences**: `cargo deny check licenses` (ok on 2026-12-30); `docs/LICENCES.md` lists every dependency of the
   crates, the wheel and `web/`.
3. **No data**: `python3 tools/check_no_data.py` over the tree; `cargo package --list` of every crate and the sdist's
   file list hold no file from `data/`, `runs/` or `.ref-env*`.
4. **Version**: one workspace version (`Cargo.toml` `[workspace.package] version`) and the internal dependencies'
   `version = "..."` (all `0.1.0` now) changed together; `pyproject.toml` reads it (`dynamic = ["version"]`).
5. **Defaults**: simulations SDIRK4 (`SimOptions::default`), fits KenCarp5 (`FitOptions::default`). The flip of the
   simulation default to KenCarp5 (2026-12-30) was reverted by owner decision 54 after the final rerun's G1 failed
   on it; the gates run on SDIRK4.
6. **Changelog**: `CHANGELOG.md`, the release's section dated.

## Publishing (only when asked)

- **crates.io**, in dependency order (each must be on crates.io before the next is packaged):
  `pkt-linalg`, `pkt-model`, `pkt-report`, `pkt-kernels`, `pkt-sbml`, `pkt-trf`, `pkt-sim`, `pkt-app`, `pkt-bif`,
  `pkt-problem`, `pkt-fit`, `phoskintime-core`, `pkt-wasmism` (the crate in `crates/pkt-wasm`; `pkt-wasm` is taken on crates.io), `pkt-standards`, `pkt-cli`. `pkt-capi` is not
  published (`publish = false`; it is built into the wheel). Checked 2026-12-30: `cargo package --workspace --exclude pkt-capi --no-verify`
  packages all 15 crates (721 files, none from `data/`; `pkt-sbml` carries its SBO table). The workflow publishes with
  `cargo publish --workspace --locked`, which takes the dependency order itself.
- **PyPI**: the sdist and cp312-abi3 wheels for Linux x86-64 and aarch64 (manylinux_2_28), macOS arm64 and x86-64,
  Windows x86-64 (decision 52), built and tested by `.github/workflows/release.yml` (started by hand; publishes only
  with its `publish` input). Locally: `tools/nanobind_manylinux.sh` in a fresh work dir. The publishing environment (crates.io secret, PyPI
  trusted publishing) is set up; the release workflow is written at release time, and the owner runs it.
- **Tag** `v<version>` on `main` after `develop` is merged into it, by the owner's request only.
- **PhosKinTime**: after the core is released, its `core-replacement` branch takes the released version as a
  dependency; PR, `main` and tag there only with the owner (CLAUDE.md rule 1).
