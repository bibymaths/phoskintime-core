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
5. **Defaults**: the simulation default method is still `Sdirk4` in `SimOptions::default` (fits use KenCarp5);
   the owner decided it flips to KenCarp5 before the release (memory: defaults KenCarp5 + ptrf). Flip it with the
   tests that read the default renamed to name their method, and rerun the gates.
6. **Changelog**: `CHANGELOG.md`, the release's section dated.

## Publishing (only when asked)

- **crates.io**, in dependency order (each must be on crates.io before the next is packaged):
  `pkt-linalg`, `pkt-model`, `pkt-report`, `pkt-kernels`, `pkt-sbml`, `pkt-trf`, `pkt-sim`, `pkt-bif`,
  `pkt-problem`, `pkt-fit`, `phoskintime-core`, `pkt-wasm`, `pkt-standards`, `pkt-cli`. `pkt-capi` is not
  published (`publish = false`; it is built into the wheel). Checked 2026-12-30: `cargo package` of the leaf crates
  `pkt-linalg`, `pkt-model`, `pkt-report` succeeds; the others need their dependencies on crates.io first.
- **PyPI**: the sdist (`uv build --sdist`) and manylinux_2_28 x86-64 wheels (`tools/nanobind_manylinux.sh`, release
  profile with `PKT_FEATURES=jit`), each built in a fresh work dir. The publishing environment (crates.io secret, PyPI
  trusted publishing) is set up; the release workflow is written at release time, and the owner runs it.
- **Tag** `v<version>` on `main` after `develop` is merged into it, by the owner's request only.
- **PhosKinTime**: after the core is released, its `core-replacement` branch takes the released version as a
  dependency; PR, `main` and tag there only with the owner (CLAUDE.md rule 1).
