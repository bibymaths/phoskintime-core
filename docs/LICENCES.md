# Licences

phoskintime-core is BSD-3-Clause. Its Rust dependencies (normal and build, all features; generated from
`cargo metadata`, checked by `cargo deny check licenses` with `deny.toml`) are all permissive (`libloading`, ISC, with a scoped exception in `deny.toml`; it comes with wgpu, used by the
opt-in `pkt-gpu` crate only):

| crate | version | licence |
|---|---|---|
| adler2 | 2.0.1 | 0BSD OR MIT OR Apache-2.0 |
| allocator-api2 | 0.2.22 | MIT OR Apache-2.0 |
| android_system_properties | 0.1.7 | MIT OR Apache-2.0 |
| anyhow | 1.0.105 | MIT OR Apache-2.0 |
| approx | 0.5.1 | Apache-2.0 |
| arbitrary | 1.5.0 | MIT OR Apache-2.0 |
| arrayvec | 0.7.9 | MIT OR Apache-2.0 |
| ash | 0.38.0+1.3.281 | MIT OR Apache-2.0 |
| autocfg | 1.5.2 | Apache-2.0 OR MIT |
| basin | 4.2.0 | MIT OR Apache-2.0 |
| bit-set | 0.11.1 | Apache-2.0 OR MIT |
| bit-vec | 0.10.2 | Apache-2.0 OR MIT |
| bitflags | 1.3.2 | MIT/Apache-2.0 |
| bitflags | 2.13.2 | MIT OR Apache-2.0 |
| block2 | 0.6.2 | MIT |
| bumpalo | 3.20.4 | MIT OR Apache-2.0 |
| bytemuck | 1.25.2 | Zlib OR Apache-2.0 OR MIT |
| bytemuck_derive | 1.12.1 | Zlib OR Apache-2.0 OR MIT |
| byteorder | 1.5.1 | Unlicense OR MIT |
| cast | 0.3.0 | MIT OR Apache-2.0 |
| cc | 1.16.0 | MIT OR Apache-2.0 |
| cfg-if | 1.0.5 | MIT OR Apache-2.0 |
| cfg_aliases | 0.2.2 | MIT |
| codespan-reporting | 0.13.1 | Apache-2.0 |
| concurrent-queue | 2.5.0 | Apache-2.0 OR MIT |
| cranelift-assembler-x64 | 0.139.1 | Apache-2.0 WITH LLVM-exception |
| cranelift-assembler-x64-meta | 0.139.1 | Apache-2.0 WITH LLVM-exception |
| cranelift-bforest | 0.139.1 | Apache-2.0 WITH LLVM-exception |
| cranelift-bitset | 0.139.1 | Apache-2.0 WITH LLVM-exception |
| cranelift-codegen | 0.139.1 | Apache-2.0 WITH LLVM-exception |
| cranelift-codegen-meta | 0.139.1 | Apache-2.0 WITH LLVM-exception |
| cranelift-codegen-shared | 0.139.1 | Apache-2.0 WITH LLVM-exception |
| cranelift-control | 0.139.1 | Apache-2.0 WITH LLVM-exception |
| cranelift-entity | 0.139.1 | Apache-2.0 WITH LLVM-exception |
| cranelift-frontend | 0.139.1 | Apache-2.0 WITH LLVM-exception |
| cranelift-isle | 0.139.1 | Apache-2.0 WITH LLVM-exception |
| cranelift-jit | 0.139.1 | Apache-2.0 WITH LLVM-exception |
| cranelift-module | 0.139.1 | Apache-2.0 WITH LLVM-exception |
| cranelift-native | 0.139.1 | Apache-2.0 WITH LLVM-exception |
| cranelift-srcgen | 0.139.1 | Apache-2.0 WITH LLVM-exception |
| crc32fast | 1.5.6 | MIT OR Apache-2.0 |
| crossbeam-utils | 0.8.23 | MIT OR Apache-2.0 |
| crunchy | 0.2.4 | MIT |
| defer | 0.2.1 | MIT/Apache-2.0 |
| dispatch2 | 0.3.1 | Zlib OR Apache-2.0 OR MIT |
| dlib | 0.5.3 | MIT |
| document-features | 0.2.12 | MIT OR Apache-2.0 |
| dyn-stack | 0.13.2 | MIT |
| dyn-stack-macros | 0.1.3 | MIT |
| enum-as-inner | 0.6.1 | MIT/Apache-2.0 |
| equator | 0.2.2 | MIT |
| equator | 0.6.0 | MIT |
| equator-macro | 0.2.1 | MIT |
| equator-macro | 0.6.0 | MIT |
| equivalent | 1.0.3 | Apache-2.0 OR MIT |
| faer | 0.24.4 | MIT |
| faer-traits | 0.24.0 | MIT |
| find-msvc-tools | 0.1.18 | MIT OR Apache-2.0 |
| flate2 | 1.2.0 | MIT OR Apache-2.0 |
| fnv | 1.0.7 | Apache-2.0 / MIT |
| foldhash | 0.2.0 | Zlib |
| futures-core | 0.3.34 | MIT OR Apache-2.0 |
| futures-task | 0.3.34 | MIT OR Apache-2.0 |
| futures-util | 0.3.34 | MIT OR Apache-2.0 |
| gemm | 0.19.0 | MIT |
| gemm-c32 | 0.19.0 | MIT |
| gemm-c64 | 0.19.0 | MIT |
| gemm-common | 0.19.0 | MIT |
| gemm-f16 | 0.19.0 | MIT |
| gemm-f32 | 0.19.0 | MIT |
| gemm-f64 | 0.19.0 | MIT |
| generativity | 1.2.1 | MIT OR Apache-2.0 |
| gimli | 0.33.0 | MIT OR Apache-2.0 |
| gl_generator | 0.14.0 | Apache-2.0 |
| glam | 0.14.0 | MIT OR Apache-2.0 |
| glam | 0.15.2 | MIT OR Apache-2.0 |
| glam | 0.16.0 | MIT OR Apache-2.0 |
| glam | 0.17.3 | MIT OR Apache-2.0 |
| glam | 0.18.0 | MIT OR Apache-2.0 |
| glam | 0.19.0 | MIT OR Apache-2.0 |
| glam | 0.20.5 | MIT OR Apache-2.0 |
| glam | 0.21.3 | MIT OR Apache-2.0 |
| glam | 0.22.0 | MIT OR Apache-2.0 |
| glam | 0.23.0 | MIT OR Apache-2.0 |
| glam | 0.24.2 | MIT OR Apache-2.0 |
| glam | 0.25.0 | MIT OR Apache-2.0 |
| glam | 0.27.0 | MIT OR Apache-2.0 |
| glam | 0.28.0 | MIT OR Apache-2.0 |
| glam | 0.29.3 | MIT OR Apache-2.0 |
| glam | 0.30.10 | MIT OR Apache-2.0 |
| glam | 0.31.1 | MIT OR Apache-2.0 |
| glam | 0.32.1 | MIT OR Apache-2.0 |
| glam | 0.33.12 | MIT OR Apache-2.0 |
| glow | 0.18.0 | MIT OR Apache-2.0 OR Zlib |
| glutin_wgl_sys | 0.6.1 | Apache-2.0 |
| gpu-allocator | 0.28.0 | MIT OR Apache-2.0 |
| half | 2.7.1 | MIT OR Apache-2.0 |
| hashbrown | 0.16.1 | MIT OR Apache-2.0 |
| hashbrown | 0.17.2 | MIT OR Apache-2.0 |
| heck | 0.5.0 | MIT OR Apache-2.0 |
| hermit-abi | 0.5.3 | MIT OR Apache-2.0 |
| indexmap | 2.15.0 | Apache-2.0 OR MIT |
| interpol | 0.2.1 | MIT |
| itoa | 1.0.19 | MIT OR Apache-2.0 |
| jni-sys | 0.3.1 | MIT OR Apache-2.0 |
| jni-sys | 0.4.1 | MIT OR Apache-2.0 |
| jni-sys-macros | 0.4.1 | MIT OR Apache-2.0 |
| js-sys | 0.3.107 | MIT OR Apache-2.0 |
| khronos-egl | 6.0.0 | MIT/Apache-2.0 |
| khronos_api | 3.1.0 | Apache-2.0 |
| libc | 0.2.192 | MIT OR Apache-2.0 |
| libloading | 0.8.9 | ISC |
| libm | 0.2.16 | MIT |
| litrs | 1.1.0 | MIT OR Apache-2.0 |
| lock_api | 0.4.14 | MIT OR Apache-2.0 |
| log | 0.4.35 | MIT OR Apache-2.0 |
| mach2 | 0.4.3 | BSD-2-Clause OR MIT OR Apache-2.0 |
| mach2 | 0.6.0 | BSD-2-Clause OR MIT OR Apache-2.0 |
| macro_rules_attribute | 0.2.3 | Apache-2.0 OR MIT OR Zlib |
| macro_rules_attribute-proc_macro | 0.2.3 | Apache-2.0 OR MIT OR Zlib |
| matrixmultiply | 0.3.11 | MIT/Apache-2.0 |
| memchr | 2.8.4 | Unlicense OR MIT |
| memmap2 | 0.9.12 | MIT OR Apache-2.0 |
| minicov | 0.3.8 | Apache-2.0/MIT |
| miniz_oxide | 0.9.1 | MIT OR Zlib OR Apache-2.0 |
| naga | 31.0.1 | MIT OR Apache-2.0 |
| naga-types | 31.0.1 | MIT OR Apache-2.0 |
| nalgebra | 0.32.6 | BSD-3-Clause |
| nalgebra | 0.33.3 | Apache-2.0 |
| nalgebra | 0.34.2 | Apache-2.0 |
| nalgebra | 0.35.0 | Apache-2.0 |
| nalgebra-macros | 0.2.2 | Apache-2.0 |
| nalgebra-macros | 0.3.0 | Apache-2.0 |
| nano-gemm | 0.2.2 | MIT |
| nano-gemm-c32 | 0.2.1 | MIT |
| nano-gemm-c64 | 0.2.1 | MIT |
| nano-gemm-codegen | 0.2.1 | MIT |
| nano-gemm-core | 0.2.1 | MIT |
| nano-gemm-f32 | 0.2.1 | MIT |
| nano-gemm-f64 | 0.2.1 | MIT |
| ndarray | 0.15.6 | MIT OR Apache-2.0 |
| ndarray | 0.16.1 | MIT OR Apache-2.0 |
| ndarray | 0.17.2 | MIT OR Apache-2.0 |
| ndk-sys | 0.6.0+11769913 | MIT OR Apache-2.0 |
| nu-ansi-term | 0.50.3 | MIT |
| num-bigint | 0.4.8 | MIT OR Apache-2.0 |
| num-complex | 0.4.6 | MIT OR Apache-2.0 |
| num-integer | 0.1.47 | MIT OR Apache-2.0 |
| num-rational | 0.4.2 | MIT OR Apache-2.0 |
| num-traits | 0.2.19 | MIT OR Apache-2.0 |
| num_cpus | 1.17.0 | MIT OR Apache-2.0 |
| objc2 | 0.6.5 | MIT |
| objc2-core-foundation | 0.3.2 | Zlib OR Apache-2.0 OR MIT |
| objc2-core-graphics | 0.3.2 | Zlib OR Apache-2.0 OR MIT |
| objc2-encode | 4.1.0 | MIT |
| objc2-foundation | 0.3.2 | MIT |
| objc2-io-surface | 0.3.2 | Zlib OR Apache-2.0 OR MIT |
| objc2-metal | 0.3.2 | Zlib OR Apache-2.0 OR MIT |
| objc2-quartz-core | 0.3.2 | Zlib OR Apache-2.0 OR MIT |
| once_cell | 1.21.4 | MIT OR Apache-2.0 |
| oorandom | 11.1.5 | MIT |
| ordered-float | 5.5.1 | MIT |
| parking_lot | 0.12.5 | MIT OR Apache-2.0 |
| parking_lot_core | 0.9.12 | MIT OR Apache-2.0 |
| paste | 1.0.15 | MIT OR Apache-2.0 |
| pastey | 0.2.4 | MIT OR Apache-2.0 |
| pin-project-lite | 0.2.19 | Apache-2.0 OR MIT |
| pkg-config | 0.3.34 | MIT OR Apache-2.0 |
| pollster | 0.4.0 | Apache-2.0/MIT |
| portable-atomic | 1.15.0 | Apache-2.0 OR MIT |
| portable-atomic-util | 0.2.8 | Apache-2.0 OR MIT |
| ppv-lite86 | 0.2.21 | MIT OR Apache-2.0 |
| presser | 0.3.1 | MIT OR Apache-2.0 |
| private-gemm-x86 | 0.1.22 | MIT |
| proc-macro2 | 1.0.107 | MIT OR Apache-2.0 |
| profiling | 1.0.18 | MIT OR Apache-2.0 |
| pulp | 0.22.3 | MIT |
| pulp-wasm-simd-flag | 0.1.1 | MIT |
| qd | 0.8.0 | MIT |
| quote | 1.0.47 | MIT OR Apache-2.0 |
| rand | 0.10.5 | MIT OR Apache-2.0 |
| rand_chacha | 0.10.1 | MIT OR Apache-2.0 |
| rand_core | 0.10.1 | MIT OR Apache-2.0 |
| rand_distr | 0.6.0 | MIT OR Apache-2.0 |
| range-alloc | 0.1.5 | MIT OR Apache-2.0 |
| raw-cpuid | 11.6.0 | MIT |
| raw-window-handle | 0.6.2 | MIT OR Apache-2.0 OR Zlib |
| raw-window-metal | 1.1.0 | MIT OR Apache-2.0 |
| rawpointer | 0.2.1 | MIT/Apache-2.0 |
| reborrow | 0.5.5 | MIT |
| redox_syscall | 0.5.18 | MIT |
| regalloc2 | 0.15.4 | Apache-2.0 WITH LLVM-exception |
| region | 3.0.2 | MIT |
| renderdoc-sys | 1.1.0 | MIT OR Apache-2.0 |
| roxmltree | 0.21.3 | MIT OR Apache-2.0 |
| rustc-hash | 1.1.0 | Apache-2.0/MIT |
| rustc-hash | 2.1.5 | Apache-2.0 OR MIT |
| rustversion | 1.0.23 | MIT OR Apache-2.0 |
| safe_arch | 0.7.4 | Zlib OR Apache-2.0 OR MIT |
| same-file | 1.0.6 | Unlicense/MIT |
| scopeguard | 1.2.0 | MIT OR Apache-2.0 |
| seq-macro | 0.3.6 | MIT OR Apache-2.0 |
| serde | 1.0.230 | MIT OR Apache-2.0 |
| serde_core | 1.0.230 | MIT OR Apache-2.0 |
| serde_derive | 1.0.230 | MIT OR Apache-2.0 |
| serde_json | 1.0.157 | MIT OR Apache-2.0 |
| shlex | 2.0.1 | MIT OR Apache-2.0 |
| simba | 0.8.1 | Apache-2.0 |
| simba | 0.9.1 | Apache-2.0 |
| simba | 0.10.2 | Apache-2.0 |
| simd-adler32 | 0.3.10 | MIT |
| slab | 0.4.12 | MIT |
| slotmap | 1.1.1 | Zlib |
| smallvec | 1.16.7 | MIT OR Apache-2.0 |
| spirv | 0.4.0+sdk-1.4.341.0 | Apache-2.0 |
| stable_deref_trait | 1.2.1 | MIT OR Apache-2.0 |
| static_assertions | 1.1.0 | MIT OR Apache-2.0 |
| syn | 1.0.109 | MIT OR Apache-2.0 |
| syn | 2.0.119 | MIT OR Apache-2.0 |
| syn | 3.0.10 | MIT OR Apache-2.0 |
| sysctl | 0.6.0 | MIT |
| target-lexicon | 0.13.6 | Apache-2.0 WITH LLVM-exception |
| thiserror | 1.0.69 | MIT OR Apache-2.0 |
| thiserror | 2.0.28 | MIT OR Apache-2.0 |
| thiserror-impl | 1.0.69 | MIT OR Apache-2.0 |
| thiserror-impl | 2.0.28 | MIT OR Apache-2.0 |
| tinyvec | 1.13.3 | Zlib OR Apache-2.0 OR MIT |
| tokio | 1.55.0 | MIT |
| typed-path | 0.12.4 | MIT OR Apache-2.0 |
| typenum | 1.20.1 | MIT OR Apache-2.0 |
| unicode-ident | 1.0.27 | (MIT OR Apache-2.0) AND Unicode-3.0 |
| unicode-normalization | 0.1.26 | (MIT OR Apache-2.0) AND Unicode-3.0 |
| unicode-width | 0.2.3 | MIT OR Apache-2.0 |
| version_check | 0.9.5 | MIT/Apache-2.0 |
| walkdir | 2.5.1 | Unlicense/MIT |
| wasm-bindgen | 0.2.130 | MIT OR Apache-2.0 |
| wasm-bindgen-futures | 0.4.80 | MIT OR Apache-2.0 |
| wasm-bindgen-macro | 0.2.130 | MIT OR Apache-2.0 |
| wasm-bindgen-macro-support | 0.2.130 | MIT OR Apache-2.0 |
| wasm-bindgen-shared | 0.2.130 | MIT OR Apache-2.0 |
| wasm-bindgen-test | 0.3.80 | MIT OR Apache-2.0 |
| wasm-bindgen-test-macro | 0.3.80 | MIT OR Apache-2.0 |
| wasm-bindgen-test-shared | 0.2.130 | MIT OR Apache-2.0 |
| wasmtime-internal-core | 52.0.1 | Apache-2.0 WITH LLVM-exception |
| wasmtime-internal-jit-icache-coherence | 52.0.1 | Apache-2.0 WITH LLVM-exception |
| wayland-sys | 0.31.11 | MIT |
| web-sys | 0.3.107 | MIT OR Apache-2.0 |
| web-time | 1.1.0 | MIT OR Apache-2.0 |
| wgpu | 31.0.1 | MIT OR Apache-2.0 |
| wgpu-core | 31.0.1 | MIT OR Apache-2.0 |
| wgpu-core-deps-apple | 31.0.1 | MIT OR Apache-2.0 |
| wgpu-core-deps-emscripten | 31.0.1 | MIT OR Apache-2.0 |
| wgpu-core-deps-linux-android-bsd | 31.0.1 | MIT OR Apache-2.0 |
| wgpu-core-deps-windows | 31.0.1 | MIT OR Apache-2.0 |
| wgpu-hal | 31.0.1 | MIT OR Apache-2.0 |
| wgpu-naga-bridge | 31.0.1 | MIT OR Apache-2.0 |
| wgpu-sync | 31.0.1 | MIT OR Apache-2.0 |
| wgpu-types | 31.0.1 | MIT OR Apache-2.0 |
| wide | 0.7.33 | Zlib OR Apache-2.0 OR MIT |
| wide | 1.8.0 | Zlib OR Apache-2.0 OR MIT |
| winapi-util | 0.1.11 | Unlicense OR MIT |
| windows | 0.62.2 | MIT OR Apache-2.0 |
| windows-collections | 0.3.2 | MIT OR Apache-2.0 |
| windows-core | 0.62.2 | MIT OR Apache-2.0 |
| windows-future | 0.3.2 | MIT OR Apache-2.0 |
| windows-implement | 0.60.2 | MIT OR Apache-2.0 |
| windows-interface | 0.59.3 | MIT OR Apache-2.0 |
| windows-link | 0.2.1 | MIT OR Apache-2.0 |
| windows-numerics | 0.3.1 | MIT OR Apache-2.0 |
| windows-result | 0.4.1 | MIT OR Apache-2.0 |
| windows-strings | 0.5.1 | MIT OR Apache-2.0 |
| windows-sys | 0.52.0 | MIT OR Apache-2.0 |
| windows-sys | 0.61.2 | MIT OR Apache-2.0 |
| windows-targets | 0.52.6 | MIT OR Apache-2.0 |
| windows-threading | 0.2.1 | MIT OR Apache-2.0 |
| windows_aarch64_gnullvm | 0.52.6 | MIT OR Apache-2.0 |
| windows_aarch64_msvc | 0.52.6 | MIT OR Apache-2.0 |
| windows_i686_gnu | 0.52.6 | MIT OR Apache-2.0 |
| windows_i686_gnullvm | 0.52.6 | MIT OR Apache-2.0 |
| windows_i686_msvc | 0.52.6 | MIT OR Apache-2.0 |
| windows_x86_64_gnu | 0.52.6 | MIT OR Apache-2.0 |
| windows_x86_64_gnullvm | 0.52.6 | MIT OR Apache-2.0 |
| windows_x86_64_msvc | 0.52.6 | MIT OR Apache-2.0 |
| xml-rs | 0.8.29 | MIT |
| zerocopy | 0.8.66 | BSD-2-Clause OR Apache-2.0 OR MIT |
| zerocopy-derive | 0.8.66 | BSD-2-Clause OR Apache-2.0 OR MIT |
| zip | 7.4.0 | MIT |
| zmij | 1.0.23 | MIT |

The optional `jit` feature (pkt-kernels, forwarded by pkt-sim, phoskintime-core and pkt-cli; x86-64 only) adds
Cranelift (`cranelift-*`, `regalloc2`, `target-lexicon`, `wasmtime-internal-*`: Apache-2.0 WITH LLVM-exception, a
permissive licence whose exception only adds permissions; allowed in `deny.toml`) and the crates they use, all listed
above. Without the feature none of them is built.

Test-only, wasm32 only: the dev-dependency `wasm-bindgen-test` 0.3.80 of pkt-kernels and pkt-wasm (their
`tests/wasm_*.rs`, run under Node with `wasm-bindgen-test-runner`) adds `wasm-bindgen-test`,
`wasm-bindgen-test-macro`, `wasm-bindgen-futures`, `cast` (MIT OR Apache-2.0), `wasm-bindgen-test-shared` 0.2.130
(MIT OR Apache-2.0), `nu-ansi-term` 0.50.3 and `oorandom` 11.1.5 (MIT); none is built by a native build or packaged.
`Cargo.lock` also lists `minicov`, `tokio`, `cc`, `shlex` and `find-msvc-tools` for it, which are not built (behind
a coverage cfg or for other hosts).

pkt-problem depends on `libm` directly too, for the priors' transcendentals (`crates/pkt-problem/src/prior.rs`); the
same crate and version, nothing added.

The Python bindings (`crates/pkt-capi`, a member of the workspace, and the C++ module `bindings/nanobind`) add no
third-party Rust crate: `pkt-capi` depends on workspace crates (the core with its `jit` feature, `pkt-sbml`,
`pkt-report`, `pkt-bif`), `serde_json` and `libm` 0.2.16 (MIT, listed above; for `libm_from_scale`). What the C++
module adds is under "Python bindings: nanobind" below.

The Python package depends on numpy only. Its `test` extra adds pytest (MIT) and jsonschema (MIT; with attrs,
jsonschema-specifications, referencing and rpds-py, all MIT), which the tests import; the backend imports jsonschema
only where it is installed (sbmlsim depends on it), to raise its `ValidationError` as sbmlsim does. Neither is
packaged.

Data compiled into the crates: `crates/pkt-fit/src/sobol_directions.bin`, the Sobol' direction numbers of the first
2048 dimensions as SciPy ships them (`scipy/stats/_sobol_direction_numbers.npz`; SciPy is BSD-3-Clause and the
table is distributed under its authors' BSD-style licence, as bundled with SciPy). Written by
`tools/sobol_directions.py`. That licence's notice is reproduced verbatim in `crates/pkt-fit/LICENSE-sobol-directions`,
which is packaged with the crate.

Ported code: `crates/pkt-trf` is a port of SciPy 1.18.1's trust-region-reflective least squares
(`scipy/optimize/_lsq/trf.py`, the helpers it uses in `common.py` and the input checks of `least_squares.py`).
SciPy is BSD-3-Clause; its copyright and licence notice is reproduced verbatim in `crates/pkt-trf/LICENSE-SciPy`
(the first section of SciPy's `LICENSE.txt`), which is packaged with the crate. The crate adds no dependency (faer is
listed above).

`crates/pkt-fit/src/gsa.rs` `direction_numbers` is adapted from SciPy 1.18.1's `scipy/stats/_sobol.pyx`
(`_initialize_v`, BSD-3-Clause); the same notice is in `crates/pkt-fit/LICENSE-SciPy`.

Derived code (owner decision 2026-12-28, `ACCEPTANCE.md`): `crates/pkt-bif` contains the source of bifurcata-rs
0.1.0 (<https://github.com/sys-bio/bifurcata-rs>, commit `b30aa09ea80e3e33a7cef1d9017e38c538748010`, 2026-12-04; not on crates.io, so vendored
rather than a dependency), MIT. Its licence notice is reproduced verbatim in `crates/pkt-bif/LICENSE-bifurcata` and
its README in `crates/pkt-bif/README-bifurcata.md`, both packaged with the crate; the crate's licence field is
`BSD-3-Clause AND MIT`. Vendored: `src/` (all modules but the Antimony reader `antimony.rs`), `src/bin/bifurcata.rs`,
`tests/` (all but `lab2.rs`, `pp2.rs`, which need the Antimony reader), `examples/` (all but `antimony.rs`), module
layout kept. Not vendored: the optional git dependency on websim's model crate (feature `antimony`), the `.ant`
models, upstream's docs and CI. Changes for the core are marked `pkt-bif:` in the source and listed in the crate
documentation (`src/lib.rs`). Its dependencies are faer 0.24 and serde_json, both listed above (upstream's
serde_json `preserve_order` feature is not enabled, so indexmap is not added by it).

## Published method coefficients

Coefficients of published integration methods, generated into `crates/pkt-sim/src/integrate/` by scripts in
`tools/` that parse the sources (never run them); no code is ported.

| file | generator | source | licence of the source |
|---|---|---|---|
| `tableaux.rs` | `gen_tableaux.py` | diffrax `_solver/*.py`; SciPy `integrate/_ivp` | Apache-2.0; BSD-3-Clause |
| `dense_coeffs.rs` | `gen_dense.py` | diffrax `_solver/kencarp{3,4,5}.py` (KenCarp continuous extensions) | Apache-2.0 |
| `tableaux_2019.rs` | `gen_kencarp2019.py` | OrdinaryDiffEqSDIRK `src/sdirk_tableaus.jl` (KenCarp47, KenCarp58) | MIT |
| `rodas_coeffs.rs` | `gen_rodas.py` | OrdinaryDiffEqRosenbrock `src/rosenbrock_tableaus.jl` (Rodas4P, Rodas5P) | MIT |

The coefficients are those of the papers each file names (Kennedy-Carpenter 2001/2003 and 2019, Steinebach 1995
and 2023); the licences of the files they were read from were read (2026-12-31: OrdinaryDiffEq `LICENSE.md`, MIT
"Expat").

## Reports: `pkt-report`

The renderers add `unicode-normalization` 0.1 ((MIT OR Apache-2.0) AND Unicode-3.0), with `tinyvec` (Zlib OR
Apache-2.0 OR MIT) and `tinyvec_macros` (MIT OR Apache-2.0 OR Zlib), and use `unicode-ident` (listed above).

No Typst compiler and no fonts are bundled: the Typst crates compile in data under GPL-2.0-or-later (Slovak
hyphenation patterns), MPL and LPPL (other patterns) and CC BY-SA 3.0 (citation styles) which no feature removes
(owner decision 2026-12-28). `compile_pdf` runs a Typst the user installed (the `typst` Python package, Apache-2.0,
or a `typst` executable); it is not a dependency of the package. `gates/r1_report.py` scans the built wheel for the
texts of those licences.

## Adapted from sbmlsim / sbmlsim-core

sbmlsim 0.84.0 declares `MIT AND CC-BY-SA-3.0` (the code is MIT; CC-BY-SA covers a bundled citation style).
sbmlsim-core 0.99.0 is MIT. None of sbmlsim's bundled resources (citation style, model XML, licence texts) is used
here. Nothing from sbmlsim-web is in this repository. No code of either project was ported: every row below is a
formula, constant, message or data format **matched by reimplementation**, so no notice file of theirs is needed.
Only the Python sources of the installed packages can be compared; sbmlsim-core's compiled Rust was not read.

"Contract" means needed for PhosKinTime compatibility (`ACCEPTANCE.md` G2/G3, `docs/INTEGRATION.md`); "free" means
phoskintime-core could choose otherwise.

| phoskintime-core | what | origin (project, version, module:function, licence) | kind | contract or free |
|---|---|---|---|---|
| `crates/pkt-report` `latex.rs`, `typst_source.rs`, `render.rs` | the LaTeX and Typst text of a report, the escape tables, the label errors; byte for byte | sbmlsim 0.84.0 `report/render.py` (MIT) | behaviour matched (read from source; the symbol tables and templates reproduced) | contract (R1) |
| `python/phoskintime_core/report` | the document model's classes, fields and checks, the renderers' names | sbmlsim 0.84.0 `report/document.py`, `report/render.py` (MIT) | behaviour matched (interface, read from source); message text copied verbatim | contract (R1) |
| `crates/pkt-problem/src/problem.rs` `terms` | correlated priors: whitened rows `L⁻¹ z` after the independent rows | sbmlsim 0.84.0 `fit/priors.py:JointPrior`, `_Correlated.whitened` (MIT); Gaussian copula, a textbook method | behaviour matched | contract (G2, pooled `fixed_tau` export) |
| `crates/pkt-problem/src/problem.rs` `correlation` | refusals of a correlation (normal priors, \|ρ\| < 1, positive definite) | sbmlsim 0.84.0 `fit/priors.py:_correlated_term` (MIT) | behaviour matched | free |
| `python/phoskintime_core/petab_import.py` | `prior_correlation` pairs `[a, b, ρ]` of `prior_correlation.json` | written by PhosKinTime for sbmlsim 0.84.0 `prior_correlation` (MIT) | behaviour matched (data format) | contract |
| `crates/pkt-cli/src/fit_cmd.rs` `x_of`, `run_x` | reads starts and fitted x from sbmlsim run files | sbmlsim 0.84.0 fit result JSON (MIT) | behaviour matched (data format) | contract (G2/G3 use the reference's starts) |
| `crates/pkt-problem/src/prior.rs` `Prior` | the eight PEtab v1 prior types as densities of the linear value, truncation at the bounds, the uniform clipped to them, the library's defaults for empty parameters | petab 0.11 `petab/v1/priors.py`, `petab/v1/distributions.py` (MIT), read from source | behaviour matched (reimplemented with libm; `gates/priors_petab.py` compares with the library) | contract (ACCEPTANCE.md "Priors, one method") |
| `crates/pkt-fit/src/fit.rs` `FitOptions` | `ftol` = `xtol` = `gtol` = 1e-8 | SciPy `least_squares` default (BSD-3-Clause); sbmlsim 0.84.0 `fit/optimization.py:LEAST_SQUARES_TOLERANCE` (MIT) uses it | behaviour matched | free (the G3 runs pass 1e-12) |
| `crates/pkt-fit/src/fit.rs` `fit_start_held` | `max_nfev` 100 per estimated parameter | SciPy TRF default (BSD-3-Clause); sbmlsim 0.84.0 `fit/optimization.py:optimizer_metadata` (MIT) | behaviour matched | free (same budget as the reference in the G3 runs) |
| `crates/pkt-fit/src/laplace.rs` `laplace` | precision `JᵀJ` + prior Hessian, pseudo-inverse covariance | textbook Laplace approximation; sbmlsim 0.84.0 `fit/posterior.py`, `fit/fisher.py` (MIT) | behaviour matched; exact prior Hessian and rank rule differ | contract (G3 Laplace, not run) |
| `crates/pkt-fit/src/bands.rs` `posterior_json` | `posterior.json` keys, refusals, 95 % past-a-bound check | sbmlsim 0.84.0 `fit/posterior.py:ParameterPosterior.to_dict` (MIT) | behaviour matched | contract (PhosKinTime reads the file; no gate) |
| `crates/pkt-fit/src/bands.rs` `posterior_json` | wording of the two `problems` messages | sbmlsim-core 0.99.0 (MIT), compiled module | message text matched | free |
| `crates/pkt-fit/src/profile.rs` `ProfileSettings` | steps 0.1 (0.01 to 1), factor 2, cost fraction 0.2 | sbmlsim 0.84.0 `fit/identifiability.py:ProfileSettings` (MIT), by way of PhosKinTime's `profile_walk.py` | behaviour matched (constants) | contract (G3 profiles agree within the reference's step, not run) |
| `crates/pkt-fit/src/gsa.rs` `saltelli`, `sobol_indices` | Saltelli design layout, S1 / ST / S2, bootstrap intervals, constant-output guard | SALib (MIT) `sample/sobol.py`, `analyze/sobol.py`; sbmlsim-core 0.99.0 `sensitivity` (MIT) is the test reference | behaviour matched | free (no gate) |
| `crates/pkt-fit/src/gsa.rs` `morris_sample`, `morris_effects` | Morris trajectories, `mu`, `mu_star`, `sigma`, interval | SALib (MIT) `sample/morris`, `analyze/morris.py`; sbmlsim-core 0.99.0 (MIT) is the test reference | behaviour matched | free (no gate) |
| `crates/pkt-fit/src/gsa.rs` `morris_select`, parameter groups | Ruano local optimisation; grouped Saltelli and Morris | SALib (MIT) `sample/morris/local.py`, `strategy.py`, `analyze/morris.py` | behaviour matched | free (no gate) |
| `crates/pkt-fit/src/gsa.rs` `fast_sample`, `fast_indices`, `lhs` | extended FAST design and indices, Latin hypercube | SALib (MIT) `sample/fast_sampler.py`, `analyze/fast.py`, `sample/latin.py` | behaviour matched | free (no gate) |
| `crates/pkt-fit/src/gsa.rs` `direction_numbers`, `sobol_sequence` | Sobol' sequence bit for bit | SciPy 1.18.1 `stats/_sobol.pyx` (BSD-3-Clause); sbmlsim-core offers the same sequence | code adapted (from SciPy, not sbmlsim) | free (no gate) |
| `python/phoskintime_core/backend.py` `FAILED_RESIDUAL`, `CoreProblem._sanitized` | failure residual 1e3; a residual which is not finite fails the evaluation | sbmlsim 0.84.0 `fit/optimization.py:LIKELIHOOD_FAILURE_RESIDUAL`, `_sanitized` (MIT) | behaviour matched (read from source) | contract (PhosKinTime's fits see sbmlsim's failures) |
| `python/phoskintime_core/backend.py` `CoreProblem._failed`, `_sbmlsim_sign`, `_out_of_bounds` | rows of a failed experiment (1e3, Jacobian 0), the others computed; residual sign; prior rows outside the bounds (1e3, Jacobian NaN) | sbmlsim-core 0.99.0, compiled module (MIT) | behaviour matched (rule measured on invented problems) | contract |
| `python/phoskintime_core/backend.py` `Settings`, `_tolerance`, `_SCALES`, `Parameter` | settings' field names (frozen), absolute tolerance fields, scale names, the parameter attributes PhosKinTime reads | sbmlsim 0.84.0 `fit/options.py:FitSettings`, `ParameterScaleType`, `model/tolerances.py:AbsoluteTolerance`, `fit/objects.py:FitParameter` (MIT) | behaviour matched (interface, read from source) | contract |
| `python/phoskintime_core/backend.py` `CoreProblem.start_values` | signature, defaults, `None` per run of another algorithm; the seed check and its message | sbmlsim 0.84.0 `fit/optimization.py:OptimizationProblem.start_values`, `fit_seed` (MIT) | behaviour matched (read from source); message text copied verbatim | contract |
| `python/phoskintime_core/backend.py` `CoreProblem.cost_least_square` | cost ½ Σ r² − offset (the core's nll: the priors as PEtab's densities, truncated at the bounds) | sbmlsim 0.84.0 `fit/optimization.py:OptimizationProblem.cost_least_square`, `fit/priors.py:JointPrior.offset` (MIT) | behaviour matched (read from source, measured) | contract |
| `python/phoskintime_core/backend.py` `sbmlsim_scales`, `_log_normal_prior` | scale of a PEtab v2 parameter (`lin` where the lower bound is not positive); conversion of v1 `parameterScale*` priors | sbmlsim 0.84.0 `fit/petab_v2/reader.py:PetabReader._scale_of` (MIT); petab 0.11.0 `petab/v2/petab1to2.py:v1v2_parameter_df` (MIT) | behaviour matched (read from source) | contract (PhosKinTime's sbmlsim steps read the v2 conversion) |
| `python/phoskintime_core/backend.py` `CoreProblem._use` | start value clipped into the bounds, and the warning | sbmlsim 0.84.0 `fit/petab_v2/reader.py:PetabReader.fit_parameters` (MIT) | behaviour matched; message text copied verbatim | free (a log line) |
| `python/phoskintime_core/backend.py` `_uniform_rows`, `CoreProblem._with_uniform_rows` | a uniform prior's row `sqrt(c − 2 log p)`, 1e3 where the density is 0, the value clipped into the bounds, its difference quotient | sbmlsim 0.84.0 `fit/priors.py:JointPrior.residuals` (MIT); sbmlsim-core 0.99.0, compiled module (MIT) | behaviour matched (row read from source; values and quotient measured) | contract (PhosKinTime's flat priors) |
| `python/phoskintime_core/backend.py` `_sbmlsim_refused_prior`, `PriorRefusedError` | refusal of a normal or log-normal prior (rule reconstructed from 279 outcomes), its message | sbmlsim-core 0.99.0, compiled module (MIT); prefix sbmlsim 0.84.0 `fit/core_problem.py:REFUSED_PROBLEM` (MIT) | behaviour matched (rule measured); message text copied verbatim | free (PhosKinTime's exports do not reach it) |
| `python/phoskintime_core/backend.py` `SBMLSIM_PETAB_OPID`, `_sbmlsim_opid` | the problem's id: the extension's, the problem's, else `PetabExperiment` | sbmlsim 0.84.0 `fit/petab_v2/reader.py:PetabReader.__init__` (MIT) | behaviour matched (read from source) | contract (messages and `posterior.json` name the problem) |
| `python/phoskintime_core/backend.py` `_PETAB_ID`, `_PETAB_ID_SCHEMA`, `_id_pattern_error`, `PetabIdError` | the id pattern and its schema; the errors of an id that is no string or fails the pattern | petab 0.11.0 `petab/schemas/petab_schema.v2.0.0.yaml`, `petab/v2/core.py:ProblemConfig` (MIT), as sbmlsim 0.84.0 (MIT) raises them; jsonschema (MIT) | pattern and schema text copied verbatim; error classes and text measured | free (PhosKinTime's exports have no id) |
| `python/phoskintime_core/backend.py` `FisherResult`, `fisher_information`, `_no_step` | fields, signature, the `step` argument | sbmlsim 0.84.0 `fit/fisher.py:FisherInformation`, `fisher_information` (MIT) | behaviour matched (interface, read from source) | contract |
| `python/phoskintime_core/backend.py` `_check_fisher_matrix`, `_rust_exp` | checks of a given matrix in sbmlsim's order and classes, the symmetry threshold, the messages | sbmlsim 0.84.0 `fit/fisher.py:FisherInformation.to_dict`, `_fingerprint` (MIT); sbmlsim-core 0.99.0 `fisher_decomposition`, compiled module (MIT) | behaviour matched (read from source; rule measured); message text copied verbatim | free (PhosKinTime gives no fisher) |
| `python/phoskintime_core/backend.py` `_check_fisher`, `_simulated` | identity of a given fisher (relative 1e-12) and its message; the message of a failed simulation | sbmlsim-core 0.99.0, compiled module (MIT) | behaviour matched (rule measured); message text copied verbatim | free |
| `python/phoskintime_core/backend.py` `posterior_laplace`, `LaplacePosterior`, `SBMLSIM_RANK_TOLERANCE`, `_unconstrained`, `_point` | signature, order of the checks, rank test and its default 1e-8, its message, the mean, the fields, `write` | sbmlsim 0.84.0 `fit/posterior.py:posterior_laplace`, `ParameterPosterior` (`mean`, `write`), `fit/fisher.py:DEFAULT_RANK_TOLERANCE` (MIT); sbmlsim-core 0.99.0 `stats_posterior_laplace`, compiled module (MIT) | behaviour matched (read from source; rank test and order measured); message text copied verbatim | contract (G3 Laplace) |
| `python/phoskintime_core/backend.py` `_laplace_prior_points`, `_PRIOR_STEP`; `crates/pkt-capi/src/misc.rs` `libm_to_scale`, `libm_from_scale` | the prior Hessian's stencil (step 1e-4, centre moved inside libm's box), its refusal and message, libm's x | sbmlsim 0.84.0 `fit/posterior.py:PRIOR_STEP` (MIT); sbmlsim-core 0.99.0 `stats_posterior_laplace`, compiled module, which links libm 0.2.16 (MIT) | behaviour matched (step read from source; stencil measured); message text copied verbatim | contract (PhosKinTime's ℓ = ln θ reaches it) |
| `python/phoskintime_core/backend.py` `_laplace_problems`, `_AT_BOUND`, `_Z95` | the two problems of a Laplace posterior: at a bound (1e-3 of the width), 95 % interval past a bound | sbmlsim-core 0.99.0, compiled module (MIT); SciPy `norm.ppf(0.975)` (BSD-3-Clause) | behaviour matched (rule measured); message text copied verbatim | free (logged and written, not read back) |
| `crates/pkt-capi/src/laplace.rs` `posterior_json` | `posterior.json` keys (by way of `pktcore::bands::posterior_json`) | sbmlsim 0.84.0 `fit/posterior.py:ParameterPosterior.to_dict` (MIT) | behaviour matched (data format) | contract (PhosKinTime reads the file) |

The rows from `python/phoskintime_core/backend.py` and `crates/pkt-capi` are the Python bindings' (the backend's purpose is sbmlsim's surface, so most are contract). "Read from source": reimplemented after reading sbmlsim's (or petab's) Python source; "measured": sbmlsim-core's compiled module (no source read), the rule measured on invented problems. No code of sbmlsim, sbmlsim-core or petab was ported; short message texts and the id's schema text are copied verbatim, as noted in the code. Notes at each place in `python/phoskintime_core/backend.py` and `crates/pkt-capi/src`.

Files that call sbmlsim / sbmlsim-core as the reference without copying it: `bench/baseline_scipy.py`,
`gates/g2_objective.py`, `gates/g2_reference_check.py`, `gates/g3_fit.py`, `tools/gsa_reference.py` (its output is
`crates/pkt-fit/tests/fixtures/gsa_reference.json`, from invented inputs).

## Data shipped: the SBO term hierarchy

`crates/pkt-sbml/data/sbo/sbo_is_a.txt` (packaged with pkt-sbml; read by the validator's SBO rules) is the is-a
hierarchy of the Systems Biology Ontology, per term its `is_a` parents and its name, unmodified from the official
release: [EBI-BioModels/SBO](https://github.com/EBI-BioModels/SBO) `SBO_OBO.obo` at commit
`2143b2973f8912db9d4324a4fe543aabcd8f8ba7` (2023-05-16; owl:versionInfo "28:08:2021 03:13"), licence **Artistic
License 2.0**, whose text ships next to the file (`crates/pkt-sbml/data/sbo/LICENSE`). The file's header records the
source URL, release and the release file's sha256. It is generated by `tools/sbo_hierarchy.py generate` from the
release downloaded into `data/references/sbo/` (not committed); `tools/sbo_hierarchy.py check` regenerates it and
compares the is-a relations. Nothing is taken from libSBML's compiled SBO table (LGPL). A newer release can be given at
run time (`validate_with`).

Not used and never packaged: libsbml (LGPL; the exporter imports it only where PhosKinTime is installed),
Kinase Library data (CC BY-NC-SA), DoRothEA (GPL-3).

## Browser engine (`web/`)

| what | version | licence | shipped? |
|---|---|---|---|
| `coi-serviceworker` (Guido Zuidhof and contributors), `web/coi-serviceworker.js` | 0.1.7 | MIT (header kept in the file) | yes: in the wheel and exported bundles |
| `playwright`, `playwright-core` (npm, `web/test/package.json` devDependencies) | 1.65.1 | Apache-2.0 | no: test-only (`gates/b9_browser.py`, `web/test/app.mjs`) |

The front end (`web/index.html`, `web/app/`) is plain JavaScript modules and SVG: no framework and no plotting
library. The vendored file is the npm package's (copied from the alignwave repository, its comment about that app replaced).
The browsers Playwright downloads stay in the user's cache (`~/.cache/ms-playwright`) and are never packaged.

## Python bindings: nanobind

| what | version | licence | linked / shipped? |
|---|---|---|---|
| nanobind | 3.1.0 | BSD-3-Clause | yes: compiled into the extension module |
| tsl::robin_map (bundled with nanobind) | as in nanobind 3.1.0 | MIT | yes: headers compiled in |
| scikit-build-core | 1.2.1 | Apache-2.0 | no: build backend |
| cbindgen | 0.29.4 | MPL-2.0 | no: **build tool only** (a system binary that writes `pkt_capi.h`); not a Cargo dependency, never linked or packaged |

Release build tools of the manylinux wheel (`tools/nanobind_manylinux.sh`). None is a
dependency of the package or of the repository, and none of them is in the wheel or the sdist:

| what | licence | use |
|---|---|---|
| PyPA `manylinux_2_28_x86_64` image (quay.io/pypa) | MIT (the image's scripts; its system packages have their own, GPL toolchain included) | the glibc 2.28 build environment |
| auditwheel (in the image) | MIT | checks the wheel and tags it `manylinux_2_28` |
| patchelf (in the image, used by auditwheel) | GPL-3.0-or-later | a program auditwheel runs; nothing of it is linked or shipped |
| CMake (in the image) | BSD-3-Clause | runs the build |
| Apptainer | BSD-3-Clause | runs the image |
| bubblewrap | LGPL-2.0-or-later | runs the unpacked image where Apptainer may not create a user namespace; a program, not linked |

The wheel links only the system's glibc, libm, libstdc++ and libgcc_s (the manylinux policy): no library is copied
into it.
