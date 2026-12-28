//! wasm32 only: the engine at 4 and 8 lanes gives the same bits with the simd128 kernels as with the portable ones
//! (the request's `"portable": true`), on a small invented model whose tapes use pow, division, exp, a comparison and
//! a selection. Run under Node with wasm-bindgen-test-runner:
//!
//! ```text
//! CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUNNER=wasm-bindgen-test-runner RUSTFLAGS="-C target-feature=+simd128" \
//!     cargo test -p pkt-wasm --release --target wasm32-unknown-unknown --test wasm_engine [--features simd128-wide]
//! ```
#![cfg(target_arch = "wasm32")]

use pkt_wasm::engine::Engine;
use serde_json::{json, Value};
use wasm_bindgen_test::wasm_bindgen_test;

/// Hill-type conversion of `s` into `p`, with a switched, damped removal of `p`.
const MODEL: &str = r#"{"format": "phoskintime-core-model/1", "id": "hill", "source": {},
  "constants": [{"id": "vmax", "value": 2.0}, {"id": "km", "value": 0.5}, {"id": "h", "value": 2.5},
                {"id": "k", "value": 0.3}],
  "discrete": [], "states": [{"id": "s", "initial": 5.0}, {"id": "p", "initial": 0.0}],
  "assignments": [], "initial_assignments": [], "reactions": [],
  "rate_rules": [
    {"target": "s", "math": ["neg", ["/", ["*", "vmax", ["pow", "s", "h"]], ["+", ["pow", "km", "h"], ["pow", "s", "h"]]]]},
    {"target": "p", "math": ["-", ["/", ["*", "vmax", ["pow", "s", "h"]], ["+", ["pow", "km", "h"], ["pow", "s", "h"]]],
                                  ["piecewise", ["*", "k", "p", ["exp", ["neg", "s"]]], ["gt", "p", 1.0], ["*", 0.5, "k", "p"]]]}],
  "events": [], "observables": [], "breakpoints": []}"#;

fn run(e: &Engine, req: Value) -> Value {
    serde_json::from_str(&e.simulate(&req.to_string()).unwrap()).unwrap()
}

#[wasm_bindgen_test]
fn simd128_equals_portable_at_4_and_8_lanes() {
    let e = Engine::new(MODEL).unwrap();
    let cases: Vec<Value> = (0..11)
        .map(|q| json!({"name": format!("c{q}"),
                        "constants": {"vmax": 1.0 + 0.3 * q as f64, "h": 1.0 + 0.25 * q as f64},
                        "times": [0.0, 0.25, 1.0, 3.0, 10.0], "selections": ["s", "p"]}))
        .collect();
    for lanes in [4, 8] {
        let simd = run(&e, json!({"lanes": lanes, "portable": false, "cases": cases}));
        let port = run(&e, json!({"lanes": lanes, "portable": true, "cases": cases}));
        #[cfg(all(target_feature = "simd128", feature = "simd128-wide"))]
        assert_eq!(simd["isa"], if lanes == 4 { "simd128 (2 x f64x2)" } else { "simd128 (4 x f64x2)" });
        assert_eq!(port["isa"], "portable");
        let ok = simd["results"].as_array().unwrap().iter().filter(|r| r["ok"] == true).count();
        assert_eq!(ok, cases.len());
        // serde_json writes every f64 so that it reads back to the same bits (float_roundtrip)
        assert_eq!(simd["results"].to_string(), port["results"].to_string(), "lanes {lanes}");
    }
}
