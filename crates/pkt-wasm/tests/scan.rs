//! Scans and rest states natively, on a small invented model (production `a`, decay `k y`).
use pkt_wasm::engine::Engine;
use pkt_wasm::scan::quantiles;
use serde_json::{json, Value};

const MODEL: &str = r#"{"format": "phoskintime-core-model/1", "id": "prod", "source": {},
  "constants": [{"id": "a", "value": 1.0}, {"id": "k", "value": 1.0}], "discrete": [],
  "states": [{"id": "y", "initial": 0.0}], "assignments": [], "initial_assignments": [], "reactions": [],
  "rate_rules": [{"target": "y", "math": ["-", "a", ["*", "k", "y"]]}],
  "events": [], "observables": [], "breakpoints": []}"#;

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A scan cut into chunks, at any lane count, gives the bits of the whole scan (per-lane step control).
#[test]
fn scan_chunks_and_lanes_give_the_same_bits() {
    let e = Engine::new(MODEL).unwrap();
    let samples: Vec<f64> = (0..11).flat_map(|i| [1.0 + i as f64, 0.5 + 0.1 * i as f64]).collect();
    let req = |lanes: usize| {
        json!({"names": ["a", "k"], "times": [0.0, 0.5, 2.0], "selections": ["y"], "lanes": lanes, "step_control": "per_lane",
               "changes": [[1.0, {"a": 0.0}]], "reductions": ["max", "integral"], "pooled": ["l2"]})
        .to_string()
    };
    let whole = e.scan(&req(2), &samples).unwrap();
    assert_eq!((whole.values.len(), whole.reduced.len(), whole.pooled.len()), (33, 22, 11));
    assert!(whole.failed.iter().all(Option::is_none));
    for lanes in [1, 4, 8] {
        assert_eq!(bits(&e.scan(&req(lanes), &samples).unwrap().values), bits(&whole.values), "lanes {lanes}");
    }
    let parts: Vec<f64> = samples.chunks(8).flat_map(|c| e.scan(&req(2), c).unwrap().values).collect();
    assert_eq!(bits(&parts), bits(&whole.values));
}

#[test]
fn quantiles_skip_failed_samples() {
    let q = quantiles(&[1.0, 100.0, 3.0], &[0, 1, 0], 1, 1, &[0.5]).unwrap();
    assert_eq!(q, [2.0]);
    assert!(quantiles(&[1.0], &[0, 0], 1, 1, &[0.5]).is_err());
}

#[test]
fn bad_requests() {
    let e = Engine::new(MODEL).unwrap();
    let ok = json!({"names": ["a"], "times": [1.0], "selections": ["y"]});
    assert!(e.scan(&ok.to_string(), &[1.0]).is_ok());
    for (key, value) in [("names", json!(["nope"])), ("selections", json!(["nope"])), ("lanes", json!(3)),
                         ("reductions", json!(["nope"])), ("constants", json!({"nope": 1.0}))] {
        let mut r = ok.clone();
        r[key] = value;
        assert!(e.scan(&r.to_string(), &[1.0]).is_err(), "{key}");
    }
    assert!(e.scan(&ok.to_string(), &[f64::NAN]).is_err());
}

#[test]
fn rest_state() {
    let e = Engine::new(MODEL).unwrap();
    let out: Value = serde_json::from_str(&e.steady_state(r#"{"constants": {"a": 3.0, "k": 2.0}}"#).unwrap()).unwrap();
    assert_eq!(out["accepted"], true, "{out}");
    assert!((out["y"][0].as_f64().unwrap() - 1.5).abs() < 1e-6);
    assert_eq!(out["states"], json!(["y"]));
    assert!(e.steady_state(r#"{"guess": [1.0, 2.0]}"#).is_err());
}
