//! The engine natively, on a small invented model (one decaying state).
use pkt_wasm::engine::Engine;
use serde_json::{json, Value};

const MODEL: &str = r#"{"format": "phoskintime-core-model/1", "id": "decay", "source": {},
  "constants": [{"id": "k", "value": 1.0}], "discrete": [], "states": [{"id": "y", "initial": 2.0}],
  "assignments": [], "initial_assignments": [], "reactions": [],
  "rate_rules": [{"target": "y", "math": ["neg", ["*", "k", "y"]]}],
  "events": [], "observables": [], "breakpoints": []}"#;

fn run(e: &Engine, req: Value) -> Value {
    serde_json::from_str(&e.simulate(&req.to_string()).unwrap()).unwrap()
}

#[test]
fn batch_change_and_errors() {
    let e = Engine::new(MODEL).unwrap();
    let ids: Value = serde_json::from_str(&e.ids()).unwrap();
    assert_eq!(ids["states"], json!(["y"]));
    let case = |n: &str, c: Value| json!({"name": n, "constants": c, "times": [0.0, 1.0], "selections": ["y"]});
    let out = run(
        &e,
        json!({"cases": [case("a", json!({})), case("b", json!({"k": 2.0})), case("c", json!({"k": 0.5})),
                         case("bad", json!({"nope": 1.0})),
                         {"name": "changed", "changes": [[0.5, {"k": 0.0}]], "times": [0.0, 1.0], "selections": ["y"]}]}),
    );
    assert_eq!(out["lanes"], 2);
    let get = |n: &str| out["results"].as_array().unwrap().iter().find(|r| r["name"] == n).unwrap().clone();
    for (n, want) in [("a", -1.0f64), ("b", -2.0), ("c", -0.5), ("changed", -0.5)] {
        let v = get(n)["values"][1][0].as_f64().unwrap();
        assert!((v - 2.0 * want.exp()).abs() < 1e-6, "{n}: {v}");
    }
    assert_eq!(get("bad")["ok"], false);
    assert!(e.simulate(r#"{"cases": [], "lanes": 3}"#).is_err());
    assert!(e.simulate(r#"{"cases": [{"times": [0]}]}"#).is_err());
}

/// `"portable": true` forces the portable tape kernels at the same width; they give the same bits as the automatic
/// choice (AVX2 natively on x86-64) at 4 and 8 lanes. Then `"portable": false` gives the automatic choice back.
#[test]
fn portable_switch() {
    let e = Engine::new(MODEL).unwrap();
    let cases: Vec<Value> = (0..8)
        .map(|q| json!({"name": format!("c{q}"), "constants": {"k": 0.25 * (q + 1) as f64},
                        "times": [0.0, 0.5, 1.0, 4.0], "selections": ["y"]}))
        .collect();
    for lanes in [4, 8] {
        let auto = run(&e, json!({"lanes": lanes, "cases": cases}));
        let port = run(&e, json!({"lanes": lanes, "portable": true, "cases": cases}));
        let back = run(&e, json!({"lanes": lanes, "portable": false, "cases": cases}));
        assert_eq!(port["isa"], "portable");
        assert_eq!(port["portable"], true);
        assert_eq!(back["portable"], false);
        assert_eq!(back["isa"], auto["isa"]);
        assert_eq!(auto["results"].to_string(), port["results"].to_string());
        assert_eq!(auto["results"].to_string(), back["results"].to_string());
    }
    assert!(e.simulate(r#"{"cases": [], "portable": 1}"#).is_err());
}
