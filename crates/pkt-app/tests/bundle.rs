//! Round trip and limits of `pktbundle/1`, with invented models.

use pkt_app::{build, read, write, App};
use pkt_sim::solver::{Compiled, SimOptions};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn model() -> String {
    json!({"format": "phoskintime-core-model/1", "id": "toy", "source": {},
        "constants": [{"id": "k_on", "value": 1.0}, {"id": "k_off", "value": 0.5}],
        "discrete": [], "states": [{"id": "x", "initial": 1.0}], "assignments": [], "initial_assignments": [],
        "reactions": [],
        "rate_rules": [{"target": "x", "math": ["-", "k_on", ["*", "k_off", "x"]]}],
        "events": [], "observables": [], "breakpoints": []})
    .to_string()
}

fn declaration() -> Value {
    json!({"title": "toy",
        "variants": [{"id": "base", "label": "model", "model": "toy"}],
        "scenarios": [{"id": "half", "label": "half", "constants": {"k_on": 0.5}, "changes": [[2.0, {"k_on": 2.0}]]}],
        "draws": {"names": ["k_on", "k_off"], "rows": [[1.0, 0.4], [1.2, 0.6]]},
        "datasets": {"obs": {"columns": ["t", "v", "who"], "rows": [[0, 1.0, "x"], [1, 1.5, "x"]]}},
        "pages": [{"id": "p", "title": "page", "panels": ["plain", "exp"]}],
        "panels": [
            {"id": "plain", "title": "plain", "curves": [{"id": "x", "label": "x"}],
             "simulation": {"end": 4.0, "points": 5, "uncertainty": {"max_draws": 8, "level": 0.9}},
             "data": [{"id": "d", "label": "d", "dataset": "obs", "x": "t", "y": "v", "sel": {"who": "x"}, "curve": "x"}],
             "knobs": [{"id": "k_on", "label": "on", "default": 1.0, "min": 0.0, "max": 3.0}]},
            {"id": "exp", "title": "exp", "curves": [{"id": "x", "label": "x"}],
             "simulation": {"end": 4.0, "points": 5,
                            "derived": {"k_off": ["*", "k_off", ["-", 1, "fraction"]]}},
             "knobs": [{"id": "fraction", "label": "reduced by", "default": 0.25, "min": 0.0, "max": 1.0}]}
        ]})
}

fn app(v: &Value) -> App {
    serde_json::from_value(v.clone()).unwrap()
}

fn models() -> BTreeMap<String, String> {
    [("toy".to_string(), model())].into()
}

fn dir(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("pkt-app-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

#[test]
fn round_trip() {
    let out = dir("round");
    let written = write(&app(&declaration()), &models(), &out).unwrap();
    let back = read(&out).unwrap();
    assert_eq!(serde_json::to_value(&back.manifest).unwrap(), serde_json::to_value(&written.manifest).unwrap());
    assert_eq!(back.documents, written.documents);
    // the plain panel keeps the document as given; the derived one gets its own
    assert_eq!(back.manifest.runs["plain"]["base"], "toy");
    assert_eq!(back.documents["toy"], model());
    let key = &back.manifest.runs["exp"]["base"];
    assert_eq!(back.manifest.models[key].rename["k_off"], "k_off__base");
    assert!(write(&app(&declaration()), &models(), &out).is_err(), "a folder that is not empty");
    std::fs::remove_dir_all(&out).unwrap();
}

#[test]
fn derived_targets_compute_in_the_engine() {
    let b = build(&app(&declaration()), &models()).unwrap();
    let run = |doc: &str, set: &[(&str, f64)]| {
        let c = Compiled::from_json(doc).unwrap();
        let mut consts: Vec<[f64; 1]> = c.const_default.iter().map(|&v| [v]).collect();
        for (id, v) in set {
            consts[c.const_ids.iter().position(|x| x == id).unwrap()] = [*v];
        }
        let sel = [c.reg_of("x").unwrap()];
        let r = c.simulate_changes::<1>(Some(&consts), &[], &[0.0, 1.0, 4.0], &sel, &SimOptions::default()).unwrap();
        r.values.iter().map(|row| row[0][0]).collect::<Vec<_>>()
    };
    let key = &b.manifest.runs["exp"]["base"];
    let derived = run(&b.documents[key], &[("fraction", 0.5)]);
    let direct = run(&model(), &[("k_off", 0.25)]);
    for (a, d) in derived.iter().zip(&direct) {
        assert!((a - d).abs() < 1e-9, "{a} {d}");
    }
    // the constant's own value moves to the __base name, so a draw or a scenario still reaches it
    let moved = run(&b.documents[key], &[("fraction", 0.5), ("k_off__base", 1.0)]);
    for (a, d) in moved.iter().zip(&run(&model(), &[("k_off", 0.5)])) {
        assert!((a - d).abs() < 1e-9);
    }
}

fn refused(change: impl Fn(&mut Value), say: &str) {
    let mut v = declaration();
    change(&mut v);
    let error = match serde_json::from_value::<App>(v) {
        Err(e) => e.to_string(),
        Ok(a) => build(&a, &models()).err().map(|e| e.to_string()).unwrap_or_default(),
    };
    assert!(error.contains(say), "wanted {say:?}, got {error:?}");
}

#[test]
fn limits_and_references() {
    refused(|v| v["panels"][0]["simulation"]["points"] = json!(2001), "points");
    refused(|v| v["panels"][0]["simulation"]["end"] = json!(2e6), "start < end");
    refused(|v| v["panels"][0]["simulation"]["start"] = json!(-1.0), "start < end");
    refused(|v| v["panels"][0]["curves"] = json!(vec![json!({"id": "x", "label": "x"}); 17]), "curves: 17");
    refused(
        |v| {
            v["panels"][0]["curves"][0]["id"] = json!("nope");
            v["panels"][0]["data"][0]["curve"] = json!("nope");
        },
        "no output",
    );
    refused(|v| v["scenarios"][0]["changes"] = json!([[1.0, {"k_off": 1.0}]]), "derived target \"k_off\" in time");
    refused(|v| v["panels"][0]["knobs"][0]["default"] = json!(9.0), "cannot take");
    refused(|v| v["panels"][0]["knobs"][0]["id"] = json!("nope"), "no derived formula reads it");
    refused(|v| v["panels"][0]["knobs"][0]["log"] = json!(true), "log slider");
    refused(|v| v["panels"][0]["simulation"]["uncertainty"]["max_draws"] = json!(257), "max_draws");
    refused(|v| v["panels"][0]["data"][0]["sel"] = json!({"who": "y"}), "selects no row");
    refused(|v| v["panels"][0]["data"][0]["y"] = json!("who"), "numbers or null");
    refused(|v| v["panels"][1]["simulation"]["derived"] = json!({"x": "fraction"}), "no constant");
    refused(|v| v["scenarios"][0]["constants"] = json!({"zz": 1.0}), "no constant");
    refused(|v| v["scenarios"][0]["changes"] = json!([[2.0, {"k_off": 1.0}], [1.0, {"k_off": 1.0}]]), "ascend");
    refused(|v| v["draws"]["rows"][0] = json!([1.0]), "values of a draw row");
    refused(|v| v["pages"][0]["panels"] = json!(["plain"]), "on no page");
    refused(|v| v["pages"][0]["scan"] = json!({"knob": "k_on", "values": [1.0]}), "no knob");
    refused(|v| v["pages"][0]["figure"] = json!(true), "figure");
    refused(|v| v["panels"][0]["extra"] = json!(1), "unknown field");
    refused(|v| v["variants"][0]["model"] = json!("other"), "no model named");
    refused(|v| v["solver"] = json!({"method": "nope"}), "unknown method");
}

#[test]
fn a_broken_bundle_is_refused() {
    let out = dir("broken");
    write(&app(&declaration()), &models(), &out).unwrap();
    let path = out.join("bundle.json");
    let good: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    for (change, say) in [
        (json!({"contract": "panelbundle/8"}), "contract"),
        (json!({"models": {"toy": {"file": "../toy.json"}}}), "is not"),
        (json!({"runs": {}}), "no run"),
    ] {
        let mut bad = good.clone();
        for (k, v) in change.as_object().unwrap() {
            bad[k] = v.clone();
        }
        std::fs::write(&path, bad.to_string()).unwrap();
        let e = read(&out).unwrap_err().to_string();
        assert!(e.contains(say), "{e}");
    }
    std::fs::remove_dir_all(&out).unwrap();
}
