//! The JSON front end (`pkt_bif::api`) on the Brusselator (Hopf at B = 2) and the relay oscillator (hybrid cycle).

#[path = "core_model.rs"]
#[allow(dead_code)]
mod core_model_tests;
#[path = "events.rs"]
#[allow(dead_code)]
mod events_tests;

use serde_json::Value;

#[test]
fn continuation_request_reports_the_hopf_point() {
    let out = pkt_bif::api::continue_json(core_model_tests::BRUSSELATOR, r#"{"parameter":"B","range":[1.0,3.0],"direction":1,"constants":{"B":1.0},"continuation":{"maxStep":0.05}}"#).unwrap();
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["format"], "pkt-bif/1");
    let hopf: Vec<&Value> = v["special_points"].as_array().unwrap().iter().filter(|p| p["kind"] == "H").collect();
    assert_eq!(hopf.len(), 1, "{out}");
    let b = hopf[0]["parameter_value"].as_f64().unwrap();
    assert!((b - 2.0).abs() < 1e-8, "B = {b}");
    assert!((hopf[0]["state"]["Y"].as_f64().unwrap() - 2.0).abs() < 1e-8);
    assert!(hopf[0]["normal_form"].as_object().unwrap().len() > 0);
}

#[test]
fn continuation_request_reports_event_crossings() {
    let out = pkt_bif::api::continue_json(events_tests::SWITCH, r#"{"parameter":"a","range":[0.3,1.5],"direction":1,"continuation":{"maxStep":0.05}}"#).unwrap();
    let v: Value = serde_json::from_str(&out).unwrap();
    let c = &v["crossings"][0];
    assert_eq!(c["event"], "up");
    assert!((c["parameter_value"].as_f64().unwrap() - 0.7f64.sqrt()).abs() < 1e-8);
    assert_eq!(v["regimes"].as_array().unwrap().len(), 2);
}

#[test]
fn hybrid_request_reports_the_period() {
    let out = pkt_bif::api::hybrid_json(events_tests::RELAY, r#"{"start":[0.5,0.5],"continue":{"parameter":"lo","values":[0.28]}}"#).unwrap();
    let v: Value = serde_json::from_str(&out).unwrap();
    let t = (0.7f64 / 0.2).ln() + (0.8f64 / 0.3).ln();
    assert!((v["period"].as_f64().unwrap() - t).abs() < 1e-8 * t);
    assert_eq!(v["continued"]["periods"].as_array().unwrap().len(), 1);
}

#[test]
fn curve_request_follows_the_hopf_curve() {
    let out = pkt_bif::api::continue_json(core_model_tests::BRUSSELATOR, r#"{"parameter":"B","range":[1.0,3.0],"direction":1,"constants":{"B":1.0},"curve":{"kind":"hopf","second":"A"},"continuation":{"maxPoints":40}}"#).unwrap();
    let v: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["seed"]["kind"], "H");
    let mut n = 0;
    for b in v["curve"]["branches"].as_array().unwrap() {
        for p in b["points"].as_array().unwrap() {
            // the active parameters, the primary first
            let l = p["lambda"].as_array().unwrap();
            let (bb, a) = (l[0].as_f64().unwrap(), l[1].as_f64().unwrap());
            assert!((bb - 1.0 - a * a).abs() < 1e-8, "B = {bb}, A = {a}");
            n += 1;
        }
    }
    assert!(n > 10);
}
