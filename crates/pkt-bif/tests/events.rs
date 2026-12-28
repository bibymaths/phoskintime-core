//! Models with events (`pkt_bif::events`, `pkt_bif::hybrid`) on invented models with closed forms.

use pkt_bif::continuation::ContinuationOptions;
use pkt_bif::core_model::{CoreModel, CoreModelOptions};
use pkt_bif::events::{EventLayer, EventOptions, Regime, continue_with_events};
use pkt_bif::hybrid::{HybridCycle, HybridOptions};

/// x' = a² s - x with s a discrete variable (1 at the start); event `up`: x > th sets s = 0. In regime s = 1 the
/// equilibrium is x = a², which crosses the trigger at a = √th; after it, regime s = 0 has x = 0.
pub const SWITCH: &str = r#"{"format":"phoskintime-core-model/1","id":"switch","source":{},
    "constants":[{"id":"a","value":0.3},{"id":"th","value":0.7}],
    "discrete":[{"id":"s","value":1.0}],
    "states":[{"id":"x","initial":0.09}],
    "assignments":[],"initial_assignments":[],
    "reactions":[{"id":"make","rate":["*","a","a","s"],"stoichiometry":[["x",1]]},
                 {"id":"lose","rate":"x","stoichiometry":[["x",-1]]}],
    "rate_rules":[],
    "events":[{"id":"up","trigger":["gt","x","th"],"persistent":true,"initial_value":false,
               "use_values_from_trigger_time":true,"assignments":[{"target":"s","math":0.0}]}],
    "observables":[],"breakpoints":[]}"#;

/// A relay oscillator: x' = s - x, y' = c (s - y); `up`: x > hi sets s = 0, `down`: x < lo sets s = 1.
pub const RELAY: &str = r#"{"format":"phoskintime-core-model/1","id":"relay","source":{},
    "constants":[{"id":"hi","value":0.8},{"id":"lo","value":0.3},{"id":"c","value":0.5}],
    "discrete":[{"id":"s","value":1.0}],
    "states":[{"id":"x","initial":0.5},{"id":"y","initial":0.5}],
    "assignments":[],"initial_assignments":[],
    "reactions":[],
    "rate_rules":[{"target":"x","math":["-","s","x"]},{"target":"y","math":["*","c",["-","s","y"]]}],
    "events":[{"id":"up","trigger":["gt","x","hi"],"persistent":true,"initial_value":false,
               "use_values_from_trigger_time":true,"assignments":[{"target":"s","math":0.0}]},
              {"id":"down","trigger":["lt","x","lo"],"persistent":true,"initial_value":false,
               "use_values_from_trigger_time":true,"assignments":[{"target":"s","math":1.0}]}],
    "observables":[],"breakpoints":[]}"#;

#[test]
fn trigger_crossing_located_and_the_event_applied() {
    let m = CoreModel::from_json(SWITCH, CoreModelOptions::default()).unwrap();
    let layer = EventLayer::new(&m).unwrap();
    let a = m.parameter_index("a").unwrap();
    let options = ContinuationOptions { parameter_min: 0.3, parameter_max: 1.5, max_step: 0.05, ..Default::default() };
    let run = continue_with_events(&m, &layer, &m.parameter_values(), a, &[0.09], 1, &options, &EventOptions::default()).unwrap();
    assert_eq!(run.crossings.len(), 1, "one crossing");
    let c = &run.crossings[0];
    assert_eq!(c.event, "up");
    assert!(c.becomes_true);
    let exact = 0.7f64.sqrt();
    assert!((c.lambda[a] - exact).abs() <= 1e-8 * exact, "crossing at a = √0.7: {} vs {exact}", c.lambda[a]);
    assert!((c.u[0] - 0.7).abs() <= 1e-8, "x = th at the crossing: {}", c.u[0]);
    assert_eq!(c.regime_after.as_ref().unwrap().discrete, vec![0.0]);
    let after = c.equilibrium_after.as_ref().expect("the new regime's equilibrium");
    assert!(after[0].abs() <= 1e-12, "x = 0 in regime s = 0: {}", after[0]);
    assert_eq!(run.branches.len(), 2, "the new regime's branch is followed");
    assert_eq!(run.branches[1].regime.discrete, vec![0.0]);
    // the model's regime is restored
    assert_eq!(m.regime().0, vec![1.0]);
}

#[test]
fn hybrid_relay_cycle_against_its_closed_form() {
    let m = CoreModel::from_json(RELAY, CoreModelOptions::default()).unwrap();
    let layer = EventLayer::new(&m).unwrap();
    let lambda = m.parameter_values();
    let (hi, lo, c) = (0.8f64, 0.3f64, 0.5f64);
    let opts = HybridOptions::default();
    let start = Regime { discrete: vec![1.0], constants: vec![] };
    let mut cyc = HybridCycle::from_simulation(&m, &layer, &[0.5, 0.5], &lambda, &start, &opts).unwrap();
    assert_eq!(cyc.segments.len(), 2);
    let t1 = ((1.0 - lo) / (1.0 - hi)).ln();
    let t2 = (hi / lo).ln();
    let t = t1 + t2;
    assert!((cyc.period() - t).abs() <= 1e-8 * t, "period {} vs {t}", cyc.period());
    let y1 = (1.0 - (-c * t1).exp()) / (1.0 - (-c * t).exp());
    let y0 = y1 * (-c * t2).exp();
    for s in &cyc.segments {
        let (dur, ystart) = if s.regime.discrete[0] == 1.0 { (t1, y0) } else { (t2, y1) };
        assert!((s.duration - dur).abs() <= 1e-8 * dur, "segment duration {} vs {dur}", s.duration);
        assert!((s.nodes[0][1] - ystart).abs() <= 1e-8, "segment start y {} vs {ystart}", s.nodes[0][1]);
    }
    let mu = cyc.floquet(&m, &layer, &opts).unwrap();
    let mut mods: Vec<f64> = mu.iter().map(|z| z.re).collect();
    mods.sort_by(|a, b| a.total_cmp(b));
    let want = (-c * t).exp();
    assert!((mods[0] - want).abs() <= 1e-8, "nontrivial multiplier {} vs {want}", mods[0]);
    assert!((mods[1] - 1.0).abs() <= 1e-8, "trivial multiplier {}", mods[1]);
    // natural continuation in lo
    let k = m.parameter_index("lo").unwrap();
    let (cycles, err) = cyc.continue_in(&m, &layer, k, &[0.28, 0.26, 0.24], &opts);
    assert!(err.is_none(), "{err:?}");
    for (cy, lo) in cycles.iter().zip([0.28f64, 0.26, 0.24]) {
        let t = ((1.0 - lo) / (1.0 - hi)).ln() + (hi / lo).ln();
        assert!((cy.period() - t).abs() <= 1e-8 * t, "period at lo = {lo}: {} vs {t}", cy.period());
    }
}
