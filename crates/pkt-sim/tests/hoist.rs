//! Constant assignments (read only constants) are left out of the per-step time tape; their values come from the
//! init tape and from `refresh` after timed changes and events. Checked against the same model with the expression
//! written inline in the rate (evaluated at every step), across a timed change and an event that change a constant
//! the assignment reads.
use pkt_sim::rk::Method;
use pkt_sim::solver::{Compiled, SimOptions};

fn model(inline: bool) -> String {
    let rate = if inline { r#"["*",["exp","lk"],"A"]"# } else { r#"["*","k","A"]"# };
    let assigns = if inline { "" } else { r#"{"target":"k","math":["exp","lk"]},"# };
    format!(
        r#"{{"format":"phoskintime-core-model/1","id":"h","source":{{"sbml_sha256":"0"}},
        "constants":[{{"id":"lk","value":-0.5}},{{"id":"g","value":0.3}}],
        "discrete":[],
        "states":[{{"id":"A","initial":2.0}},{{"id":"B","initial":0.0}}],
        "assignments":[{assigns}{{"target":"out","math":["+","A","g"]}}],
        "initial_assignments":[],
        "reactions":[{{"id":"r1","rate":{rate},"stoichiometry":[["A",-1],["B",1]]}},
                     {{"id":"r2","rate":["*","g","B"],"stoichiometry":[["B",-1]]}}],
        "rate_rules":[],
        "events":[{{"id":"e","trigger":["geq","time",3.0],"persistent":true,"initial_value":true,
                   "use_values_from_trigger_time":true,"assignments":[{{"target":"lk","math":0.4}}]}}],
        "observables":[],"breakpoints":[]}}"#
    )
}

#[test]
fn constant_assignments_follow_changes_and_events() {
    let times = [0.0, 0.5, 1.0, 1.5, 2.5, 3.0, 3.5, 5.0];
    let changes: Vec<(f64, Vec<(usize, [f64; 2])>)> = vec![(1.2, vec![(0, [0.9, -1.1])])];
    let consts = [[-0.5, 0.2], [0.3, 0.6]];
    for m in [Method::Tsit5, Method::Kvaerno5, Method::Radau5, Method::Bdf] {
        let o = SimOptions { method: m, rtol: 1e-10, atol: 1e-12, ..Default::default() };
        let mut res = vec![];
        for inline in [false, true] {
            let c = Compiled::from_json(&model(inline)).unwrap();
            let sel = [c.reg_of("A").unwrap(), c.reg_of("B").unwrap()];
            res.push(c.simulate_changes::<2>(Some(&consts), &changes, &times, &sel, &o).unwrap());
        }
        let mut worst = 0.0f64;
        for t in 0..times.len() {
            for j in 0..2 {
                for q in 0..2 {
                    let (a, b) = (res[0].values[t][j][q], res[1].values[t][j][q]);
                    worst = worst.max((a - b).abs() / b.abs().max(1e-12));
                }
            }
        }
        // different tapes (assignment vs inline) give the same arithmetic but may differ in step sizes chosen at
        // the last bit; both must follow the changed constant
        assert!(worst < 1e-9, "{}: {worst:e}", m.name());
    }
}
