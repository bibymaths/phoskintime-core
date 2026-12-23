//! Load core models and report their structure (or the refusal by name); simulate once at the stored values.
use pktcore::{Compiled, SimOptions};
fn main() {
    for path in std::env::args().skip(1) {
        let text = std::fs::read_to_string(&path).unwrap();
        let name = path.split('/').rev().nth(2).unwrap_or(&path).to_string();
        match Compiled::from_json(&text) {
            Err(e) => println!("{name:28} REFUSED {e}"),
            Ok(c) => {
                let (nb, big, nl) = c.structure_summary();
                let sel: Vec<u32> = c.state_regs.clone();
                let o = SimOptions { rtol: 1e-8, atol: 1e-10, ..Default::default() };
                let t0 = std::time::Instant::now();
                let r = c.simulate::<4>(None, &[0.0, 1.0, 10.0, 100.0], &sel, &o);
                let dt = t0.elapsed().as_secs_f64() * 1e3;
                let sim = match r {
                    Ok(r) => format!("ok steps {} rej {} factor {} ({:.0} ms) newton {} total {:.1} ms", r.steps, r.rejected, r.jac_evals, r.factor_secs*1e3, r.newton_iters, dt),
                    Err(e) => format!("FAILED {e}"),
                };
                println!("{name:28} states {:5} blocks {:5} largest {:3} nonlinear {:4} | {sim}", c.n_states(), nb, big, nl);
            }
        }
    }
}
