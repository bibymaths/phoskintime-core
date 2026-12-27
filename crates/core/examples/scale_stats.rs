//! Structure of a problem for the scale benchmarks (`bench/synth_problem.py`, `bench/README.md`): load time
//! (parse, compile, JIT), states, blocks by size, estimated parameters, the direction colours of the forward
//! sensitivities and the lane width and sweeps the Jacobian takes. `cargo run --release -p phoskintime-core
//! --features jit --example scale_stats -- <problem.json> ...`
use pktcore::problem::Problem;

fn main() {
    for path in std::env::args().skip(1) {
        let text = std::fs::read_to_string(&path).unwrap();
        let t0 = std::time::Instant::now();
        let p = match Problem::from_json(&text) {
            Ok(p) => p,
            Err(e) => {
                println!("{{\"problem\": {path:?}, \"refused\": {:?}}}", format!("{e}"));
                continue;
            }
        };
        let load = t0.elapsed().as_secs_f64();
        let mut sizes = std::collections::BTreeMap::new();
        for n in p.compiled.block_sizes() {
            *sizes.entry(n).or_insert(0usize) += 1;
        }
        let which: Vec<usize> = p.est.iter().map(|&i| p.params[i].constant).collect();
        let t1 = std::time::Instant::now();
        let colours = p.compiled.direction_colours(&which).into_iter().max().map_or(0, |m| m + 1);
        let colour_secs = t1.elapsed().as_secs_f64();
        let w = p.jacobian_width();
        let blocks: Vec<String> = sizes.iter().map(|(k, v)| format!("\"{k}\": {v}")).collect();
        println!(
            "{{\"problem\": {path:?}, \"load_seconds\": {load}, \"states\": {}, \"n_x\": {}, \"residual_rows\": {}, \
             \"colours\": {colours}, \"colour_seconds\": {colour_secs}, \"width\": {w}, \"sweeps\": {}, \"blocks\": {{{}}}}}",
            p.compiled.n_states(),
            p.n_x(),
            p.n_residuals(),
            colours.div_ceil(w),
            blocks.join(", ")
        );
    }
}
