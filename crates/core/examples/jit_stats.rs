//! What the JIT made for a model: `cargo run --release -p phoskintime-core --features jit --example jit_stats --
//! <model.json | problem.json> ...` (a problem file's `model` is used). Prints the one-lane code (Cranelift) and the
//! 8- and 16-lane code (AVX2) statistics: tapes, instructions, functions, bytes, compile time; and the blocks by size.
use pktcore::Compiled;

fn main() {
    for path in std::env::args().skip(1) {
        let text = std::fs::read_to_string(&path).unwrap();
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        let model = v.get("model").map(|m| m.to_string()).unwrap_or(text);
        let t0 = std::time::Instant::now();
        let c = Compiled::from_json(&model).unwrap();
        let total = t0.elapsed().as_secs_f64();
        println!("{path}: model compiled in {:.1} ms (JIT included)", total * 1e3);
        let mut sizes = std::collections::BTreeMap::new();
        for n in c.block_sizes() {
            *sizes.entry(n).or_insert(0usize) += 1;
        }
        println!("  blocks by number of states: {sizes:?}");
        for (name, s) in [("one lane", c.jit_stats()), ("8 and 16 lanes", c.jit_wide_stats())] {
            match s {
                Some(Ok(s)) => println!(
                    "  {name}: {} tapes, {} instructions, {} functions, {} KB, {:.2} ms",
                    s.tapes,
                    s.instructions,
                    s.functions,
                    s.code_bytes / 1024,
                    s.secs * 1e3
                ),
                Some(Err(e)) => println!("  {name}: not made ({e})"),
                None => println!("  {name}: not attempted"),
            }
        }
    }
}
