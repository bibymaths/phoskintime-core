use pktcore::{Compiled, SimOptions};
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let c = Compiled::from_json(&std::fs::read_to_string(&path).unwrap()).unwrap();
    println!("steady {:?}, blocks {}", c.steady, c.blocks.len());
    for (i, b) in c.blocks.iter().enumerate().take(6) {
        println!("block {i}: n {} linear {} rank {}", b.states.len(), b.linear, b.range_rank());
    }
    let o = SimOptions { rtol: 1e-8, atol: 1e-10, ..Default::default() };
    let sel = c.state_regs.clone();
    match c.simulate::<1>(None, &[0.0], &sel, &o) {
        Ok(r) => println!("ok {:?}", r.steady.map(|s| (s.max_abs_rate, s.iterations))),
        Err(e) => println!("err {e}"),
    }
}
