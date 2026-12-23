//! Time W=4 (AVX2 and portable) against W=1 on one model: 4 parameter sets each.
use pktcore::{lanes, Compiled, SimOptions};
fn run<const W: usize>(c: &Compiled, reps: usize) -> f64 {
    let sel = c.state_regs.clone();
    let o = SimOptions { rtol: 1e-8, atol: 1e-10, ..Default::default() };
    let times = [0.0, 1.0, 10.0, 100.0];
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t = std::time::Instant::now();
        for _ in 0..(8 / W) {
            c.simulate::<W>(None, &times, &sel, &o).unwrap();
        }
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    best
}
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let c = Compiled::from_json(&std::fs::read_to_string(&path).unwrap()).unwrap();
    println!("AVX2 detected: {}", lanes::has_avx2());
    let a8 = run::<8>(&c, 7);
    let a = run::<4>(&c, 7);
    lanes::force_portable(true);
    let p = run::<4>(&c, 7);
    let s = run::<1>(&c, 7);
    println!("8 parameter sets, best of 7 runs:");
    println!("  W=8 AVX2      {a8:8.1} ms (1 run)");
    println!("  W=4 AVX2      {a:8.1} ms (2 runs)");
    println!("  W=4 portable  {p:8.1} ms (2 runs, SSE2)");
    println!("  W=1 scalar    {s:8.1} ms (8 separate runs)");
}
