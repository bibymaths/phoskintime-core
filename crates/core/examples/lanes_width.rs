//! 32 parameter sets per model: every constant multiplied by a log-normal factor (sigma given), seed fixed.
//! Each width runs the 32 sets in batches of W lanes; time is the best of 5 repetitions. Also reports the steps.
use pktcore::{Compiled, SimOptions};
fn sets(c: &Compiled, n: usize, sigma: f64) -> Vec<Vec<f64>> {
    let mut s = 20261223u64;
    let mut u = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            c.const_default
                .iter()
                .map(|&v| {
                    let g = (-2.0 * u().max(1e-300).ln()).sqrt() * (2.0 * std::f64::consts::PI * u()).cos();
                    if v.is_finite() { v * (sigma * g).exp() } else { v }
                })
                .collect()
        })
        .collect()
}
fn run<const W: usize>(c: &Compiled, sets: &[Vec<f64>]) -> (f64, usize) {
    let sel = c.state_regs.clone();
    let o = SimOptions { rtol: 1e-8, atol: 1e-10, ..Default::default() };
    let times = [0.0, 1.0, 10.0, 100.0];
    let mut best = f64::INFINITY;
    let mut steps = 0;
    for _ in 0..5 {
        steps = 0;
        let t = std::time::Instant::now();
        for b in sets.chunks(W) {
            let consts: Vec<[f64; W]> = (0..c.const_default.len()).map(|k| std::array::from_fn(|q| b[q % b.len()][k])).collect();
            let r = c.simulate::<W>(Some(&consts), &times, &sel, &o).unwrap();
            steps += r.steps * W;
        }
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    (best, steps)
}
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let sigma: f64 = std::env::args().nth(2).map(|s| s.parse().unwrap()).unwrap_or(0.3);
    let c = Compiled::from_json(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let s = sets(&c, 32, sigma);
    let regs = c.tape_sizes()["registers"];
    println!("{} (registers {regs}), 32 parameter sets, sigma {sigma}:", path.split('/').rev().nth(2).unwrap());
    let r1 = run::<1>(&c, &s);
    for (w, (t, st)) in [(1, r1), (4, run::<4>(&c, &s)), (8, run::<8>(&c, &s)), (16, run::<16>(&c, &s)), (32, run::<32>(&c, &s))] {
        println!("  W={w:2}  {t:8.1} ms  speed-up vs W=1 {:4.2}x  lane-steps {st:6} ({:.2}x W=1's)  register file {} KB", r1.0 / t, st as f64 / r1.1 as f64, regs * w * 8 / 1024);
    }
}
