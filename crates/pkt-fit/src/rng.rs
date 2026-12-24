//! A small, dependency-free random number generator (deterministic streams from a seed and a key).

/// SplitMix64 (Steele, Lea, Flood 2014) seeded from (seed, key): a small, dependency-free generator (the profiles' restarts, the posterior draws).
pub(crate) struct SplitMix(u64);

impl SplitMix {
    pub(crate) fn new(seed: u64, key: [u64; 4]) -> Self {
        let mut s = SplitMix(seed ^ 0x9E37_79B9_7F4A_7C15);
        for k in key {
            s.0 ^= k.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            s.next();
        }
        s
    }
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// uniform in (0, 1)
    pub(crate) fn uniform(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    /// standard normal (Box-Muller)
    pub(crate) fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}
