// Copyright (c) 2026 STARGO Contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

//! Deterministic PRNG (SplitMix64) used for Zobrist tables, routing, MCTS
//! sampling, and the prototype's cold-start exploration. Fixed-seed by design so
//! a given seed reproduces a run (paper's determinism requirement, P5).

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0, 1)`. Takes the top 24 bits and divides by 2^24.
    /// (The previous expression divided by `1u32 << 23` = 8_388_608, which is
    /// smaller than the 24-bit dividend range — values up to ~2.0 escaped
    /// [0,1) and `range_f32` could return out-of-bounds samples.)
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }

    /// Uniform float in `[lo, hi)`.
    pub fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + self.next_f32() * (hi - lo)
    }

    /// Uniform integer in `[0, n)`.
    pub fn range_usize(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        (self.next_u64() as usize) % n
    }

    pub fn fill_u64(&mut self, out: &mut [u64]) {
        for x in out.iter_mut() {
            *x = self.next_u64();
        }
    }

    /// Sample one element (by value) from a non-empty slice.
    pub fn pick<T: Clone>(&mut self, items: &[T]) -> T {
        items[self.range_usize(items.len())].clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression: next_f32 must stay in [0, 1). The old expression
    /// `(x >> 40) as f32 / (1u32 << 23) as f32` overflowed in u32 arithmetic
    /// (1<<23 == 8388608 < 24-bit max 16777215), letting range_f32 return
    /// values outside [lo, hi) — α 1.0065 from a [0.1, 0.9] quota sample.
    #[test]
    fn next_f32_in_unit_range() {
        let mut rng = Rng::new(1);
        for _ in 0..100_000 {
            let v = rng.next_f32();
            assert!((0.0..1.0).contains(&v), "next_f32 escaped [0,1): {v}");
        }
    }

    #[test]
    fn range_f32_respects_bounds() {
        let mut rng = Rng::new(7);
        for _ in 0..100_000 {
            let v = rng.range_f32(0.1, 0.9);
            assert!((0.1..0.9).contains(&v), "range_f32 escaped [0.1,0.9): {v}");
            let w = rng.range_f32(-2.0, 3.5);
            assert!((-2.0..3.5).contains(&w), "range_f32 escaped [-2.0,3.5): {w}");
        }
    }
}
