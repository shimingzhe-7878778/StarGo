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

//! Titans neural long-term memory (paper §3.2, Algorithm 1).
//!
//! Full system: a 3-layer memory MLP (hidden 512, ~800K params, paper §3.2)
//! with surprise-metric-driven dynamic weight updates, momentum, per-memory
//! confidence, and neuron locking. Prototype: the paper-shaped 3-layer MLP
//! (at dim/hidden 512 that is ~788K params) emitting a corrected feature
//! `F_Titans` plus a surprise signal, with a momentum gate that (placeholder)
//! triggers an update.

use crate::nn::{mse, Mlp};
use crate::rng::Rng;

use super::{StepTracker, Trainable};

#[derive(Debug, Clone)]
pub struct TitansMemory {
    mlp: Mlp,
    /// Scalar momentum of the surprise metric (Algorithm 1 line 5).
    momentum: f32,
    /// Per-dimension confidence vector C (Algorithm 1).
    confidence: Vec<f32>,
    /// Surprise threshold θ.
    surprise_threshold: f32,
    /// Momentum decay γ.
    gamma_momentum: f32,
    tracker: StepTracker,
}

impl TitansMemory {
    pub fn new(dim: usize, hidden: usize, rng: &mut Rng) -> Self {
        // Paper §3.2: a 3-layer MLP (three linear layers, hidden `hidden`).
        let mlp = Mlp::new(&[dim, hidden, hidden, dim], rng);
        TitansMemory {
            mlp,
            momentum: 0.0,
            confidence: vec![1.0; dim],
            surprise_threshold: 0.5,
            gamma_momentum: 0.9,
            tracker: StepTracker::default(),
        }
    }

    /// Feature correction step. Returns `(F_Titans, surprise)`.
    pub fn correct(&mut self, x: &[f32]) -> (Vec<f32>, f32) {
        let f = self.mlp.forward(x);
        let surprise = mse(&f, x);
        self.momentum = self.gamma_momentum * self.momentum + (1.0 - self.gamma_momentum) * surprise;
        if self.momentum > self.surprise_threshold {
            // Placeholder dynamic weight update (Algorithm 1 lines 6-11).
            self.tracker.tick();
            for c in self.confidence.iter_mut() {
                *c *= 0.98;
            }
        }
        (f, surprise)
    }

    pub fn mean_confidence(&self) -> f32 {
        self.confidence.iter().sum::<f32>() / self.confidence.len().max(1) as f32
    }
}

impl Trainable for TitansMemory {
    fn name(&self) -> &'static str {
        "titans_memory"
    }
    fn param_count(&self) -> usize {
        self.mlp.param_count()
    }
    fn step(&mut self, _lr: f32) {
        self.tracker.tick();
    }
    fn steps(&self) -> u64 {
        self.tracker.get()
    }
}
