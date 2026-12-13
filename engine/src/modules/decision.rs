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

//! Decision network `d_ψ` (paper §3.4, Pipeline 4).
//!
//! Aggregates global search information into a decision and, under information
//! insufficiency, proactively requests more computation (budget negotiation).

use crate::nn::Mlp;
use crate::rng::Rng;
use crate::types::{BudgetRequest, TreeSummary};

use super::{StepTracker, Trainable};

#[derive(Debug, Clone)]
pub struct Decision {
    pub net: Mlp,
    tracker: StepTracker,
}

impl Decision {
    /// `summary_dim` must match `TreeSummary::to_vec().len()` (4 + n_branches).
    pub fn new(summary_dim: usize, rng: &mut Rng) -> Self {
        Decision {
            net: Mlp::new(&[summary_dim, 32, 2], rng),
            tracker: StepTracker::default(),
        }
    }

    /// Produce a decision value in [-1, 1] and a budget request.
    pub fn decide(&self, summary: &TreeSummary) -> (f32, BudgetRequest) {
        let out = self.net.forward(&summary.to_vec());
        let value = out[0].tanh();
        let urgency = out[1].abs().min(1.0);
        (
            value,
            BudgetRequest {
                urgency,
                extra_simulations: (urgency * 32.0) as usize,
            },
        )
    }

    /// Simplified supervised signal from a decision-flip label (Pipeline 4),
    /// with a real hand-written gradient through the tanh decision head
    /// (output 1, the urgency channel, stays a stub and receives no gradient).
    pub fn train_forward(&mut self, summary: &TreeSummary, flip_label: f32) -> f32 {
        let z = self.net.forward_train(&summary.to_vec());
        let value = z[0].tanh();
        let loss = crate::nn::scalar_mse(value, flip_label);
        let d_z = 2.0 * (value - flip_label) * (1.0 - value * value);
        self.net.backward_train(&[d_z, 0.0]);
        loss
    }
}

impl Trainable for Decision {
    fn name(&self) -> &'static str {
        "decision_d_psi"
    }
    fn param_count(&self) -> usize {
        self.net.param_count()
    }
    fn step(&mut self, lr: f32) {
        self.net.apply_update(lr);
        self.tracker.tick();
    }
    fn steps(&self) -> u64 {
        self.tracker.get()
    }
}
