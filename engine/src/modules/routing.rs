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

//! Context-aware decentralized differentiable federated routing (paper §3.6, Algorithm 2).
//!
//! Offline base network + lightweight online adaptation layer. Routing headers
//! (fixed-length binary vectors derived from expert weights) are re-extracted at
//! the start of each round and drive the LFCS activation / rule-expert gating.

use crate::nn::{normalize, softmax, Mlp};
use crate::rng::Rng;

use super::{StepTracker, Trainable};

#[derive(Debug, Clone)]
pub struct FederatedRouter {
    /// Offline base: `[F_final; feedback] -> n_branches` scores.
    pub offline_base: Mlp,
    /// Online adaptation layer: `feedback -> n_branches` (hidden 32 per paper).
    pub online_adapter: Mlp,
    /// Routing headers: `n_branches x feature_dim` (stub of the L2+LSH
    /// extraction from expert first-layer weights).
    pub headers: Vec<Vec<f32>>,
    /// Bidding normalisation constant λ (learnable, init 0.1).
    pub lambda: f32,
    /// η_online (paper: 1% of the offline learning rate).
    pub eta_online: f32,
    tracker: StepTracker,
}

impl FederatedRouter {
    pub fn new(feature_dim: usize, feedback_dim: usize, n_branches: usize, rng: &mut Rng) -> Self {
        let offline_base = Mlp::new(&[feature_dim + feedback_dim, 32, n_branches], rng);
        let online_adapter = Mlp::new(&[feedback_dim, 32, n_branches], rng);
        let headers = (0..n_branches)
            .map(|_| {
                (0..feature_dim)
                    .map(|_| {
                        if rng.range_usize(2) == 0 {
                            1.0
                        } else {
                            -1.0
                        }
                    })
                    .collect()
            })
            .collect();
        FederatedRouter {
            offline_base,
            online_adapter,
            headers,
            lambda: 0.1,
            eta_online: 0.01,
            tracker: StepTracker::default(),
        }
    }

    /// Routing weights over the branches (Algorithm 2, lines 1-8).
    pub fn route(&self, f: &[f32], feedback: &[f32]) -> Vec<f32> {
        let mut z = Vec::with_capacity(f.len() + feedback.len());
        z.extend_from_slice(f);
        z.extend_from_slice(feedback);
        let c = self.offline_base.forward(&z);
        let delta = self.online_adapter.forward(feedback);
        let combined: Vec<f32> = c
            .iter()
            .zip(delta.iter())
            .map(|(a, b)| a + self.eta_online * b)
            .collect();
        softmax(&combined)
    }

    /// Differentiable alignment of the routing distribution with the branch
    /// win rates (a smooth surrogate for the paper's non-differentiable
    /// Spearman bid objective). Backprops into the offline base; the online
    /// adapter is a frozen stub. Returns the cross-entropy loss.
    pub fn train_forward(&mut self, f: &[f32], feedback: &[f32], win_rates: &[f32]) -> f32 {
        let mut z = Vec::with_capacity(f.len() + feedback.len());
        z.extend_from_slice(f);
        z.extend_from_slice(feedback);
        let c = self.offline_base.forward_train(&z);
        let delta = self.online_adapter.forward(feedback);
        let combined: Vec<f32> =
            c.iter().zip(delta.iter()).map(|(a, b)| a + self.eta_online * b).collect();
        let w = softmax(&combined);
        let t = normalize(win_rates);
        let loss = -t.iter().zip(w.iter()).map(|(a, b)| a * b.max(1e-9).ln()).sum::<f32>();
        // d(CE)/d(combined logit) = w - t ; delta is treated as constant.
        let grad: Vec<f32> = w.iter().zip(t.iter()).map(|(a, b)| a - b).collect();
        self.offline_base.backward_train(&grad);
        loss
    }

    /// LFCS activation scores: batched dot of routing headers with the feature.
    pub fn header_scores(&self, f: &[f32]) -> Vec<f32> {
        self.headers
            .iter()
            .map(|h| h.iter().zip(f.iter()).map(|(a, b)| a * b).sum())
            .collect()
    }

    /// Re-extract routing headers at the start of a training round (stub).
    pub fn reextract_headers(&mut self, rng: &mut Rng) {
        let dim = self.headers.first().map(|h| h.len()).unwrap_or(0);
        for h in self.headers.iter_mut() {
            for e in h.iter_mut() {
                *e = if rng.range_usize(2) == 0 { 1.0 } else { -1.0 };
            }
        }
        let _ = dim;
    }
}

impl Trainable for FederatedRouter {
    fn name(&self) -> &'static str {
        "federated_router"
    }
    fn param_count(&self) -> usize {
        self.offline_base.param_count() + self.online_adapter.param_count()
    }
    fn step(&mut self, lr: f32) {
        // offline base learns; online adapter is a frozen stub.
        self.offline_base.apply_update(lr);
        self.tracker.tick();
    }
    fn steps(&self) -> u64 {
        self.tracker.get()
    }
}
