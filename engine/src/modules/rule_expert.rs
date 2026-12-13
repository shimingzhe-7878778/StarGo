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

//! Rule-expert compliance gate — gating-free MoE (paper §3.5.2, Algorithm 3).
//!
//! A set of lightweight binary classifiers. They are trained offline on
//! noise-free synthetic data from the Rule Engine and then frozen. At inference
//! an activated expert (routing-header score above threshold) can veto a move:
//! `C(s,a) = ∏ r_j` over activated experts (one-vote veto).

use crate::nn::{bce, Mlp, sigmoid};
use crate::rng::Rng;

use super::{StepTracker, Trainable};

#[derive(Debug, Clone)]
pub struct RuleExpert {
    pub id: usize,
    pub net: Mlp,
}

impl RuleExpert {
    pub fn new(id: usize, feature_dim: usize, rng: &mut Rng) -> Self {
        RuleExpert {
            id,
            net: Mlp::new(&[feature_dim, 128, 1], rng),
        }
    }

    /// Binary compliance verdict.
    pub fn verdict(&self, f: &[f32]) -> bool {
        sigmoid(self.net.forward(f)[0]) > 0.5
    }

    /// Offline training signal: BCE against a legality label from the Rule
    /// Engine (the noise-free synthetic supervision of Algorithm 3).
    pub fn train_forward(&self, f: &[f32], legal: bool) -> f32 {
        let p = sigmoid(self.net.forward(f)[0]);
        bce(p, if legal { 1.0 } else { 0.0 })
    }
}

impl Trainable for RuleExpert {
    fn name(&self) -> &'static str {
        const NAMES: [&str; 8] = [
            "rule_expert_0",
            "rule_expert_1",
            "rule_expert_2",
            "rule_expert_3",
            "rule_expert_4",
            "rule_expert_5",
            "rule_expert_6",
            "rule_expert_7",
        ];
        NAMES.get(self.id).copied().unwrap_or("rule_expert")
    }
    fn param_count(&self) -> usize {
        self.net.param_count()
    }
    /// Frozen at inference; the offline EI pipeline is represented by the gate.
    fn step(&mut self, _lr: f32) {}
    fn steps(&self) -> u64 {
        0
    }
}

#[derive(Debug, Clone)]
pub struct RuleExpertGate {
    pub experts: Vec<RuleExpert>,
    /// Activation threshold on the routing-header scores (paper: 0.3).
    pub threshold: f32,
    /// Per-expert routing headers: `n_experts x feature_dim` (stub of the
    /// L2+LSH extraction from each expert's first-layer weights). Per
    /// §3.5.2.2 the rule experts gate on **their own** headers — not on the
    /// style branches' scores — which also keeps the verdict indexing safe
    /// when `n_experts != n_branches`.
    pub headers: Vec<Vec<f32>>,
    tracker: StepTracker,
}

impl RuleExpertGate {
    pub fn new(n: usize, feature_dim: usize, rng: &mut Rng) -> Self {
        let experts = (0..n).map(|i| RuleExpert::new(i, feature_dim, rng)).collect();
        let headers = (0..n)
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
        RuleExpertGate {
            experts,
            threshold: 0.3,
            headers,
            tracker: StepTracker::default(),
        }
    }

    /// Expert activation scores: batched dot of each expert's own routing
    /// header with the board feature (§3.5.2.2).
    pub fn header_scores(&self, f: &[f32]) -> Vec<f32> {
        self.headers
            .iter()
            .map(|h| h.iter().zip(f.iter()).map(|(a, b)| a * b).sum())
            .collect()
    }

    /// Re-extract routing headers at the start of a training round (Algorithm
    /// 11 phase 1: all expert blocks, *including rule experts*).
    pub fn reextract_headers(&mut self, rng: &mut Rng) {
        for h in self.headers.iter_mut() {
            for e in h.iter_mut() {
                *e = if rng.range_usize(2) == 0 { 1.0 } else { -1.0 };
            }
        }
    }

    /// One-vote-veto compliance check (§3.5.2.2): activate the experts whose
    /// own routing-header score exceeds the threshold, then AND their binary
    /// verdicts — any single 0 rejects the candidate.
    pub fn check(&self, f: &[f32]) -> bool {
        let scores = self.header_scores(f);
        let activated = scores
            .iter()
            .enumerate()
            .filter(|(_, s)| **s > self.threshold)
            .map(|(i, _)| self.experts[i].verdict(f))
            .collect::<Vec<_>>();
        if activated.is_empty() {
            return true; // no expert activated -> pass
        }
        activated.into_iter().all(|ok| ok)
    }

    pub fn count(&self) -> usize {
        self.experts.len()
    }
}

impl Trainable for RuleExpertGate {
    fn name(&self) -> &'static str {
        "rule_expert_gate"
    }
    fn param_count(&self) -> usize {
        self.experts.iter().map(|e| e.param_count()).sum()
    }
    fn step(&mut self, _lr: f32) {
        // Offline EI pipeline placeholder (experts themselves are frozen).
        self.tracker.tick();
    }
    fn steps(&self) -> u64 {
        self.tracker.get()
    }
}
