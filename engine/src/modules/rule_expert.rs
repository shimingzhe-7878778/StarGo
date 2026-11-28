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
    tracker: StepTracker,
}

impl RuleExpertGate {
    pub fn new(n: usize, feature_dim: usize, rng: &mut Rng) -> Self {
        let experts = (0..n).map(|i| RuleExpert::new(i, feature_dim, rng)).collect();
        RuleExpertGate {
            experts,
            threshold: 0.3,
            tracker: StepTracker::default(),
        }
    }

    /// One-vote-veto compliance check (Algorithm 3, line 8). `scores` are the
    /// routing-header activation scores, one per expert.
    pub fn check(&self, f: &[f32], scores: &[f32]) -> bool {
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
