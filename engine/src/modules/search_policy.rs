//! Search policy network `f_θ` (paper §3.4, Pipeline 2).
//!
//! Replaces the handcrafted UCT formula: it outputs a search-priority
//! distribution over candidate moves, sampled to drive MCTS selection. Trained
//! by EI on the normalised MCTS visit-frequency distribution (KL loss) — with a
//! **real hand-written gradient** (∂KL/∂logits = softmax − target).

use crate::data::sample::MOVES;
use crate::nn::{kl_divergence, softmax, Mlp};
use crate::rng::Rng;

use super::{StepTracker, Trainable};

#[derive(Debug, Clone)]
pub struct SearchPolicy {
    pub net: Mlp,
    tracker: StepTracker,
}

impl SearchPolicy {
    pub fn new(feature_dim: usize, rng: &mut Rng) -> Self {
        SearchPolicy {
            net: Mlp::new(&[feature_dim, 128, MOVES], rng),
            tracker: StepTracker::default(),
        }
    }

    /// Search-priority distribution over the 362 moves (inference path).
    pub fn forward(&self, f: &[f32]) -> Vec<f32> {
        softmax(&self.net.forward(f))
    }

    /// EI training (Pipeline 2): forward, KL loss vs the normalised visit
    /// distribution, backprop. Apply the update with [`step`].
    pub fn train_forward(&mut self, f: &[f32], visit_target: &[f32]) -> f32 {
        let logits = self.net.forward_train(f);
        let pred = softmax(&logits);
        let loss = kl_divergence(visit_target, &pred);
        let delta: Vec<f32> = pred.iter().zip(visit_target.iter()).map(|(p, t)| p - t).collect();
        self.net.backward_train(&delta);
        loss
    }
}

impl Trainable for SearchPolicy {
    fn name(&self) -> &'static str {
        "search_policy_f_theta"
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
