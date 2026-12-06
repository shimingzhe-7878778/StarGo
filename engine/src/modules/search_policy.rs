//! Search policy network `f_θ` (paper §3.4, Pipeline 2).
//!
//! Replaces the handcrafted UCT formula: it outputs a search-priority
//! distribution over candidate moves, sampled to drive MCTS selection. Trained
//! by EI on the normalised MCTS visit-frequency distribution (KL loss) — with a
//! **real hand-written gradient** (∂KL/∂logits = softmax − target).
//!
//! Paper spec (§3.4): a **4-layer MLP with hidden dimension 256**; the input
//! is `F_final (512) ⊕ search-tree state vector (128) = 640` dims (see
//! [`crate::types::build_tree_state`]); the output is the priority distribution
//! over the 362-move space.

use crate::data::sample::MOVES;
use crate::nn::{kl_divergence, softmax, Mlp};
use crate::rng::Rng;
use crate::types::{F_THETA_INPUT_DIM, TREE_STATE_DIM};

use super::{StepTracker, Trainable};

/// f_θ hidden width (paper §3.4: hidden dimension 256).
const F_THETA_HIDDEN: usize = 256;

#[derive(Debug, Clone)]
pub struct SearchPolicy {
    pub net: Mlp,
    tracker: StepTracker,
}

impl SearchPolicy {
    /// Paper-spec f_θ (§3.4): input `F_final (512) ⊕ tree state (128) = 640`,
    /// four linear layers with hidden 256, output = 362-move priority logits.
    pub fn new(rng: &mut Rng) -> Self {
        SearchPolicy {
            net: Mlp::new(
                &[
                    F_THETA_INPUT_DIM,
                    F_THETA_HIDDEN,
                    F_THETA_HIDDEN,
                    F_THETA_HIDDEN,
                    MOVES,
                ],
                rng,
            ),
            tracker: StepTracker::default(),
        }
    }

    /// Concatenate the position feature with the tree-state vector (§3.4 input).
    fn input(&self, f: &[f32], tree: &[f32]) -> Vec<f32> {
        debug_assert_eq!(f.len() + tree.len(), F_THETA_INPUT_DIM, "f_θ input dim mismatch");
        debug_assert_eq!(tree.len(), TREE_STATE_DIM, "tree state dim mismatch");
        let mut v = Vec::with_capacity(f.len() + tree.len());
        v.extend_from_slice(f);
        v.extend_from_slice(tree);
        v
    }

    /// Search-priority distribution over the 362 moves (inference path).
    pub fn forward(&self, f: &[f32], tree: &[f32]) -> Vec<f32> {
        softmax(&self.net.forward(&self.input(f, tree)))
    }

    /// EI training (Pipeline 2): forward, KL loss vs the normalised visit
    /// distribution, backprop. Apply the update with [`step`].
    pub fn train_forward(&mut self, f: &[f32], tree: &[f32], visit_target: &[f32]) -> f32 {
        let logits = self.net.forward_train(&self.input(f, tree));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::types::{build_tree_state, FEATURE_DIM};

    /// The network must match the paper §3.4 contract exactly: 4 linear
    /// layers, hidden 256, input 640 = F_final(512) ⊕ tree(128), output 362.
    #[test]
    fn f_theta_matches_paper_spec() {
        let mut rng = Rng::new(3);
        let net = SearchPolicy::new(&mut rng);
        assert_eq!(net.net.layers.len(), 4, "§3.4: 4-layer MLP");
        assert_eq!(net.net.layers[0].in_dim, F_THETA_INPUT_DIM);
        assert!(net.net.layers.windows(2).all(|w| w[0].out_dim == w[1].in_dim));
        for l in &net.net.layers[1..3] {
            assert_eq!(l.out_dim, F_THETA_HIDDEN, "hidden width 256");
        }
        assert_eq!(net.net.layers[3].out_dim, MOVES);

        let f = vec![0.1f32; FEATURE_DIM];
        let tree = build_tree_state(&[], 0.0, 0.0, 2, 32.0, 0.0);
        let out = net.forward(&f, &tree);
        assert_eq!(out.len(), MOVES);
        let sum: f32 = out.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4, "priority distribution must sum to 1");
    }

    /// EI training must genuinely reduce the KL loss under hand-written SGD.
    #[test]
    fn train_forward_reduces_kl() {
        let mut rng = Rng::new(5);
        let mut net = SearchPolicy::new(&mut rng);
        let f = vec![0.05f32; FEATURE_DIM];
        let tree = build_tree_state(&[], 0.2, 0.1, 1, 64.0, 32.0);
        let mut target = vec![0.0f32; MOVES];
        target[10] = 1.0; // peaked visit-distribution label

        let first = net.train_forward(&f, &tree, &target);
        let mut last = first;
        for _ in 0..300 {
            last = net.train_forward(&f, &tree, &target);
            net.step(0.05);
        }
        assert!(last < first, "KL loss must decrease: {first} -> {last}");
    }
}
