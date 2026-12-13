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
//!
//! Two further §3.4 / Algorithm 3 pieces live here as well:
//! * **γ_θ edge-decay MLP** (Algorithm 3 line 5): a small net taking
//!   `[depth, child-Q variance]` and emitting the per-edge backpropagation
//!   decay factor through a sigmoid; trained through EI
//!   ([`SearchPolicy::train_decay`]).
//! * **Depth-consistency loss** (Algorithm 3 line 17):
//!   `L_depth = λ·(1/L)·Σ_ℓ ‖π̃^(ℓ) − sg(π^(ℓ))‖²` over the full 362-move
//!   space ([`SearchPolicy::depth_consistency`]).

use crate::data::sample::MOVES;
use crate::nn::{kl_divergence, mse, scalar_mse, sigmoid, softmax, Mlp};
use crate::rng::Rng;
use crate::types::{build_tree_state, F_THETA_INPUT_DIM, TREE_STATE_DIM};

use super::{StepTracker, Trainable};

/// f_θ hidden width (paper §3.4: hidden dimension 256).
const F_THETA_HIDDEN: usize = 256;
/// γ_θ small-MLP hidden width (paper: "a small MLP" over 2 inputs → 1 output).
const DECAY_HIDDEN: usize = 16;
/// λ_depth (paper §3.4: the coefficient provides mild regularization).
const LAMBDA_DEPTH: f32 = 0.1;

#[derive(Debug, Clone)]
pub struct SearchPolicy {
    pub net: Mlp,
    /// γ_θ edge-decay network (Algorithm 3 line 5), widths `[2, 16, 1]`;
    /// the output logit goes through a sigmoid to become the decay factor.
    pub decay: Mlp,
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
            decay: Mlp::new(&[2, DECAY_HIDDEN, 1], rng),
            tracker: StepTracker::default(),
        }
    }

    /// Per-edge decay factor γ_e = sigmoid(MLP([depth, child-Q variance]))
    /// (§3.4 backpropagation: Γ = Π γ_e along the path).
    pub fn gamma(&self, depth: f32, q_var: f32) -> f32 {
        sigmoid(self.decay.forward(&[depth, q_var])[0])
    }

    /// One backpropagation edge update: `Q ← Q + (Γ·v − Q)/N` (§3.4). The
    /// full tree applies this per node along the reversed path with the
    /// cumulative edge product Γ; the prototype exercises a single edge.
    pub fn backprop_q(&self, q: f32, n: f32, gamma: f32, v: f32) -> f32 {
        q + (gamma * v - q) / n
    }

    /// EI training of γ_θ (Algorithm 3 line 5): MSE between the
    /// backpropagated Q and the target Q, with the hand-written gradient
    /// `∂L/∂pre = 2(Q−Q*)·v/N · γ(1−γ)` through the sigmoid, then one SGD
    /// step on the decay net.
    pub fn train_decay(
        &mut self,
        depth: f32,
        q_var: f32,
        q: f32,
        n: f32,
        v: f32,
        target_q: f32,
        lr: f32,
    ) -> f32 {
        let pre = self.decay.forward_train(&[depth, q_var]);
        let g = sigmoid(pre[0]);
        let q_new = self.backprop_q(q, n, g, v);
        let loss = scalar_mse(q_new, target_q);
        let dpre = 2.0 * (q_new - target_q) / n * v * g * (1.0 - g);
        self.decay.backward_train(&[dpre]);
        self.decay.apply_update(lr);
        loss
    }

    /// Depth-consistency loss (§3.4 / Algorithm 3 line 17): for each depth
    /// term ℓ, pull f_θ's prediction π̃^(ℓ) (tree state at `base_depth + ℓ`)
    /// toward the stop-gradient search target π^(ℓ) with MSE over the full
    /// 362-move space (illegal moves are zero in both distributions). The
    /// prototype applies one SGD micro-step per term — a simplification of
    /// the summed loss, since `Mlp::forward_train` zeroes the gradient
    /// caches between terms. Returns `λ_depth · mean_ℓ MSE`.
    pub fn depth_consistency(
        &mut self,
        f: &[f32],
        base_depth: usize,
        n_terms: usize,
        target: &[f32],
        lr: f32,
    ) -> f32 {
        let terms = n_terms.max(1);
        let d = target.len().max(1) as f32;
        let mut total = 0.0f32;
        for k in 0..terms {
            let tree = build_tree_state(&[], 0.0, 0.0, base_depth + k, 1.0, 0.0);
            let logits = self.net.forward_train(&self.input(f, &tree));
            let pred = softmax(&logits);
            total += mse(&pred, target);
            // ∂MSE/∂logits through the softmax Jacobian:
            // c = 2(pred − target)/d ; delta_j = pred_j·(c_j − ⟨pred, c⟩).
            let c: Vec<f32> = pred
                .iter()
                .zip(target.iter())
                .map(|(p, t)| 2.0 * (p - t) / d)
                .collect();
            let dot: f32 = pred.iter().zip(c.iter()).map(|(p, ci)| p * ci).sum();
            let delta: Vec<f32> = pred.iter().zip(c.iter()).map(|(p, ci)| p * (ci - dot)).collect();
            self.net.backward_train(&delta);
            self.net.apply_update(lr);
        }
        LAMBDA_DEPTH * total / terms as f32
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
        self.net.param_count() + self.decay.param_count()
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

    /// γ_θ (Algorithm 3 line 5): the decay net takes [depth, q_var] and its
    /// sigmoid output is a valid decay factor in (0, 1).
    #[test]
    fn gamma_is_sigmoid_bounded() {
        let mut rng = Rng::new(11);
        let net = SearchPolicy::new(&mut rng);
        assert_eq!(net.decay.layers[0].in_dim, 2, "γ_θ input = [depth, q_var]");
        assert_eq!(net.decay.layers.last().unwrap().out_dim, 1);
        for &(d, v) in &[(0.0f32, 0.0f32), (3.0, 0.25), (19.0, 4.0), (64.0, 0.0)] {
            let g = net.gamma(d, v);
            assert!((0.0..1.0).contains(&g), "γ_θ out of (0,1): {g}");
        }
    }

    /// EI training of γ_θ must reduce the backprop-Q MSE under SGD.
    #[test]
    fn train_decay_reduces_mse() {
        let mut rng = Rng::new(13);
        let mut net = SearchPolicy::new(&mut rng);
        // q = 0, n = 1 ⇒ Q_new = γ·v; target 0.5·v pushes γ toward 0.5.
        let v = 0.8f32;
        let target = 0.5 * v;
        let first = net.train_decay(2.0, 0.25, 0.0, 1.0, v, target, 0.5);
        let mut last = first;
        for _ in 0..200 {
            last = net.train_decay(2.0, 0.25, 0.0, 1.0, v, target, 0.5);
        }
        assert!(last < first, "γ_θ MSE must decrease: {first} -> {last}");
        let g = net.gamma(2.0, 0.25);
        assert!((g - 0.5).abs() < 0.15, "γ_θ should approach target/v = 0.5, got {g}");
    }

    /// The depth-consistency loss must decrease as f_θ is pulled toward the
    /// search target across depths (§3.4 / Algorithm 3 line 17).
    #[test]
    fn depth_consistency_reduces_loss() {
        let mut rng = Rng::new(17);
        let mut net = SearchPolicy::new(&mut rng);
        let f = vec![0.05f32; FEATURE_DIM];
        let mut target = vec![0.0f32; MOVES];
        target[7] = 1.0;
        let first = net.depth_consistency(&f, 0, 2, &target, 0.05);
        let mut last = first;
        for _ in 0..100 {
            last = net.depth_consistency(&f, 0, 2, &target, 0.05);
        }
        assert!(last < first, "L_depth must decrease: {first} -> {last}");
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
