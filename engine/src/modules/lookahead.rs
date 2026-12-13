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

//! Look-ahead network `g_φ` and its style-aware simulation (paper §3.4.1, §3.4.2,
//! Algorithm 4, Pipeline 3).
//!
//! `g_φ` drives a K-ply look-ahead whose board transitions are computed exactly
//! by the deterministic Rule Engine (no learned dynamics), with the opponent
//! modelled by a proxy network. Training uses hybrid supervision: conventional
//! samples against the frozen evaluator, anchor samples against the Rule Engine
//! (weighted by `λ_anchor`).

use crate::data::sample::MOVES;
use crate::go::board::{Board, Stone};
use crate::go::rule_engine::RuleEngine;
use crate::nn::{scalar_mse, Mlp};
use crate::rng::Rng;
use crate::types::FEATURE_DIM;

use super::{StepTracker, Trainable};

/// Coarse 64-dim feature of a live board (stand-in for backbone features on the
/// search path, which operates on boards rather than npz features).
pub fn board_to_feature(b: &Board) -> Vec<f32> {
    let mut v = vec![0.0f32; FEATURE_DIM];
    let mut black = 0usize;
    let mut white = 0usize;
    for &s in b.stones.iter() {
        match s {
            Stone::Black => black += 1,
            Stone::White => white += 1,
            Stone::Empty => {}
        }
    }
    v[0] = black as f32 / 361.0;
    v[1] = white as f32 / 361.0;
    v[2] = (black as f32 - white as f32) / 361.0;

    // 4 quadrant (black - white) occupancy differences -> v[3..7]
    let half = 9;
    for (qi, (r0, c0)) in [(0usize, 0usize), (1, 0), (2, 9), (3, 9)]
        .iter()
        .enumerate()
    {
        let mut qb = 0.0f32;
        let mut qw = 0.0f32;
        for r in *r0..*r0 + half {
            for c in *c0..*c0 + half {
                match b.stones[r * 19 + c] {
                    Stone::Black => qb += 1.0,
                    Stone::White => qw += 1.0,
                    _ => {}
                }
            }
        }
        v[3 + qi] = (qb - qw) / (half * half) as f32;
    }

    // mobility: empty neighbours per colour -> v[7..9]
    let (bm, wm) = mobility(b);
    v[7] = bm as f32 / 361.0;
    v[8] = wm as f32 / 361.0;
    v
}

fn mobility(b: &Board) -> (usize, usize) {
    let mut bm = 0;
    let mut wm = 0;
    for (i, &s) in b.stones.iter().enumerate() {
        if s == Stone::Empty {
            continue;
        }
        for &n in Board::neighbors(i).iter() {
            if n != usize::MAX && b.stones[n] == Stone::Empty {
                if s == Stone::Black {
                    bm += 1;
                } else {
                    wm += 1;
                }
            }
        }
    }
    (bm, wm)
}

/// Online style encoder (paper §3.4.1); pre-trained and frozen before use.
#[derive(Debug, Clone)]
pub struct StyleEncoder {
    pub net: Mlp,
}

impl StyleEncoder {
    pub fn new(rng: &mut Rng) -> Self {
        StyleEncoder {
            net: Mlp::new(&[FEATURE_DIM, 32, 16], rng),
        }
    }
    pub fn encode(&self, f: &[f32]) -> Vec<f32> {
        self.net.forward(f)
    }
}

/// Opponent proxy base network (paper §3.4.1); pre-trained on multi-style data
/// and frozen. Maps `[F_final; z_opponent]` to an opponent move policy.
#[derive(Debug, Clone)]
pub struct OpponentProxy {
    pub net: Mlp,
}

impl OpponentProxy {
    pub fn new(style_dim: usize, rng: &mut Rng) -> Self {
        OpponentProxy {
            net: Mlp::new(&[FEATURE_DIM + style_dim, 32, MOVES], rng),
        }
    }
    /// Sample an opponent move from the proxy policy.
    pub fn sample_move(&self, f: &[f32], style: &[f32], legal: &[usize], rng: &mut Rng) -> usize {
        let mut z = Vec::with_capacity(f.len() + style.len());
        z.extend_from_slice(f);
        z.extend_from_slice(style);
        let logits = self.net.forward(&z);
        // pick the highest-logit legal move (greedy proxy).
        let best = legal
            .iter()
            .copied()
            .max_by(|&a, &b| logits[a].partial_cmp(&logits[b]).unwrap_or(std::cmp::Ordering::Equal));
        best.unwrap_or_else(|| rng.pick(legal))
    }
}

/// The look-ahead / evaluation network `g_φ`.
#[derive(Debug, Clone)]
pub struct Lookahead {
    pub style_encoder: StyleEncoder,
    pub opponent_proxy: OpponentProxy,
    pub value_head: Mlp,
    pub early_stop_head: Mlp,
    /// Frozen evaluator snapshot `g_φ^frozen` (capability-based updates).
    pub frozen: Option<Mlp>,
    pub lambda_anchor: f32,
    tracker: StepTracker,
}

impl Lookahead {
    pub fn new(rng: &mut Rng) -> Self {
        Lookahead {
            style_encoder: StyleEncoder::new(rng),
            opponent_proxy: OpponentProxy::new(16, rng),
            value_head: Mlp::new(&[FEATURE_DIM, 32, 1], rng),
            early_stop_head: Mlp::new(&[FEATURE_DIM, 1], rng),
            frozen: None,
            // Hybrid supervision (paper §3.4.1): the value term fits the spatial
            // value target, the anchor term fits the position's win rate
            // (globalTarget[0]). Equal weight keeps both learnable; the paper's
            // weight-5 "hard anchor" applies only to a small anchor-position
            // subset, not every sample.
            lambda_anchor: 1.0,
            tracker: StepTracker::default(),
        }
    }

    /// Evaluate a board position with the value head (tanh-bounded).
    pub fn evaluate(&self, b: &Board) -> f32 {
        let f = board_to_feature(b);
        (self.value_head.forward(&f)[0]).tanh()
    }

    /// A simplified K-ply look-ahead (Algorithm 4): our moves are greedy from the
    /// value head's view, opponent moves are sampled from the proxy; transitions
    /// are computed exactly by the Rule Engine.
    pub fn lookahead_value(
        &self,
        board: &Board,
        depth: usize,
        rules: &RuleEngine,
        rng: &mut Rng,
    ) -> f32 {
        let style = self.style_encoder.encode(&board_to_feature(board));
        let mut b = board.clone();
        for _ in 0..depth {
            if b.is_game_over() {
                break;
            }
            let legal = rules.legal_moves(&b);
            if legal.is_empty() {
                break;
            }
            let f = board_to_feature(&b);
            let move_ = self.opponent_proxy.sample_move(&f, &style, &legal, rng);
            b = rules.apply(&b, move_);
        }
        self.evaluate(&b)
    }

    /// Hybrid-supervised training step on a real sample (Pipeline 3):
    /// `L_total = L_conventional + λ_anchor · L_anchor`, with a real hand-written
    /// gradient through the tanh output (∂pred/∂z = 1 − pred²).
    pub fn train_forward(&mut self, f: &[f32], value_target: &[i8], anchor: f32) -> f32 {
        let z = self.value_head.forward_train(f);
        let pred = z[0].tanh();
        let target = value_target.iter().map(|&x| x as i32).sum::<i32>() as f32
            / value_target.len().max(1) as f32
            / 120.0;
        let anchor = anchor.clamp(-1.0, 1.0);
        let l_conv = scalar_mse(pred, target);
        let l_anchor = scalar_mse(pred, anchor);
        let loss = l_conv + self.lambda_anchor * l_anchor;
        let d_pred = 2.0 * (pred - target) + self.lambda_anchor * 2.0 * (pred - anchor);
        self.value_head.backward_train(&[d_pred * (1.0 - pred * pred)]);
        loss
    }

    /// Capability-based frozen-snapshot update (paper §3.8, Algorithm 11 line 69-70).
    pub fn snapshot_frozen(&mut self) {
        self.frozen = Some(self.value_head.clone());
        self.tracker.tick();
    }

    /// Frozen-evaluator value (for cognitive calibration); falls back to the
    /// live head until the first snapshot is taken.
    pub fn frozen_value(&self, f: &[f32]) -> f32 {
        let net = self.frozen.as_ref().unwrap_or(&self.value_head);
        (net.forward(f)[0]).tanh()
    }
}

impl Trainable for Lookahead {
    fn name(&self) -> &'static str {
        "lookahead_g_phi"
    }
    fn param_count(&self) -> usize {
        self.value_head.param_count() + self.early_stop_head.param_count()
    }
    fn step(&mut self, lr: f32) {
        // value_head learns (Pipeline 3); the early-stop head stays a stub.
        self.value_head.apply_update(lr);
        self.tracker.tick();
    }
    fn steps(&self) -> u64 {
        self.tracker.get()
    }
}
