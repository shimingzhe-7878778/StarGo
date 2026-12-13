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

//! MCTS shell (paper §3.3, §3.5).
//!
//! The full system maintains a persistent search tree with selection /
//! expansion / simulation / backprop. In the prototype the tree is a lightweight
//! shell: selection samples the root's `f_θ` priority distribution over legal
//! moves, and each branch's candidate is evaluated by `g_φ`'s Rule-Engine-driven
//! look-ahead. The visit distribution produced here is exactly the label shape
//! `f_θ` is trained on.

use crate::data::sample::MOVES;
use crate::go::board::Board;
use crate::go::rule_engine::RuleEngine;
use crate::modules::lookahead::Lookahead;
use crate::modules::search_policy::SearchPolicy;
use crate::nn::normalize;
use crate::rng::Rng;
use crate::types::{build_tree_state, BranchResult, TreeSummary};

pub struct Mcts {
    pub f_theta: SearchPolicy,
    pub g_phi: Lookahead,
    pub rules: RuleEngine,
    pub rng: Rng,
}

impl Mcts {
    pub fn new(f_theta: SearchPolicy, g_phi: Lookahead, rules: RuleEngine, rng: Rng) -> Self {
        Mcts {
            f_theta,
            g_phi,
            rules,
            rng,
        }
    }

    /// Sync the search-side copies with the training-side (learned) networks at
    /// the start of a round. (The full system would share one weight set; the
    /// prototype keeps search and training on separate copies and refreshes
    /// them each round.)
    pub fn refresh(&mut self, f_theta: &SearchPolicy, g_phi: &Lookahead) {
        self.f_theta = f_theta.clone();
        self.g_phi = g_phi.clone();
    }

    /// Sample one move from `policy`, restricted to `legal`.
    fn sample_move(&mut self, policy: &[f32], legal: &[usize]) -> usize {
        if legal.is_empty() {
            return 0;
        }
        let lp = normalize(&legal.iter().map(|&m| policy[m]).collect::<Vec<_>>());
        let r = self.rng.next_f32();
        let mut acc = 0.0f32;
        for (i, &m) in legal.iter().enumerate() {
            acc += lp[i];
            if r <= acc {
                return m;
            }
        }
        *legal.last().unwrap()
    }

    /// Run the simplified search from `board` with feature vector `f` at the
    /// given game `depth`. Returns (per-branch results, tree summary, root
    /// visit distribution).
    pub fn search(
        &mut self,
        board: &Board,
        f: &[f32],
        n_branches: usize,
        sims: usize,
        depth: usize,
    ) -> (Vec<BranchResult>, TreeSummary, Vec<f32>) {
        let legal = self.rules.legal_moves(board);
        // §3.4 tree-state encoding of this node. The shell evaluates one ply
        // per position with no accumulated visits/Q statistics yet, so N is the
        // planned simulation budget and the Q fields encode as 0; per-node
        // statistics arrive with the full MCTS tree integration.
        let tree = build_tree_state(&[], 0.0, 0.0, depth, sims as f32, 0.0);
        let policy = self.f_theta.forward(f, &tree);

        if legal.is_empty() {
            let empty = TreeSummary {
                branch_values: vec![0.0; n_branches],
                uncertainty: 0.0,
                lambda_sparse: 0.0,
                simulations: 0,
            };
            return (Vec::new(), empty, vec![0.0; MOVES]);
        }

        // Root visit distribution from f_θ-guided sampling (EI label shape).
        let mut visits = vec![0.0f32; MOVES];
        for _ in 0..sims {
            visits[self.sample_move(&policy, &legal)] += 1.0;
        }
        let visit_dist = normalize(&visits);

        // Per-branch candidate + look-ahead value.
        let mut results: Vec<BranchResult> = Vec::with_capacity(n_branches);
        let mut values: Vec<f32> = Vec::with_capacity(n_branches);
        for i in 0..n_branches {
            let cand = legal[self.rng.range_usize(legal.len())];
            let after = self.rules.apply(board, cand);
            let value = self.g_phi.lookahead_value(&after, 3, &self.rules, &mut self.rng);
            let a = 1.0 + value.abs().clamp(0.0, 0.9) * 20.0;
            let b = 21.0 - a;
            values.push(value);
            results.push(BranchResult {
                branch: i,
                move_: cand,
                alpha: a,
                beta: b,
                value,
                policy: policy.clone(),
                compliant: true,
            });
        }

        let mean = values.iter().sum::<f32>() / values.len().max(1) as f32;
        let uncertainty = values
            .iter()
            .map(|v| (v - mean) * (v - mean))
            .sum::<f32>()
            / values.len().max(1) as f32;

        // Sparsity: 1 - (duplicate candidate ratio), a coverage proxy (§3.9).
        let mut distinct = std::collections::HashSet::new();
        for r in &results {
            distinct.insert(r.move_);
        }
        let dup_frac = 1.0 - distinct.len() as f32 / results.len().max(1) as f32;
        let lambda_sparse = 1.0 - dup_frac * 0.5;

        let summary = TreeSummary {
            branch_values: values,
            uncertainty,
            lambda_sparse,
            simulations: sims * n_branches,
        };
        (results, summary, visit_dist)
    }
}
