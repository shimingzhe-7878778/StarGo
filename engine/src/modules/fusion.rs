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

//! Dual-layer weighted-product fusion + DFPN hard override (paper §3.7, Algorithm 5).
//!
//! Compliant branch value estimates are fused into a single win-rate via the
//! sparsity-discounted weighted product `P = Πv^p / (Πv^p + Π(1-v)^p)`. The DFPN
//! (distribution-free probabilistic neural network) can override the result on a
//! conclusive proof — stubbed here as a pass-through.

use crate::go::board::PASS;
use crate::types::{BranchResult, FusionResult};

#[derive(Debug, Clone, Default)]
pub struct Fusion;

impl Fusion {
    pub fn new() -> Self {
        Fusion
    }

    /// Weighted-product fusion over the compliant branches (Algorithm 5).
    pub fn fuse(&self, branches: &[BranchResult], lambda_sparse: f32) -> FusionResult {
        let compliant: Vec<&BranchResult> =
            branches.iter().filter(|b| b.compliant).collect();
        if compliant.is_empty() {
            return FusionResult {
                p_win: 0.5,
                move_: PASS,
            };
        }
        let total: f32 = compliant
            .iter()
            .map(|b| (b.alpha + b.beta).max(1e-7).powf(lambda_sparse))
            .sum();
        let (mut num, mut den) = (1.0f32, 1.0f32);
        for b in &compliant {
            let n = (b.alpha + b.beta).max(1e-7);
            let p = n.powf(lambda_sparse) / total;
            let v = (b.alpha / (b.alpha + b.beta)).clamp(1e-7, 1.0 - 1e-7);
            num *= v.powf(p);
            den *= (1.0 - v).powf(p);
        }
        let p_branches = num / (num + den);
        let p_win = dfpn_override(p_branches);
        let move_ = compliant
            .iter()
            .max_by(|a, b| a.value.partial_cmp(&b.value).unwrap_or(std::cmp::Ordering::Equal))
            .map(|b| b.move_)
            .unwrap_or(PASS);
        FusionResult { p_win, move_ }
    }
}

/// DFPN hard-override (paper §3.7). Prototype: no conclusive proof is found, so
/// the neural-fusion result passes through unchanged.
fn dfpn_override(p_branches: f32) -> f32 {
    p_branches
}
