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

//! Static frozen hybrid backbone (paper §3.2).
//!
//! Full system: a pre-trained, converged CNN + Swin Transformer (~25M params)
//! with gradient blocking during non-retraining periods. Prototype: a single
//! frozen linear projection. It is the one trainable interface that is
//! *intentionally never stepped* — its `step` is a no-op by design.

use crate::nn::Linear;
use crate::rng::Rng;
use crate::types::Features;

use super::Trainable;

#[derive(Debug, Clone)]
pub struct FrozenBackbone {
    proj: Linear,
}

impl FrozenBackbone {
    pub fn new(feature_dim: usize, out_dim: usize, rng: &mut Rng) -> Self {
        FrozenBackbone {
            proj: Linear::new(feature_dim, out_dim, rng),
        }
    }

    /// Frozen feature extraction.
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        self.proj.forward(x)
    }

    /// Feature extraction tagged with the current weight version.
    pub fn features(&self, x: &[f32], version: u64) -> Features {
        Features::new(self.forward(x), version)
    }

    pub fn out_dim(&self) -> usize {
        self.proj.out_dim
    }
}

impl Trainable for FrozenBackbone {
    fn name(&self) -> &'static str {
        "frozen_backbone"
    }
    fn param_count(&self) -> usize {
        self.proj.param_count()
    }
    /// FROZEN: gradient is blocked (paper §1.2). Retraining is a separate,
    /// infrequent pipeline, not part of the per-sample step.
    fn step(&mut self, _lr: f32) {}
    fn steps(&self) -> u64 {
        0
    }
}
