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
