//! Meta-controller (paper §3.11, Algorithm 8): physical-feedback scheduler.
//!
//! Manages the shared buffer pool and arbitrates budget requests against live
//! hardware state, with PSI-driven pool shrinking and a circuit-breaker.
//! The decision network follows the paper §4.5 spec (4-layer MLP, hidden 256);
//! the buffer-pool and arbitration logic is implemented for real.

use crate::nn::Mlp;
use crate::rng::Rng;
use crate::types::{BudgetRequest, BudgetResponse, HardwareState};

use super::{StepTracker, Trainable};

#[derive(Debug, Clone)]
pub struct MetaController {
    pub net: Mlp,
    /// Shared buffer pool size (search).
    pub buffer_pool: usize,
    /// δ: fraction of the pool shrunk on a PSI warning (paper: 10%).
    pub pool_delta_frac: f32,
    tracker: StepTracker,
}

impl MetaController {
    pub fn new(rng: &mut Rng, pool_size: usize) -> Self {
        MetaController {
            // §4.5: 4-layer MLP, hidden dimension 256 (input: the 3-dim
            // physical-feedback state; output: 4 scheduling actions).
            net: Mlp::new(&[3, 256, 256, 256, 4], rng),
            buffer_pool: pool_size,
            pool_delta_frac: 0.1,
            tracker: StepTracker::default(),
        }
    }

    /// Arbitrate a budget request against hardware state and the buffer pool.
    pub fn process(&mut self, req: &BudgetRequest, hw: &HardwareState) -> BudgetResponse {
        let need = req.extra_simulations;
        let approved = need > 0 && need <= self.buffer_pool && hw.psi_level < 2;
        if approved {
            self.buffer_pool -= need;
        }
        BudgetResponse {
            approved,
            allocated: if approved { need } else { 0 },
        }
    }

    /// PSI warning: shrink the buffer pool by δ (Algorithm 8, lines 17-20).
    pub fn on_psi_warning(&mut self, level: u8) {
        if level > 0 {
            self.buffer_pool = (self.buffer_pool as f32 * (1.0 - self.pool_delta_frac)) as usize;
        }
    }

    /// Online supervised update from physical feedback (placeholder step).
    pub fn update(&mut self, _feedback: f32) {
        self.tracker.tick();
    }
}

impl Trainable for MetaController {
    fn name(&self) -> &'static str {
        "meta_controller"
    }
    fn param_count(&self) -> usize {
        self.net.param_count()
    }
    fn step(&mut self, _lr: f32) {
        self.tracker.tick();
    }
    fn steps(&self) -> u64 {
        self.tracker.get()
    }
}
