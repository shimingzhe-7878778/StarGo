//! Distribution-drift monitor (paper §3.10, Algorithm 10).
//!
//! Compares per-module output distributions across rounds; on significant drift
//! it lowers the affected module's learning rate and enables batch-sharing.
//! Prototype: a simplified Wasserstein proxy (mean shift) with a per-module
//! learning-rate scale vector.

use super::StepTracker;

#[derive(Debug, Clone)]
pub struct DriftMonitor {
    /// Previous round's per-module output mean.
    prev_means: Vec<f32>,
    /// Wasserstein threshold θ_w (Algorithm 10).
    pub theta_w: f32,
    /// Per-module learning-rate scale (shrunk on drift, reset periodically).
    pub lr_scale: Vec<f32>,
    /// Whether batch-sharing is active this round.
    pub share_flag: bool,
    tracker: StepTracker,
}

impl DriftMonitor {
    pub fn new(n_modules: usize) -> Self {
        DriftMonitor {
            prev_means: vec![0.0; n_modules],
            theta_w: 0.25,
            lr_scale: vec![1.0; n_modules],
            share_flag: false,
            tracker: StepTracker::default(),
        }
    }

    /// `module_outputs[i]` is module i's per-sample output this round.
    /// Returns the (mutated) per-module learning-rate scale.
    pub fn evaluate(&mut self, module_outputs: &[Vec<f32>]) -> &Vec<f32> {
        let mut any_drift = false;
        for (i, out) in module_outputs.iter().enumerate().take(self.lr_scale.len()) {
            let mean = out.iter().sum::<f32>() / out.len().max(1) as f32;
            let prev = self.prev_means.get(i).copied().unwrap_or(mean);
            let w = (mean - prev).abs(); // simplified Wasserstein pre-filter
            if w > self.theta_w {
                self.lr_scale[i] *= 0.5;
                any_drift = true;
            }
            if let Some(slot) = self.prev_means.get_mut(i) {
                *slot = mean;
            }
        }
        self.share_flag = any_drift;
        &self.lr_scale
    }

    /// Reset scales at the start of a fresh epoch (prevents permanent decay).
    pub fn reset_scales(&mut self) {
        for s in self.lr_scale.iter_mut() {
            *s = 1.0;
        }
        self.share_flag = false;
    }
}

impl DriftMonitor {
    pub fn steps(&self) -> u64 {
        self.tracker.get()
    }
}
