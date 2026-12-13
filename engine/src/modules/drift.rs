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
