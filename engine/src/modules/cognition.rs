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

//! Cognitive calibrator — random exploration – frozen evaluation – supervised
//! learning (paper §3.8, Algorithm 9).
//!
//! Novel positions (low routing coverage + high cross-branch value variance) are
//! evaluated by the frozen `g_φ^frozen` and the live `g_φ` is pulled toward it
//! with `L_calib = MSE(g_φ, g_φ^frozen)`.

use crate::nn::scalar_mse;

use super::StepTracker;

#[derive(Debug, Clone)]
pub struct CognitiveCalibrator {
    /// Routing-coverage threshold (Algorithm 9, line 5).
    pub coverage_threshold: f32,
    /// Cross-branch variance threshold.
    pub variance_threshold: f32,
    tracker: StepTracker,
}

impl Default for CognitiveCalibrator {
    fn default() -> Self {
        CognitiveCalibrator {
            coverage_threshold: 0.15,
            variance_threshold: 0.8,
            tracker: StepTracker::default(),
        }
    }
}

impl CognitiveCalibrator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Novelty test (Algorithm 9, lines 4-5).
    pub fn is_novel(&self, coverage: f32, var_branches: f32) -> bool {
        coverage < self.coverage_threshold && var_branches > self.variance_threshold
    }

    /// `L_calib`, zero for non-novel positions (Algorithm 9, line 8).
    pub fn calibrate(&mut self, g_pred: f32, g_frozen: f32, is_novel: bool) -> f32 {
        if is_novel {
            self.tracker.tick();
            scalar_mse(g_pred, g_frozen)
        } else {
            0.0
        }
    }
}
