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

//! Hardware adapter (paper §3.12): kernel-level scheduling.
//!
//! Full system drives cgroups v1/v2, nice/ionice, CPU affinity, NUMA policy and
//! SCHED_DEADLINE. Prototype: a simulated adapter exposing a [`HardwareState`]
//! and applying virtual quotas; the OS-specific syscalls are deferred (compat
//! priority: local Linux first, then Windows / other platforms).

use crate::types::HardwareState;

use super::{StepTracker, Trainable};

#[derive(Debug, Clone)]
pub struct HardwareAdapter {
    /// Free compute capacity C_free (normalised).
    pub c_free: f32,
    /// Current virtual quota C_virtual = α·C_free.
    pub quota: f32,
    /// Pressure-stall-information level (0 = none, 2 = critical).
    psi_level: u8,
    tracker: StepTracker,
}

impl Default for HardwareAdapter {
    fn default() -> Self {
        HardwareAdapter {
            c_free: 1.0,
            quota: 0.5,
            psi_level: 0,
            tracker: StepTracker::default(),
        }
    }
}

impl HardwareAdapter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn state(&self) -> HardwareState {
        HardwareState {
            free_frac: self.quota,
            psi_level: self.psi_level,
            load: 0.5,
        }
    }

    /// Quota randomisation: `C_virtual = α·C_free`, α ∈ [0.1, 0.9] (paper §3.11).
    pub fn set_virtual_quota(&mut self, alpha: f32) {
        self.quota = (alpha * self.c_free).clamp(0.1, 0.9);
    }

    pub fn set_psi_level(&mut self, level: u8) {
        self.psi_level = level;
    }
}

impl Trainable for HardwareAdapter {
    fn name(&self) -> &'static str {
        "hardware_adapter"
    }
    fn param_count(&self) -> usize {
        0 // not learned; the meta-controller is the learned scheduler
    }
    fn step(&mut self, _lr: f32) {
        self.tracker.tick();
    }
    fn steps(&self) -> u64 {
        self.tracker.get()
    }
}
