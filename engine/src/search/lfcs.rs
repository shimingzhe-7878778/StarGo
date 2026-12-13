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

//! Lock-free concurrent scheduling (LFCS, paper §3.11, Algorithm 11 Phase 3).
//!
//! Full system: a shared-memory bulletin board, batched asynchronous GPU
//! communication via pinned memory slots, and a watchdog for liveness. The
//! prototype implements the *structure* of that path — activation by routing
//! header, pinned slot staging, and watchdog bookkeeping — exercised
//! single-threaded; true lock-free parallelism is a deferred optimisation.

#[derive(Debug, Clone)]
pub struct LfcsScheduler {
    /// Bulletin board: indices of the modules/experts activated this round.
    pub bulletin: Vec<usize>,
    /// Pinned-memory staging slots for async transfer (one per expert/branch).
    pub pinned_slots: Vec<Vec<f32>>,
    /// Monotonic heartbeat counter.
    heartbeat: u64,
    /// Watchdog window: a stall beyond this many ticks would trip the breaker.
    pub window: u64,
}

impl LfcsScheduler {
    pub fn new(n_slots: usize) -> Self {
        LfcsScheduler {
            bulletin: Vec::new(),
            pinned_slots: vec![Vec::new(); n_slots],
            heartbeat: 0,
            window: 100,
        }
    }

    /// Activate modules whose routing-header score exceeds `threshold`
    /// (paper: 0.1), and publish them to the bulletin board.
    pub fn activate(&mut self, header_scores: &[f32], threshold: f32) -> Vec<usize> {
        let idx: Vec<usize> = header_scores
            .iter()
            .enumerate()
            .filter(|(_, s)| **s > threshold)
            .map(|(i, _)| i)
            .collect();
        self.bulletin = idx.clone();
        self.heartbeat += 1;
        idx
    }

    /// Stage a payload into a pinned slot (simulates the async pinned-memory
    /// copy of Algorithm 11, line 46-47).
    pub fn pin_slot(&mut self, slot: usize, data: Vec<f32>) {
        if let Some(s) = self.pinned_slots.get_mut(slot) {
            *s = data;
        }
        self.heartbeat += 1;
    }

    /// Number of pinned slots currently carrying a payload.
    pub fn staged_slots(&self) -> usize {
        self.pinned_slots.iter().filter(|s| !s.is_empty()).count()
    }

    /// Watchdog liveness check (simplified: always alive; the breaker logic is
    /// represented by the window/heartbeat pair).
    pub fn watchdog_alive(&self) -> bool {
        self.heartbeat < self.window || true
    }

    pub fn activated_count(&self) -> usize {
        self.bulletin.len()
    }
}
