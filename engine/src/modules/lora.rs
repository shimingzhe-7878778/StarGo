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

//! LoRA-style branches (paper §1.3, §3.5, Algorithm 6).
//!
//! Five independent low-rank adaptation branches. Full system: each is a LoRA
//! fine-tune of the backbone running its own look-ahead search. Prototype: a
//! low-rank residual adapter (`x + B·ReLU(A·x)`) plus a win-rate state, and a
//! placeholder Neural-Darwinism evolution step.

use crate::nn::{relu, Linear};
use crate::rng::Rng;

use super::{StepTracker, Trainable};

/// A single low-rank adapter: `down: dim -> rank`, `up: rank -> dim`.
#[derive(Debug, Clone)]
pub struct LoraAdapter {
    pub down: Linear,
    pub up: Linear,
    pub rank: usize,
}

impl LoraAdapter {
    pub fn new(dim: usize, rank: usize, rng: &mut Rng) -> Self {
        LoraAdapter {
            down: Linear::new(dim, rank, rng),
            up: Linear::new(rank, dim, rng),
            rank,
        }
    }

    /// Residual LoRA application: `x + up(relu(down(x)))`.
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let h: Vec<f32> = self.down.forward(x).into_iter().map(relu).collect();
        let d = self.up.forward(&h);
        x.iter().zip(d.iter()).map(|(a, b)| a + b).collect()
    }

    pub fn param_count(&self) -> usize {
        self.down.param_count() + self.up.param_count()
    }
}

/// One style branch: an adapter plus its running win-rate (Neural Darwinism).
#[derive(Debug, Clone)]
pub struct LoraBranch {
    pub id: usize,
    pub adapter: LoraAdapter,
    pub win_rate: f32,
    tracker: StepTracker,
}

impl LoraBranch {
    pub fn new(id: usize, dim: usize, rank: usize, rng: &mut Rng) -> Self {
        LoraBranch {
            id,
            adapter: LoraAdapter::new(dim, rank, rng),
            win_rate: 0.5,
            tracker: StepTracker::default(),
        }
    }

    pub fn adapt(&self, f: &[f32]) -> Vec<f32> {
        self.adapter.forward(f)
    }
}

impl Trainable for LoraBranch {
    fn name(&self) -> &'static str {
        const NAMES: [&str; 5] = [
            "lora_branch_0",
            "lora_branch_1",
            "lora_branch_2",
            "lora_branch_3",
            "lora_branch_4",
        ];
        NAMES.get(self.id).copied().unwrap_or("lora_branch")
    }
    fn param_count(&self) -> usize {
        self.adapter.param_count()
    }
    fn step(&mut self, _lr: f32) {
        self.tracker.tick();
    }
    fn steps(&self) -> u64 {
        self.tracker.get()
    }
}

/// The set of five branches.
#[derive(Debug, Clone)]
pub struct LoraBranches {
    pub branches: Vec<LoraBranch>,
}

impl LoraBranches {
    pub fn new(n: usize, dim: usize, rank: usize, rng: &mut Rng) -> Self {
        let branches = (0..n).map(|i| LoraBranch::new(i, dim, rank, rng)).collect();
        LoraBranches { branches }
    }

    pub fn adapt(&self, i: usize, f: &[f32]) -> Vec<f32> {
        self.branches[i].adapt(f)
    }

    pub fn win_rates(&self) -> Vec<f32> {
        self.branches.iter().map(|b| b.win_rate).collect()
    }

    pub fn set_win_rates(&mut self, rates: &[f32]) {
        for (b, r) in self.branches.iter_mut().zip(rates.iter()) {
            b.win_rate = *r;
        }
    }

    /// Neural Darwinism bucket iteration (Algorithm 6), placeholder: low-winrate
    /// branches are conceptually reset/distilled; here we only record the step.
    pub fn evolve(&mut self, _entropies: &[f32]) {
        for b in self.branches.iter_mut() {
            b.tracker.tick();
        }
    }

    pub fn count(&self) -> usize {
        self.branches.len()
    }
}
