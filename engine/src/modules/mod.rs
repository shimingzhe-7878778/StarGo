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

//! The neural modules of the STARGO architecture, one file each.
//!
//! Every module is present with its real input/output contract and a real
//! (simplified) forward pass. Weight updates are **placeholders**: the
//! [`Trainable::step`] method records that the module's Expert-Iteration
//! pipeline ran this round, while the full supervised gradient step is deferred
//! to the reference implementation. The frozen components (backbone, rule
//! experts, frozen evaluator) intentionally never step.
//!
//! [`pipeline`] wires these modules (plus explicit empty-interface stubs for
//! the modules retained per the scope decision) into the paper §3.1
//! eight-layer data flow as one runnable serial chain.

pub mod backbone;
pub mod cognition;
pub mod decision;
pub mod drift;
pub mod fusion;
pub mod hardware;
pub mod lookahead;
pub mod lora;
pub mod meta_controller;
pub mod pipeline;
pub mod rule_expert;
pub mod routing;
pub mod search_policy;
pub mod titans;

pub use backbone::FrozenBackbone;
pub use cognition::CognitiveCalibrator;
pub use decision::Decision;
pub use drift::DriftMonitor;
pub use fusion::Fusion;
pub use hardware::HardwareAdapter;
pub use lookahead::{Lookahead, OpponentProxy, StyleEncoder};
pub use lora::{LoraAdapter, LoraBranch, LoraBranches};
pub use meta_controller::MetaController;
pub use pipeline::{PaperPipeline, PipelineOutput};
pub use rule_expert::{RuleExpert, RuleExpertGate};
pub use routing::FederatedRouter;
pub use search_policy::SearchPolicy;
pub use titans::TitansMemory;

/// Uniform interface for the placeholder training step.
pub trait Trainable {
    fn name(&self) -> &'static str;
    fn param_count(&self) -> usize;
    /// Placeholder EI update (real gradient step in the full system).
    fn step(&mut self, lr: f32);
    /// Number of placeholder steps taken.
    fn steps(&self) -> u64;
}

/// Shared counter backing the placeholder `step` so modules stay uniform.
#[derive(Debug, Default, Clone)]
pub struct StepTracker {
    count: u64,
}

impl StepTracker {
    pub fn tick(&mut self) {
        self.count += 1;
    }
    pub fn get(&self) -> u64 {
        self.count
    }
}
