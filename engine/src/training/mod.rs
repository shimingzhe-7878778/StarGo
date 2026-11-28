//! Training orchestration: the per-module EI pipelines and the Algorithm 11
//! main loop.

pub mod engine;
pub mod main_loop;
pub mod report;

pub use engine::TrainingEngine;
pub use main_loop::run_training;
pub use report::{EpochStats, TrainingReport};
