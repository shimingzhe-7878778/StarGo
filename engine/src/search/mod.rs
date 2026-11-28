//! Search and concurrency layer: the (empty-shell) MCTS tree driven by `f_θ`
//! and `g_φ`, and the lock-free concurrent scheduler (LFCS).

pub mod lfcs;
pub mod mcts;

pub use lfcs::LfcsScheduler;
pub use mcts::Mcts;
