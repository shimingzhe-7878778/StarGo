//! Go game core: board representation, a deterministic (non-learnable) rule
//! engine, D4-canonicalised Zobrist hashing, positional superko, and
//! Chinese/Japanese scoring. The rule engine is the one component whose
//! correctness is not approximated — every other module in the architecture
//! either learns from data or defers state transitions to it.

pub mod board;
pub mod features;
pub mod game;
pub mod globals;
pub mod ladders;
pub mod rule_engine;
pub mod scoring;
pub mod zobrist;

pub use board::{Board, Color, Move, Stone, MOVES, PASS, POINTS, SIZE};
pub use game::{generate_random_game, RandomGame};
pub use rule_engine::{PositionHistory, RuleEngine};
pub use scoring::{area_score, score, territory_score, winner, DEFAULT_KOMI, ScoringRule};
pub use zobrist::Zobrist;
