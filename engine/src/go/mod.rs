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
