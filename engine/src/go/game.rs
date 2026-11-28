//! Random-but-legal game generation (Algorithm 11, line 3: "re-extract routing
//! headers, generate self-play games"). Because the training data carries packed
//! features rather than playable boards, the search/inference path is exercised
//! on a synthetic game produced here by the (real) rule engine.

use super::board::{Board, Move};
use super::rule_engine::RuleEngine;
use crate::rng::Rng;

/// A short random game: every position plus the move that reached it.
#[derive(Debug, Clone)]
pub struct RandomGame {
    pub positions: Vec<Board>,
    pub moves: Vec<Move>,
}

/// Play up to `plies` random legal plies, recording each resulting position.
pub fn generate_random_game(rules: &RuleEngine, rng: &mut Rng, plies: usize) -> RandomGame {
    let mut b = Board::new();
    let mut positions = vec![b.clone()];
    let mut moves: Vec<Move> = Vec::new();
    for _ in 0..plies {
        if b.is_game_over() {
            break;
        }
        let legal = rules.legal_moves(&b);
        if legal.is_empty() {
            break;
        }
        let m = legal[rng.range_usize(legal.len())];
        moves.push(m);
        b = rules.apply(&b, m);
        positions.push(b.clone());
    }
    RandomGame { positions, moves }
}
