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

//! Zobrist hashing with D4 (dihedral) canonicalisation — the key construction
//! for the intra-game episodic memory (paper §3.13.2). A position and its eight
//! symmetric images share the same key; the side-to-move bit is D4-invariant and
//! is XORed in after the minimisation.

use super::board::{Board, Color, POINTS, SIZE, Stone};
use crate::rng::Rng;

/// Seed salt so Zobrist tables are distinct from other PRNG streams.
const ZZIST: u64 = 0x1FC7;

fn transform(r: usize, c: usize, e: usize) -> (usize, usize) {
    let n = SIZE - 1;
    match e {
        0 => (r, c),
        1 => (r, n - c),
        2 => (n - r, c),
        3 => (c, r),
        4 => (c, n - r),
        5 => (n - r, n - c),
        6 => (n - c, r),
        7 => (n - c, n - r),
        _ => unreachable!(),
    }
}

/// A deterministic Zobrist table.
#[derive(Debug, Clone)]
pub struct Zobrist {
    /// `tables[point][0]` for Black, `tables[point][1]` for White.
    tables: [[u64; 2]; POINTS],
    turn_bit: u64,
}

impl Zobrist {
    /// Build a deterministic table from `seed`.
    pub fn init(seed: u64) -> Self {
        let mut rng = Rng::new(seed ^ ZZIST);
        let mut tables = [[0u64; 2]; POINTS];
        for point in 0..POINTS {
            tables[point][0] = rng.next_u64();
            tables[point][1] = rng.next_u64();
        }
        let turn_bit = rng.next_u64();
        Zobrist {
            tables,
            turn_bit,
        }
    }

    /// Plain (non-canonical) hash of the stone layout, ignoring side to move.
    fn hash_points(&self, stones: &[Stone; POINTS]) -> u64 {
        let mut h = 0u64;
        for (i, &s) in stones.iter().enumerate() {
            match s {
                Stone::Black => h ^= self.tables[i][0],
                Stone::White => h ^= self.tables[i][1],
                Stone::Empty => {}
            }
        }
        h
    }

    /// D4-canonicalised position key with side-to-move folded in (paper `k(s)`).
    pub fn key(&self, b: &Board) -> u64 {
        let mut best = u64::MAX;
        for e in 0..8 {
            let mut transformed = [Stone::Empty; POINTS];
            for r in 0..SIZE {
                for c in 0..SIZE {
                    let (tr, tc) = transform(r, c, e);
                    transformed[tr * SIZE + tc] = b.stones[r * SIZE + c];
                }
            }
            best = best.min(self.hash_points(&transformed));
        }
        let turn = match b.turn {
            Color::Black => 0u64,
            Color::White => self.turn_bit,
        };
        best ^ turn
    }

    /// Orientation-sensitive full-board key with side-to-move, for positional
    /// superko (a position repeats only if stones and side to move match
    /// exactly, not under D4 symmetry).
    pub fn raw_key(&self, b: &Board) -> u64 {
        let h = self.hash_points(&b.stones);
        let turn = match b.turn {
            Color::Black => 0u64,
            Color::White => self.turn_bit,
        };
        h ^ turn
    }

    /// Incremental update after a move (paper §3.13.2, O(1)): XOR in the played
    /// stone and, for each captured point, XOR out the removed stone.
    pub fn update(
        &self,
        prev_key_without_turn: u64,
        played: Option<(usize, Stone)>,
        captured: &[(usize, Stone)],
    ) -> u64 {
        let mut h = prev_key_without_turn;
        if let Some((p, s)) = played {
            h ^= self.tables[p][stone_index(s)];
        }
        for &(p, s) in captured {
            h ^= self.tables[p][stone_index(s)];
        }
        h
    }
}

fn stone_index(s: Stone) -> usize {
    match s {
        Stone::Black => 0,
        Stone::White => 1,
        Stone::Empty => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::super::board::{Board, Color, Stone};
    use super::*;

    #[test]
    fn symmetric_positions_share_key() {
        let z = Zobrist::init(123);
        let mut b1 = Board::new();
        b1.stones[Board::idx(0, 0)] = Stone::Black; // a corner
        let mut b2 = Board::new();
        b2.stones[Board::idx(0, 18)] = Stone::Black; // D4-mirror corner
        assert_eq!(z.key(&b1), z.key(&b2), "D4-symmetric positions must share a key");
    }

    #[test]
    fn side_to_move_changes_key() {
        let z = Zobrist::init(123);
        let mut b1 = Board::new();
        b1.stones[Board::idx(3, 3)] = Stone::Black;
        b1.turn = Color::Black;
        let mut b2 = b1.clone();
        b2.turn = Color::White;
        assert_ne!(z.key(&b1), z.key(&b2), "side to move must affect the key");
    }

    #[test]
    fn distinct_orbits_distinct_keys() {
        let z = Zobrist::init(123);
        let mut a = Board::new();
        a.stones[Board::idx(0, 0)] = Stone::Black; // corner orbit
        let mut b = Board::new();
        b.stones[Board::idx(0, 1)] = Stone::Black; // edge orbit
        assert_ne!(z.key(&a), z.key(&b), "different D4 orbits must differ");
    }
}
