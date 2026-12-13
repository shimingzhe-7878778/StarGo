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

//! Deterministic Go rule engine: legality, captures, suicide and one-point ko.
//!
//! This is the non-differentiable core of the architecture (paper §3.4.2,
//! §3.5.2.5). It is implemented for real — not stubbed — because it defines the
//! ground-truth state transitions that `g_φ`'s look-ahead and the rule experts'
//! training labels depend on.

use super::board::{Board, Color, Move, PASS, POINTS, Stone};

/// Stateless rule engine (all state lives in [`Board`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct RuleEngine;

impl RuleEngine {
    /// The connected same-colour group containing `start` and its liberties.
    pub fn group_and_liberties(b: &Board, start: usize) -> (Vec<usize>, Vec<usize>) {
        let color = b.get(start);
        if color == Stone::Empty {
            return (Vec::new(), Vec::new());
        }
        let mut members: Vec<usize> = Vec::new();
        let mut libs: Vec<usize> = Vec::new();
        let mut seen = [false; POINTS];
        let mut stack = vec![start];
        seen[start] = true;
        while let Some(x) = stack.pop() {
            members.push(x);
            for &y in Board::neighbors(x).iter() {
                if y == usize::MAX {
                    continue;
                }
                match b.get(y) {
                    Stone::Empty => {
                        if !libs.contains(&y) {
                            libs.push(y);
                        }
                    }
                    s if s == color && !seen[y] => {
                        seen[y] = true;
                        stack.push(y);
                    }
                    _ => {}
                }
            }
        }
        (members, libs)
    }

    /// Opponent stones that would be captured if `color` played at empty `point`.
    fn captures_if(b: &Board, point: usize, color: Color) -> Vec<usize> {
        let opponent = color.other();
        let mut captured: Vec<usize> = Vec::new();
        for &n in Board::neighbors(point).iter() {
            if n == usize::MAX {
                continue;
            }
            if b.get(n) != opponent.stone() {
                continue;
            }
            if captured.contains(&n) {
                continue;
            }
            let (_, libs) = Self::group_and_liberties(b, n);
            if libs.len() == 1 && libs[0] == point {
                let (members, _) = Self::group_and_liberties(b, n);
                captured.extend(members);
            }
        }
        captured
    }

    /// Resolve `color` playing `point` (must be empty). Returns the resulting
    /// board and the captured stones, or `None` if the move is suicide.
    fn place_and_resolve(
        b: &Board,
        point: usize,
        color: Color,
    ) -> Option<(Board, Vec<usize>)> {
        if b.get(point) != Stone::Empty {
            return None;
        }
        let captured = Self::captures_if(b, point, color);
        let mut nb = b.clone();
        nb.stones[point] = color.stone();
        for &c in &captured {
            nb.stones[c] = Stone::Empty;
        }
        // Suicide: the placed group has no liberties and captured nothing.
        let (_, libs) = Self::group_and_liberties(&nb, point);
        if libs.is_empty() && captured.is_empty() {
            return None;
        }
        Some((nb, captured))
    }

    /// Is `m` a legal move for the side to move on `b`?
    pub fn is_legal(&self, b: &Board, m: Move) -> bool {
        if m == PASS {
            // A pass is legal once at least one stone has been played.
            return b.move_number > 0;
        }
        if b.ko_point == Some(m) {
            return false;
        }
        Self::place_and_resolve(b, m, b.turn).is_some()
    }

    /// All legal moves for the side to move (point moves plus pass).
    pub fn legal_moves(&self, b: &Board) -> Vec<Move> {
        let mut out: Vec<Move> = Vec::new();
        for m in 0..POINTS {
            if b.ko_point != Some(m) && Self::place_and_resolve(b, m, b.turn).is_some() {
                out.push(m);
            }
        }
        if b.move_number > 0 {
            out.push(PASS);
        }
        out
    }

    /// Apply a legal move, returning the next board (turn flipped, ko updated).
    pub fn apply(&self, b: &Board, m: Move) -> Board {
        let mut nb = b.clone();
        if m == PASS {
            nb.pass_count += 1;
            nb.ko_point = None;
            nb.turn = nb.turn.other();
            nb.move_number += 1;
            return nb;
        }
        let (resolved, captured) =
            Self::place_and_resolve(b, m, b.turn).expect("apply() called on an illegal move");
        nb.stones = resolved.stones;
        nb.pass_count = 0;
        // Record captures by the side that just moved.
        match b.turn {
            Color::Black => nb.black_captures += captured.len() as u32,
            Color::White => nb.white_captures += captured.len() as u32,
        }
        // Classic one-point ko (mirrors KataGo `playMoveAssumeLegal`): exactly
        // one stone captured, and the played stone is itself a lone group with
        // exactly *one* liberty — that liberty is the captured point, so the
        // opponent may not recapture there. (The previous `== 2` condition
        // never fired on a real ko shape; found 2026-12-12 while porting the
        // ladder search, which depends on ko semantics.)
        nb.ko_point = if captured.len() == 1 {
            let (members, libs) = Self::group_and_liberties(&nb, m);
            if members.len() == 1 && libs.len() == 1 {
                Some(captured[0])
            } else {
                None
            }
        } else {
            None
        };
        nb.turn = nb.turn.other();
        nb.move_number += 1;
        nb
    }
}

/// Positional superko history: a move is illegal if it reproduces a board
/// position (stones + side to move) that has already occurred. This generalises
/// the one-point ko and is the stricter, more common tournament rule.
#[derive(Debug, Clone, Default)]
pub struct PositionHistory {
    keys: std::collections::HashSet<u64>,
}

impl PositionHistory {
    pub fn new() -> Self {
        PositionHistory {
            keys: std::collections::HashSet::new(),
        }
    }

    /// Record a position (call after every applied move, including the start).
    pub fn record(&mut self, z: &crate::go::zobrist::Zobrist, b: &Board) {
        self.keys.insert(z.raw_key(b));
    }

    /// Is `b` a repetition of any earlier position?
    pub fn is_repeated(&self, z: &crate::go::zobrist::Zobrist, b: &Board) -> bool {
        self.keys.contains(&z.raw_key(b))
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::super::board::{Board, Color, SIZE};
    use super::super::board::Stone;
    use super::*;

    fn set(b: &mut Board, r: usize, c: usize, s: Stone) {
        b.stones[r * SIZE + c] = s;
    }

    #[test]
    fn empty_board_all_points_legal() {
        let b = Board::new();
        let re = RuleEngine;
        let mv = re.legal_moves(&b);
        assert_eq!(mv.len(), POINTS, "fresh board: 361 point moves, no pass yet");
        assert!(!mv.contains(&PASS));
    }

    #[test]
    fn captures_opponent_group() {
        let mut b = Board::new();
        set(&mut b, 0, 1, Stone::White); // white with a single liberty at (0,0)
        set(&mut b, 0, 2, Stone::Black);
        set(&mut b, 1, 1, Stone::Black);
        b.turn = Color::Black;
        let re = RuleEngine;
        let last_liberty = Board::idx(0, 0);
        assert!(re.is_legal(&b, last_liberty), "playing the last liberty captures");
        let nb = re.apply(&b, last_liberty);
        assert_eq!(nb.stones[Board::idx(0, 1)], Stone::Empty, "white stone was captured");
    }

    #[test]
    fn suicide_is_illegal() {
        // Black to play (1,1); the surrounding black group has zero liberties
        // and the move captures nothing -> suicide.
        let mut b = Board::new();
        set(&mut b, 0, 1, Stone::Black);
        set(&mut b, 2, 1, Stone::Black);
        set(&mut b, 1, 0, Stone::Black);
        set(&mut b, 1, 2, Stone::Black);
        set(&mut b, 0, 0, Stone::White);
        set(&mut b, 0, 2, Stone::White);
        set(&mut b, 2, 0, Stone::White);
        set(&mut b, 2, 2, Stone::White);
        // seal the group's two remaining external liberties
        set(&mut b, 1, 3, Stone::White);
        set(&mut b, 3, 1, Stone::White);
        b.turn = Color::Black;
        let re = RuleEngine;
        assert!(!re.is_legal(&b, Board::idx(1, 1)), "suicide must be illegal");
    }

    #[test]
    fn ko_detected_after_single_stone_capture() {
        // Canonical one-point ko: white (1,1) sits in atari; black plays the
        // capture point (1,2), takes the single stone, and is itself left as
        // a lone stone with exactly one liberty — the captured point — which
        // is therefore banned for white (the side to move next). Mirrors
        // KataGo `playMoveAssumeLegal`'s ko rule.
        let mut b = Board::new();
        b.move_number = 10;
        set(&mut b, 1, 1, Stone::White); // the capturable stone (1 liberty)
        set(&mut b, 0, 1, Stone::Black);
        set(&mut b, 2, 1, Stone::Black);
        set(&mut b, 1, 0, Stone::Black);
        // white stones adjacent to the capture point, each with spare liberties
        set(&mut b, 0, 2, Stone::White);
        set(&mut b, 2, 2, Stone::White);
        set(&mut b, 1, 3, Stone::White);
        b.turn = Color::Black;
        let re = RuleEngine;
        let x = Board::idx(1, 2);
        assert!(re.is_legal(&b, x), "the ko capture must be legal for black");
        let nb = re.apply(&b, x);
        assert_eq!(
            nb.ko_point,
            Some(Board::idx(1, 1)),
            "one-point ko must ban the captured point"
        );
        // White (now to move) may not recapture at the ko point.
        assert!(!re.is_legal(&nb, Board::idx(1, 1)), "ko recapture must be illegal");
    }

    #[test]
    fn ko_point_forbids_recapture_and_pass_clears_it() {
        let mut b = Board::new();
        b.move_number = 10;
        b.ko_point = Some(Board::idx(9, 9));
        b.turn = Color::Black;
        let re = RuleEngine;
        assert!(!re.is_legal(&b, Board::idx(9, 9)), "ko point must be forbidden");
        let nb = re.apply(&b, PASS);
        assert_eq!(nb.ko_point, None, "pass clears the ko point");
    }

    #[test]
    fn captures_are_tracked() {
        let mut b = Board::new();
        set(&mut b, 0, 1, Stone::White);
        set(&mut b, 0, 2, Stone::Black);
        set(&mut b, 1, 1, Stone::Black);
        b.turn = Color::Black;
        let re = RuleEngine;
        let nb = re.apply(&b, Board::idx(0, 0));
        assert_eq!(nb.black_captures, 1, "black captured one white stone");
        assert_eq!(nb.white_captures, 0);
    }

    #[test]
    fn positional_superko_flags_repetition() {
        use super::super::zobrist::Zobrist;
        // Build a position, record it, and confirm an identical board is a
        // repeat while a different one is not.
        let mut b = Board::new();
        b.move_number = 5;
        set(&mut b, 9, 9, Stone::Black);
        b.turn = Color::White;
        let z = Zobrist::init(1);
        let mut hist = PositionHistory::new();
        hist.record(&z, &b);
        assert!(hist.is_repeated(&z, &b), "same position must be a repeat");
        let mut b2 = b.clone();
        set(&mut b2, 10, 10, Stone::White);
        assert!(!hist.is_repeated(&z, &b2), "different position must not be a repeat");
    }
}
