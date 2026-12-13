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

//! Scoring: Chinese-rule area counting and Japanese-rule territory + captures.
//!
//! Both operate on a *confirmed* end position: dead stones are supplied by the
//! caller (in real play they are agreed mutually; the prototype passes `&[]`
//! for pass-terminated random games, where would-be dead stones are usually
//! already captured). Area scoring removes dead stones first, so the points they
//! occupied fall to the surrounding colour's territory — the standard
//! Chinese-rule treatment.

use super::board::{Board, Color, Stone, POINTS};

/// Standard komi (white's compensation), in points.
pub const DEFAULT_KOMI: f32 = 7.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScoringRule {
    /// Chinese: stones on the board + surrounded empty points.
    Area,
    /// Japanese: empty territory + captured stones.
    Territory,
}

/// Flood-fill one empty region; return its points and which colour (if a single
/// one) borders it. `None` owner = dame (both colours border) or no stones.
fn region_owner(board: &[Stone; POINTS], start: usize) -> (Vec<usize>, Option<Color>) {
    let mut region = Vec::new();
    let mut visited = [false; POINTS];
    let mut border_black = false;
    let mut border_white = false;
    let mut stack = vec![start];
    visited[start] = true;
    while let Some(p) = stack.pop() {
        region.push(p);
        for &n in Board::neighbors(p).iter() {
            if n == usize::MAX {
                continue;
            }
            match board[n] {
                Stone::Empty => {
                    if !visited[n] {
                        visited[n] = true;
                        stack.push(n);
                    }
                }
                Stone::Black => border_black = true,
                Stone::White => border_white = true,
            }
        }
    }
    let owner = match (border_black, border_white) {
        (true, false) => Some(Color::Black),
        (false, true) => Some(Color::White),
        _ => None,
    };
    (region, owner)
}

fn remove_dead(board: &Board, dead: &[usize]) -> [Stone; POINTS] {
    let mut s = board.stones;
    for &d in dead {
        if d < POINTS {
            s[d] = Stone::Empty;
        }
    }
    s
}

/// Chinese-rule area score `(black, white)`; komi is added to white.
pub fn area_score(board: &Board, dead: &[usize], komi: f32) -> (f32, f32) {
    let s = remove_dead(board, dead);
    let mut black = 0.0f32;
    let mut white = 0.0f32;
    let mut visited = [false; POINTS];
    for i in 0..POINTS {
        match s[i] {
            Stone::Black => black += 1.0,
            Stone::White => white += 1.0,
            Stone::Empty => {
                if !visited[i] {
                    let (region, owner) = region_owner(&s, i);
                    for &p in &region {
                        visited[p] = true;
                    }
                    if let Some(Color::Black) = owner {
                        black += region.len() as f32;
                    } else if let Some(Color::White) = owner {
                        white += region.len() as f32;
                    }
                }
            }
        }
    }
    white += komi;
    (black, white)
}

/// Japanese-rule territory score `(black, white)`; komi added to white.
/// Black's captures are white stones, and vice versa (see [`Board`]).
pub fn territory_score(board: &Board, dead: &[usize], komi: f32) -> (f32, f32) {
    let s = remove_dead(board, dead);
    let mut black = board.black_captures as f32;
    let mut white = board.white_captures as f32 + komi;
    let mut visited = [false; POINTS];
    for i in 0..POINTS {
        if s[i] == Stone::Empty && !visited[i] {
            let (region, owner) = region_owner(&s, i);
            for &p in &region {
                visited[p] = true;
            }
            if let Some(Color::Black) = owner {
                black += region.len() as f32;
            } else if let Some(Color::White) = owner {
                white += region.len() as f32;
            }
        }
    }
    (black, white)
}

/// Score under the chosen rule.
pub fn score(board: &Board, dead: &[usize], rule: ScoringRule, komi: f32) -> (f32, f32) {
    match rule {
        ScoringRule::Area => area_score(board, dead, komi),
        ScoringRule::Territory => territory_score(board, dead, komi),
    }
}

/// Winner under the chosen rule, or `None` for a tie / undecided position.
pub fn winner(board: &Board, dead: &[usize], rule: ScoringRule, komi: f32) -> Option<Color> {
    let (b, w) = score(board, dead, rule, komi);
    if b > w {
        Some(Color::Black)
    } else if w > b {
        Some(Color::White)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::super::board::{Board, Stone, SIZE};
    use super::*;

    fn set(b: &mut Board, r: usize, c: usize, s: Stone) {
        b.stones[r * SIZE + c] = s;
    }

    /// Black owns row 0, White owns row 1; everything below is White territory.
    fn two_row_position() -> Board {
        let mut b = Board::new();
        for c in 0..SIZE {
            set(&mut b, 0, c, Stone::Black);
            set(&mut b, 1, c, Stone::White);
        }
        b
    }

    #[test]
    fn area_score_counts_stones_and_territory() {
        let b = two_row_position();
        // Black: 19 stones, no territory. White: 19 stones + 17*19 territory + komi.
        let (bl, wh) = area_score(&b, &[], 7.5);
        assert_eq!(bl, 19.0);
        assert_eq!(wh, 19.0 + (17 * 19) as f32 + 7.5);
    }

    #[test]
    fn territory_score_counts_only_empty_and_captures() {
        let mut b = two_row_position();
        b.black_captures = 3;
        b.white_captures = 1;
        // Black: 3 captures, no empty territory. White: 1 capture + 17*19 + komi.
        let (bl, wh) = territory_score(&b, &[], 7.5);
        assert_eq!(bl, 3.0);
        assert_eq!(wh, 1.0 + (17 * 19) as f32 + 7.5);
    }

    #[test]
    fn dame_is_neutral() {
        // Black left column, White right column; the middle is dame (both border).
        let mut b = Board::new();
        for r in 0..SIZE {
            set(&mut b, r, 0, Stone::Black);
            set(&mut b, r, SIZE - 1, Stone::White);
        }
        let (bl, wh) = area_score(&b, &[], 0.0);
        // Black: 19 stones. White: 19 stones. No territory (all empty is dame).
        assert_eq!(bl, 19.0);
        assert_eq!(wh, 19.0);
    }

    #[test]
    fn dead_stones_flip_territory() {
        let b = two_row_position();
        // Remove all black stones (dead) -> the top row becomes white territory.
        let dead: Vec<usize> = (0..SIZE).map(|c| Board::idx(0, c)).collect();
        let (bl, wh) = area_score(&b, &dead, 0.0);
        assert_eq!(bl, 0.0, "dead black stones removed, no black territory");
        assert_eq!(wh, 19.0 + (18 * 19) as f32, "white owns all empty now");
    }

    #[test]
    fn winner_reflects_score() {
        let b = two_row_position();
        assert_eq!(winner(&b, &[], ScoringRule::Area, 7.5), Some(Color::White));
    }

    #[test]
    fn winner_is_none_on_tie() {
        // Symmetric position with zero komi: equal area scores.
        let mut b = Board::new();
        set(&mut b, 0, 0, Stone::Black);
        set(&mut b, 0, 1, Stone::White);
        assert_eq!(winner(&b, &[], ScoringRule::Area, 0.0), None);
    }
}
