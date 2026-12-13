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

//! 19×19 Go board and move representation.

/// Board side length.
pub const SIZE: usize = 19;
/// Total intersections (361).
pub const POINTS: usize = SIZE * SIZE;
/// Move index reserved for PASS (361), so the move space is 0..=361 (362 moves).
pub const PASS: usize = POINTS;
/// Total moves including pass (362) — matches the data's `*362*` axes.
pub const MOVES: usize = POINTS + 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stone {
    Empty,
    Black,
    White,
}

/// Side to move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Color {
    Black,
    White,
}

/// A move: a board point (0..=360) or [`PASS`] (361).
pub type Move = usize;

impl Color {
    pub const fn other(self) -> Color {
        match self {
            Color::Black => Color::White,
            Color::White => Color::Black,
        }
    }

    pub const fn stone(self) -> Stone {
        match self {
            Color::Black => Stone::Black,
            Color::White => Stone::White,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Board {
    /// Flattened 19×19 stone layout.
    pub stones: [Stone; POINTS],
    /// Side to move.
    pub turn: Color,
    /// Half-moves played (passes included).
    pub move_number: u32,
    /// Consecutive passes (two in a row ends the game).
    pub pass_count: u32,
    /// One-point ko: the intersection the side to move may not play.
    pub ko_point: Option<usize>,
    /// White stones captured by Black (for territory scoring).
    pub black_captures: u32,
    /// Black stones captured by White (for territory scoring).
    pub white_captures: u32,
}

impl Board {
    /// Empty 19×19 board, Black to move.
    pub fn new() -> Self {
        Board {
            stones: [Stone::Empty; POINTS],
            turn: Color::Black,
            move_number: 0,
            pass_count: 0,
            ko_point: None,
            black_captures: 0,
            white_captures: 0,
        }
    }

    #[inline]
    pub const fn idx(row: usize, col: usize) -> usize {
        row * SIZE + col
    }

    #[inline]
    pub const fn rc(i: usize) -> (usize, usize) {
        (i / SIZE, i % SIZE)
    }

    #[inline]
    pub fn get(&self, i: usize) -> Stone {
        self.stones[i]
    }

    /// The up-to-four orthogonal neighbours of intersection `i`.
    pub fn neighbors(i: usize) -> [usize; 4] {
        let (r, c) = Self::rc(i);
        let mut out = [usize::MAX; 4];
        let mut k = 0;
        if r > 0 {
            out[k] = i - SIZE;
            k += 1;
        }
        if r + 1 < SIZE {
            out[k] = i + SIZE;
            k += 1;
        }
        if c > 0 {
            out[k] = i - 1;
            k += 1;
        }
        if c + 1 < SIZE {
            out[k] = i + 1;
        }
        out
    }

    /// True if the position is over (two consecutive passes).
    pub fn is_game_over(&self) -> bool {
        self.pass_count >= 2
    }
}

impl Default for Board {
    fn default() -> Self {
        Self::new()
    }
}
