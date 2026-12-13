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

//! KataGo V7 input-plane feature engineering: [`Board`] → 22 × 361 planes.
//!
//! Mirrors `NNInputs::fillRowV7` in KataGo's `cpp/neuralnet/nninputs.cpp`
//! (MIT © David J Wu — attribution in `NOTICE.md`). The training data's
//! `binaryInputNCHWPacked` (22 planes) together with `globalInputNC` (19
//! global features) identifies the **V7** feature set (only V7 has 19 global
//! features; V3/V4 have 14, V5 12, V6 16). The frozen backbone consumes the
//! spatial planes; the engine's head contract does not consume the 19 global
//! features on the inference path, so only the spatial planes are built here.
//!
//! Plane layout (V7; `pla` = side to move, `opp` = the other colour):
//!
//! | plane | content |
//! |---|---|
//! | 0 | on board (all 1s inside 19×19) |
//! | 1 | `pla` stones |
//! | 2 | `opp` stones |
//! | 3 | stones of groups with exactly 1 liberty |
//! | 4 | stones of groups with exactly 2 liberties |
//! | 5 | stones of groups with exactly 3 liberties |
//! | 6 | ko-ban locations (one-point ko; see caveats) |
//! | 7 | encore no-second-ko-capture (unused in normal play → 0) |
//! | 8 | unused → 0 |
//! | 9–13 | locations of the last five moves, newest first (passes omitted) |
//! | 14 | ladder-capturable chain heads on the current board |
//! | 15 | ladder-capturable chain heads on the board one ply ago |
//! | 16 | ladder-capturable chain heads on the board two plies ago |
//! | 17 | attacker working moves (plane-14 heads that are `opp` stones with >1 liberty) |
//! | 18 | `pla` area: own stones + empty regions bordered by `pla` only |
//! | 19 | `opp` area (same rule) |
//! | 20–21 | second-encore start stones (unused → 0) |
//!
//! Planes 14–17 are computed by [`super::ladders::iter_ladders`] — the port of
//! KataGo's `iterLadders` / `searchIsLadderCaptured` ladder search.
//!
//! # Caveats (documented deviations from the full V7 reference)
//!
//! * **Plane 6 carries the one-point ko only.** KataGo also marks the
//!   positional-superko ban set (`hist.superKoBanned`); the engine's
//!   [`PositionHistory`] is not threaded into this function.
//! * **Planes 18/19 use plain flood-fill ownership.** KataGo's
//!   `calculateArea` additionally applies pass-alive/dead-stone reasoning;
//!   here every stone on the board counts as alive (same convention as
//!   [`crate::go::scoring`], where dead stones are supplied by the caller).
//! * **Passes in the last-five-move history** set global-feature flags
//!   (globals 0–4) in the full V7 input; those globals are not consumed on
//!   the engine's inference path, so the spatial planes simply omit them.

use super::board::{Board, Move, PASS, POINTS, Stone};
use super::ladders::{find_liberties, iter_ladders};
use super::rule_engine::RuleEngine;

/// Number of spatial input planes (KataGo V7: `NUM_FEATURES_SPATIAL_V7`).
pub const NUM_PLANES: usize = 22;

/// Build the 22 × 361 V7 input planes for `board` (plane-major, NCHW order).
///
/// `last_moves` lists the moves that led to this position, **newest first**
/// (at most five are used). A move of [`PASS`] occupies its plane slot as a
/// global pass flag in the full V7 input and is omitted here.
///
/// `prev` / `prev2` are the boards one and two plies ago (planes 15/16 run
/// the ladder search on them); pass `board` itself when the history is
/// shorter, mirroring KataGo's `(numTurnsOfHistoryIncluded < 1) ? board :
/// hist.getRecentBoard(1)` fallback.
pub fn board_to_planes_v7(
    board: &Board,
    last_moves: &[Move],
    prev: &Board,
    prev2: &Board,
) -> Vec<f32> {
    let mut p = vec![0.0f32; NUM_PLANES * POINTS];
    let pla = board.turn;
    let opp = pla.other();
    let pla_stone = pla.stone();
    let opp_stone = opp.stone();

    // Plane 0: on board.
    for i in 0..POINTS {
        p[i] = 1.0;
    }

    // Planes 1/2: stones of each colour (turn-relative).
    for i in 0..POINTS {
        let plane = match board.stones[i] {
            Stone::Empty => continue,
            s if s == pla_stone => 1,
            s if s == opp_stone => 2,
            _ => continue,
        };
        p[plane * POINTS + i] = 1.0;
    }

    // Planes 3/4/5: stones whose group has exactly 1/2/3 liberties. One
    // flood-fill per chain (each stone is visited once).
    let mut seen = [false; POINTS];
    for i in 0..POINTS {
        if board.stones[i] == Stone::Empty || seen[i] {
            continue;
        }
        let (group, libs) = RuleEngine::group_and_liberties(board, i);
        for &g in &group {
            seen[g] = true;
        }
        let plane = match libs.len() {
            1 => 3,
            2 => 4,
            3 => 5,
            _ => continue,
        };
        for &g in &group {
            p[plane * POINTS + g] = 1.0;
        }
    }

    // Plane 6: ko-ban location (one-point ko; superko set omitted — see
    // module caveats).
    if let Some(ko) = board.ko_point {
        if ko < POINTS {
            p[6 * POINTS + ko] = 1.0;
        }
    }

    // Planes 9–13: the last five moves, newest first. Each move keeps its
    // age-indexed plane slot; passes are omitted (global flags in V7).
    for (k, &m) in last_moves.iter().take(5).enumerate() {
        if m != PASS && m < POINTS {
            p[(9 + k) * POINTS + m] = 1.0;
        }
    }

    // Planes 14–17: ladder features (KataGo `iterLadders` + the
    // `addLadderFeature` / `addPrevLadderFeature` callbacks of `fillRowV7`).
    // Plane 14 marks ladder-capturable chain heads on the current board;
    // plane 17 marks the attacker's working moves when the head is an
    // opponent stone with more than one liberty; planes 15/16 mark the same
    // heads on the boards one and two plies ago.
    iter_ladders(board, |loc, working| {
        p[14 * POINTS + loc] = 1.0;
        if board.stones[loc] == opp_stone && find_liberties(board, loc).len() > 1 {
            for &w in working {
                if w < POINTS {
                    p[17 * POINTS + w] = 1.0;
                }
            }
        }
    });
    iter_ladders(prev, |loc, _| {
        p[15 * POINTS + loc] = 1.0;
    });
    iter_ladders(prev2, |loc, _| {
        p[16 * POINTS + loc] = 1.0;
    });

    // Planes 18/19: area ownership — stones count as their colour's area,
    // and each empty region bordered by exactly one colour belongs to it
    // (dame / borderless regions are neutral).
    for i in 0..POINTS {
        let plane = match board.stones[i] {
            Stone::Empty => continue,
            s if s == pla_stone => 18,
            s if s == opp_stone => 19,
            _ => continue,
        };
        p[plane * POINTS + i] = 1.0;
    }
    let mut seen2 = [false; POINTS];
    for i in 0..POINTS {
        if board.stones[i] != Stone::Empty || seen2[i] {
            continue;
        }
        let mut region = vec![i];
        seen2[i] = true;
        let mut stack = vec![i];
        let mut border_pla = false;
        let mut border_opp = false;
        while let Some(x) = stack.pop() {
            for &y in Board::neighbors(x).iter() {
                if y == usize::MAX {
                    continue;
                }
                match board.stones[y] {
                    Stone::Empty => {
                        if !seen2[y] {
                            seen2[y] = true;
                            region.push(y);
                            stack.push(y);
                        }
                    }
                    s if s == pla_stone => border_pla = true,
                    s if s == opp_stone => border_opp = true,
                    _ => {}
                }
            }
        }
        let plane = if border_pla && !border_opp {
            18
        } else if border_opp && !border_pla {
            19
        } else {
            continue; // dame or no surrounding stones → neutral
        };
        for &r in &region {
            p[plane * POINTS + r] = 1.0;
        }
    }

    p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::go::board::Color;

    fn board_with(stones: &[(usize, Stone)], turn: Color, ko: Option<usize>) -> Board {
        let mut b = Board::new();
        b.turn = turn;
        for &(i, s) in stones {
            b.stones[i] = s;
        }
        b.ko_point = ko;
        b
    }

    #[test]
    fn empty_board_layout() {
        let b = Board::new(); // black to move, no stones
        let p = board_to_planes_v7(&b, &[], &b, &b);
        assert_eq!(p.len(), NUM_PLANES * POINTS);
        // plane 0: all ones
        assert!(p[..POINTS].iter().all(|&v| v == 1.0));
        // every other plane zero: no stones, no libs, no ko, no moves, and
        // the single borderless empty region is neutral (dame) → 18/19 zero.
        for plane in 1..NUM_PLANES {
            assert!(
                p[plane * POINTS..(plane + 1) * POINTS].iter().all(|&v| v == 0.0),
                "plane {plane} must be zero on the empty board"
            );
        }
    }

    #[test]
    fn corner_stone_liberty_and_area() {
        // Black corner stone, white to move → the stone is on the *opp* plane.
        let b = board_with(&[(0, Stone::Black)], Color::White, None);
        let p = board_to_planes_v7(&b, &[], &b, &b);
        assert_eq!(p[2 * POINTS + 0], 1.0, "black stone = opp plane");
        assert_eq!(p[1 * POINTS + 0], 0.0);
        // corner group has 2 liberties → plane 4
        assert_eq!(p[4 * POINTS + 0], 1.0);
        assert_eq!(p[3 * POINTS + 0], 0.0);
        assert_eq!(p[5 * POINTS + 0], 0.0);
        // area: black = opp → plane 19 for the stone and the whole
        // single-bordered empty region
        assert_eq!(p[19 * POINTS + 0], 1.0);
        assert_eq!(p[19 * POINTS + 1], 1.0);
        assert!(p[18 * POINTS..19 * POINTS].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn liberty_planes_per_chain() {
        // Two disconnected black chains, white to move:
        //  - corner stone at 0 → 2 libs (plane 4)
        //  - stone at 20 with white at 19,21,40... keep it simple: a lone
        //    edge-ish stone with 3+ libs must NOT appear on 3/4/5.
        let b = board_with(&[(0, Stone::Black), (100, Stone::Black)], Color::White, None);
        let p = board_to_planes_v7(&b, &[], &b, &b);
        assert_eq!(p[4 * POINTS + 0], 1.0, "corner: 2 liberties");
        // point 100 (row 5, col 5) has 4 liberties → no liberty plane
        assert_eq!(p[3 * POINTS + 100], 0.0);
        assert_eq!(p[4 * POINTS + 100], 0.0);
        assert_eq!(p[5 * POINTS + 100], 0.0);
        // dame check: two separate black stones leave regions bordered by
        // black only on this empty board → whole board is black(opp) area
        assert_eq!(p[19 * POINTS + 100], 1.0);
    }

    #[test]
    fn last_five_move_planes_keep_age_slots() {
        let b = Board::new();
        // newest first: a real move, a pass, then two more real moves
        let moves = [100usize, PASS, 200, 50];
        let p = board_to_planes_v7(&b, &moves, &b, &b);
        assert_eq!(p[9 * POINTS + 100], 1.0, "plane 9 = most recent move");
        assert!(
            p[10 * POINTS..11 * POINTS].iter().all(|&v| v == 0.0),
            "pass occupies its slot as a global flag, not a spatial plane"
        );
        assert_eq!(p[11 * POINTS + 200], 1.0, "plane 11 = third-newest move");
        assert_eq!(p[12 * POINTS + 50], 1.0, "plane 12 = fourth-newest move");
        assert_eq!(p[13 * POINTS], 0.0, "no fifth move supplied");
    }

    #[test]
    fn ko_point_plane() {
        let b = board_with(&[], Color::Black, Some(42));
        let p = board_to_planes_v7(&b, &[], &b, &b);
        assert_eq!(p[6 * POINTS + 42], 1.0);
        assert_eq!(p[6 * POINTS + 43], 0.0);
    }

    #[test]
    fn split_board_single_colour_regions() {
        // Black wall on column 5, white wall on column 6 (all rows): the left
        // region (cols 0-4) borders black only → pla area = 18; the right
        // region (cols 7-18) borders white only → opp area = 19.
        let mut stones = Vec::new();
        for r in 0..19usize {
            stones.push((r * 19 + 5, Stone::Black));
            stones.push((r * 19 + 6, Stone::White));
        }
        let b = board_with(&stones, Color::Black, None);
        let p = board_to_planes_v7(&b, &[], &b, &b);
        assert_eq!(p[18 * POINTS + 0], 1.0);
        assert_eq!(p[19 * POINTS + (0 * 19 + 7)], 1.0);
        // the walls themselves: black stones → 18, white → 19
        assert_eq!(p[18 * POINTS + (0 * 19 + 5)], 1.0);
        assert_eq!(p[19 * POINTS + (0 * 19 + 6)], 1.0);
    }

    #[test]
    fn dame_region_is_neutral() {
        // One black and one white stone far apart: the single empty region
        // borders both colours → neutral. No empty point lands on 18/19; the
        // stones themselves still count as their colour's area.
        let b = board_with(&[(0, Stone::Black), (360, Stone::White)], Color::Black, None);
        let p = board_to_planes_v7(&b, &[], &b, &b);
        assert_eq!(p[18 * POINTS + 0], 1.0); // black stone = pla area
        assert_eq!(p[19 * POINTS + 360], 1.0); // white stone = opp area
        for i in 0..POINTS {
            if i == 0 || i == 360 {
                continue;
            }
            assert_eq!(p[18 * POINTS + i], 0.0, "empty point {i} must be neutral");
            assert_eq!(p[19 * POINTS + i], 0.0);
        }
    }

    #[test]
    fn ladder_planes_corner_trap() {
        // White corner stone in atari, black able to ladder-capture it
        // (degenerate corner trap): plane 14 marks the head. The head has
        // only one liberty, so the plane-17 working-move condition (>1
        // liberty) does not fire.
        let mut b = Board::new();
        b.stones[0] = Stone::White; // (0,0)
        b.stones[1] = Stone::Black; // (0,1)
        b.stones[20] = Stone::Black; // (1,1)
        b.turn = Color::Black;
        let p = board_to_planes_v7(&b, &[], &b, &b);
        assert_eq!(p[14 * POINTS + 0], 1.0, "ladder-capturable head → plane 14");
        assert!(
            p[17 * POINTS..18 * POINTS].iter().all(|&v| v == 0.0),
            "1-liberty head → no working moves on plane 17"
        );
    }

    #[test]
    fn ladder_planes_open_escape_not_marked() {
        // White (5,5) in atari, but its single liberty opens into 3 empty
        // neighbours → provable escape → not a ladder → planes 14–17 zero.
        let mut b = Board::new();
        b.stones[100] = Stone::White; // (5,5)
        b.stones[81] = Stone::Black; // (4,5)
        b.stones[119] = Stone::Black; // (6,5)
        b.stones[99] = Stone::Black; // (5,4)
        b.turn = Color::White;
        let p = board_to_planes_v7(&b, &[], &b, &b);
        for plane in [14usize, 15, 16, 17] {
            assert!(
                p[plane * POINTS..(plane + 1) * POINTS].iter().all(|&v| v == 0.0),
                "plane {plane} must stay zero on the open escape"
            );
        }
    }

    #[test]
    fn ladder_planes_use_prev_boards() {
        // `prev` holds the corner trap; the current board is the post-capture
        // position (no white stone left). Plane 15 marks the head on `prev`,
        // plane 14 stays zero on the current board.
        let mut prev = Board::new();
        prev.stones[0] = Stone::White;
        prev.stones[1] = Stone::Black;
        prev.stones[20] = Stone::Black;
        prev.turn = Color::White;
        let mut cur = Board::new();
        cur.stones[1] = Stone::Black;
        cur.stones[20] = Stone::Black;
        cur.turn = Color::White;
        let p = board_to_planes_v7(&cur, &[], &prev, &prev);
        assert_eq!(p[15 * POINTS + 0], 1.0, "plane 15 marks the ladder head on prev");
        assert_eq!(p[16 * POINTS + 0], 1.0, "plane 16 (prev2 = prev) marks it too");
        assert!(
            p[14 * POINTS..15 * POINTS].iter().all(|&v| v == 0.0),
            "current board has no ladder"
        );
    }
}