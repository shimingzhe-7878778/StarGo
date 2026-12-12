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
//! | 14–17 | ladder features — **not ported** (see caveats) |
//! | 18 | `pla` area: own stones + empty regions bordered by `pla` only |
//! | 19 | `opp` area (same rule) |
//! | 20–21 | second-encore start stones (unused → 0) |
//!
//! # Caveats (documented deviations from the full V7 reference)
//!
//! * **Planes 14–17 (ladders) are zeroed.** KataGo's `iterLadders` runs
//!   `Board::searchIsLadderCaptured` — an iterative stack-machine ladder
//!   search coupled to KataGo's incremental chain tracking (`chain_data`,
//!   `chain_head`) plus six search heuristics (`getBoundNumLibertiesAfterPlay`,
//!   `wouldBeKoCapture`, `findLibertyGainingCaptures`, …). A faithful port is
//!   deferred; on the inference path's random synthetic games ladder shapes
//!   are rare, so the practical distribution shift is small. Flagged as a
//!   follow-up in `engine/README.md`.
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

use super::board::{Board, Color, Move, PASS, POINTS, Stone};
use super::rule_engine::RuleEngine;

/// Number of spatial input planes (KataGo V7: `NUM_FEATURES_SPATIAL_V7`).
pub const NUM_PLANES: usize = 22;

/// Build the 22 × 361 V7 input planes for `board` (plane-major, NCHW order).
///
/// `last_moves` lists the moves that led to this position, **newest first**
/// (at most five are used). A move of [`PASS`] occupies its plane slot as a
/// global pass flag in the full V7 input and is omitted here.
pub fn board_to_planes_v7(board: &Board, last_moves: &[Move]) -> Vec<f32> {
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
        let p = board_to_planes_v7(&b, &[]);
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
        let p = board_to_planes_v7(&b, &[]);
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
        let p = board_to_planes_v7(&b, &[]);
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
        let p = board_to_planes_v7(&b, &moves);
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
        let p = board_to_planes_v7(&b, &[]);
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
        let p = board_to_planes_v7(&b, &[]);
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
        let p = board_to_planes_v7(&b, &[]);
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
}