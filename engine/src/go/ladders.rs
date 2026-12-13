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

//! KataGo ladder-feature search — planes 14–17 of the V7 input.
//!
//! Faithful port of KataGo's `cpp/game/board.cpp`
//! (`searchIsLadderCaptured`, `searchIsLadderCapturedAttackerFirst2Libs`,
//! `playMoveAssumeLegal` and the helpers they call) plus
//! `NNInputs::iterLadders` in `cpp/neuralnet/nninputs.cpp`
//! (MIT © David J Wu — attribution in `NOTICE.md`).
//!
//! # Porting strategy
//!
//! KataGo maintains incremental chain structures (`chain_head` / `chain_data`
//! with liberty counts) and plays via `playMoveRecorded` / `undo` records on
//! one mutable board. This port instead:
//!
//! * derives chain identity and liberty counts **on demand** via flood-fill
//!   ([`RuleEngine::group_and_liberties`]) — a pure function of the board
//!   state, hence identical results; chain identity = smallest member index
//!   (KataGo's `chain_head` is an arbitrary canonical member; the minimum is
//!   equally canonical and gives the same de-duplication semantics);
//! * plays moves on **cloned boards** ([`raw_play`], mirroring
//!   `playMoveAssumeLegal` including the one-point-ko rule) instead of
//!   undo records — the engine `Board` is cheap to copy;
//! * rewrites the iterative stack machine of `searchIsLadderCaptured` as a
//!   bounded recursion (depth cap = KataGo's `stackSize − 1`), preserving its
//!   control flow exactly: base cases, the defender's liberty-bound escape
//!   shortcut, the attacker's double-ko-death shortcut, the non-adjacent
//!   early quitouts, the connection-liberties move ordering, the illegal-move
//!   handling, and the 25 000-node budget ("assume it doesn't work").

use super::board::{Board, Color, Stone, POINTS};
use super::rule_engine::RuleEngine;

/// KataGo's `MAX_LADDER_SEARCH_NODE_BUDGET`.
const NODE_BUDGET: usize = 25_000;
/// KataGo's `stackSize = x_size*y_size*3/2 + 1`; a level with
/// `stackIdx >= stackSize - 1` is treated as a failed ladder.
const MAX_DEPTH: usize = POINTS * 3 / 2; // 541

#[derive(Debug, Clone, Copy)]
struct LadderCtx {
    nodes: usize,
    exhausted: bool,
}

fn color_of(s: Stone) -> Color {
    match s {
        Stone::Black => Color::Black,
        Stone::White => Color::White,
        Stone::Empty => panic!("ladders: color_of(Empty)"),
    }
}

/// The chain containing `loc`: members, liberties, and a canonical id
/// (smallest member index — KataGo's `chain_head` equivalent for de-dup).
fn chain_of(b: &Board, loc: usize) -> (Vec<usize>, Vec<usize>, usize) {
    let (members, libs) = RuleEngine::group_and_liberties(b, loc);
    let id = members.iter().copied().min().unwrap_or(loc);
    (members, libs, id)
}

/// KataGo `getNumImmediateLiberties`: empty adjacent points of `loc`.
fn num_immediate_liberties(b: &Board, loc: usize) -> usize {
    Board::neighbors(loc)
        .iter()
        .filter(|&&n| n != usize::MAX && b.stones[n] == Stone::Empty)
        .count()
}

/// KataGo `isIllegalSuicide` (the ladder search runs with
/// `isMultiStoneSuicideLegal = false`).
fn is_illegal_suicide(b: &Board, loc: usize, color: Color) -> bool {
    let opp = color.other();
    for &adj in Board::neighbors(loc).iter() {
        if adj == usize::MAX {
            continue;
        }
        match b.stones[adj] {
            Stone::Empty => return false,
            s if s == color.stone() => {
                let (_, libs, _) = chain_of(b, adj);
                if libs.len() > 1 {
                    return false;
                }
            }
            s if s == opp.stone() => {
                let (_, libs, _) = chain_of(b, adj);
                if libs.len() == 1 {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

/// KataGo `isLegal` for the ladder search: empty, not the simple-ko point,
/// not an illegal suicide.
fn is_legal_search(b: &Board, loc: usize, color: Color) -> bool {
    b.stones[loc] == Stone::Empty
        && b.ko_point != Some(loc)
        && !is_illegal_suicide(b, loc, color)
}

/// Mirror of KataGo `playMoveAssumeLegal`: place the stone, capture adjacent
/// opponent chains left without liberties, handle suicide, and set the
/// one-point ko (exactly one capture + played lone stone + one liberty left).
/// Turn / move numbers are untouched — the search plays for either colour.
fn raw_play(b: &Board, loc: usize, color: Color) -> Board {
    let mut nb = b.clone();
    let opp = color.other();
    nb.stones[loc] = color.stone();

    let mut num_captured = 0usize;
    let mut ko_loc: Option<usize> = None;
    let mut seen: Vec<usize> = Vec::new();
    for &adj in Board::neighbors(loc).iter() {
        if adj == usize::MAX || nb.stones[adj] != opp.stone() {
            continue;
        }
        let (members, libs, id) = chain_of(&nb, adj);
        if seen.contains(&id) {
            continue;
        }
        seen.push(id);
        if libs.is_empty() {
            num_captured += members.len();
            ko_loc = Some(adj);
            for &m in &members {
                nb.stones[m] = Stone::Empty;
            }
        }
    }

    let (members, libs, _) = chain_of(&nb, loc);
    nb.ko_point = if num_captured == 1 && members.len() == 1 && libs.len() == 1 {
        ko_loc
    } else {
        None
    };

    // Suicide: mirrored for completeness (the search gates with
    // `is_legal_search` before playing, so this never fires there).
    if libs.is_empty() {
        for &m in &members {
            nb.stones[m] = Stone::Empty;
        }
        nb.ko_point = None;
    }
    nb
}

/// Liberties of the chain containing `loc` (de-duplicated) — KataGo
/// `findLiberties`.
pub fn find_liberties(b: &Board, loc: usize) -> Vec<usize> {
    let (_, libs, _) = chain_of(b, loc);
    libs
}

/// KataGo `findLibertyGainingCaptures`: for every adjacent opponent chain in
/// atari, its single liberty — the points where playing would capture and
/// thereby gain liberties. Ordered, de-duplicated per chain and overall.
fn find_liberty_gaining_captures(b: &Board, loc: usize, color: Color) -> Vec<usize> {
    let opp = color.other();
    let mut out: Vec<usize> = Vec::new();
    let mut heads_checked: Vec<usize> = Vec::new();
    let (members, _) = RuleEngine::group_and_liberties(b, loc);
    for &cur in &members {
        for &adj in Board::neighbors(cur).iter() {
            if adj == usize::MAX || b.stones[adj] != opp.stone() {
                continue;
            }
            let (m2, libs2, id) = chain_of(b, adj);
            if heads_checked.contains(&id) {
                continue;
            }
            heads_checked.push(id);
            let _ = m2;
            if libs2.len() == 1 {
                for &l in &libs2 {
                    if !out.contains(&l) {
                        out.push(l);
                    }
                }
            }
        }
    }
    out
}

/// KataGo `hasLibertyGainingCaptures`: does the chain at `loc` border any
/// opponent chain in atari?
fn has_liberty_gaining_captures(b: &Board, loc: usize, color: Color) -> bool {
    let opp = color.other();
    let (members, _) = RuleEngine::group_and_liberties(b, loc);
    members.iter().any(|&cur| {
        Board::neighbors(cur).iter().any(|&adj| {
            adj != usize::MAX && b.stones[adj] == opp.stone() && find_liberties(b, adj).len() == 1
        })
    })
}

/// KataGo `getBoundNumLibertiesAfterPlay`: cheap bounds on the liberties the
/// defender's chain would have after playing `loc` (no chain de-duplication —
/// ported literally, as in the C++).
fn get_bound_num_liberties_after_play(b: &Board, loc: usize, pla: Color) -> (usize, usize) {
    let opp = pla.other();
    let mut num_imm = 0usize;
    let mut num_caps = 0usize;
    let mut potential_from_caps = 0usize;
    let mut num_conn = 0usize;
    let mut max_conn = 0usize;
    for &adj in Board::neighbors(loc).iter() {
        if adj == usize::MAX {
            continue;
        }
        if b.stones[adj] == Stone::Empty {
            num_imm += 1;
        } else if b.stones[adj] == opp.stone() {
            let (members, libs, _) = chain_of(b, adj);
            if libs.len() == 1 {
                num_caps += 1;
                potential_from_caps += members.len();
            }
        } else if b.stones[adj] == pla.stone() {
            let (_, libs, _) = chain_of(b, adj);
            let conn = libs.len().saturating_sub(1);
            num_conn += conn;
            if conn > max_conn {
                max_conn = conn;
            }
        }
    }
    let lower = num_caps + max_conn.max(num_imm);
    let upper = num_imm + potential_from_caps + num_conn;
    (lower, upper)
}

/// KataGo `getNumLibertiesAfterPlay`: exact liberty count the chain through
/// `loc` would have after `pla` plays there, capped at `max`.
fn get_num_liberties_after_play(b: &Board, loc: usize, pla: Color, max: usize) -> usize {
    let opp = pla.other();
    let mut libs: Vec<usize> = Vec::new();
    let mut captured_heads: Vec<usize> = Vec::new();
    for &adj in Board::neighbors(loc).iter() {
        if adj == usize::MAX {
            continue;
        }
        if b.stones[adj] == Stone::Empty {
            libs.push(adj);
            if libs.len() >= max {
                return max;
            }
        } else if b.stones[adj] == opp.stone() {
            let (_, l2, id) = chain_of(b, adj);
            if l2.len() == 1 {
                libs.push(adj);
                if libs.len() >= max {
                    return max;
                }
                if !captured_heads.contains(&id) {
                    captured_heads.push(id);
                }
            }
        }
    }
    // wouldBeEmpty: an empty point, or a stone of a captured opponent chain.
    let would_be_empty = |lc: usize| -> bool {
        if b.stones[lc] == Stone::Empty {
            return true;
        }
        if b.stones[lc] == opp.stone() {
            let (_, _, id) = chain_of(b, lc);
            return captured_heads.contains(&id);
        }
        false
    };
    let mut conn_heads: Vec<usize> = Vec::new();
    for &adj in Board::neighbors(loc).iter() {
        if adj == usize::MAX || b.stones[adj] != pla.stone() {
            continue;
        }
        let (members, _, id) = chain_of(b, adj);
        if conn_heads.contains(&id) {
            continue;
        }
        conn_heads.push(id);
        for &cur in &members {
            for &pl in Board::neighbors(cur).iter() {
                if pl == usize::MAX || pl == loc || !would_be_empty(pl) {
                    continue;
                }
                if libs.contains(&pl) {
                    continue;
                }
                libs.push(pl);
                if libs.len() >= max {
                    return max;
                }
            }
        }
    }
    libs.len()
}

/// KataGo `wouldBeKoCapture`: would `pla` playing `loc` capture a lone
/// opponent stone in a ko shape (every neighbour wall/opponent, exactly one
/// capturable chain, and that chain is a single stone)?
fn would_be_ko_capture(b: &Board, loc: usize, pla: Color) -> bool {
    if b.stones[loc] != Stone::Empty {
        return false;
    }
    let opp = pla.other();
    let mut capturable: Option<(usize, usize)> = None; // (loc, chain size)
    for &adj in Board::neighbors(loc).iter() {
        if adj == usize::MAX {
            continue; // wall: allowed
        }
        if b.stones[adj] != opp.stone() {
            return false;
        }
        let (members, libs, _) = chain_of(b, adj);
        if libs.len() == 1 {
            if capturable.is_some() {
                return false;
            }
            capturable = Some((adj, members.len()));
        }
    }
    match capturable {
        Some((_, size)) => size == 1,
        None => false,
    }
}

/// KataGo `countHeuristicConnectionLibertiesX2`: move-ordering heuristic —
/// sum over friendly chains adjacent to `loc` with >1 liberties of
/// `libs * 2 − 3`.
fn count_heuristic_connection_liberties_x2(b: &Board, loc: usize, pla: Color) -> i32 {
    let mut x2 = 0i32;
    for &adj in Board::neighbors(loc).iter() {
        if adj == usize::MAX || b.stones[adj] != pla.stone() {
            continue;
        }
        let (_, libs, _) = chain_of(b, adj);
        let l = libs.len() as i32;
        if l > 1 {
            x2 += l * 2 - 3;
        }
    }
    x2
}

/// Recursive port of `Board::searchIsLadderCaptured`'s stack machine.
/// `is_defender` alternates per level; `loc` is the defender group's head
/// stone (the group is never captured during the search — the base cases
/// fire first, and `loc` itself is never played on).
fn search_level(
    board: &Board,
    loc: usize,
    is_defender: bool,
    depth: usize,
    ctx: &mut LadderCtx,
) -> bool {
    if ctx.exhausted {
        return false;
    }
    if depth >= MAX_DEPTH {
        return false; // "consider it a failed ladder"
    }

    let (_, libs, _) = chain_of(board, loc);
    let nlibs = libs.len();
    // Base cases (KataGo's order).
    if !is_defender {
        if nlibs <= 1 {
            return true; // attacker: already in atari → captured
        }
        if nlibs >= 3 {
            return false; // attacker: too many liberties → not a ladder
        }
    } else {
        if nlibs >= 2 {
            return false; // defender: escaped to 2+ liberties
        }
        if board.ko_point.is_some() {
            return false; // defender: attacker left a simple ko → assume escape
        }
    }

    let pla = color_of(board.stones[loc]); // the defender's colour
    let opp = pla.other();

    if is_defender {
        // Move list: liberty-gaining captures first, then the group's
        // liberties (de-duplicated against the captures).
        let mut moves = find_liberty_gaining_captures(board, loc, pla);
        for l in libs.iter() {
            if !moves.contains(l) {
                moves.push(*l);
            }
        }
        // The defender group has exactly one liberty here (base case:
        // nlibs < 2, and a live chain has ≥ 1). KataGo's scratch-buffer
        // dance for `loneLiberty` reduces to this.
        let lone_lib = libs[0];
        let (lower, upper) = get_bound_num_liberties_after_play(board, lone_lib, pla);
        if lower >= 3 {
            return false; // provably enough liberties → defender wins
        }
        if moves.len() == 1 && upper <= 1 {
            return true; // no alternative and still ≤ 1 liberty → attacker wins
        }

        for m in moves {
            if ctx.exhausted {
                return false;
            }
            if !is_legal_search(board, m, pla) {
                continue; // illegal → a failed move, try the next
            }
            let nb = raw_play(board, m, pla);
            ctx.nodes += 1;
            if ctx.nodes >= NODE_BUDGET {
                ctx.exhausted = true;
            }
            let child = search_level(&nb, loc, false, depth + 1, ctx);
            if ctx.exhausted {
                return false;
            }
            if !child {
                return false; // the defender escaped via this move
            }
        }
        return true; // every defender move was ladder-captured
    }

    // Attacker level: nlibs == 2 is guaranteed by the base cases.
    let mut moves = libs.clone();
    let (m0, m1) = (moves[0], moves[1]);
    let libs0 = num_immediate_liberties(board, m0) as i32;
    let libs1 = num_immediate_liberties(board, m1) as i32;

    // Double-ko-death shortcut (KataGo: "better than nothing").
    if libs0 == 0
        && libs1 == 0
        && would_be_ko_capture(board, m0, opp)
        && would_be_ko_capture(board, m1, opp)
        && get_num_liberties_after_play(board, m0, pla, 3) <= 2
        && get_num_liberties_after_play(board, m1, pla, 3) <= 2
        && !has_liberty_gaining_captures(board, loc, pla)
    {
        return true;
    }

    // Early quitouts when the two liberties are not adjacent (filling one
    // does not fill an immediate liberty of the other). Ported literally.
    if !Board::neighbors(m0).contains(&m1) {
        if libs0 >= 3 && libs1 >= 3 {
            return false;
        } else if libs0 >= 3 {
            moves.truncate(1); // keep m0
        } else if libs1 >= 3 {
            moves = vec![m1]; // C++ swaps then shrinks
        }
    }

    // Ordering heuristic: try the more promising liberty first.
    if moves.len() > 1 {
        let s0 = libs0 * 2 + count_heuristic_connection_liberties_x2(board, m0, pla);
        let s1 = libs1 * 2 + count_heuristic_connection_liberties_x2(board, m1, pla);
        if s1 > s0 {
            moves.swap(0, 1);
        }
    }

    for m in moves {
        if ctx.exhausted {
            return false;
        }
        if !is_legal_search(board, m, opp) {
            continue;
        }
        let nb = raw_play(board, m, opp);
        ctx.nodes += 1;
        if ctx.nodes >= NODE_BUDGET {
            ctx.exhausted = true;
        }
        let child = search_level(&nb, loc, true, depth + 1, ctx);
        if ctx.exhausted {
            return false;
        }
        if child {
            return true; // this attacker move continues the ladder capture
        }
    }
    return false; // no attacker move worked → not a ladder
}

/// Public entry: is the chain containing `loc` capturable in a pure ladder?
/// Mirror of KataGo `Board::searchIsLadderCaptured`. `defender_first`
/// alternates the first mover (the feature pipeline always passes `true`,
/// which also clears the root ko — "assume all kos work for the defender").
pub fn search_is_ladder_captured(board: &Board, loc: usize, defender_first: bool) -> bool {
    let stone = board.stones[loc];
    if stone == Stone::Empty {
        return false;
    }
    let (_, libs, _) = chain_of(board, loc);
    // Root guard: >2 liberties (or >1 when the defender moves first) → not
    // a ladder.
    if libs.len() > 2 || (defender_first && libs.len() > 1) {
        return false;
    }

    let mut ctx = LadderCtx {
        nodes: 0,
        exhausted: false,
    };
    let mut b = board.clone();
    if defender_first {
        b.ko_point = None;
    }
    let result = search_level(&b, loc, defender_first, 0, &mut ctx);
    // Budget exhausted → "just assume it doesn't work."
    if ctx.exhausted {
        false
    } else {
        result
    }
}

/// Mirror of KataGo
/// `Board::searchIsLadderCapturedAttackerFirst2Libs`: for a chain with
/// exactly 2 liberties, try the attacker playing each liberty and check
/// whether the defender is then ladder-captured. Returns `(laddered,
/// working_moves)` — the working moves are the attacker's candidate points
/// (plane 17 of the V7 input).
pub fn search_is_ladder_captured_attacker_first_2_libs(
    board: &Board,
    loc: usize,
) -> (bool, Vec<usize>) {
    let stone = board.stones[loc];
    if stone == Stone::Empty {
        return (false, Vec::new());
    }
    let (_, libs, _) = chain_of(board, loc);
    if libs.len() != 2 {
        return (false, Vec::new());
    }
    let pla = color_of(stone); // the defender
    let opp = pla.other();
    let mut working: Vec<usize> = Vec::new();
    let mut any = false;
    for &m in libs.iter() {
        if is_legal_search(board, m, opp) {
            let nb = raw_play(board, m, opp);
            if search_is_ladder_captured(&nb, loc, true) {
                any = true;
                if !working.contains(&m) {
                    working.push(m);
                }
            }
        }
    }
    (any, working)
}

/// Mirror of KataGo `NNInputs::iterLadders`: for every chain with 1 or 2
/// liberties, decide whether it is ladder-captured and invoke
/// `f(stone_loc, working_moves)` when it is. Per-chain results are cached
/// (KataGo's `chainHeadsSolved`).
pub fn iter_ladders(board: &Board, mut f: impl FnMut(usize, &[usize])) {
    let mut solved: Vec<(usize, bool)> = Vec::new();
    for i in 0..POINTS {
        let stone = board.stones[i];
        if stone == Stone::Empty {
            continue;
        }
        let (_, libs, id) = chain_of(board, i);
        if libs.len() != 1 && libs.len() != 2 {
            continue;
        }
        if let Some(&(_, v)) = solved.iter().find(|&&(h, _)| h == id) {
            if v {
                f(i, &[]);
            }
            continue;
        }
        let (laddered, working) = if libs.len() == 1 {
            (search_is_ladder_captured(board, i, true), Vec::new())
        } else {
            search_is_ladder_captured_attacker_first_2_libs(board, i)
        };
        solved.push((id, laddered));
        if laddered {
            f(i, &working);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Degenerate corner-trap ladder: white (0,0) in atari, its only escape
    /// (1,0) still leaves ≤ 1 liberty → ladder-captured.
    #[test]
    fn corner_trap_is_ladder_captured() {
        let mut b = Board::new();
        b.stones[0] = Stone::White; // (0,0)
        b.stones[1] = Stone::Black; // (0,1)
        b.stones[20] = Stone::Black; // (1,1)
        assert_eq!(find_liberties(&b, 0), vec![19], "white corner has one liberty (1,0)");
        assert!(search_is_ladder_captured(&b, 0, true));
    }

    /// Open-board escape: white (5,5) in atari, but its single liberty opens
    /// into 3 immediate liberties → provable escape → not a ladder.
    #[test]
    fn open_escape_is_not_a_ladder() {
        let mut b = Board::new();
        b.stones[100] = Stone::White; // (5,5)
        b.stones[81] = Stone::Black; // (4,5)
        b.stones[119] = Stone::Black; // (6,5)
        b.stones[99] = Stone::Black; // (5,4)
        assert_eq!(find_liberties(&b, 100), vec![101]);
        assert!(!search_is_ladder_captured(&b, 100, true));
    }

    /// Root guard: chains with >1 liberties never enter the defender-first
    /// ladder search; empty points are rejected too.
    #[test]
    fn root_guard_rejects_many_liberties() {
        let mut b = Board::new();
        b.stones[100] = Stone::White; // 4 liberties, open board
        assert!(!search_is_ladder_captured(&b, 100, true));
        assert!(!search_is_ladder_captured(&b, 101, true), "empty point");
    }

    /// The 2-liberty variant: a corner stone with two liberties IS ladder-
    /// captured on an otherwise empty board. The defender's extensions are
    /// forced (the attacker's ladder wall never enters atari, so no
    /// liberty-gaining capture is ever available) and the attacker steers the
    /// ladder to the edge. ("Open board → escape" would require the defender
    /// to reach 3+ liberties at a defender level, which a forced ladder
    /// never grants — an earlier guess to the contrary was wrong.)
    #[test]
    fn attacker_first_2_libs_corner_is_captured() {
        let mut b = Board::new();
        b.stones[0] = Stone::White; // corner, 2 liberties
        let (laddered, working) = search_is_ladder_captured_attacker_first_2_libs(&b, 0);
        assert!(laddered, "forced corner ladder runs to the edge → captured");
        assert!(!working.is_empty(), "working moves recorded (plane 17 source)");
        // A 1-liberty chain is not a 2-lib candidate.
        let mut b2 = Board::new();
        b2.stones[0] = Stone::White;
        b2.stones[1] = Stone::Black;
        let (l2, w2) = search_is_ladder_captured_attacker_first_2_libs(&b2, 0);
        assert!(!l2 && w2.is_empty(), "1-lib chain rejected by the 2-lib variant");
    }

    /// raw_play mirrors playMoveAssumeLegal's ko rule: a single-stone
    /// capture leaving the played stone with one liberty sets the ko point.
    #[test]
    fn raw_play_sets_ko() {
        let mut b = Board::new();
        b.stones[Board::idx(1, 1)] = Stone::White; // in atari at (1,2)
        b.stones[Board::idx(0, 1)] = Stone::Black;
        b.stones[Board::idx(2, 1)] = Stone::Black;
        b.stones[Board::idx(1, 0)] = Stone::Black;
        b.stones[Board::idx(0, 2)] = Stone::White;
        b.stones[Board::idx(2, 2)] = Stone::White;
        b.stones[Board::idx(1, 3)] = Stone::White;
        let nb = raw_play(&b, Board::idx(1, 2), Color::Black);
        assert_eq!(nb.stones[Board::idx(1, 1)], Stone::Empty, "white stone captured");
        assert_eq!(nb.ko_point, Some(Board::idx(1, 1)), "ko point = captured location");
    }

    /// iter_ladders caches per chain and marks 1/2-liberty ladder heads.
    #[test]
    fn iter_ladders_visits_laddered_chains() {
        let mut b = Board::new();
        b.stones[0] = Stone::White; // corner trap (1 liberty)
        b.stones[1] = Stone::Black;
        b.stones[20] = Stone::Black;
        b.stones[100] = Stone::White; // open escape (1 liberty, not laddered)
        b.stones[81] = Stone::Black;
        b.stones[119] = Stone::Black;
        b.stones[99] = Stone::Black;
        let mut hits = Vec::new();
        iter_ladders(&b, |loc, working| hits.push((loc, working.to_vec())));
        assert_eq!(hits, vec![(0usize, Vec::new())], "only the corner trap is laddered");
    }
}