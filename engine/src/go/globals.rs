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

//! KataGo V7 global input features (19-dim): live game state → globals.
//!
//! Mirrors the "Global features" tail of `NNInputs::fillRowV7` in KataGo's
//! `cpp/neuralnet/nninputs.cpp` (MIT © David J Wu — attribution in
//! `NOTICE.md`), together with `BoardHistory::currentSelfKomi` /
//! `passWouldEndPhase` from `cpp/game/boardhistory.cpp`. The trained heads
//! consume `[f_final ⊕ globals]` (531-dim), so the play engine must build
//! these 19 channels exactly as the training data did (`globalInputNC`).
//!
//! Channel layout (V7):
//!
//! | ch | content |
//! |---|---|
//! | 0–4 | pass flags of the last five moves, newest first (a pass sets the flag instead of a spatial plane 9–13 mark) |
//! | 5 | `selfKomi / 20` — komi from the side-to-move's perspective (±komi in standard play; KataGo clips at board area + 20) |
//! | 6,7 | ko rule: positional/situational superko → `(1, 0.5)` / `(1, -0.5)`; simple → `(0, 0)` |
//! | 8 | multi-stone suicide legal → 1 |
//! | 9 | territory scoring → 1 (area scoring → 0) |
//! | 10,11 | tax rule: seki → `(1, 0)`; all → `(1, 1)`; none → `(0, 0)` |
//! | 12,13 | encore phase flags (always 0 in normal play) |
//! | 14 | a pass by the side to move would end the phase — positional/situational ko: the opponent just passed (`consecutive_passes ≥ 1`) |
//! | 15,16 | playout doubling advantage (unused by the play engine → 0) |
//! | 17 | button rule (unused → 0) |
//! | 18 | komi-parity triangle wave: linearises the "drawable komi" parity structure of the board area (see `komi_parity_wave`) |
//!
//! # Deviations from the full KataGo reference (documented)
//!
//! * Ch 14 ignores the spight-like repetition ending (only applies to simple
//!   ko / encore rules, which the engine does not use).
//! * Ch 5 ignores handicap bonuses and the draw-equivalence adjustment
//!   (`drawEquivalentWinsForWhite = 0.5` makes it zero for the standard
//!   komi values anyway).
//! * The pass flags (ch 0–4) assume strictly alternating play from
//!   `clear_board` — KataGo additionally caps history at phase-valid turns,
//!   which is the same thing in a normal game.

use super::board::{Color, Move, PASS, POINTS};

/// Number of global input features (KataGo V7: `NUM_FEATURES_GLOBAL_V7`).
pub const NUM_GLOBALS: usize = 19;

/// Ruleset encoding for the rule-dependent global channels (6–11, 17).
///
/// Default = the engine's standard Chinese-rules play: positional superko,
/// suicide illegal, area scoring, no tax, no button. (The training data
/// jittered these channels per game — the model learned to read them — so
/// they stay configurable rather than hard-coded.)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuleEncoding {
    /// Situational superko (`(1, -0.5)`) instead of positional (`(1, 0.5)`).
    pub ko_situational: bool,
    /// Multi-stone suicide is legal (ch 8).
    pub suicide_legal: bool,
    /// Territory scoring instead of area (ch 9).
    pub territory_scoring: bool,
    /// Seki tax (ch 10).
    pub tax_seki: bool,
    /// Full group tax (ch 10 + 11).
    pub tax_all: bool,
    /// Button rule (ch 17).
    pub has_button: bool,
}

impl Default for RuleEncoding {
    fn default() -> Self {
        RuleEncoding {
            ko_situational: false,
            suicide_legal: false,
            territory_scoring: false,
            tax_seki: false,
            tax_all: false,
            has_button: false,
        }
    }
}

/// Komi from the side-to-move's perspective (`BoardHistory::currentSelfKomi`
/// for standard play: white gets `+komi`, black `-komi`; bonus terms are 0).
pub fn self_komi(komi: f32, white_to_move: bool) -> f32 {
    if white_to_move {
        komi
    } else {
        -komi
    }
}

/// Komi-parity triangle wave (the tail of `fillRowV7`, ch 18).
///
/// KataGo's observation: from white's perspective, komi values that can
/// produce a jigo have a different marginal value than those that cannot,
/// and the pattern is an "xor-like" function of komi parity vs board-area
/// parity. Adding 0.5× a period-2 triangle wave centred on the drawable-komi
/// values linearises it for the net. `board_area` = 19×19 = 361 (odd) for
/// standard play.
pub fn komi_parity_wave(self_komi: f32, board_area: usize) -> f32 {
    let drawable_even = board_area % 2 == 0;
    let komi_floor = if drawable_even {
        (self_komi / 2.0).floor() * 2.0
    } else {
        ((self_komi - 1.0) / 2.0).floor() * 2.0 + 1.0
    };
    // Cap floating-point edge cases (the reference asserts, we clamp).
    let delta = (self_komi - komi_floor).clamp(0.0, 2.0);
    if delta < 0.5 {
        delta
    } else if delta < 1.5 {
        1.0 - delta
    } else {
        delta - 2.0
    }
}

/// Build the 19 global features for the position in which `turn` is to move.
///
/// `last_moves` are the moves that led to this position, **newest first**
/// (passes included — they set the ch 0–4 flags; at most five are used).
/// `consecutive_passes` is the current run of passes (`Board::pass_count`):
/// when ≥ 1, a pass by the side to move would end the phase (ch 14).
pub fn board_to_globals_v7(
    komi: f32,
    turn: Color,
    last_moves: &[Move],
    consecutive_passes: u32,
    rules: &RuleEncoding,
) -> Vec<f32> {
    let mut g = vec![0.0f32; NUM_GLOBALS];

    // Ch 0–4: pass flags of the last five moves, newest first.
    for (k, &m) in last_moves.iter().take(5).enumerate() {
        if m == PASS {
            g[k] = 1.0;
        }
    }

    // Ch 5: self komi / 20, clipped like the reference (board area + 20).
    let sk = self_komi(komi, turn == Color::White);
    let clip = POINTS as f32 + 20.0;
    let sk = sk.clamp(-clip, clip);
    g[5] = sk / 20.0;

    // Ch 6,7: ko rule encoding.
    g[6] = 1.0;
    g[7] = if rules.ko_situational { -0.5 } else { 0.5 };

    // Ch 8: suicide.
    if rules.suicide_legal {
        g[8] = 1.0;
    }

    // Ch 9: scoring rule.
    if rules.territory_scoring {
        g[9] = 1.0;
    }

    // Ch 10,11: tax rule.
    if rules.tax_seki {
        g[10] = 1.0;
    }
    if rules.tax_all {
        g[10] = 1.0;
        g[11] = 1.0;
    }

    // Ch 12,13: encore phase — never active in normal play.
    // Ch 14: our pass would end the phase (opponent just passed; see module
    // docs for the spight-like caveat).
    if consecutive_passes >= 1 {
        g[14] = 1.0;
    }
    // Ch 15,16: playout doubling advantage — unused by the play engine.
    // Ch 17: button.
    if rules.has_button {
        g[17] = 1.0;
    }

    // Ch 18: komi-parity triangle wave.
    g[18] = komi_parity_wave(sk, POINTS);

    g
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_board_black_to_move_komi_7_5() {
        let g = board_to_globals_v7(7.5, Color::Black, &[], 0, &RuleEncoding::default());
        assert_eq!(g.len(), NUM_GLOBALS);
        assert_eq!(g[5], -0.375, "selfKomi = -komi for black");
        assert_eq!((g[6], g[7]), (1.0, 0.5), "positional superko");
        assert_eq!(g[18], -0.5, "parity wave at selfKomi -7.5 (odd board area)");
        for (i, &v) in g.iter().enumerate() {
            if i != 5 && i != 6 && i != 7 && i != 18 {
                assert_eq!(v, 0.0, "channel {i} must be 0 in a fresh position");
            }
        }
    }

    #[test]
    fn empty_board_white_to_move_komi_7_5() {
        let g = board_to_globals_v7(7.5, Color::White, &[], 0, &RuleEncoding::default());
        assert_eq!(g[5], 0.375);
        assert_eq!(g[18], 0.5, "parity wave at selfKomi +7.5");
    }

    /// Anchor against the real training data: the 2026-01-01 archive's
    /// `globalInputNC` shows selfKomi = ±23.110264 → ch5 = ±1.1555132 and
    /// ch18 = ±0.11026382 (verified empirically 2026-12-13).
    #[test]
    fn matches_empirical_training_data_komi_wheel() {
        let k: f32 = 23.110264;
        let gw = board_to_globals_v7(k, Color::White, &[], 0, &RuleEncoding::default());
        let gb = board_to_globals_v7(k, Color::Black, &[], 0, &RuleEncoding::default());
        assert!((gw[5] - 1.1555132).abs() < 1e-6);
        assert!((gw[18] - 0.11026382).abs() < 1e-6);
        assert!((gb[5] + 1.1555132).abs() < 1e-6);
        assert!((gb[18] + 0.11026382).abs() < 1e-6);
    }

    #[test]
    fn parity_wave_known_values() {
        // Python cross-check (2026-12-13): wave(7.0)=0, wave(5.544)=0.456,
        // wave(-4.544)=0.456, wave(6.246)=-0.246, wave(38.662)=-0.338.
        let cases = [
            (7.0f32, 0.0f32),
            (5.544, 0.456),
            (-4.544, 0.456),
            (6.246, -0.246),
            (38.662, -0.338),
            (-23.110264, -0.11026382),
        ];
        for &(sk, want) in &cases {
            let got = komi_parity_wave(sk, POINTS);
            assert!((got - want).abs() < 1e-5, "wave({sk}) = {got}, want {want}");
        }
        // Even board area (e.g. 9×9=81 is odd; 10×10=100 even) switches the
        // floor parity branch — sanity: wave is continuous in selfKomi.
        for sk in [-10.0f32, -3.7, 0.0, 2.5, 9.99] {
            let a = komi_parity_wave(sk, 361);
            assert!(a >= -0.5 && a <= 0.5, "wave out of range at {sk}: {a}");
        }
    }

    #[test]
    fn pass_flags_newest_first() {
        // History (newest first): pass, D4, pass, then older moves beyond 5.
        let last = [PASS, 3 * 19 + 3, PASS, 0, 1, 2, 3, 4, 5, 6];
        let g = board_to_globals_v7(7.5, Color::Black, &last, 0, &RuleEncoding::default());
        assert_eq!((g[0], g[1], g[2], g[3], g[4]), (1.0, 0.0, 1.0, 0.0, 0.0));
    }

    #[test]
    fn consecutive_pass_sets_ch14() {
        let g0 = board_to_globals_v7(7.5, Color::Black, &[PASS], 0, &RuleEncoding::default());
        let g1 = board_to_globals_v7(7.5, Color::Black, &[PASS], 1, &RuleEncoding::default());
        assert_eq!(g0[14], 0.0, "no pass yet → our pass would not end the game");
        assert_eq!(g1[14], 1.0, "opponent just passed → our pass ends the phase");
    }

    #[test]
    fn rule_encoding_variants() {
        let sit = RuleEncoding {
            ko_situational: true,
            suicide_legal: true,
            territory_scoring: true,
            tax_all: true,
            ..Default::default()
        };
        let g = board_to_globals_v7(7.5, Color::Black, &[], 0, &sit);
        assert_eq!((g[6], g[7]), (1.0, -0.5), "situational superko");
        assert_eq!(g[8], 1.0, "suicide legal");
        assert_eq!(g[9], 1.0, "territory scoring");
        assert_eq!((g[10], g[11]), (1.0, 1.0), "tax all");

        // The 2026-01-01 archive's observed encoding: (c6..c11) = (1,-0.5,0,0,1,1)
        // — situational ko, suicide illegal, area scoring, tax all.
        let archive = RuleEncoding {
            ko_situational: true,
            tax_all: true,
            ..Default::default()
        };
        let g = board_to_globals_v7(23.110264, Color::White, &[], 0, &archive);
        assert_eq!((g[6], g[7], g[8], g[9], g[10], g[11]), (1.0, -0.5, 0.0, 0.0, 1.0, 1.0));
    }
}