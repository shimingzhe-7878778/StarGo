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

//! GTP (Go Text Protocol) play server — the GUI-facing face of the engine.
//!
//! Any standard GTP client (Sabaki, KaTrain, Lizzie, Q5GO, ...) can drive the
//! exported model over stdin/stdout:
//!
//! ```text
//! cd engine && cargo run --release -- --gtp \
//!     --inference-weights ../checkpoints/gpu_run/stargo_inference.safetensors
//! ```
//!
//! Move selection is **policy-head direct**: one trunk+head forward per move
//! (CPU, ~seconds for the 25M mini backbone), argmax of the 362 policy logits
//! over the legal moves. Pass is excluded from candidates by default (a weak
//! model passing early would end games prematurely) — `--allow-pass` makes
//! the engine respect the network's pass logit too. Value/score head outputs
//! are logged to stderr per move for model inspection.
//!
//! Wire format follows KataGo's GTP implementation (verified against
//! `cpp/command/gtp.cpp`, MIT © David J Wu — attribution in `NOTICE.md`):
//! single-line responses `= text` / `? error` (or `=id text` when the command
//! carried an id), multi-line responses `=\n<lines>\n\n`, blank line ends
//! every response.
//!
//! Coordinate mapping (verified against KataGo `Location::tryOfString` +
//! `NNPos::xyToPos`): GTP vertex column letter (A–T, skipping I) → x; GTP row
//! number r (1 = bottom) → internal y = 19 − r; engine point index =
//! `y * 19 + x` — identical to the `pos` the training data's planes use, so
//! the model sees the board in the orientation it was trained on.

use std::io::{BufRead, Write};
use std::time::Instant;

use anyhow::{Context, Result};

use super::{PlayNet, PlayOutput};
use crate::go::board::{Board, Color, Move, PASS, SIZE};
use crate::go::features::board_to_planes_v7;
use crate::go::rule_engine::RuleEngine;
use crate::go::scoring::area_score;

/// GTP column letters (I is skipped by convention).
const COLS: [u8; SIZE] = *b"ABCDEFGHJKLMNOPQRST";

/// Commands this server answers (for `known_command` / `list_commands`).
const COMMANDS: &[&str] = &[
    "protocol_version",
    "name",
    "version",
    "version_id",
    "known_command",
    "list_commands",
    "quit",
    "boardsize",
    "clear_board",
    "komi",
    "play",
    "genmove",
    "undo",
    "showboard",
    "final_score",
];

/// Parse a GTP vertex ("D4", "A1", "T19", ...) into an engine point index.
/// Returns `None` for anything else (callers handle "pass"/"resign" first).
pub fn parse_vertex(s: &str) -> Option<Move> {
    let b = s.as_bytes();
    if b.len() < 2 {
        return None;
    }
    let col = COLS
        .iter()
        .position(|&c| c.eq_ignore_ascii_case(&b[0]))?;
    let row: usize = s[1..].parse().ok()?;
    if row < 1 || row > SIZE {
        return None;
    }
    // GTP row r ↔ internal y = SIZE − r (KataGo `Location::tryOfString`).
    Some(Board::idx(SIZE - row, col))
}

/// Format an engine point index back into a GTP vertex.
pub fn format_vertex(m: Move) -> String {
    if m == PASS {
        return "pass".to_string();
    }
    let (r, c) = Board::rc(m);
    format!("{}{}", COLS[c] as char, SIZE - r)
}

fn parse_color(s: &str) -> Option<Color> {
    match s.to_ascii_lowercase().as_str() {
        "b" | "black" => Some(Color::Black),
        "w" | "white" => Some(Color::White),
        _ => None,
    }
}

/// The GTP game state: board + full move/board history (for the V7 input's
/// last-five-move planes and the prev/prev-two boards the ladder planes need).
pub struct GtpGame {
    pub board: Board,
    pub komi: f32,
    /// Moves played so far, chronological, passes included.
    pub moves: Vec<Move>,
    /// Position snapshots: `boards[k]` = board after k moves; `boards[0]` is
    /// the initial empty board. `board == boards.last()`.
    pub boards: Vec<Board>,
    pub over: bool,
    /// Respect the policy's pass logit as a genmove candidate.
    pub allow_pass: bool,
}

impl GtpGame {
    pub fn new(komi: f32, allow_pass: bool) -> Self {
        let board = Board::new();
        let boards = vec![board.clone()];
        GtpGame {
            board,
            komi,
            moves: Vec::new(),
            boards,
            over: false,
            allow_pass,
        }
    }

    pub fn clear_board(&mut self) {
        let board = Board::new();
        self.board = board.clone();
        self.moves.clear();
        self.boards = vec![board];
        self.over = false;
    }

    /// The last five moves, newest first (passes included — they feed the
    /// globals' pass flags; `board_to_planes_v7` skips them spatially).
    fn last_five(&self) -> Vec<Move> {
        self.moves.iter().rev().take(5).copied().collect()
    }

    /// The board one ply ago (KataGo `getRecentBoard(1)` fallback: the current
    /// board when the history is shorter).
    fn prev_board(&self) -> &Board {
        if self.boards.len() >= 2 {
            &self.boards[self.boards.len() - 2]
        } else {
            &self.board
        }
    }

    fn prev2_board(&self) -> &Board {
        if self.boards.len() >= 3 {
            &self.boards[self.boards.len() - 3]
        } else {
            self.prev_board()
        }
    }

    /// Build the model's spatial input (22 V7 planes) for the current
    /// position. The decoupled stack (paper §3.4) consumes planes only — the
    /// module I/O has no globals channel; `go::globals` remains available for
    /// the future look-ahead integration.
    pub fn model_input(&self) -> Vec<f32> {
        let last5 = self.last_five();
        board_to_planes_v7(&self.board, &last5, self.prev_board(), self.prev2_board())
    }

    /// Apply a move (legality per the engine [`RuleEngine`]: suicide/occupied/
    /// ko-banned rejected; pass allowed once any stone has been played).
    pub fn play(&mut self, m: Move) -> std::result::Result<(), String> {
        if self.over {
            return Err("game is over".to_string());
        }
        if !RuleEngine.is_legal(&self.board, m) {
            return Err(format!("illegal move {}", if m == PASS { "pass".to_string() } else { format_vertex(m) }));
        }
        self.board = RuleEngine.apply(&self.board, m);
        self.moves.push(m);
        self.boards.push(self.board.clone());
        if self.board.is_game_over() {
            self.over = true;
        }
        Ok(())
    }

    /// Undo the last move (GTP `undo`).
    pub fn undo(&mut self) -> std::result::Result<(), String> {
        if self.moves.is_empty() {
            return Err("no moves to undo".to_string());
        }
        self.moves.pop();
        self.boards.pop();
        self.board = self.boards.last().cloned().unwrap_or_default();
        self.over = false;
        Ok(())
    }

    /// Policy-head move choice for the current position: argmax of the policy
    /// d_ψ final-action logits over the candidate moves (legal points; pass
    /// only when allowed or when no point move is legal). Returns the move,
    /// the full module output, and the inference time.
    ///
    /// The tree-state vector is zero-filled: the decoupled stack was trained
    /// with the same placeholder (the npz data carries no MCTS tree state),
    /// so train and inference stay consistent until the runtime look-ahead
    /// integration fills it from the live tree (paper §3.4).
    pub fn genmove(&mut self, net: &mut PlayNet) -> Result<(Move, PlayOutput, std::time::Duration)> {
        if self.over {
            anyhow::bail!("game is over");
        }
        let planes = self.model_input();
        let tree = vec![0.0f32; net.tree_state_dim];
        let t0 = Instant::now();
        let out = net.forward(&planes, &tree).context("network forward")?;
        let elapsed = t0.elapsed();

        let legal = RuleEngine.legal_moves(&self.board);
        let mut candidates: Vec<Move> = if self.allow_pass {
            legal.clone()
        } else {
            legal.iter().copied().filter(|&m| m != PASS).collect()
        };
        if candidates.is_empty() {
            candidates = vec![PASS];
        }
        // The paper's decision step: d_ψ aggregates the search information and
        // outputs the FINAL action; f_θ (priority) and g_φ (value) are logged
        // for model inspection but do not place the move here.
        let best = *candidates
            .iter()
            .max_by(|&a, &b| {
                out.d_psi[*a]
                    .partial_cmp(&out.d_psi[*b])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .context("no candidate move")?;
        Ok((best, out, elapsed))
    }
}

/// Render the board in GTP `showboard` format (row 19 at the top).
fn render_board(board: &Board) -> String {
    let mut s = String::new();
    s.push_str("   ");
    for &c in COLS.iter() {
        s.push_str(&format!("{} ", c as char));
    }
    s.push('\n');
    for row in 0..SIZE {
        // engine row `row` ↔ GTP row SIZE − row; printing engine rows
        // top-down (0 → 18) emits GTP labels 19 → 1, the showboard order.
        s.push_str(&format!("{:>2} ", SIZE - row));
        for col in 0..SIZE {
            let ch = match board.stones[Board::idx(row, col)] {
                crate::go::board::Stone::Empty => '.',
                crate::go::board::Stone::Black => 'X',
                crate::go::board::Stone::White => 'O',
            };
            s.push_str(&format!("{ch} "));
        }
        s.push('\n');
    }
    s
}

/// Format a float for GTP output: integers without a decimal point, otherwise
/// one decimal (komi arithmetic is exact in these ranges).
fn fmt_pts(v: f32) -> String {
    if (v * 10.0).fract().abs() < 1e-3 {
        format!("{}", (v * 10.0).round() / 10.0)
    } else {
        format!("{v:.2}")
    }
}

/// One command dispatch. `Ok(text)` = success response, `Err(msg)` = `?` error.
/// Multi-line successes are joined with '\n' and emitted via the header form.
fn dispatch(game: &mut GtpGame, net: &mut PlayNet, cmd: &str, args: &[&str]) -> std::result::Result<String, String> {
    match cmd {
        "protocol_version" => Ok("2".to_string()),
        "name" => Ok("stargo".to_string()),
        "version" => Ok(format!(
            "STARGO play engine 0.1 (policy-head direct; komi {})",
            fmt_pts(game.komi)
        )),
        "version_id" => Ok("1".to_string()),
        "known_command" => {
            let known = args.first().map(|c| COMMANDS.contains(&c.to_lowercase().as_str())).unwrap_or(false);
            Ok(if known { "t".into() } else { "f".into() })
        }
        "list_commands" => Ok(COMMANDS.join("\n")),
        "boardsize" => {
            let n: usize = args
                .first()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| "boardsize: expected a number".to_string())?;
            if n != SIZE {
                return Err("only 19x19 is supported".to_string());
            }
            Ok(String::new())
        }
        "clear_board" => {
            game.clear_board();
            Ok(String::new())
        }
        "komi" => {
            // Accept "komi 7.5" and the handicap form "komi -H 7.5".
            let v: f32 = args
                .iter()
                .rev()
                .find_map(|s| s.parse().ok())
                .ok_or_else(|| "komi: expected a number".to_string())?;
            game.komi = v;
            Ok(String::new())
        }
        "fixed_handicap" => Err("fixed_handicap is not supported (play even games)".to_string()),
        "quit" => Ok(String::new()),
        "play" => {
            let mut it = args.iter().copied();
            let mut color: Option<Color> = None;
            let vertex = loop {
                match it.next() {
                    None => return Err("play: expected <color> <vertex> or <vertex>".to_string()),
                    Some(tok) => {
                        if let Some(c) = parse_color(tok) {
                            if color.is_some() {
                                return Err("play: duplicate color".to_string());
                            }
                            color = Some(c);
                            continue;
                        }
                        break tok;
                    }
                }
            };
            if let Some(c) = color {
                if c != game.board.turn {
                    return Err(format!("not {}'s turn", if c == Color::Black { "black" } else { "white" }));
                }
            }
            if game.over {
                return Err("game is over".to_string());
            }
            match vertex {
                "resign" => {
                    game.over = true;
                    Ok(String::new())
                }
                "pass" | "pss" => game.play(PASS).map(|()| String::new()),
                v => match parse_vertex(v) {
                    Some(m) => game.play(m).map(|()| String::new()),
                    None => Err(format!("could not parse vertex '{v}'")),
                },
            }
        }
        "genmove" => {
            let color = args
                .first()
                .and_then(|s| parse_color(s))
                .ok_or_else(|| "genmove: expected <color>".to_string())?;
            if color != game.board.turn {
                return Err(format!("not {}'s turn", if color == Color::Black { "black" } else { "white" }));
            }
            let (m, out, elapsed) = game.genmove(net).map_err(|e| e.to_string())?;
            // stderr inspection log: d_ψ (the placing module) top-3, f_θ
            // (search priority) top-3, g_φ value, timing.
            let legal: Vec<Move> = RuleEngine
                .legal_moves(&game.board)
                .into_iter()
                .filter(|&x| game.allow_pass || x != PASS)
                .collect();
            let fmt_top = |logits: &[f32]| -> String {
                PlayOutput::top(logits, &legal, 3)
                    .iter()
                    .map(|&(mv, p)| format!("{} {:.3}", format_vertex(mv), p))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            let info = format!(
                "[genmove {} move#{}] d_psi: {} | f_theta: {} | g_phi {:.3} (side to move) | {:.0}ms",
                format_vertex(m),
                game.moves.len() + 1,
                fmt_top(&out.d_psi),
                fmt_top(&out.f_theta),
                out.g_phi.clamp(-1.0, 1.0),
                elapsed.as_secs_f64() * 1e3
            );
            eprintln!("{info}");
            game.play(m).map_err(|e| e)?;
            Ok(format_vertex(m))
        }
        "undo" => game.undo().map(|()| String::new()),
        "showboard" => Ok(render_board(&game.board)),
        "final_score" => {
            // Area scoring with no dead-stone removal (the play engine has no
            // agreed-dead-stones pass; for pass-ended games most dead stones
            // are already captured — same convention as the training report).
            let (b, w) = area_score(&game.board, &[], game.komi);
            let diff = w - b;
            Ok(if diff > 0.0 {
                format!("W+{}", fmt_pts(diff))
            } else if diff < 0.0 {
                format!("B+{}", fmt_pts(-diff))
            } else {
                "0".to_string()
            })
        }
        other => Err(format!("unknown command '{other}'")),
    }
}

/// Split one input line into `(id, command, args)`. An optional leading
/// integer token is the GTP command id (echoed back in the response).
fn split_line(line: &str) -> (Option<i64>, String, Vec<String>) {
    let mut pieces: Vec<String> = line
        .split_whitespace()
        .map(|s| s.to_string())
        .collect();
    let id = if pieces.len() > 1 && pieces[0].parse::<i64>().is_ok() {
        Some(pieces.remove(0).parse().unwrap())
    } else {
        None
    };
    let cmd = pieces.first().cloned().unwrap_or_default();
    if !cmd.is_empty() {
        pieces.remove(0);
    }
    (id, cmd, pieces)
}

/// Write one GTP response to `out` (KataGo wire format).
fn write_response<W: Write>(out: &mut W, id: Option<i64>, text: &str, is_error: bool) -> Result<()> {
    let marker = if is_error { '?' } else { '=' };
    let id_str = id.map(|i| i.to_string()).unwrap_or_default();
    if text.contains('\n') {
        // Multi-line: header form "=\n<lines>\n\n" (or "=id\n<lines>\n\n").
        if id.is_some() {
            writeln!(out, "{marker}{id_str}")?;
        } else {
            writeln!(out, "{marker}")?;
        }
        writeln!(out, "{text}")?;
    } else {
        // Single-line: "= text" / "=id text" (classic GTP).
        if id.is_some() {
            writeln!(out, "{marker}{id_str} {text}")?;
        } else {
            writeln!(out, "{marker} {text}")?;
        }
    }
    writeln!(out)?;
    out.flush()?;
    Ok(())
}

/// Run the GTP server loop on stdin/stdout until `quit` or EOF.
pub fn run_gtp(net: &mut PlayNet, allow_pass: bool, komi0: f32) -> Result<()> {
    let mut game = GtpGame::new(komi0, allow_pass);
    eprintln!(
        "stargo GTP server: {} params, komi {komi0}, allow_pass={allow_pass} — waiting for commands on stdin",
        net.param_count()
    );
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();

    for line in stdin.lock().lines() {
        let line = line.context("reading stdin")?;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let (id, cmd, args) = split_line(trimmed);
        if cmd.is_empty() {
            write_response(&mut out, id, "empty command", true)?;
            continue;
        }
        let arg_refs: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
        let is_quit = cmd == "quit";
        match dispatch(&mut game, net, &cmd, &arg_refs) {
            Ok(text) => write_response(&mut out, id, &text, false)?,
            Err(msg) => write_response(&mut out, id, &msg, true)?,
        }
        if is_quit {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::go::board::POINTS;

    #[test]
    fn vertex_roundtrip() {
        // A1 = bottom-left: engine idx (19-1)*19 + 0 = 342 (KataGo pos of
        // Loc(0,0) with y = 18 — verified against Location::tryOfString).
        assert_eq!(parse_vertex("A1"), Some(18 * 19 + 0));
        assert_eq!(format_vertex(18 * 19 + 0), "A1");
        // D4 → x=3, y=15 → idx 15*19+3 = 288.
        assert_eq!(parse_vertex("D4"), Some(15 * 19 + 3));
        assert_eq!(format_vertex(15 * 19 + 3), "D4");
        // T19 → x=18, y=0 → idx 18. (I is skipped: J is x=8.)
        assert_eq!(parse_vertex("T19"), Some(18));
        assert_eq!(parse_vertex("J1"), Some(18 * 19 + 8));
        assert_eq!(format_vertex(8), "J19");
        // Case-insensitive.
        assert_eq!(parse_vertex("d4"), Some(15 * 19 + 3));
        // Out of range / malformed.
        assert_eq!(parse_vertex("U1"), None); // no U column on 19×19
        assert_eq!(parse_vertex("A0"), None);
        assert_eq!(parse_vertex("A20"), None);
        assert_eq!(parse_vertex("A"), None);
    }

    #[test]
    fn game_play_undo_pass() {
        let mut g = GtpGame::new(7.5, false);
        let d4 = parse_vertex("D4").unwrap();
        g.play(d4).unwrap();
        assert_eq!(g.board.turn, Color::White);
        assert_eq!(g.moves.len(), 1);
        assert_eq!(g.boards.len(), 2);
        // Occupied point is illegal.
        assert!(g.play(d4).is_err());
        // Pass is illegal before any stone (move_number 0)... here we have 1
        // move, so pass is legal:
        g.play(PASS).unwrap();
        assert_eq!(g.board.pass_count, 1);
        assert_eq!(g.moves.len(), 2);
        // A real move resets the pass run and clears the ko point.
        let q16 = parse_vertex("Q16").unwrap();
        g.play(q16).unwrap();
        assert_eq!(g.board.pass_count, 0);
        // Undo pops back to the position after white's pass (black to move).
        g.undo().unwrap();
        assert_eq!(g.moves.len(), 2);
        assert_eq!(g.board.turn, Color::Black);
        assert_eq!(g.boards.len(), 3);
        assert_eq!(g.board.stones[q16], crate::go::board::Stone::Empty);
    }

    #[test]
    fn two_passes_end_the_game() {
        let mut g = GtpGame::new(7.5, false);
        g.play(parse_vertex("D4").unwrap()).unwrap();
        g.play(PASS).unwrap();
        assert!(!g.over);
        g.play(PASS).unwrap();
        assert!(g.over);
        assert!(g.play(PASS).is_err(), "moves after game over are rejected");
        g.undo().unwrap();
        assert!(!g.over, "undo reopens the game");
    }

    #[test]
    fn planes_use_history() {
        let mut g = GtpGame::new(7.5, false);
        let d4 = parse_vertex("D4").unwrap();
        g.play(d4).unwrap(); // black
        g.play(PASS).unwrap(); // white passes → history (newest first) = [PASS, D4]
        let planes = g.model_input();
        // The pass occupies age-slot 0 (no spatial mark); D4 marks plane 10
        // (age-slot 1) at its point.
        assert_eq!(planes[10 * POINTS + d4], 1.0, "D4 must mark plane 10");
        assert_eq!(planes[9 * POINTS + d4], 0.0, "the pass must not mark plane 9");
    }

    #[test]
    fn model_input_dimensions() {
        let mut g = GtpGame::new(7.5, false);
        let planes = g.model_input();
        assert_eq!(planes.len(), 22 * POINTS);
    }

    #[test]
    fn showboard_header_and_stones() {
        let mut g = GtpGame::new(7.5, false);
        // A1 (bottom-left) must render on the LAST row, leftmost column.
        g.play(parse_vertex("A1").unwrap()).unwrap();
        let s = render_board(&g.board);
        let lines: Vec<&str> = s.lines().collect();
        assert!(lines[0].starts_with("   A B C"), "header must be letters: {}", lines[0]);
        assert!(lines[1].starts_with("19 "), "top row is GTP 19");
        assert!(lines[lines.len() - 1].starts_with(" 1 ") && lines[lines.len() - 1].contains('X'), "bottom row shows the black stone at A1");
        assert!(lines[lines.len() - 2].contains('.'), "row 2 must be empty");
    }

    #[test]
    fn split_line_ids() {
        let (id, cmd, args) = split_line("123 genmove b");
        assert_eq!(id, Some(123));
        assert_eq!(cmd, "genmove");
        assert_eq!(args, vec!["b"]);
        let (id, cmd, _) = split_line("clear_board");
        assert_eq!(id, None);
        assert_eq!(cmd, "clear_board");
        // A bare number is not an id (no command follows).
        let (id, cmd, _) = split_line("42");
        assert_eq!(id, None);
        assert_eq!(cmd, "42");
    }
}