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

//! Aggregated training results.

use crate::go::Color;
use crate::types::ModuleLosses;

/// Per-round (epoch) statistics.
#[derive(Debug, Clone)]
pub struct EpochStats {
    pub epoch: usize,
    pub samples: usize,
    pub losses: ModuleLosses,
    /// Total training steps taken across all modules this round (the core
    /// networks do real SGD; auxiliary modules count placeholder steps).
    pub steps: u64,
    /// Sum of modules activated by LFCS across the inference positions.
    pub activated: usize,
    /// Chinese-rule area score `(black, white)` of the synthetic game's final
    /// position (the rule engine participating in the data flow).
    pub game_score: Option<(f32, f32)>,
    /// Winner of that final position, if decisive.
    pub game_winner: Option<Color>,
}

/// The full run report.
#[derive(Debug, Clone)]
pub struct TrainingReport {
    pub epochs: Vec<EpochStats>,
    /// Total trainable parameters across all modules.
    pub total_params: usize,
    pub module_count: usize,
    pub samples_total: usize,
}

impl std::fmt::Display for TrainingReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "STARGO prototype — {} modules, {} params, {} samples over {} rounds\n",
            self.module_count, self.total_params, self.samples_total, self.epochs.len()
        )?;
        for e in &self.epochs {
            write!(
                f,
                "  round {:>2}: f_θ={:.4} g_φ={:.4} d_ψ={:.4} route={:.4} rule={:.4} titans={:.4} | steps={} activated={}\n",
                e.epoch,
                e.losses.f_theta,
                e.losses.g_phi,
                e.losses.d_psi,
                e.losses.routing,
                e.losses.rule_expert,
                e.losses.titans,
                e.steps,
                e.activated,
            )?;
            if let Some((b, w)) = e.game_score {
                let win = match e.game_winner {
                    Some(Color::Black) => "B",
                    Some(Color::White) => "W",
                    None => "=",
                };
                write!(f, "         game: area {b:.1} : {w:.1} ({win})\n")?;
            }
        }
        Ok(())
    }
}
