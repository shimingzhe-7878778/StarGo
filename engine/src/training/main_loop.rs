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

//! The Algorithm 11 training driver.

use crate::backbone::{BackboneConfig, HybridBackboneNet};
use crate::config::Config;
use crate::data::dataset::Dataset;
use crate::go::game::{generate_random_game, RandomGame};
use crate::go::rule_engine::RuleEngine;
use crate::rng::Rng;

use super::engine::TrainingEngine;
use super::report::TrainingReport;

/// Load the real self-play batch, generate a synthetic rule-engine game for the
/// inference path, run `cfg.epochs` rounds, and aggregate the report.
pub fn run_training(cfg: &Config) -> anyhow::Result<TrainingReport> {
    let samples = Dataset::new(cfg.clone()).load_batch()?;
    if samples.is_empty() {
        anyhow::bail!("no training samples loaded from '{}'", cfg.archive);
    }

    let rules = RuleEngine;
    let mut gen_rng = Rng::new(cfg.seed ^ 0xC0FFEE);
    let game: RandomGame = generate_random_game(&rules, &mut gen_rng, 64);

    let mut engine = TrainingEngine::new(cfg.clone());
    // Real CNN+Swin backbone body (--backbone-weights): replaces the frozen
    // linear stub in the training path; frozen, never stepped.
    if let Some(p) = &cfg.backbone_weights {
        let w = crate::weights::Weights::load(p)?;
        let bc = BackboneConfig::from_metadata(&w);
        let trunk = HybridBackboneNet::from_weights(&w, &bc)?;
        log::info!(
            "trunk: loaded real CNN+Swin backbone ({} params) from {p}",
            trunk.param_count()
        );
        engine.trunk = Some(trunk);
    }
    log::info!(
        "engine: {} modules, {} params, synthetic game = {} positions",
        engine.module_count(),
        engine.total_params(),
        game.positions.len()
    );

    let mut epochs = Vec::new();
    for e in 0..cfg.epochs {
        let stats = engine.epoch(&samples, &game, e);
        match stats.game_score {
            Some((b, w)) => log::info!(
                "round {:>2} | f_θ={:.4} g_φ={:.4} d_ψ={:.4} route={:.4} rule={:.4} titans={:.4} | steps={} activated={} | game area {b:.1} : {w:.1}",
                stats.epoch,
                stats.losses.f_theta,
                stats.losses.g_phi,
                stats.losses.d_psi,
                stats.losses.routing,
                stats.losses.rule_expert,
                stats.losses.titans,
                stats.steps,
                stats.activated,
            ),
            None => log::info!(
                "round {:>2} | f_θ={:.4} g_φ={:.4} d_ψ={:.4} route={:.4} rule={:.4} titans={:.4} | steps={} activated={}",
                stats.epoch,
                stats.losses.f_theta,
                stats.losses.g_phi,
                stats.losses.d_psi,
                stats.losses.routing,
                stats.losses.rule_expert,
                stats.losses.titans,
                stats.steps,
                stats.activated,
            ),
        }
        epochs.push(stats);
    }

    Ok(TrainingReport {
        epochs,
        total_params: engine.total_params(),
        module_count: engine.module_count(),
        samples_total: samples.len(),
    })
}
