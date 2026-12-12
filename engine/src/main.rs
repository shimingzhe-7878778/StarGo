//! STARGO training-program prototype entry point.
//!
//! Streams real self-play samples from a daily `.tgz` archive, runs the full
//! Algorithm 11 module interaction (supervised training path + a synthetic
//! rule-engine game through the search/inference path), and prints a per-round
//! loss report.

use anyhow::{Context, Result};
use stargo::config::Config;
use stargo::data::dataset::Dataset;
use stargo::training::run_training;
use stargo::weights;

fn main() -> Result<()> {
    env_logger::Builder::new()
        .filter_level(log::LevelFilter::Info)
        .try_init()
        .ok();

    let cfg = Config::from_args(std::env::args().skip(1));
    log::info!("config: {}", cfg.summary());

    // Weight-bridge verification mode: load the exported heads, replay the
    // golden trunk vector, compare against the Python reference outputs.
    if cfg.verify_weights {
        let path = cfg
            .weights
            .as_deref()
            .context("--verify-weights requires --weights <path>")?;
        println!("=== weight bridge verification ===\nfile: {path}\n");
        let ok = weights::verify_bridge(path)?;
        std::process::exit(if ok { 0 } else { 1 });
    }

    // Backbone-bridge verification mode: replay the golden plane vectors
    // through the Rust CNN+Swin body, compare against the Python outputs.
    if cfg.verify_backbone {
        let path = cfg
            .backbone_weights
            .as_deref()
            .context("--verify-backbone requires --backbone-weights <path>")?;
        println!("=== backbone bridge verification ===\nfile: {path}\n");
        let ok = stargo::backbone::verify_backbone(path)?;
        std::process::exit(if ok { 0 } else { 1 });
    }

    // Normal training path: report (but don't yet inject) loaded weights —
    // head injection into the live dataflow awaits the Rust-side backbone.
    if let Some(p) = &cfg.weights {
        let w = weights::Weights::load(p)?;
        log::info!(
            "weights: loaded {} tensors from {p} (head injection pending the backbone bridge)",
            w.tensors.len()
        );
    }

    // Show that the real data pipeline is functional before training.
    let samples = Dataset::new(cfg.clone()).load_batch()?;
    log::info!("data: loaded {} real samples", samples.len());
    if let Some(s) = samples.first() {
        log::info!("data: sample[0] {}", s.field_dims());
    }

    // Run the full prototype training loop.
    let report = run_training(&cfg)?;
    println!("\n{report}");
    if let Some(last) = report.epochs.last() {
        log::info!(
            "done: {} rounds, final total loss {:.4}",
            report.epochs.len(),
            last.losses.total()
        );
    }
    Ok(())
}
