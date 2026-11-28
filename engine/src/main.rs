//! STARGO training-program prototype entry point.
//!
//! Streams real self-play samples from a daily `.tgz` archive, runs the full
//! Algorithm 11 module interaction (supervised training path + a synthetic
//! rule-engine game through the search/inference path), and prints a per-round
//! loss report.

use anyhow::Result;
use stargo::config::Config;
use stargo::data::dataset::Dataset;
use stargo::training::run_training;

fn main() -> Result<()> {
    env_logger::Builder::new()
        .filter_level(log::LevelFilter::Info)
        .try_init()
        .ok();

    let cfg = Config::from_args(std::env::args().skip(1));
    log::info!("config: {}", cfg.summary());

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
