//! Dataset assembly: stream `.npz` members from a daily `.tgz` and decode them
//! into flat batches of [`Sample`].

use super::npz::read_npz;
use super::sample::{batch_from_npz, Sample};
use super::tgz::read_npz_members;
use crate::config::Config;
use anyhow::Result;

pub struct Dataset {
    cfg: Config,
}

impl Dataset {
    pub fn new(cfg: Config) -> Self {
        Dataset { cfg }
    }

    /// Load up to `cfg.max_npz` `.npz` files from `cfg.archive` and flatten all
    /// their rows into a single sample batch.
    pub fn load_batch(&self) -> Result<Vec<Sample>> {
        let members = read_npz_members(&self.cfg.archive, self.cfg.max_npz)?;
        if members.is_empty() {
            return Err(anyhow::anyhow!(
                "no .npz members found in '{}'",
                self.cfg.archive
            ));
        }
        log::info!(
            "dataset: streamed {} npz ({} bytes total) from {}",
            members.len(),
            members.iter().map(|m| m.data.len()).sum::<usize>(),
            self.cfg.archive
        );
        let mut samples: Vec<Sample> = Vec::new();
        for m in &members {
            let arrs = read_npz(&m.data)?;
            let n = arrs.iter().map(|a| a.nrows()).min().unwrap_or(0);
            let batch = batch_from_npz(&arrs, &m.path)?;
            log::debug!(
                "  npz '{}' -> {n} rows x {} fields",
                m.path,
                arrs.len()
            );
            samples.extend(batch);
        }
        Ok(samples)
    }
}
