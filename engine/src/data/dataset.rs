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
