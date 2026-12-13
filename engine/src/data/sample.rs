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

//! Typed view of one self-play sample, mapped 1:1 onto the `.npz` fields.

use super::npy::NpyArray;
use super::npz::get;
use anyhow::Result;

/// Move space: 361 board points + 1 pass. Matches the data's `*362*` axes.
pub const MOVES: usize = 362;
/// Board size (19x19); points = 361.
pub const BOARD: usize = 19;
/// Packed binary planes per position (KataGo-style input).
pub const PLANES: usize = 22;
/// Bytes per packed plane.
pub const PLANE_BYTES: usize = 46;

/// One training sample (a single MCTS position) decoded from an `.npz` row.
#[derive(Debug, Clone)]
pub struct Sample {
    /// `binaryInputNCHWPacked` (22, 46) uint8 — packed planar board input.
    pub binary_input: Vec<u8>,
    /// `globalInputNC` (19,) f32 — global features.
    pub global_input: Vec<f32>,
    /// `policyTargetsNCMove` (2, 362) i16 — policy target (visit counts).
    pub policy_target: Vec<i16>,
    /// `globalTargetsNC` (64,) f32 — global targets (win rate, score, ...).
    pub global_target: Vec<f32>,
    /// `scoreDistrN` (842,) i8 — score-classification distribution (sums to 100).
    pub score_distr: Vec<i8>,
    /// `valueTargetsNCHW` (5, 19, 19) i8 — custom spatial value target.
    pub value_target: Vec<i8>,
    /// `qValueTargetsNCMove` (3, 362) i16 — custom Q-value target.
    pub q_value_target: Vec<i16>,
    /// Provenance: the `.npz` member path this sample came from.
    pub source: String,
}

impl Sample {
    /// Unpack `binary_input` (22 × 46 bytes, KataGo `packBits`: big-endian
    /// within each byte, point i → bit 7 − i%8) into 22 × 361 float planes
    /// (the trailing 7 padding bits per plane are dropped). NCHW order.
    pub fn unpacked_planes(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(PLANES * 361);
        for c in 0..PLANES {
            for i in 0..361 {
                let byte = self.binary_input[c * PLANE_BYTES + i / 8];
                out.push(((byte >> (7 - i % 8)) & 1) as f32);
            }
        }
        out
    }

    /// Human-readable per-field lengths, for logging/verification.
    pub fn field_dims(&self) -> String {
        format!(
            "bin={} glob={} pol={} gt={} sd={} vt={} qv={}",
            self.binary_input.len(),
            self.global_input.len(),
            self.policy_target.len(),
            self.global_target.len(),
            self.score_distr.len(),
            self.value_target.len(),
            self.q_value_target.len(),
        )
    }
}

/// Decode row `row` of an `.npz` into a [`Sample`].
pub fn sample_from_npz(arrs: &[NpyArray], row: usize, source: &str) -> Result<Sample> {
    let s = Sample {
        binary_input: get(arrs, "binaryInputNCHWPacked")?.u8_row(row).to_vec(),
        global_input: get(arrs, "globalInputNC")?.f32_row(row),
        policy_target: get(arrs, "policyTargetsNCMove")?.i16_row(row),
        global_target: get(arrs, "globalTargetsNC")?.f32_row(row),
        score_distr: get(arrs, "scoreDistrN")?.i8_row(row),
        value_target: get(arrs, "valueTargetsNCHW")?.i8_row(row),
        q_value_target: get(arrs, "qValueTargetsNCMove")?.i16_row(row),
        source: source.to_string(),
    };
    Ok(s)
}

/// Decode all `N` rows of an `.npz` into a batch of [`Sample`].
pub fn batch_from_npz(arrs: &[NpyArray], source: &str) -> Result<Vec<Sample>> {
    let n = arrs.iter().map(|a| a.nrows()).min().unwrap_or(0);
    let mut out = Vec::with_capacity(n);
    for r in 0..n {
        out.push(sample_from_npz(arrs, r, source)?);
    }
    Ok(out)
}
