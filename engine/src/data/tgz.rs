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

//! Streaming reader for the daily `.tgz` archives (tar + gzip) of `.npz` files.
//!
//! Because gzip is not seekable, members must be read in order. We therefore
//! stream from the front and stop as soon as `limit` `.npz` files have been
//! collected, avoiding decompressing the (often ~900 MB) tail of the archive.

use std::io::Read;

use anyhow::{Context, Result};
use flate2::read::GzDecoder;
use tar::Archive;

/// One `.npz` member pulled out of a `.tgz`.
#[derive(Debug)]
pub struct TgzNpz {
    /// Member path inside the archive (e.g. `2026-01-01npzs/kata1-.../HASH.npz`).
    pub path: String,
    /// Raw `.npz` (zip) bytes.
    pub data: Vec<u8>,
}

/// Read up to `limit` `.npz` members (0 = all) from a `.tgz` file.
pub fn read_npz_members(tgz_path: &str, limit: usize) -> Result<Vec<TgzNpz>> {
    let file = std::fs::File::open(tgz_path)
        .with_context(|| format!("failed to open archive '{tgz_path}'"))?;
    let decoder = GzDecoder::new(std::io::BufReader::new(file));
    let mut archive = Archive::new(decoder);

    let mut out: Vec<TgzNpz> = Vec::new();
    let entries = archive
        .entries()
        .with_context(|| format!("failed to read tar entries of '{tgz_path}'"))?;
    for entry_res in entries {
        let mut entry = entry_res?;
        let path = entry
            .path()
            .ok()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default();
        if !path.ends_with(".npz") {
            continue;
        }
        let mut buf = Vec::new();
        entry
            .read_to_end(&mut buf)
            .with_context(|| format!("failed to read npz member '{path}'"))?;
        out.push(TgzNpz { path, data: buf });
        if limit > 0 && out.len() >= limit {
            break;
        }
    }
    Ok(out)
}
