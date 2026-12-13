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

//! Reader for KataGo-style `.npz` archives (a ZIP container of `.npy` arrays).

use std::io::{Cursor, Read};
use zip::ZipArchive;

use super::npy::{parse_npy, NpyArray};

/// Decode every array member of an `.npz` blob.
///
/// KataGo stores members under their bare field name (no `.npy` suffix); a
/// trailing `.npy` is stripped if present so both conventions work.
pub fn read_npz(npz_bytes: &[u8]) -> anyhow::Result<Vec<NpyArray>> {
    let mut zip = ZipArchive::new(Cursor::new(npz_bytes))
        .map_err(|e| anyhow::anyhow!("npz: not a valid zip: {e}"))?;
    let mut out = Vec::with_capacity(zip.len());
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        let name = entry.name().to_string();
        if name.ends_with('/') {
            continue; // directory entry
        }
        let mut buf = Vec::new();
        entry.read_to_end(&mut buf)?;
        let base = name.strip_suffix(".npy").unwrap_or(&name);
        out.push(parse_npy(base, &buf)?);
    }
    Ok(out)
}

/// Look up a named array among already-decoded arrays.
pub fn get<'a>(arrs: &'a [NpyArray], name: &str) -> anyhow::Result<&'a NpyArray> {
    arrs.iter()
        .find(|a| a.name == name)
        .ok_or_else(|| anyhow::anyhow!("npz is missing array '{name}'"))
}
