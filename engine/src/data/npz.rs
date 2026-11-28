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
