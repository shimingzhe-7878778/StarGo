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

//! Minimal reader for the NumPy `.npy` binary format (v1.0 and v2.0).
//!
//! Layout: 6-byte magic `\x93NUMPY`, 2-byte version, then a little-endian
//! header length (2 bytes for v1.0, 4 bytes for v2.0), an ASCII header dict,
//! and finally the raw array data. KataGo's `npzs` store each field as its own
//! array, and (unlike the Python `numpy` default) the zip members carry the
//! bare field name with **no** `.npy` extension.

use anyhow::{bail, Result};

/// The scalar dtypes actually present in the STARGO self-play data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    U8,
    I8,
    I16,
    F32,
}

impl Dtype {
    pub fn item_size(self) -> usize {
        match self {
            Dtype::U8 | Dtype::I8 => 1,
            Dtype::I16 => 2,
            Dtype::F32 => 4,
        }
    }

    /// Parse a NumPy `descr` string such as `|u1`, `|i1`, `<i2`, `<f4`.
    fn from_descr(descr: &str) -> Result<Dtype> {
        let t = descr.trim().trim_start_matches(['|', '<', '>', '=']);
        match t {
            "u1" => Ok(Dtype::U8),
            "i1" => Ok(Dtype::I8),
            "i2" => Ok(Dtype::I16),
            "f4" => Ok(Dtype::F32),
            other => bail!("unsupported dtype descr '{descr}' (saw '{other}')"),
        }
    }
}

/// A single named array extracted from an `.npz`.
#[derive(Debug, Clone)]
pub struct NpyArray {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
    pub data: Vec<u8>,
}

impl NpyArray {
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// First axis length (the sample count `N`).
    pub fn nrows(&self) -> usize {
        self.shape.first().copied().unwrap_or(1)
    }

    /// Number of scalar elements in one row = product of `shape[1..]`.
    pub fn row_stride(&self) -> usize {
        self.shape.iter().skip(1).product::<usize>().max(1)
    }

    pub fn row_bytes(&self) -> usize {
        self.row_stride() * self.dtype.item_size()
    }

    pub fn u8_row(&self, r: usize) -> &[u8] {
        let s = r * self.row_bytes();
        &self.data[s..s + self.row_bytes()]
    }

    pub fn i8_row(&self, r: usize) -> Vec<i8> {
        self.u8_row(r).iter().map(|&b| b as i8).collect()
    }

    pub fn i16_row(&self, r: usize) -> Vec<i16> {
        let bytes = self.u8_row(r);
        let mut out = Vec::with_capacity(bytes.len() / 2);
        for c in bytes.chunks_exact(2) {
            out.push(i16::from_le_bytes([c[0], c[1]]));
        }
        out
    }

    pub fn f32_row(&self, r: usize) -> Vec<f32> {
        let bytes = self.u8_row(r);
        let mut out = Vec::with_capacity(bytes.len() / 4);
        for c in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        out
    }
}

/// Parse one `.npy` blob (a single zip member) into an [`NpyArray`].
pub fn parse_npy(name: &str, bytes: &[u8]) -> Result<NpyArray> {
    if bytes.len() < 12 || &bytes[0..6] != b"\x93NUMPY" {
        bail!("{name}: not an .npy file (bad magic, len={})", bytes.len());
    }
    let ver = bytes[6];
    let (header_len, header_off) = match ver {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 => (
            u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize,
            16,
        ),
        _ => bail!("{name}: unsupported .npy version {ver}"),
    };
    if bytes.len() < header_off + header_len {
        bail!("{name}: truncated .npy header");
    }
    let header = std::str::from_utf8(&bytes[header_off..header_off + header_len])
        .map_err(|e| anyhow::anyhow!("{name}: non-utf8 header: {e}"))?;

    let shape = parse_shape(name, header)?;
    let descr = parse_descr(name, header)?;
    let dtype = Dtype::from_descr(&descr)?;

    let data_off = header_off + header_len;
    let expected = shape.iter().product::<usize>() * dtype.item_size();
    if bytes.len() < data_off + expected {
        bail!(
            "{name}: data truncated (have {} bytes, need {expected})",
            bytes.len() - data_off
        );
    }
    let data = bytes[data_off..data_off + expected].to_vec();
    Ok(NpyArray {
        name: name.to_string(),
        shape,
        dtype,
        data,
    })
}

fn parse_shape(name: &str, header: &str) -> Result<Vec<usize>> {
    let key = "'shape'";
    let i = header
        .find(key)
        .ok_or_else(|| anyhow::anyhow!("{name}: no 'shape' in npy header"))?;
    let rest = &header[i + key.len()..];
    let colon = rest
        .find(':')
        .ok_or_else(|| anyhow::anyhow!("{name}: malformed shape field"))?;
    let rest = &rest[colon + 1..];
    let open = rest
        .find('(')
        .ok_or_else(|| anyhow::anyhow!("{name}: no '(' in shape field"))?;
    let close = rest
        .find(')')
        .ok_or_else(|| anyhow::anyhow!("{name}: no ')' in shape field"))?;
    let inner = rest[open + 1..close].trim();
    if inner.is_empty() {
        return Ok(vec![]); // 0-dimensional array
    }
    let mut out = Vec::new();
    for tok in inner.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        out.push(
            t.parse::<usize>()
                .map_err(|e| anyhow::anyhow!("{name}: bad shape element '{t}': {e}"))?,
        );
    }
    Ok(out)
}

fn parse_descr(name: &str, header: &str) -> Result<String> {
    let key = "'descr'";
    let i = header
        .find(key)
        .ok_or_else(|| anyhow::anyhow!("{name}: no 'descr' in npy header"))?;
    let rest = &header[i + key.len()..];
    let colon = rest
        .find(':')
        .ok_or_else(|| anyhow::anyhow!("{name}: malformed descr field"))?;
    let rest = rest[colon + 1..].trim();
    let q1 = rest
        .find('\'')
        .ok_or_else(|| anyhow::anyhow!("{name}: no opening quote in descr"))?;
    let q2 = rest[q1 + 1..]
        .find('\'')
        .ok_or_else(|| anyhow::anyhow!("{name}: no closing quote in descr"))?;
    Ok(rest[q1 + 1..q1 + 1 + q2].to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid v1.0 `.npy` blob for a given shape/dtype/data.
    fn make_npy(shape: &[usize], descr: &str, data: Vec<u8>) -> Vec<u8> {
        let shape_str = format!(
            "({})",
            shape.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")
        );
        let mut header = format!(
            "{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_str}, }}"
        );
        while (10 + header.len()) % 64 != 0 {
            header.push(' ');
        }
        let header_len = header.len() as u16;
        let mut out = Vec::new();
        out.extend_from_slice(b"\x93NUMPY");
        out.extend_from_slice(&[1u8, 0]);
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&data);
        out
    }

    #[test]
    fn parse_f32_array() {
        let data: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let blob = make_npy(&[2, 3], "<f4", data);
        let arr = parse_npy("t", &blob).unwrap();
        assert_eq!(arr.shape, vec![2, 3]);
        assert_eq!(arr.dtype, Dtype::F32);
        assert_eq!(arr.f32_row(0), vec![1.0, 2.0, 3.0]);
        assert_eq!(arr.f32_row(1), vec![4.0, 5.0, 6.0]);
    }

    #[test]
    fn parse_i16_array() {
        let data: Vec<u8> = [5i16, -3, 100, -200]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let blob = make_npy(&[2, 2], "<i2", data);
        let arr = parse_npy("t", &blob).unwrap();
        assert_eq!(arr.dtype, Dtype::I16);
        assert_eq!(arr.i16_row(0), vec![5, -3]);
        assert_eq!(arr.i16_row(1), vec![100, -200]);
    }

    #[test]
    fn parse_u8_and_i8() {
        let blob = make_npy(&[1, 3], "|u1", vec![0, 255, 128]);
        let arr = parse_npy("t", &blob).unwrap();
        assert_eq!(arr.dtype, Dtype::U8);
        assert_eq!(arr.u8_row(0), &[0, 255, 128]);

        let blob = make_npy(&[1, 3], "|i1", vec![0, 255, 128]);
        let arr = parse_npy("t", &blob).unwrap();
        assert_eq!(arr.i8_row(0), vec![0i8, -1, -128]);
    }
}
