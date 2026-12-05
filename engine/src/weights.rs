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

//! Weight bridge (Phase 2 task ①): load PyTorch-exported `safetensors` weight
//! files into the runtime's hand-written [`Mlp`] modules, and verify that a
//! loaded head reproduces the Python reference outputs on the same input.
//!
//! safetensors layout (all little-endian):
//!
//! ```text
//! u64 header_len | JSON header | raw tensor bytes
//! ```
//!
//! The JSON header maps tensor name -> `{"dtype", "shape", "data_offsets"}`
//! (offsets into the byte blob after the header), plus an optional
//! `"__metadata__"` string map. Only `F32` / `F64` tensors are accepted
//! (`F64` is down-cast to `f32`); other dtypes are rejected with a clear error.
//!
//! Scope of this bridge version: the three supervised heads
//! (`policy_head` / `value_head` / `score_head`), each a
//! `Sequential(Linear, ReLU, Linear)` — structurally identical to [`Mlp`].
//! The CNN+Swin backbone has no Rust counterpart yet; injecting backbone
//! weights is deferred until the Rust-side backbone exists.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, Context, Result};

use crate::nn::{Linear, Mlp};

/// One tensor: declared dtype/shape plus its data as row-major `f32`.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// A parsed safetensors file.
#[derive(Debug, Default)]
pub struct Weights {
    pub tensors: BTreeMap<String, Tensor>,
    pub metadata: BTreeMap<String, String>,
}

impl Weights {
    /// Read and parse a safetensors file from disk.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let bytes = std::fs::read(p)
            .with_context(|| format!("reading weights file {}", p.display()))?;
        Self::from_bytes(&bytes)
            .with_context(|| format!("parsing safetensors file {}", p.display()))
    }

    /// Parse the safetensors binary layout from an in-memory buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 8 {
            bail!("safetensors: file too short for a header length");
        }
        let hlen = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        if 8 + hlen > bytes.len() {
            bail!("safetensors: header length {hlen} exceeds file size");
        }
        let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + hlen])
            .context("safetensors: header is not valid JSON")?;
        let obj = header
            .as_object()
            .context("safetensors: header is not a JSON object")?;
        let blob = &bytes[8 + hlen..];

        let mut tensors = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        for (name, spec) in obj {
            if name == "__metadata__" {
                if let Some(m) = spec.as_object() {
                    for (k, v) in m {
                        metadata.insert(
                            k.clone(),
                            v.as_str().unwrap_or_default().to_string(),
                        );
                    }
                }
                continue;
            }
            let dtype = spec
                .get("dtype")
                .and_then(|v| v.as_str())
                .with_context(|| format!("tensor '{name}': missing dtype"))?
                .to_string();
            let shape_arr = spec
                .get("shape")
                .and_then(|v| v.as_array())
                .with_context(|| format!("tensor '{name}': missing shape"))?;
            let shape: Vec<usize> = shape_arr
                .iter()
                .map(|v| {
                    v.as_u64()
                        .with_context(|| format!("tensor '{name}': non-integer shape entry"))
                        .map(|n| n as usize)
                })
                .collect::<Result<_>>()?;
            let offs_arr = spec
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .with_context(|| format!("tensor '{name}': missing data_offsets"))?;
            if offs_arr.len() != 2 {
                bail!("tensor '{name}': data_offsets must have exactly 2 entries");
            }
            let begin = offs_arr[0].as_u64().context("data_offsets[0] not an integer")? as usize;
            let end = offs_arr[1].as_u64().context("data_offsets[1] not an integer")? as usize;
            let raw = blob
                .get(begin..end)
                .with_context(|| format!("tensor '{name}': data offsets out of range"))?;

            let esize: usize = match dtype.as_str() {
                "F32" => 4,
                "F64" => 8,
                other => bail!("tensor '{name}': unsupported dtype '{other}'"),
            };
            if raw.len() % esize != 0 {
                bail!("tensor '{name}': byte length not a multiple of dtype size");
            }
            let data: Vec<f32> = match dtype.as_str() {
                "F32" => raw
                    .chunks(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
                _ => raw
                    .chunks(8)
                    .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32)
                    .collect(),
            };
            let numel: usize = shape.iter().product();
            if numel != data.len() {
                bail!(
                    "tensor '{name}': shape product {numel} != {}/{} data elements",
                    esize,
                    raw.len() / esize
                );
            }
            tensors.insert(
                name.clone(),
                Tensor {
                    dtype,
                    shape,
                    data,
                },
            );
        }
        Ok(Weights { tensors, metadata })
    }

    /// Look up a tensor by name.
    pub fn get(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .with_context(|| format!("safetensors: missing tensor '{name}'"))
    }
}

/// Encode tensors into the safetensors binary layout (test / round-trip helper;
/// always writes `F32` little-endian).
pub fn encode(tensors: &BTreeMap<String, Tensor>, metadata: &BTreeMap<String, String>) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut offset = 0u64;
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    for (name, t) in tensors {
        let mut spec = serde_json::Map::new();
        spec.insert("dtype".into(), serde_json::Value::String("F32".into()));
        spec.insert(
            "shape".into(),
            serde_json::Value::Array(t.shape.iter().map(|&n| serde_json::Value::from(n as u64)).collect()),
        );
        let nbytes = (t.data.len() * 4) as u64;
        spec.insert(
            "data_offsets".into(),
            serde_json::Value::Array(vec![
                serde_json::Value::from(offset),
                serde_json::Value::from(offset + nbytes),
            ]),
        );
        header.insert(name.clone(), serde_json::Value::Object(spec));
        offset += nbytes;
        let mut buf = Vec::with_capacity(t.data.len() * 4);
        for &v in &t.data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        blobs.push(buf);
    }
    if !metadata.is_empty() {
        let mut m = serde_json::Map::new();
        for (k, v) in metadata {
            m.insert(k.clone(), serde_json::Value::String(v.clone()));
        }
        header.insert("__metadata__".into(), serde_json::Value::Object(m));
    }
    let mut hjson = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    // Pad with spaces to an 8-byte boundary (the canonical safetensors layout).
    let pad = (8 - hjson.len() % 8) % 8;
    hjson.extend(std::iter::repeat(b' ').take(pad));

    let mut out = Vec::new();
    out.extend_from_slice(&(hjson.len() as u64).to_le_bytes());
    out.extend_from_slice(&hjson);
    for b in &blobs {
        out.extend_from_slice(b);
    }
    out
}

/// Reconstruct a PyTorch head `Sequential(Linear, ReLU, Linear)` (parameter
/// names `<prefix>.0.*` / `<prefix>.2.*`) as a Rust [`Mlp`]. PyTorch stores
/// Linear weights row-major `[out, in]` — exactly [`Linear`]'s layout — and
/// the ReLU placement matches `Mlp::forward`.
pub fn load_head(w: &Weights, prefix: &str) -> Result<Mlp> {
    let lw = w.get(&format!("{prefix}.0.weight"))?;
    let lb = w.get(&format!("{prefix}.0.bias"))?;
    let uw = w.get(&format!("{prefix}.2.weight"))?;
    let ub = w.get(&format!("{prefix}.2.bias"))?;
    if lw.shape.len() != 2 || uw.shape.len() != 2 {
        bail!("head '{prefix}': expected 2-D weight matrices");
    }
    let (o1, i1) = (lw.shape[0], lw.shape[1]);
    let (o2, i2) = (uw.shape[0], uw.shape[1]);
    if o1 != i2 {
        bail!("head '{prefix}': layer dim mismatch (layer0 out {o1} != layer1 in {i2})");
    }
    if lb.data.len() != o1 || ub.data.len() != o2 {
        bail!("head '{prefix}': bias length mismatch");
    }
    if lw.data.len() != o1 * i1 || uw.data.len() != o2 * i2 {
        bail!("head '{prefix}': weight element count mismatch");
    }
    let l1 = Linear::from_weights(i1, o1, lw.data.clone(), lb.data.clone());
    let l2 = Linear::from_weights(i2, o2, uw.data.clone(), ub.data.clone());
    Ok(Mlp::from_layers(vec![l1, l2]))
}

/// Verify the weight bridge end-to-end: reload the golden trunk input stored
/// in the export file, run every exported head through the freshly loaded
/// Rust `Mlp`, and compare against the Python reference outputs.
///
/// Pass criterion: `|rust − ref| ≤ 1e-4 · (1 + |ref|)` per element (f32
/// reassociation in the matmul makes exact equality unattainable; 1e-4 is the
/// documented acceptance bound).
pub fn verify_bridge(path: &str) -> Result<bool> {
    let w = Weights::load(path)?;
    let x = w.get("golden/trunk_input")?;
    let heads = [
        ("policy_head", "golden/policy_logits"),
        ("value_head", "golden/value"),
        ("score_head", "golden/score_logits"),
    ];
    let mut all_ok = true;
    for (prefix, golden_name) in heads {
        let net = load_head(&w, prefix)?;
        let out = net.forward(&x.data);
        let exp = w.get(golden_name)?;
        if out.len() != exp.data.len() {
            bail!(
                "{prefix}: output length {} != golden length {}",
                out.len(),
                exp.data.len()
            );
        }
        let mut max_abs = 0.0f32;
        let mut ok = true;
        for (a, b) in out.iter().zip(exp.data.iter()) {
            let d = (a - b).abs();
            max_abs = max_abs.max(d);
            if d > 1e-4 * (1.0 + b.abs()) {
                ok = false;
            }
        }
        println!(
            "  {prefix}: {} outputs, max|Δ| = {max_abs:.3e} -> {}",
            out.len(),
            if ok { "PASS" } else { "FAIL" }
        );
        all_ok &= ok;
    }
    println!(
        "{}",
        if all_ok {
            "✓ weight bridge verified (tolerance 1e-4·(1+|ref|))"
        } else {
            "✗ weight bridge FAILED"
        }
    );
    Ok(all_ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_weights(n: usize, salt: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32) * 0.37 + salt).sin() * 0.1)
            .collect()
    }

    #[test]
    fn safetensors_roundtrip() {
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "a".to_string(),
            Tensor {
                dtype: "F32".into(),
                shape: vec![2, 3],
                data: (0..6).map(|i| i as f32 * 0.5).collect(),
            },
        );
        let mut metadata = BTreeMap::new();
        metadata.insert("format".to_string(), "pt".to_string());
        let bytes = encode(&tensors, &metadata);
        let w = Weights::from_bytes(&bytes).unwrap();
        assert_eq!(w.metadata.get("format").map(|s| s.as_str()), Some("pt"));
        let t = w.get("a").unwrap();
        assert_eq!(t.shape, vec![2, 3]);
        assert_eq!(t.data, vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5]);
    }

    #[test]
    fn rejects_unsupported_dtype() {
        // Hand-build a header declaring I64.
        let header = br#"{"x": {"dtype": "I64", "shape": [2], "data_offsets": [0, 8]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&[0u8; 8]);
        assert!(Weights::from_bytes(&bytes).is_err());
    }

    #[test]
    fn load_head_reconstructs_mlp() {
        // Known two-layer net; the loaded Mlp forward must equal a manual
        // f32 matmul (Linear -> ReLU -> Linear).
        let (i1, h, o) = (4usize, 5usize, 3usize);
        let w1 = det_weights(i1 * h, 0.1);
        let b1 = det_weights(h, 0.2);
        let w2 = det_weights(h * o, 0.3);
        let b2 = det_weights(o, 0.4);

        let mut tensors = BTreeMap::new();
        let mut put = |name: &str, shape: Vec<usize>, data: Vec<f32>| {
            tensors.insert(
                name.to_string(),
                Tensor {
                    dtype: "F32".into(),
                    shape,
                    data,
                },
            );
        };
        put("head.0.weight", vec![h, i1], w1.clone());
        put("head.0.bias", vec![h], b1.clone());
        put("head.2.weight", vec![o, h], w2.clone());
        put("head.2.bias", vec![o], b2.clone());

        let wf = Weights::from_bytes(&encode(&tensors, &BTreeMap::new())).unwrap();
        let net = load_head(&wf, "head").unwrap();

        let x = vec![0.3f32, -1.2, 0.7, 2.0];
        let out = net.forward(&x);

        let hid: Vec<f32> = (0..h)
            .map(|oo| {
                let mut acc = b1[oo];
                for k in 0..i1 {
                    acc += w1[oo * i1 + k] * x[k];
                }
                acc.max(0.0)
            })
            .collect();
        let exp: Vec<f32> = (0..o)
            .map(|oo| {
                let mut acc = b2[oo];
                for k in 0..h {
                    acc += w2[oo * h + k] * hid[k];
                }
                acc
            })
            .collect();
        for (a, b) in out.iter().zip(exp.iter()) {
            assert!((a - b).abs() < 1e-6, "loaded head forward mismatch: {a} vs {b}");
        }
    }
}