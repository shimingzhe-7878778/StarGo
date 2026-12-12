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

//! The real static frozen hybrid backbone (paper §3.2): CNN + Swin forward.
//!
//! Rust counterpart of the Python `HybridBackbone`
//! (`trainer/stargo/models/model.py` + `swin.py`):
//!
//! ```text
//! planes (22 × 19 × 19, NCHW)
//!   ├─ ResNet18-style CNN branch (stem 7×7 s2 + 4 stages + GAP + head)
//!   │                            → f_cnn  (feature_dim)
//!   ├─ Swin encoder (patch 2×2, windowed attn + rel-pos bias + cyclic
//!   │  shift, GAP) → swin_proj   → f_swin (feature_dim)
//!   └─ gate σ(Linear([f_cnn ⊕ f_swin])):
//!      F_bb = α·g·f_cnn + (1−α)·(1−g)·f_swin
//! ```
//!
//! BatchNorm is **folded into the preceding conv at export time** (the model
//! is frozen and always evaluated in eval mode), so the Rust side only needs
//! conv / linear / LayerNorm / GELU / attention primitives — all hand-written,
//! no autodiff, no GPU. The backbone never trains here (`step` stays a no-op
//! in [`crate::modules::backbone`]); this module is the inference-time body.
//!
//! Weights load from the safetensors file produced by
//! `trainer/export_backbone.py`; tensor names follow the PyTorch `state_dict`
//! names (with folded BN entries replaced by their γ/√(var+ε) scale vectors).
//! Verification replays the exported golden plane vectors against the Python
//! reference outputs (tolerance `1e-4·(1+|ref|)`, same contract as the head
//! bridge in [`crate::weights`]).

use std::collections::BTreeMap;

use anyhow::{bail, Context, Result};

use crate::nn::sigmoid;
use crate::weights::{Tensor, Weights};

/// Backbone architecture contract (mirrors the Python `ModelConfig` fields
/// the forward pass depends on).
#[derive(Debug, Clone)]
pub struct BackboneConfig {
    pub num_planes: usize,
    pub board: usize,
    pub feature_dim: usize,
    /// Gated-fusion constant (training logs / paper: α = 0.3).
    pub alpha: f32,
    /// CNN branch base channels (ResNet18-style: base, base, 2×, 4×, 8×).
    pub cnn_base: usize,
    /// Swin embedding dimension.
    pub swin_dim: usize,
    pub swin_depth: usize,
    pub swin_heads: usize,
    pub swin_window: usize,
    pub swin_patch: usize,
}

impl BackboneConfig {
    /// Paper-scale mini config (`ModelConfig.mini()`: cnn_base 88, swin_dim
    /// 256 → ~25.4M backbone params).
    pub fn mini() -> Self {
        BackboneConfig {
            num_planes: 22,
            board: 19,
            feature_dim: 512,
            alpha: 0.3,
            cnn_base: 88,
            swin_dim: 256,
            swin_depth: 4,
            swin_heads: 8,
            swin_window: 5,
            swin_patch: 2,
        }
    }

    /// Tiny config (`ModelConfig.smoke()`-scaled), for unit tests.
    pub fn smoke() -> Self {
        BackboneConfig {
            num_planes: 22,
            board: 19,
            feature_dim: 64,
            alpha: 0.3,
            cnn_base: 16,
            swin_dim: 32,
            swin_depth: 2,
            swin_heads: 2,
            swin_window: 5,
            swin_patch: 2,
        }
    }

    /// Parse from safetensors `__metadata__` (falls back to
    /// [`BackboneConfig::mini`] for missing keys).
    pub fn from_metadata(w: &Weights) -> Self {
        let m = &w.metadata;
        let get = |k: &str, d: usize| m.get(k).and_then(|v| v.parse().ok()).unwrap_or(d);
        let alpha = m.get("alpha").and_then(|v| v.parse().ok()).unwrap_or(0.3);
        BackboneConfig {
            num_planes: get("num_planes", 22),
            board: get("board", 19),
            feature_dim: get("feature_dim", 512),
            alpha,
            cnn_base: get("cnn_base", 88),
            swin_dim: get("swin_dim", 256),
            swin_depth: get("swin_depth", 4),
            swin_heads: get("swin_heads", 8),
            swin_window: get("swin_window", 5),
            swin_patch: get("swin_patch", 2),
        }
    }

    /// Post-patch-embed token grid (board padded up, then / patch).
    pub fn swin_grid(&self) -> usize {
        (self.board + self.pad()) / self.swin_patch
    }

    /// Bottom/right padding that makes the board divisible by the patch size.
    pub fn pad(&self) -> usize {
        (self.swin_patch - self.board % self.swin_patch) % self.swin_patch
    }
}

// ---------------------------------------------------------------------------
// primitives
// ---------------------------------------------------------------------------

/// y = xWᵀ + b for one vector; `w` is row-major `[out][in]` (PyTorch
/// `nn.Linear.weight` layout, same as [`crate::nn::Linear`]).
fn linear_vec(x: &[f32], w: &[f32], b: &[f32]) -> Vec<f32> {
    let out_dim = b.len();
    let in_dim = x.len();
    (0..out_dim)
        .map(|o| {
            let row = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = b[o];
            for (k, &xk) in x.iter().enumerate() {
                acc += row[k] * xk;
            }
            acc
        })
        .collect()
}

/// Exact GELU (PyTorch default `approximate='none'`): `0.5·x·(1 + erf(x/√2))`.
/// `erf` uses the Abramowitz & Stegun 7.1.26 approximation (|ε| ≤ 1.5e-7,
/// far inside the 1e-4 bridge tolerance).
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x / std::f32::consts::SQRT_2))
}

fn erf(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    const P: f32 = 0.327_591_1;
    // Horner consumes A[4] first (t⁵ coefficient), so A is ordered a1..a5.
    const A: [f32; 5] = [
        0.254_829_592,
        -0.284_496_736,
        1.421_413_741,
        -1.453_152_027,
        1.061_405_429,
    ];
    let t = 1.0 / (1.0 + P * x);
    // erfc(x) ≈ t·poly(t)·e^(−x²)  (A&S 7.1.26)
    let y =
        1.0 - (((((A[4] * t + A[3]) * t) + A[2]) * t + A[1]) * t + A[0]) * t * (-x * x).exp();
    sign * y
}

/// Naive 2-D convolution, NCHW, optional bias. Weight layout `[O][C][KH][KW]`
/// row-major — exactly PyTorch's `nn.Conv2d.weight`.
pub fn conv2d(
    x: &[f32],
    c: usize,
    h: usize,
    w: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    kh: usize,
    kw: usize,
    stride: usize,
    pad: usize,
) -> Vec<f32> {
    let o = weight.len() / (c * kh * kw);
    let oh = (h + 2 * pad - kh) / stride + 1;
    let ow = (w + 2 * pad - kw) / stride + 1;
    let mut out = vec![0.0f32; o * oh * ow];
    for oc in 0..o {
        for oy in 0..oh {
            for ox in 0..ow {
                let mut acc = bias.map(|b| b[oc]).unwrap_or(0.0);
                for ic in 0..c {
                    for ky in 0..kh {
                        // input coordinate = oy·stride + ky − pad
                        let iy = oy * stride + ky;
                        if iy < pad || iy >= pad + h {
                            continue;
                        }
                        let iy = iy - pad;
                        for kx in 0..kw {
                            let ix = ox * stride + kx;
                            if ix < pad || ix >= pad + w {
                                continue;
                            }
                            let ix = ix - pad;
                            let xv = x[ic * h * w + iy * w + ix];
                            let wv = weight[oc * c * kh * kw + ic * kh * kw + ky * kw + kx];
                            acc += xv * wv;
                        }
                    }
                }
                out[oc * oh * ow + oy * ow + ox] = acc;
            }
        }
    }
    out
}

/// LayerNorm over one token's `dim` entries (PyTorch default ε = 1e-5).
/// Sums use Kahan compensation: at dim 256+ plain f32 accumulation drifts
/// ~1e-2 through the variance, enough to fail the 1e-4 bridge tolerance.
fn layer_norm(x: &mut [f32], weight: &[f32], bias: &[f32]) {
    let dim = x.len();
    let (mean, mut c) = (0.0f32, 0.0f32);
    let mut sum = mean;
    for &v in x.iter() {
        let y = v - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    let mean = sum / dim as f32;
    let mut var = 0.0f32;
    let mut vc = 0.0f32;
    for &v in x.iter() {
        let d = v - mean;
        let y = d * d - vc;
        let t = var + y;
        vc = (t - var) - y;
        var = t;
    }
    let var = var / dim as f32;
    let inv = 1.0 / (var + 1e-5).sqrt();
    for i in 0..dim {
        x[i] = (x[i] - mean) * inv * weight[i] + bias[i];
    }
}

// ---------------------------------------------------------------------------
// CNN branch (ResNet18-style, BN folded into convs)
// ---------------------------------------------------------------------------

/// One BasicBlock: `relu(conv2(relu(conv1(x))) + downsample(x))`. After BN
/// folding the "bias" vectors carry the folded affine scale (γ/√(var+ε)) and
/// the true bias (β − mean·γ/√(var+ε)) computed by the exporter.
struct BasicBlock {
    c_in: usize,
    c_out: usize,
    stride: usize,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    dw: Option<Vec<f32>>,
    db: Option<Vec<f32>>,
}

impl BasicBlock {
    fn forward(&self, x: &[f32], h: usize, w: usize) -> (Vec<f32>, usize, usize) {
        let (ci, co, st) = (self.c_in, self.c_out, self.stride);
        let mut out = conv2d(x, ci, h, w, &self.w1, Some(&self.b1), 3, 3, st, 1);
        let oh = (h + 2 - 3) / st + 1;
        let ow = (w + 2 - 3) / st + 1;
        for v in out.iter_mut() {
            *v = v.max(0.0);
        }
        out = conv2d(&out, co, oh, ow, &self.w2, Some(&self.b2), 3, 3, 1, 1);
        let identity = match (&self.dw, &self.db) {
            (Some(dw), Some(db)) => conv2d(x, ci, h, w, dw, Some(db), 1, 1, st, 0),
            _ => x.to_vec(),
        };
        for (o, &i) in out.iter_mut().zip(identity.iter()) {
            *o += i;
        }
        for v in out.iter_mut() {
            *v = v.max(0.0);
        }
        (out, oh, ow)
    }
}

pub struct CnnBranch {
    cfg: BackboneConfig,
    stem_w: Vec<f32>,
    stem_b: Vec<f32>,
    /// Four stages, one BasicBlock each (this model's ResNet18 variant:
    /// `_stage(c, c, 2)` builds 2 blocks — expanded below to match).
    stages: Vec<Vec<BasicBlock>>,
    head_w: Vec<f32>,
    head_b: Vec<f32>,
}

impl CnnBranch {
    fn new(cfg: &BackboneConfig) -> Self {
        let base = cfg.cnn_base;
        // Python `_stage(cin, cout, blocks, stride)`: first block carries the
        // transition, the rest are identity-shaped; ResNet18 = 2 blocks/stage.
        let spec = [
            (base, base, 1),
            (base, base * 2, 2),
            (base * 2, base * 4, 2),
            (base * 4, base * 8, 2),
        ];
        let mut stages = Vec::new();
        for (s, &(cin, cout, stride)) in spec.iter().enumerate() {
            let mut blocks = Vec::new();
            for b in 0..2 {
                let (bi, bo, bs) = if b == 0 {
                    (cin, cout, stride)
                } else {
                    (cout, cout, 1)
                };
                blocks.push(BasicBlock {
                    c_in: bi,
                    c_out: bo,
                    stride: bs,
                    w1: Vec::new(),
                    b1: Vec::new(),
                    w2: Vec::new(),
                    b2: Vec::new(),
                    dw: None,
                    db: None,
                });
            }
            let _ = s;
            stages.push(blocks);
        }
        CnnBranch {
            cfg: cfg.clone(),
            stem_w: Vec::new(),
            stem_b: Vec::new(),
            stages,
            head_w: Vec::new(),
            head_b: Vec::new(),
        }
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let cfg = &self.cfg;
        let b = cfg.board;
        // stem: conv 7×7 stride 2 pad 3 (BN folded) + ReLU → 10×10
        let mut v = conv2d(x, cfg.num_planes, b, b, &self.stem_w, Some(&self.stem_b), 7, 7, 2, 3);
        for e in v.iter_mut() {
            *e = e.max(0.0);
        }
        let (mut h, mut w) = ((b + 6 - 7) / 2 + 1, (b + 6 - 7) / 2 + 1);
        for stage in &self.stages {
            for blk in stage {
                let (nv, nh, nw) = blk.forward(&v, h, w);
                v = nv;
                h = nh;
                w = nw;
            }
        }
        // global average pool over h×w, then head Linear(c4 → feature_dim)
        let c4 = cfg.cnn_base * 8;
        let mut pooled = vec![0.0f32; c4];
        let hw = (h * w).max(1) as f32;
        for oc in 0..c4 {
            let mut acc = 0.0;
            for p in 0..h * w {
                acc += v[oc * h * w + p];
            }
            pooled[oc] = acc / hw;
        }
        linear_vec(&pooled, &self.head_w, &self.head_b)
    }
}

// ---------------------------------------------------------------------------
// Swin branch
// ---------------------------------------------------------------------------

struct SwinAttn {
    dim: usize,
    heads: usize,
    window: usize,
    qkv_w: Vec<f32>,
    qkv_b: Vec<f32>,
    proj_w: Vec<f32>,
    proj_b: Vec<f32>,
    /// Relative position bias table `[(2W−1)², heads]` (row-major).
    rel_table: Vec<f32>,
    /// `relative_position_index` (W², W²), recomputed exactly as the Python
    /// module: `idx(i,j) = (rj−ri+W−1)·(2W−1) + (cj−ci+W−1)` where
    /// `coords[i] = (i/W, i%W)`.
    rel_index: Vec<usize>,
}

impl SwinAttn {
    fn new(dim: usize, heads: usize, window: usize) -> Self {
        let l = window * window;
        let mut rel_index = vec![0usize; l * l];
        for i in 0..l {
            for j in 0..l {
                let (ri, ci) = (i / window, i % window);
                let (rj, cj) = (j / window, j % window);
                let idx = (rj + window - 1 - ri) * (2 * window - 1) + (cj + window - 1 - ci);
                rel_index[i * l + j] = idx;
            }
        }
        SwinAttn {
            dim,
            heads,
            window,
            qkv_w: Vec::new(),
            qkv_b: Vec::new(),
            proj_w: Vec::new(),
            proj_b: Vec::new(),
            rel_table: Vec::new(),
            rel_index,
        }
    }

    /// Windowed multi-head attention in place over `windows`
    /// `(n_w, W², dim)`; `mask` is `(n_w, W², W²)` (−100 / 0) or `None`.
    fn forward(&self, windows: &mut [f32], n_w: usize, mask: Option<&[f32]>) {
        let (l, dim, heads) = (self.window * self.window, self.dim, self.heads);
        let head_dim = dim / heads;
        let scale = (head_dim as f32).powf(-0.5);

        // qkv projection for every window token.
        let mut qkv = vec![0.0f32; n_w * l * 3 * dim];
        for t in 0..n_w * l {
            let o = linear_vec(
                &windows[t * dim..(t + 1) * dim],
                &self.qkv_w,
                &self.qkv_b,
            );
            qkv[t * 3 * dim..(t + 1) * 3 * dim].copy_from_slice(&o);
        }

        let mut attn_out = vec![0.0f32; n_w * l * dim];
        let mut scores = vec![0.0f32; l * l];
        for nw in 0..n_w {
            let base = nw * l;
            for hd in 0..heads {
                // scores = q·kᵀ·scale + rel_bias + mask. The qkv row layout is
                // (token, 3·dim) with q | k | v as consecutive dim-slices.
                for i in 0..l {
                    for j in 0..l {
                        let mut acc = 0.0;
                        for d in 0..head_dim {
                            let q = qkv[(base + i) * 3 * dim + hd * head_dim + d];
                            let k = qkv[(base + j) * 3 * dim + dim + hd * head_dim + d];
                            acc += q * k;
                        }
                        let ridx = self.rel_index[i * l + j];
                        acc = acc * scale + self.rel_table[ridx * heads + hd];
                        if let Some(m) = mask {
                            acc += m[(nw * l + i) * l + j];
                        }
                        scores[i * l + j] = acc;
                    }
                }
                // softmax over keys
                for i in 0..l {
                    let row = &mut scores[i * l..(i + 1) * l];
                    let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let sum: f32 = row.iter().map(|v| (v - mx).exp()).sum();
                    for v in row.iter_mut() {
                        *v = (*v - mx).exp() / sum;
                    }
                }
                // attn @ v (v occupies the third dim-sized slice of each qkv
                // row: offset 2·dim), merged into (n_w, L, dim) head layout.
                for i in 0..l {
                    for d in 0..head_dim {
                        let mut acc = 0.0;
                        for j in 0..l {
                            let a = scores[i * l + j];
                            let v = qkv[(base + j) * 3 * dim + 2 * dim + hd * head_dim + d];
                            acc += a * v;
                        }
                        attn_out[(base + i) * dim + hd * head_dim + d] = acc;
                    }
                }
            }
        }

        // output projection, in place
        let mut projected = vec![0.0f32; attn_out.len()];
        for t in 0..n_w * l {
            let o = linear_vec(
                &attn_out[t * dim..(t + 1) * dim],
                &self.proj_w,
                &self.proj_b,
            );
            projected[t * dim..(t + 1) * dim].copy_from_slice(&o);
        }
        windows.copy_from_slice(&projected);
    }
}

struct SwinBlock {
    dim: usize,
    window: usize,
    shift: usize,
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    attn: SwinAttn,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    mlp1_w: Vec<f32>,
    mlp1_b: Vec<f32>,
    mlp2_w: Vec<f32>,
    mlp2_b: Vec<f32>,
}

pub struct SwinEncoder {
    cfg: BackboneConfig,
    patch_w: Vec<f32>,
    patch_b: Vec<f32>,
    blocks: Vec<SwinBlock>,
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
}

impl SwinEncoder {
    fn new(cfg: &BackboneConfig) -> Self {
        let grid = cfg.swin_grid();
        assert_eq!(grid % cfg.swin_window, 0, "grid not divisible by window");
        SwinEncoder {
            cfg: cfg.clone(),
            patch_w: Vec::new(),
            patch_b: Vec::new(),
            blocks: (0..cfg.swin_depth)
                .map(|i| SwinBlock {
                    dim: cfg.swin_dim,
                    window: cfg.swin_window,
                    shift: if i % 2 == 1 { cfg.swin_window / 2 } else { 0 },
                    norm1_w: vec![1.0; cfg.swin_dim],
                    norm1_b: vec![0.0; cfg.swin_dim],
                    attn: SwinAttn::new(cfg.swin_dim, cfg.swin_heads, cfg.swin_window),
                    norm2_w: vec![1.0; cfg.swin_dim],
                    norm2_b: vec![0.0; cfg.swin_dim],
                    mlp1_w: Vec::new(),
                    mlp1_b: Vec::new(),
                    mlp2_w: Vec::new(),
                    mlp2_b: Vec::new(),
                })
                .collect(),
            norm_w: vec![1.0; cfg.swin_dim],
            norm_b: vec![0.0; cfg.swin_dim],
        }
    }

    /// (num_planes, board, board) NCHW → pooled (swin_dim,) feature. When
    /// `dbg` is given, per-stage token snapshots are recorded under
    /// `swin_patch` / `swin_block{i}` (bridge debugging).
    fn forward(
        &mut self,
        x: &[f32],
        mut dbg: Option<&mut BTreeMap<String, Vec<f32>>>,
    ) -> Vec<f32> {
        let cfg = &self.cfg;
        let b = cfg.board;
        let pad = cfg.pad();
        let spatial = b + pad;
        let dim = cfg.swin_dim;
        let grid = cfg.swin_grid();
        let n = grid * grid;

        // pad board (bottom/right zeros, matching F.pad (0,pad,0,pad))
        let mut padded = vec![0.0f32; cfg.num_planes * spatial * spatial];
        for c in 0..cfg.num_planes {
            for y in 0..b {
                for xx in 0..b {
                    padded[c * spatial * spatial + y * spatial + xx] = x[c * b * b + y * b + xx];
                }
            }
        }
        // patch embed: conv patch×patch stride patch (with bias) → (dim, grid, grid)
        let tokens = conv2d(
            &padded,
            cfg.num_planes,
            spatial,
            spatial,
            &self.patch_w,
            Some(&self.patch_b),
            cfg.swin_patch,
            cfg.swin_patch,
            cfg.swin_patch,
            0,
        );
        // flatten to (grid², dim) token sequence
        let mut seq = vec![0.0f32; n * dim];
        for t in 0..n {
            for d in 0..dim {
                seq[t * dim + d] = tokens[d * n + t];
            }
        }
        if let Some(m) = dbg.as_deref_mut() {
            m.insert("swin_patch".into(), seq.clone());
        }
        // NOTE: the Python reference (`SwinEncoder.forward`) lets `attn_mask`
        // *persist* across blocks — it is recomputed only on shifted blocks,
        // so an unshifted block following a shifted one still receives the
        // previous mask. The bridge mirrors the reference exactly, quirks
        // included (passing None there diverges ~0.5 per token).
        let mut mask: Option<Vec<f32>> = None;
        for (bi, blk) in self.blocks.iter_mut().enumerate() {
            if blk.shift > 0 {
                mask = Some(build_attn_mask(grid, blk.window, blk.shift));
            }
            blk.forward(&mut seq, grid, mask.as_deref(), dbg.as_deref_mut(), bi);
            if let Some(m) = dbg.as_deref_mut() {
                m.insert(format!("swin_block{bi}"), seq.clone());
            }
        }
        // final LayerNorm + global average pool over tokens
        for i in 0..n {
            layer_norm(&mut seq[i * dim..(i + 1) * dim], &self.norm_w, &self.norm_b);
        }
        let mut pooled = vec![0.0f32; dim];
        for d in 0..dim {
            let mut acc = 0.0;
            for t in 0..n {
                acc += seq[t * dim + d];
            }
            pooled[d] = acc / n as f32;
        }
        pooled
    }
}

impl SwinBlock {
    fn forward(
        &mut self,
        seq: &mut Vec<f32>,
        grid: usize,
        mask: Option<&[f32]>,
        mut dbg: Option<&mut BTreeMap<String, Vec<f32>>>,
        bi: usize,
    ) {
        let dim = self.dim;
        let n = grid * grid;
        let shortcut = seq.clone();

        // norm1 (pre-attn LayerNorm)
        for i in 0..n {
            layer_norm(&mut seq[i * dim..(i + 1) * dim], &self.norm1_w, &self.norm1_b);
        }
        if let Some(m) = dbg.as_deref_mut() {
            m.insert(format!("swin_block{bi}_norm1"), seq.clone());
        }

        // cyclic shift: torch.roll(x, shifts=(−s, −s)) ⇒ output[i] =
        // input[(i + s) % n] (roll moves elements *by* the shift, so a
        // negative shift reads from ahead).
        let ws = self.window;
        let shifted: Vec<f32> = if self.shift > 0 {
            let s = self.shift;
            let mut v = vec![0.0f32; n * dim];
            for y in 0..grid {
                for x in 0..grid {
                    let sy = (y + s) % grid;
                    let sx = (x + s) % grid;
                    v[(y * grid + x) * dim..(y * grid + x + 1) * dim]
                        .copy_from_slice(&seq[(sy * grid + sx) * dim..(sy * grid + sx + 1) * dim]);
                }
            }
            v
        } else {
            seq.clone()
        };

        // window partition: (grid², dim) → (n_w, ws², dim)
        let nw_per_side = grid / ws;
        let n_w = nw_per_side * nw_per_side;
        let mut windows = vec![0.0f32; n_w * ws * ws * dim];
        for wy in 0..nw_per_side {
            for wx in 0..nw_per_side {
                for iy in 0..ws {
                    for ix in 0..ws {
                        let src = ((wy * ws + iy) * grid + (wx * ws + ix)) * dim;
                        let dst = ((wy * nw_per_side + wx) * ws * ws + iy * ws + ix) * dim;
                        windows[dst..dst + dim].copy_from_slice(&shifted[src..src + dim]);
                    }
                }
            }
        }

        self.attn.forward(&mut windows, n_w, mask);
        if let Some(m) = dbg.as_deref_mut() {
            m.insert(format!("swin_block{bi}_attn"), windows.clone());
        }

        // window reverse + un-shift (torch.roll by (+s, +s))
        let mut merged = vec![0.0f32; n * dim];
        for wy in 0..nw_per_side {
            for wx in 0..nw_per_side {
                for iy in 0..ws {
                    for ix in 0..ws {
                        let src = ((wy * nw_per_side + wx) * ws * ws + iy * ws + ix) * dim;
                        let dst = ((wy * ws + iy) * grid + (wx * ws + ix)) * dim;
                        merged[dst..dst + dim].copy_from_slice(&windows[src..src + dim]);
                    }
                }
            }
        }
        if self.shift > 0 {
            let s = self.shift;
            let mut unshifted = vec![0.0f32; n * dim];
            for y in 0..grid {
                for x in 0..grid {
                    let dy = (y + s) % grid;
                    let dx = (x + s) % grid;
                    unshifted[(dy * grid + dx) * dim..(dy * grid + dx + 1) * dim]
                        .copy_from_slice(&merged[(y * grid + x) * dim..(y * grid + x + 1) * dim]);
                }
            }
            merged = unshifted;
        }

        // residual: x = shortcut + attn_out (into `merged`; `seq` still holds
        // the norm1'd tokens and must not be overwritten before norm2 reads
        // the residual — Python keeps `shortcut` immutable).
        for i in 0..n * dim {
            merged[i] = shortcut[i] + merged[i];
        }
        if let Some(m) = dbg.as_deref_mut() {
            m.insert(format!("swin_block{bi}_res"), merged.clone());
        }
        // x = x + mlp(norm2(x)): norm2 runs on a *copy* — `merged` keeps the
        // residual (an in-place LayerNorm here would silently drop it).
        let mut n2 = merged.clone();
        for i in 0..n {
            layer_norm(&mut n2[i * dim..(i + 1) * dim], &self.norm2_w, &self.norm2_b);
        }
        if let Some(m) = dbg.as_deref_mut() {
            m.insert(format!("swin_block{bi}_norm2"), n2.clone());
        }
        let hidden = dim * 4; // mlp_ratio = 4 in the paper config
        for i in 0..n {
            let mut h = vec![0.0f32; hidden];
            for o in 0..hidden {
                let row = &self.mlp1_w[o * dim..(o + 1) * dim];
                let mut acc = self.mlp1_b[o];
                for (k, &xk) in n2[i * dim..(i + 1) * dim].iter().enumerate() {
                    acc += row[k] * xk;
                }
                h[o] = gelu(acc);
            }
            let o = linear_vec(&h, &self.mlp2_w, &self.mlp2_b);
            for d in 0..dim {
                merged[i * dim + d] += o[d];
            }
        }
        if let Some(m) = dbg.as_deref_mut() {
            m.insert(format!("swin_block{bi}_mlp"), merged.clone());
        }
        seq.copy_from_slice(&merged);
    }
}

/// Cyclic-shift attention mask (Python `build_attn_mask`): −100 where a query
/// and key fall in different windows after the shift, 0 otherwise.
/// Layout `(n_w, ws², ws²)`. Window id of a token = the 3×3 region its
/// (row, col) falls into under the (0, −W), (−W, −s), (−s, None) splits.
fn build_attn_mask(grid: usize, ws: usize, shift: usize) -> Vec<f32> {
    let nw_per_side = grid / ws;
    let n_w = nw_per_side * nw_per_side;
    let l = ws * ws;
    let g = grid as isize;
    let w = ws as isize;
    let s = shift as isize;
    let mut img_mask = vec![0i32; grid * grid];
    for y in 0..grid {
        for x in 0..grid {
            let (yy, xx) = (y as isize, x as isize);
            let h_region = if yy < g - w { 0 } else if yy < g - s { 1 } else { 2 };
            let w_region = if xx < g - w { 0 } else if xx < g - s { 1 } else { 2 };
            img_mask[y * grid + x] = h_region * 3 + w_region;
        }
    }
    let mut mask = vec![0.0f32; n_w * l * l];
    for nw in 0..n_w {
        let wy = nw / nw_per_side;
        let wx = nw % nw_per_side;
        for i in 0..l {
            for j in 0..l {
                let (iy, ix) = (i / ws, i % ws);
                let (jy, jx) = (j / ws, j % ws);
                let mi = img_mask[(wy * ws + iy) * grid + (wx * ws + ix)];
                let mj = img_mask[(wy * ws + jy) * grid + (wx * ws + jx)];
                mask[(nw * l + i) * l + j] = if mi == mj { 0.0 } else { -100.0 };
            }
        }
    }
    mask
}

// ---------------------------------------------------------------------------
// hybrid backbone
// ---------------------------------------------------------------------------

pub struct HybridBackboneNet {
    pub cfg: BackboneConfig,
    cnn: CnnBranch,
    swin: SwinEncoder,
    swin_proj_w: Vec<f32>,
    swin_proj_b: Vec<f32>,
    gate_w: Vec<f32>,
    gate_b: Vec<f32>,
}

impl HybridBackboneNet {
    pub fn new(cfg: &BackboneConfig) -> Self {
        HybridBackboneNet {
            cfg: cfg.clone(),
            cnn: CnnBranch::new(cfg),
            swin: SwinEncoder::new(cfg),
            swin_proj_w: Vec::new(),
            swin_proj_b: Vec::new(),
            gate_w: Vec::new(),
            gate_b: Vec::new(),
        }
    }

    /// Load all tensors from a parsed safetensors file (names = PyTorch
    /// state_dict names with BN folded away by the exporter).
    pub fn from_weights(w: &Weights, cfg: &BackboneConfig) -> Result<Self> {
        let mut net = HybridBackboneNet::new(cfg);
        let get = |name: &str| -> Result<Vec<f32>> { Ok(w.get(name)?.data.clone()) };
        let expect = |name: &str, shape: &[usize]| -> Result<()> {
            let t = w.get(name)?;
            if t.shape != shape {
                bail!("tensor '{name}': shape {:?} != expected {shape:?}", t.shape);
            }
            Ok(())
        };

        // ---- CNN branch ----
        // BN is folded into the conv at export time: the conv `bias` entries
        // carry the folded affine (β − mean·γ/√(var+ε)), and the BN tensors
        // themselves are absent from the file.
        let base = cfg.cnn_base;
        expect("cnn.stem.0.weight", &[base, cfg.num_planes, 7, 7])?;
        net.cnn.stem_w = get("cnn.stem.0.weight")?;
        net.cnn.stem_b = get("cnn.stem.0.bias")?;

        // Python `_stage(cin, cout, 2, stride)`: block 0 = transition,
        // block 1 = identity. Channels: base → base → 2base → 4base → 8base.
        let spec = [
            (base, base, 1usize),
            (base, base * 2, 2usize),
            (base * 2, base * 4, 2usize),
            (base * 4, base * 8, 2usize),
        ];
        for (s, &(cin, cout, stride)) in spec.iter().enumerate() {
            let p = format!("cnn.layer{}", s + 1);
            for b in 0..2 {
                let (bi, bo, bs) = if b == 0 {
                    (cin, cout, stride)
                } else {
                    (cout, cout, 1)
                };
                let pre = format!("{p}.{b}");
                let blk = &mut net.cnn.stages[s][b];
                blk.c_in = bi;
                blk.c_out = bo;
                blk.stride = bs;
                blk.w1 = get(&format!("{pre}.conv1.weight"))?;
                blk.b1 = get(&format!("{pre}.conv1.bias"))?;
                blk.w2 = get(&format!("{pre}.conv2.weight"))?;
                blk.b2 = get(&format!("{pre}.conv2.bias"))?;
                if bs != 1 || bi != bo {
                    blk.dw = Some(get(&format!("{pre}.downsample.0.weight"))?);
                    blk.db = Some(get(&format!("{pre}.downsample.0.bias"))?);
                }
            }
        }
        let fd = cfg.feature_dim;
        expect("cnn.head.1.weight", &[fd, base * 8])?;
        net.cnn.head_w = get("cnn.head.1.weight")?;
        net.cnn.head_b = get("cnn.head.1.bias")?;

        // ---- Swin branch ----
        let dim = cfg.swin_dim;
        expect(
            "swin.patch_embed.weight",
            &[dim, cfg.num_planes, cfg.swin_patch, cfg.swin_patch],
        )?;
        net.swin.patch_w = get("swin.patch_embed.weight")?;
        net.swin.patch_b = get("swin.patch_embed.bias")?;
        for i in 0..cfg.swin_depth {
            let p = format!("swin.blocks.{i}");
            let blk = &mut net.swin.blocks[i];
            expect(&format!("{p}.attn.qkv.weight"), &[3 * dim, dim])?;
            blk.norm1_w = get(&format!("{p}.norm1.weight"))?;
            blk.norm1_b = get(&format!("{p}.norm1.bias"))?;
            blk.attn.qkv_w = get(&format!("{p}.attn.qkv.weight"))?;
            blk.attn.qkv_b = get(&format!("{p}.attn.qkv.bias"))?;
            blk.attn.proj_w = get(&format!("{p}.attn.proj.weight"))?;
            blk.attn.proj_b = get(&format!("{p}.attn.proj.bias"))?;
            expect(
                &format!("{p}.attn.relative_position_bias_table"),
                &[(2 * blk.window - 1) * (2 * blk.window - 1), cfg.swin_heads],
            )?;
            blk.attn.rel_table = get(&format!("{p}.attn.relative_position_bias_table"))?;
            blk.norm2_w = get(&format!("{p}.norm2.weight"))?;
            blk.norm2_b = get(&format!("{p}.norm2.bias"))?;
            expect(&format!("{p}.mlp.0.weight"), &[dim * 4, dim])?;
            blk.mlp1_w = get(&format!("{p}.mlp.0.weight"))?;
            blk.mlp1_b = get(&format!("{p}.mlp.0.bias"))?;
            blk.mlp2_w = get(&format!("{p}.mlp.2.weight"))?;
            blk.mlp2_b = get(&format!("{p}.mlp.2.bias"))?;
        }
        net.swin.norm_w = get("swin.norm.weight")?;
        net.swin.norm_b = get("swin.norm.bias")?;
        expect("swin_proj.weight", &[fd, dim])?;
        net.swin_proj_w = get("swin_proj.weight")?;
        net.swin_proj_b = get("swin_proj.bias")?;

        // ---- gate ----
        expect("gate.0.weight", &[fd, 2 * fd])?;
        net.gate_w = get("gate.0.weight")?;
        net.gate_b = get("gate.0.bias")?;

        Ok(net)
    }

    /// Frozen forward: planes (num_planes × board × board, NCHW) → F_bb
    /// (feature_dim).
    pub fn forward(&mut self, planes: &[f32]) -> Vec<f32> {
        self.forward_stages(planes, None).4
    }

    /// Per-stage intermediates for bridge debugging:
    /// `(f_cnn, swin_pooled, f_swin, gate, out)`. When `dbg` is given, the
    /// stage outputs plus the Swin per-block token snapshots are recorded.
    pub fn forward_stages(
        &mut self,
        planes: &[f32],
        mut dbg: Option<&mut BTreeMap<String, Vec<f32>>>,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let cfg = &self.cfg;
        let n = cfg.num_planes * cfg.board * cfg.board;
        assert_eq!(planes.len(), n, "planes dim mismatch: got {}, want {n}", planes.len());
        let f_cnn = self.cnn.forward(planes);
        let swin_pooled = self.swin.forward(planes, dbg.as_deref_mut());
        let f_swin = linear_vec(&swin_pooled, &self.swin_proj_w, &self.swin_proj_b);

        let mut cat = Vec::with_capacity(2 * cfg.feature_dim);
        cat.extend_from_slice(&f_cnn);
        cat.extend_from_slice(&f_swin);
        let gate: Vec<f32> = linear_vec(&cat, &self.gate_w, &self.gate_b)
            .iter()
            .map(|&v| sigmoid(v))
            .collect();
        let alpha = cfg.alpha;
        let out: Vec<f32> = (0..cfg.feature_dim)
            .map(|d| alpha * gate[d] * f_cnn[d] + (1.0 - alpha) * (1.0 - gate[d]) * f_swin[d])
            .collect();
        if let Some(m) = dbg {
            m.insert("f_cnn".into(), f_cnn.clone());
            m.insert("swin_pooled".into(), swin_pooled.clone());
            m.insert("f_swin".into(), f_swin.clone());
            m.insert("gate".into(), gate.clone());
            m.insert("out".into(), out.clone());
        }
        (f_cnn, swin_pooled, f_swin, gate, out)
    }

    pub fn param_count(&self) -> usize {
        let mut n = self.cnn.stem_w.len() + self.cnn.stem_b.len();
        for stage in &self.cnn.stages {
            for blk in stage {
                n += blk.w1.len() + blk.b1.len() + blk.w2.len() + blk.b2.len();
                if let Some(dw) = &blk.dw {
                    n += dw.len();
                }
                if let Some(db) = &blk.db {
                    n += db.len();
                }
            }
        }
        n += self.cnn.head_w.len() + self.cnn.head_b.len();
        n += self.swin.patch_w.len() + self.swin.patch_b.len();
        for blk in &self.swin.blocks {
            n += blk.norm1_w.len() + blk.norm1_b.len();
            n += blk.attn.qkv_w.len() + blk.attn.qkv_b.len();
            n += blk.attn.proj_w.len() + blk.attn.proj_b.len();
            n += blk.attn.rel_table.len();
            n += blk.norm2_w.len() + blk.norm2_b.len();
            n += blk.mlp1_w.len() + blk.mlp1_b.len();
            n += blk.mlp2_w.len() + blk.mlp2_b.len();
        }
        n += self.swin.norm_w.len() + self.swin.norm_b.len();
        n += self.swin_proj_w.len() + self.swin_proj_b.len();
        n += self.gate_w.len() + self.gate_b.len();
        n
    }
}

/// Verify the backbone bridge: replay every exported golden plane vector
/// through the loaded Rust backbone and compare against the Python reference
/// outputs (tolerance `1e-4·(1+|ref|)`, same contract as
/// [`crate::weights::verify_bridge`]).
pub fn verify_backbone(path: &str) -> Result<bool> {
    let w = Weights::load(path)?;
    let cfg = BackboneConfig::from_metadata(&w);
    let mut net = HybridBackboneNet::from_weights(&w, &cfg)
        .context("loading backbone weights")?;

    let mut idx = 0;
    let mut all_ok = true;
    loop {
        let in_name = format!("golden/backbone_planes_{idx}");
        let out_name = format!("golden/backbone_out_{idx}");
        if !w.tensors.contains_key(&in_name) {
            break;
        }
        let planes = w.get(&in_name)?.data.clone();
        let mut dbg: BTreeMap<String, Vec<f32>> = BTreeMap::new();
        let stages = net.forward_stages(&planes, Some(&mut dbg));
        let out = &stages.4;
        // per-stage drift diagnosis for every debug vector the exporter
        // embedded (golden/dbg_{tag}_{idx}); tags without a reference are
        // skipped (e.g. CNN internals when only the Swin side is suspect).
        for (tag, got) in &dbg {
            let name = format!("golden/dbg_{tag}_{idx}");
            if let Ok(exp) = w.get(&name) {
                let max_abs: f32 = got
                    .iter()
                    .zip(exp.data.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                println!("    stage {tag}: max|Δ| = {max_abs:.3e}");
            }
        }
        let exp = w.get(&out_name)?;
        if out.len() != exp.data.len() {
            bail!(
                "golden vector {idx}: output length {} != golden length {}",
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
            "  backbone golden[{idx}]: {} outputs, max|Δ| = {max_abs:.3e} -> {}",
            out.len(),
            if ok { "PASS" } else { "FAIL" }
        );
        all_ok &= ok;
        idx += 1;
    }
    if idx == 0 {
        bail!("no golden/backbone_planes_* vectors found in {path}");
    }
    println!(
        "{}",
        if all_ok {
            "✓ backbone bridge verified (tolerance 1e-4·(1+|ref|))"
        } else {
            "✗ backbone bridge FAILED"
        }
    );
    Ok(all_ok)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::weights::encode;

    #[test]
    fn gelu_matches_reference() {
        // PyTorch exact GELU (erf-based) spot values: gelu(x) = x·Φ(x).
        assert!(gelu(0.0).abs() < 1e-6);
        assert!((gelu(1.0) - 0.841_345).abs() < 1e-4);
        assert!((gelu(-1.0) + 0.158_655).abs() < 1e-4);
        assert!((gelu(3.0) - 2.995_950).abs() < 1e-4);
        // monotone non-decreasing for x ≥ 0 (GELU dips to ≈ −0.17 near
        // x ≈ −0.75, so no global-monotonicity claim)
        let mut prev = f32::NEG_INFINITY;
        for i in 0..=200 {
            let y = gelu(i as f32 * 0.05);
            assert!(y >= prev - 1e-6, "GELU not monotone for x ≥ 0");
            prev = y;
        }
        // the negative dip must exist and stay bounded
        assert!(gelu(-0.75) < -0.1, "GELU should dip negative near -0.75");
        assert!(gelu(-0.75) > -0.2);
    }

    #[test]
    fn conv2d_small_exact() {
        // 1 channel, 3×3 input, 2×2 kernel stride 2, no padding → exactly
        // one window: (3 − 2)/2 + 1 = 1 output element.
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let w = [1.0, 0.0, 0.0, 1.0]; // picks top-left + bottom-right
        let out = conv2d(&x, 1, 3, 3, &w, None, 2, 2, 2, 0);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0], 1.0 + 5.0);
    }

    #[test]
    fn attn_mask_shift_boundaries() {
        // grid 10, window 5, shift 2 → 2×2 windows. Region splits (Python
        // build_attn_mask): rows/cols 0-4 → region 0, 5-7 → region 1, 8-9 →
        // region 2. Window (0,0) covers rows/cols 0-4 → entirely region 0,
        // so nothing is masked there. Window (0,1) (nw = 1) spans cols 5-9
        // and mixes regions 1 and 2.
        let m = build_attn_mask(10, 5, 2);
        assert_eq!(m.len(), 4 * 25 * 25);
        for nw in 0..4 {
            for i in 0..25 {
                assert_eq!(m[(nw * 25 + i) * 25 + i], 0.0, "self-attention must stay open");
            }
        }
        // window (0,0): all 625 entries open (single region)
        for e in &m[0..625] {
            assert_eq!(*e, 0.0);
        }
        // window nw=1: query token (0,5) [region 1] vs key (3,8) [region 2]
        // → masked; vs key (3,7) [region 1] → open.
        assert_eq!(m[(1 * 25 + 0) * 25 + 18], -100.0);
        assert_eq!(m[(1 * 25 + 0) * 25 + 17], 0.0);
    }

    /// Deterministic fake weights → encode → load → forward round-trip on a
    /// tiny config; verifies shape contracts and output finiteness.
    #[test]
    fn smoke_roundtrip_forward() {
        let cfg = BackboneConfig {
            num_planes: 4,
            board: 19,
            feature_dim: 16,
            alpha: 0.3,
            cnn_base: 4,
            swin_dim: 8,
            swin_depth: 2,
            swin_heads: 2,
            swin_window: 5,
            swin_patch: 2,
        };
        let mut rng = Rng::new(5);
        let mut tensors = BTreeMap::new();
        let mut put = |name: &str,
                       shape: Vec<usize>,
                       tensors: &mut BTreeMap<String, Tensor>| {
            let n: usize = shape.iter().product();
            let data = (0..n).map(|_| rng.range_f32(-0.2, 0.2)).collect();
            tensors.insert(name.to_string(), Tensor { dtype: "F32".into(), shape, data });
        };
        let b = cfg.cnn_base;
        put("cnn.stem.0.weight", vec![b, cfg.num_planes, 7, 7], &mut tensors);
        put("cnn.stem.0.bias", vec![b], &mut tensors);
        let spec = [(b, b, 1usize), (b, b * 2, 2usize), (b * 2, b * 4, 2usize), (b * 4, b * 8, 2usize)];
        for (s, &(cin, cout, stride)) in spec.iter().enumerate() {
            let p = format!("cnn.layer{}", s + 1);
            for bi in 0..2 {
                let (bs, bo, has_ds) = if bi == 0 {
                    (cin, cout, stride != 1 || cin != cout)
                } else {
                    (cout, cout, false)
                };
                let pre = format!("{p}.{bi}");
                put(&format!("{pre}.conv1.weight"), vec![bo, bs, 3, 3], &mut tensors);
                put(&format!("{pre}.conv1.bias"), vec![bo], &mut tensors);
                put(&format!("{pre}.conv2.weight"), vec![bo, bo, 3, 3], &mut tensors);
                put(&format!("{pre}.conv2.bias"), vec![bo], &mut tensors);
                if has_ds {
                    put(&format!("{pre}.downsample.0.weight"), vec![bo, bs, 1, 1], &mut tensors);
                    put(&format!("{pre}.downsample.0.bias"), vec![bo], &mut tensors);
                }
            }
        }
        put("cnn.head.1.weight", vec![cfg.feature_dim, b * 8], &mut tensors);
        put("cnn.head.1.bias", vec![cfg.feature_dim], &mut tensors);
        put(
            "swin.patch_embed.weight",
            vec![cfg.swin_dim, cfg.num_planes, cfg.swin_patch, cfg.swin_patch],
            &mut tensors,
        );
        put("swin.patch_embed.bias", vec![cfg.swin_dim], &mut tensors);
        for i in 0..cfg.swin_depth {
            let p = format!("swin.blocks.{i}");
            put(&format!("{p}.norm1.weight"), vec![cfg.swin_dim], &mut tensors);
            put(&format!("{p}.norm1.bias"), vec![cfg.swin_dim], &mut tensors);
            put(&format!("{p}.attn.qkv.weight"), vec![3 * cfg.swin_dim, cfg.swin_dim], &mut tensors);
            put(&format!("{p}.attn.qkv.bias"), vec![3 * cfg.swin_dim], &mut tensors);
            put(&format!("{p}.attn.proj.weight"), vec![cfg.swin_dim, cfg.swin_dim], &mut tensors);
            put(&format!("{p}.attn.proj.bias"), vec![cfg.swin_dim], &mut tensors);
            put(
                &format!("{p}.attn.relative_position_bias_table"),
                vec![(2 * cfg.swin_window - 1).pow(2) as usize, cfg.swin_heads],
                &mut tensors,
            );
            put(&format!("{p}.norm2.weight"), vec![cfg.swin_dim], &mut tensors);
            put(&format!("{p}.norm2.bias"), vec![cfg.swin_dim], &mut tensors);
            put(&format!("{p}.mlp.0.weight"), vec![cfg.swin_dim * 4, cfg.swin_dim], &mut tensors);
            put(&format!("{p}.mlp.0.bias"), vec![cfg.swin_dim * 4], &mut tensors);
            put(&format!("{p}.mlp.2.weight"), vec![cfg.swin_dim, cfg.swin_dim * 4], &mut tensors);
            put(&format!("{p}.mlp.2.bias"), vec![cfg.swin_dim], &mut tensors);
        }
        put("swin.norm.weight", vec![cfg.swin_dim], &mut tensors);
        put("swin.norm.bias", vec![cfg.swin_dim], &mut tensors);
        put("swin_proj.weight", vec![cfg.feature_dim, cfg.swin_dim], &mut tensors);
        put("swin_proj.bias", vec![cfg.feature_dim], &mut tensors);
        put("gate.0.weight", vec![cfg.feature_dim, 2 * cfg.feature_dim], &mut tensors);
        put("gate.0.bias", vec![cfg.feature_dim], &mut tensors);

        let mut metadata = BTreeMap::new();
        metadata.insert("format".into(), "pt".into());
        let bytes = encode(&tensors, &metadata);
        let w = Weights::from_bytes(&bytes).unwrap();
        let mut net = HybridBackboneNet::from_weights(&w, &cfg).unwrap();

        let planes: Vec<f32> = (0..cfg.num_planes * 19 * 19)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let out = net.forward(&planes);
        assert_eq!(out.len(), cfg.feature_dim);
        assert!(out.iter().all(|v| v.is_finite()), "backbone output must be finite");
    }
}