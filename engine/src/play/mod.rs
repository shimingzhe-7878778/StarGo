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

//! The play network: the complete trained supervised core in one artifact.
//!
//! Rust counterpart of Python `STARGO.trunk` + heads
//! (`trainer/stargo/models/model.py`), loading the unified safetensors file
//! produced by `trainer/export_inference.py`:
//!
//! ```text
//! planes (22 × 361)                 globals (19, go::globals)
//!   → HybridBackboneNet (CNN+Swin,     │
//!     BN folded at export)  → f_bb      │
//!   → TitansNet (residual GELU MLP)    │
//!     → f_final (512)                   │
//!   → trunk = [f_final ⊕ globals] (531) ←┘
//!   → policy_head → 362 logits (index 361 = pass)
//!   → value_head  → scalar (side-to-move perspective, trained toward [-1,1])
//!   → score_head  → 842 logits
//! ```
//!
//! This is the *inference-time* model — the training-side prototype modules
//! (`modules/`: Titans/LoRA stubs, router, meta-controller) are deliberately
//! not part of this path; playing the exported model means reproducing
//! exactly what Python trained and validated.

pub mod gtp;

use anyhow::{bail, Context, Result};

use crate::backbone::{gelu, BackboneConfig, HybridBackboneNet};
use crate::go::board::MOVES;
use crate::nn::{softmax, Linear, Mlp};
use crate::weights::{load_head, Weights};

/// Number of global features the heads consume alongside `f_final`
/// (KataGo V7; overridable via the export metadata `global_dim`).
pub const GLOBAL_DIM: usize = 19;

/// Python `TitansMemory.net`: `Linear → GELU → Linear → GELU → Linear`,
/// applied residually (`forward(x) = x + net(x)`).
pub struct TitansNet {
    l0: Linear,
    l1: Linear,
    l2: Linear,
}

impl TitansNet {
    fn from_weights(w: &Weights) -> Result<Self> {
        let get = |name: &str| -> Result<(usize, usize, Vec<f32>, Vec<f32>)> {
            let t = w.get(name)?;
            if t.shape.len() != 2 {
                bail!("tensor '{name}': expected 2-D weight");
            }
            let b = w.get(&name.replace(".weight", ".bias"))?;
            if b.data.len() != t.shape[0] {
                bail!("tensor '{name}': bias length {} != weight rows {}", b.data.len(), t.shape[0]);
            }
            Ok((t.shape[1], t.shape[0], t.data.clone(), b.data.clone()))
        };
        let (i0, o0, w0, b0) = get("titans.net.0.weight")?;
        let (i1, o1, w1, b1) = get("titans.net.2.weight")?;
        let (i2, o2, w2, b2) = get("titans.net.4.weight")?;
        if !(i1 == o0 && i2 == o1 && o0 == o2) {
            bail!("titans dim mismatch: {i0}->{o0}->{i1}->{o1}->{i2}->{o2}");
        }
        Ok(TitansNet {
            l0: Linear::from_weights(i0, o0, w0, b0),
            l1: Linear::from_weights(i1, o1, w1, b1),
            l2: Linear::from_weights(i2, o2, w2, b2),
        })
    }

    /// `x + net(x)` with GELU between the linears (no activation on the last).
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut v = self.l0.forward(x);
        for e in v.iter_mut() {
            *e = gelu(*e);
        }
        let mut v2 = self.l1.forward(&v);
        for e in v2.iter_mut() {
            *e = gelu(*e);
        }
        let out = self.l2.forward(&v2);
        out.iter().zip(x).map(|(&a, &b)| a + b).collect()
    }

    pub fn param_count(&self) -> usize {
        self.l0.param_count() + self.l1.param_count() + self.l2.param_count()
    }
}

/// The three head outputs for one position.
pub struct PlayOutput {
    /// 362 policy logits (index 361 = pass), raw (unnormalized).
    pub policy: Vec<f32>,
    /// Value scalar from the side-to-move's perspective (trained toward
    /// [-1, 1]; the raw head output is *not* tanh'd — clamp for display).
    pub value: f32,
    /// 842 score-distribution logits (raw; semantic decoding is future work).
    pub score: Vec<f32>,
}

impl PlayOutput {
    /// Softmax over the policy logits restricted to candidate moves; returns
    /// `(move, probability)` pairs sorted by probability descending.
    pub fn policy_top(&self, candidates: &[usize], k: usize) -> Vec<(usize, f32)> {
        let p = softmax(&self.policy);
        let mut pairs: Vec<(usize, f32)> = candidates.iter().map(|&m| (m, p[m])).collect();
        pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        pairs.truncate(k);
        pairs
    }
}

/// The full inference network loaded from one unified safetensors file.
pub struct PlayNet {
    pub cfg: BackboneConfig,
    /// `feature_dim + global_dim` — the heads' input width.
    pub trunk_dim: usize,
    pub backbone: HybridBackboneNet,
    pub titans: TitansNet,
    pub policy_head: Mlp,
    pub value_head: Mlp,
    pub score_head: Mlp,
}

impl PlayNet {
    pub fn from_weights(w: &Weights) -> Result<Self> {
        let cfg = BackboneConfig::from_metadata(w);
        let backbone = HybridBackboneNet::from_weights(w, &cfg)?;
        let titans = TitansNet::from_weights(w)?;

        let global_dim = w
            .metadata
            .get("global_dim")
            .and_then(|v| v.parse().ok())
            .unwrap_or(GLOBAL_DIM);
        let trunk_dim = cfg.feature_dim + global_dim;

        let policy_head = load_head(w, "policy_head").context("policy_head")?;
        let value_head = load_head(w, "value_head").context("value_head")?;
        let score_head = load_head(w, "score_head").context("score_head")?;

        // Contract checks: the heads must consume the trunk and produce the
        // data's move/score axes.
        let check = |name: &str, net: &Mlp, in_dim: usize, out_dim: usize| -> Result<()> {
            let first = &net.layers[0];
            let last = net.layers.last().unwrap();
            if first.in_dim != in_dim || last.out_dim != out_dim {
                bail!(
                    "{name}: dims {}→{}…→{} != contract {in_dim}→…→{out_dim}",
                    first.in_dim,
                    last.out_dim,
                    first.in_dim
                );
            }
            Ok(())
        };
        check("policy_head", &policy_head, trunk_dim, MOVES)?;
        check("value_head", &value_head, trunk_dim, 1)?;
        check("score_head", &score_head, trunk_dim, 842)?;

        Ok(PlayNet {
            cfg,
            trunk_dim,
            backbone,
            titans,
            policy_head,
            value_head,
            score_head,
        })
    }

    /// One forward pass: `(planes, globals)` → the three head outputs.
    pub fn forward(&mut self, planes: &[f32], globals: &[f32]) -> Result<PlayOutput> {
        if globals.len() != self.trunk_dim - self.cfg.feature_dim {
            bail!(
                "globals dim {} != expected {}",
                globals.len(),
                self.trunk_dim - self.cfg.feature_dim
            );
        }
        let f_bb = self.backbone.forward(planes);
        let f_final = self.titans.forward(&f_bb);
        let mut trunk = Vec::with_capacity(self.trunk_dim);
        trunk.extend_from_slice(&f_final);
        trunk.extend_from_slice(globals);
        Ok(PlayOutput {
            policy: self.policy_head.forward(&trunk),
            value: self.value_head.forward(&trunk)[0],
            score: self.score_head.forward(&trunk),
        })
    }

    /// Intermediate `f_final` (Titans output) — for bridge debugging.
    pub fn trunk_feature(&mut self, planes: &[f32]) -> Vec<f32> {
        let f_bb = self.backbone.forward(planes);
        self.titans.forward(&f_bb)
    }

    pub fn param_count(&self) -> usize {
        self.backbone.param_count()
            + self.titans.param_count()
            + self.policy_head.param_count()
            + self.value_head.param_count()
            + self.score_head.param_count()
    }
}

/// `--verify-inference` replay: for every golden `(planes, globals)` pair in
/// the export file, run the loaded [`PlayNet`] and compare all head outputs
/// (plus the `f_final`/`trunk` intermediates when present) against the Python
/// reference. Pass criterion: `|rust − ref| ≤ 1e-4 · (1 + |ref|)` per element
/// — the same contract as the head and backbone bridges.
pub fn verify_inference(path: &str) -> Result<bool> {
    let w = Weights::load(path)?;
    let mut net = PlayNet::from_weights(&w)?;
    println!(
        "=== inference bridge verification ===\nfile: {path}\nnetwork: {} params (backbone {} + titans {} + heads {})",
        net.param_count(),
        net.backbone.param_count(),
        net.titans.param_count(),
        net.policy_head.param_count() + net.value_head.param_count() + net.score_head.param_count()
    );

    let mut all_ok = true;
    let mut i = 0;
    loop {
        let Ok(planes_t) = w.get(&format!("golden/planes_{i}")) else { break };
        let globals_t = w.get(&format!("golden/globals_{i}"))?;
        let planes = planes_t.data.clone();
        let globals = globals_t.data.clone();

        let out = net.forward(&planes, &globals)?;
        let f_final = net.trunk_feature(&planes);

        println!("  golden[{i}]:");
        // Intermediates (diagnostic — they localise a mismatch to a stage).
        for (name, got, want_t) in [
            ("f_final", &f_final[..], w.get(&format!("golden/f_final_{i}"))?.data.as_slice()),
            ("trunk", &[f_final.clone(), globals.clone()].concat()[..], w.get(&format!("golden/trunk_{i}"))?.data.as_slice()),
        ] {
            if got.len() != want_t.len() {
                println!("    {name}: length {} != golden {} — SKIP", got.len(), want_t.len());
                continue;
            }
            let max_abs = stage_max_abs(got, want_t);
            let ok = stage_ok(got, want_t);
            println!("    {name}: {} dims, max|Δ| = {max_abs:.3e} -> {}", got.len(), if ok { "PASS" } else { "FAIL" });
            all_ok &= ok;
        }
        // Head outputs — the contract.
        for (name, got, want_t) in [
            ("policy_logits", &out.policy[..], w.get(&format!("golden/policy_logits_{i}"))?.data.as_slice()),
            ("value", &[out.value][..], w.get(&format!("golden/value_{i}"))?.data.as_slice()),
            ("score_logits", &out.score[..], w.get(&format!("golden/score_logits_{i}"))?.data.as_slice()),
        ] {
            if got.len() != want_t.len() {
                bail!("{name}: output length {} != golden {}", got.len(), want_t.len());
            }
            let max_abs = stage_max_abs(got, want_t);
            let ok = stage_ok(got, want_t);
            println!("    {name}: {} outputs, max|Δ| = {max_abs:.3e} -> {}", got.len(), if ok { "PASS" } else { "FAIL" });
            all_ok &= ok;
        }
        i += 1;
    }
    if i == 0 {
        bail!("no golden/planes_* vectors found in {path}");
    }
    println!(
        "{}",
        if all_ok {
            format!("✓ inference bridge verified over {i} golden vector(s) (tolerance 1e-4·(1+|ref|))")
        } else {
            "✗ inference bridge FAILED".to_string()
        }
    );
    Ok(all_ok)
}

fn stage_max_abs(got: &[f32], want: &[f32]) -> f32 {
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn stage_ok(got: &[f32], want: &[f32]) -> bool {
    got.iter()
        .zip(want)
        .all(|(a, b)| (a - b).abs() <= 1e-4 * (1.0 + b.abs()))
}