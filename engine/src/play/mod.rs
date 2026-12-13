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

//! The play network: the DECOUPLED inference stack in one artifact (schema
//! `decoupled-v2`, paper §3.4/§4.3).
//!
//! Rust counterpart of the Python decoupled modules
//! (`trainer/stargo/models/model.py`), loading the unified safetensors file
//! produced by `trainer/export_inference.py --joint <warmup> --modules <decoupled>`:
//!
//! ```text
//! planes (22 × 361)                tree state (128; zero-filled in direct play)
//!   → HybridBackboneNet (CNN+Swin,     │
//!     BN folded at export)  → f_bb     │
//!   → TitansNet (residual GELU MLP)    │
//!     → f_final (512)                  │
//!   → f_θ   SearchPolicy  [f_final ⊕ tree]        (640 → 256×3 → 362) priority logits
//!   → g_φ   LookaheadValue [f_final]              (512 → 256×2 → 1)   value scalar
//!   → d_ψ   DecisionNet   [f_final ⊕ tree ⊕ agg]  (644 → 256×2 → 362) final-action logits
//! ```
//!
//! `agg` = the four detached search aggregates d_ψ consumes
//! (`search_aggregates`: [v_gφ, max π_θ, H(π_θ), top1−top2 gap]) — identical
//! formula to the Python `search_aggregates`.
//!
//! The style encoder + opponent proxy (paper §3.4.1 look-ahead pre-training)
//! are exported in the file but NOT loaded here: the direct-play path does
//! not consume them; they serve the runtime look-ahead integration (MCTS +
//! Rule-Engine rollouts), which is future work.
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
use crate::weights::Weights;

/// Number of global features in the V7 input (KataGo). The decoupled module
/// I/O does NOT consume globals (the paper's module specs have no
/// global-features channel); the export keeps them in the golden vectors for
/// fidelity and the future look-ahead integration.
pub const GLOBAL_DIM: usize = 19;

/// Load an N-layer MLP stored as `{prefix}.{2i}.weight|bias` — the
/// `nn.Sequential(Linear, ReLU, Linear, ReLU, ..., Linear)` layout PyTorch
/// gives the decoupled modules' `self.net`.
pub fn load_mlp(w: &Weights, prefix: &str, n_layers: usize) -> Result<Mlp> {
    let mut layers = Vec::with_capacity(n_layers);
    for i in 0..n_layers {
        let lw = w.get(&format!("{prefix}.{}.weight", 2 * i))
            .with_context(|| format!("{prefix}: layer {i} weight"))?;
        let lb = w.get(&format!("{prefix}.{}.bias", 2 * i))
            .with_context(|| format!("{prefix}: layer {i} bias"))?;
        if lw.shape.len() != 2 {
            bail!("{prefix}: layer {i} weight: expected 2-D, got {:?} shape", lw.shape);
        }
        let (o, in_dim) = (lw.shape[0], lw.shape[1]);
        if lb.data.len() != o {
            bail!("{prefix}: layer {i}: bias length {} != weight rows {o}", lb.data.len());
        }
        if lw.data.len() != o * in_dim {
            bail!("{prefix}: layer {i}: weight element count mismatch");
        }
        layers.push(Linear::from_weights(in_dim, o, lw.data.clone(), lb.data.clone()));
    }
    Ok(Mlp::from_layers(layers))
}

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

/// The d_ψ search aggregates (paper §3.4 decision step input): detached
/// summaries of the f_θ / g_φ outputs — `[v_gφ, max π_θ, H(π_θ), top1−top2]`.
/// Identical formula to the Python `search_aggregates`.
pub fn search_aggregates(probs: &[f32], g_phi_value: f32) -> Vec<f32> {
    let mut t1 = f32::NEG_INFINITY;
    let mut t2 = f32::NEG_INFINITY;
    for &p in probs {
        if p > t1 {
            t2 = t1;
            t1 = p;
        } else if p > t2 {
            t2 = p;
        }
    }
    let entropy: f32 = probs.iter().map(|&p| -p * (p + 1e-12).ln()).sum();
    vec![g_phi_value, t1, entropy, t1 - t2]
}

/// The decoupled stack outputs for one position.
pub struct PlayOutput {
    /// f_θ search-priority logits over the 362 moves (raw; index 361 = pass).
    pub f_theta: Vec<f32>,
    /// g_φ value scalar (side-to-move perspective; raw head output — clamp
    /// for display).
    pub g_phi: f32,
    /// d_ψ final-action logits over the 362 moves (raw).
    pub d_psi: Vec<f32>,
}

impl PlayOutput {
    /// Softmax a logit vector restricted to candidate moves; returns
    /// `(move, probability)` pairs sorted by probability descending.
    pub fn top(logits: &[f32], candidates: &[usize], k: usize) -> Vec<(usize, f32)> {
        let p = softmax(logits);
        let mut pairs: Vec<(usize, f32)> = candidates.iter().map(|&m| (m, p[m])).collect();
        pairs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        pairs.truncate(k);
        pairs
    }
}

/// The full decoupled inference network loaded from one unified safetensors
/// file (schema `decoupled-v2`).
pub struct PlayNet {
    pub cfg: BackboneConfig,
    pub backbone: HybridBackboneNet,
    pub titans: TitansNet,
    /// f_θ: `[feature_dim + tree_state_dim] → hidden×3 → MOVES`.
    pub f_theta: Mlp,
    /// g_φ value: `[feature_dim] → hidden×2 → 1`.
    pub g_phi: Mlp,
    /// d_ψ: `[feature_dim + tree_state_dim + agg_dim] → hidden×2 → MOVES`.
    pub d_psi: Mlp,
    pub tree_state_dim: usize,
    pub agg_dim: usize,
}

impl PlayNet {
    pub fn from_weights(w: &Weights) -> Result<Self> {
        let schema = w.metadata.get("schema").map(|s| s.as_str()).unwrap_or("");
        if schema != "decoupled-v2" {
            bail!(
                "unexpected export schema '{schema}' — this engine expects 'decoupled-v2' \
                 (re-run trainer/export_inference.py --joint ... --modules ...)"
            );
        }
        let cfg = BackboneConfig::from_metadata(w);
        let backbone = HybridBackboneNet::from_weights(w, &cfg)?;
        let titans = TitansNet::from_weights(w)?;

        let tree_state_dim = w
            .metadata
            .get("tree_state_dim")
            .and_then(|v| v.parse().ok())
            .unwrap_or(128);
        let f_theta_hidden = w
            .metadata
            .get("f_theta_hidden")
            .and_then(|v| v.parse().ok())
            .unwrap_or(256);
        let g_phi_hidden = w
            .metadata
            .get("g_phi_hidden")
            .and_then(|v| v.parse().ok())
            .unwrap_or(256);
        let d_psi_hidden = w
            .metadata
            .get("d_psi_hidden")
            .and_then(|v| v.parse().ok())
            .unwrap_or(256);
        let agg_dim = 4usize; // [v_gφ, max π_θ, H(π_θ), top1−top2] — fixed by search_aggregates

        let f_theta = load_mlp(w, "f_theta.net", 4).context("f_theta")?;
        let g_phi = load_mlp(w, "g_phi.net", 3).context("g_phi")?;
        let d_psi = load_mlp(w, "d_psi.net", 3).context("d_psi")?;

        // Contract checks (paper §3.4 dims): f_θ 640→256×3→362 with 4 linear
        // layers; g_φ 512→1; d_ψ (512+128+4)→362.
        let check = |name: &str, net: &Mlp, n_layers: usize, in_dim: usize, hidden: usize, out_dim: usize| -> Result<()> {
            if net.layers.len() != n_layers {
                bail!("{name}: {} linear layers != paper contract {n_layers}", net.layers.len());
            }
            if net.layers[0].in_dim != in_dim {
                bail!("{name}: input dim {} != contract {in_dim}", net.layers[0].in_dim);
            }
            for l in &net.layers[1..net.layers.len() - 1] {
                if l.out_dim != hidden {
                    bail!("{name}: hidden width {} != contract {hidden}", l.out_dim);
                }
            }
            let last = net.layers.last().unwrap();
            if last.out_dim != out_dim {
                bail!("{name}: output dim {} != contract {out_dim}", last.out_dim);
            }
            for a in net.layers.windows(2) {
                if a[0].out_dim != a[1].in_dim {
                    bail!("{name}: layer dim mismatch {}→{}", a[0].out_dim, a[1].in_dim);
                }
            }
            Ok(())
        };
        check(
            "f_theta",
            &f_theta,
            4,
            cfg.feature_dim + tree_state_dim,
            f_theta_hidden,
            MOVES,
        )?;
        check("g_phi", &g_phi, 3, cfg.feature_dim, g_phi_hidden, 1)?;
        check(
            "d_psi",
            &d_psi,
            3,
            cfg.feature_dim + tree_state_dim + agg_dim,
            d_psi_hidden,
            MOVES,
        )?;

        Ok(PlayNet {
            cfg,
            backbone,
            titans,
            f_theta,
            g_phi,
            d_psi,
            tree_state_dim,
            agg_dim,
        })
    }

    /// One forward pass: `(planes, tree_state)` → the three module outputs.
    pub fn forward(&mut self, planes: &[f32], tree_state: &[f32]) -> Result<PlayOutput> {
        if tree_state.len() != self.tree_state_dim {
            bail!("tree state dim {} != expected {}", tree_state.len(), self.tree_state_dim);
        }
        let f_bb = self.backbone.forward(planes);
        let f_final = self.titans.forward(&f_bb);

        let mut f_in = Vec::with_capacity(f_final.len() + tree_state.len());
        f_in.extend_from_slice(&f_final);
        f_in.extend_from_slice(tree_state);
        let f_theta = self.f_theta.forward(&f_in);

        let g_phi = self.g_phi.forward(&f_final)[0];

        let probs = softmax(&f_theta);
        let agg = search_aggregates(&probs, g_phi);
        let mut d_in = Vec::with_capacity(f_final.len() + tree_state.len() + agg.len());
        d_in.extend_from_slice(&f_final);
        d_in.extend_from_slice(tree_state);
        d_in.extend_from_slice(&agg);
        let d_psi = self.d_psi.forward(&d_in);

        Ok(PlayOutput { f_theta, g_phi, d_psi })
    }

    /// Intermediate `f_final` (Titans output) — for bridge debugging.
    pub fn trunk_feature(&mut self, planes: &[f32]) -> Vec<f32> {
        let f_bb = self.backbone.forward(planes);
        self.titans.forward(&f_bb)
    }

    pub fn param_count(&self) -> usize {
        self.backbone.param_count()
            + self.titans.param_count()
            + self.f_theta.param_count()
            + self.g_phi.param_count()
            + self.d_psi.param_count()
    }
}

/// `--verify-inference` replay (schema `decoupled-v2`): for every golden
/// `(planes, tree)` pair in the export file, run the loaded [`PlayNet`] and
/// compare `f_final`, the f_θ / g_φ / d_ψ outputs against the Python
/// reference. Pass criterion: `|rust − ref| ≤ 1e-4 · (1 + |ref|)` per
/// element — the same contract as the head and backbone bridges.
pub fn verify_inference(path: &str) -> Result<bool> {
    let w = Weights::load(path)?;
    let mut net = PlayNet::from_weights(&w)?;
    println!(
        "=== inference bridge verification (decoupled-v2) ===\nfile: {path}\nnetwork: {} params (backbone {} + titans {} + f_θ {} + g_φ {} + d_ψ {})",
        net.param_count(),
        net.backbone.param_count(),
        net.titans.param_count(),
        net.f_theta.param_count(),
        net.g_phi.param_count(),
        net.d_psi.param_count()
    );

    let mut all_ok = true;
    let mut i = 0;
    loop {
        let Ok(planes_t) = w.get(&format!("golden/planes_{i}")) else { break };
        let planes = planes_t.data.clone();
        let tree = w.get(&format!("golden/tree_{i}"))?.data.clone();

        let out = net.forward(&planes, &tree)?;
        let f_final = net.trunk_feature(&planes);

        println!("  golden[{i}]:");
        // Intermediates (diagnostic — they localise a mismatch to a stage).
        for (name, got, want_t) in [
            ("f_final", &f_final[..], w.get(&format!("golden/f_final_{i}"))?.data.as_slice()),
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
        // Module outputs — the contract.
        for (name, got, want_t) in [
            ("f_theta_logits", &out.f_theta[..], w.get(&format!("golden/f_theta_logits_{i}"))?.data.as_slice()),
            ("g_phi_value", &[out.g_phi][..], w.get(&format!("golden/g_phi_value_{i}"))?.data.as_slice()),
            ("d_psi_logits", &out.d_psi[..], w.get(&format!("golden/d_psi_logits_{i}"))?.data.as_slice()),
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Regression guard for the d_ψ aggregate formula: the 4th feature is the
    /// top-2 PROBABILITY gap (an earlier Python version accidentally used the
    /// topk INDICES gap — `topk()` returns (values, indices)). Rust and Python
    /// must agree element-wise or the bridge verification fails.
    #[test]
    fn search_aggregates_top2_is_value_gap() {
        let probs = vec![0.5f32, 0.25, 0.125, 0.125];
        let agg = search_aggregates(&probs, 0.75);
        assert_eq!(agg.len(), 4);
        assert_eq!(agg[0], 0.75, "v_gphi passes through");
        assert!((agg[1] - 0.5).abs() < 1e-6, "max prob");
        let expect_h = -(0.5f32 * 0.5f32.ln() + 0.25 * 0.25f32.ln() + 2.0 * 0.125 * 0.125f32.ln());
        assert!((agg[2] - expect_h).abs() < 1e-5, "entropy");
        assert!((agg[3] - 0.25).abs() < 1e-6, "top1-top2 VALUE gap (not indices)");
    }

    /// The aggregate input width is part of the d_ψ contract (644 = 512+128+4).
    #[test]
    fn agg_dim_matches_contract() {
        assert_eq!(search_aggregates(&vec![0.25; 362], 0.0).len(), 4);
    }
}