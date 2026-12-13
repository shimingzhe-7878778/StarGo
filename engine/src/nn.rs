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

//! Tiny neural primitives for the prototype.
//!
//! The full architecture uses a CNN + Swin Transformer backbone and deep expert
//! networks; here each is reduced to a small linear / MLP stub. The core EI
//! networks (f_θ, g_φ, d_ψ, router) perform **real hand-written backprop and
//! SGD updates** (`Mlp::forward_train` / `backward_train` / `apply_update`), so
//! their losses genuinely decrease over rounds. Auxiliary modules (Titans,
//! LoRA, rule experts, meta-controller) keep placeholder steps.

use crate::rng::Rng;

/// A single fully-connected layer, row-major `[out_dim][in_dim]`.
#[derive(Debug, Clone)]
pub struct Linear {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl Linear {
    /// Random initialisation (small uniform) from `rng`.
    pub fn new(in_dim: usize, out_dim: usize, rng: &mut Rng) -> Self {
        let scale = (1.0 / in_dim.max(1) as f32).sqrt();
        let w = (0..out_dim * in_dim).map(|_| rng.range_f32(-scale, scale)).collect();
        let b = vec![0.0f32; out_dim];
        Linear {
            in_dim,
            out_dim,
            w,
            b,
        }
    }

    /// He-uniform initialisation for deep stacks: the generic `new` uses a
    /// 1/sqrt(in_dim) scale that explodes through wide hidden layers (a
    /// 3→256→256→256→4 net reached |output| ≈ 5800, saturating every
    /// downstream softmax). The 1/sqrt(fan_in)·sqrt(2) ReLU-aware scale keeps
    /// activations O(1) at any depth.
    pub fn new_he(in_dim: usize, out_dim: usize, rng: &mut Rng) -> Self {
        let scale = (2.0 / in_dim.max(1) as f32).sqrt();
        let w = (0..out_dim * in_dim).map(|_| rng.range_f32(-scale, scale)).collect();
        let b = vec![0.0f32; out_dim];
        Linear {
            in_dim,
            out_dim,
            w,
            b,
        }
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.in_dim, "Linear dim mismatch");
        (0..self.out_dim)
            .map(|o| {
                let mut acc = self.b[o];
                let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
                for (k, &xk) in x.iter().enumerate() {
                    acc += row[k] * xk;
                }
                acc
            })
            .collect()
    }

    pub fn param_count(&self) -> usize {
        self.w.len() + self.b.len()
    }

    /// Build from existing row-major `[out_dim][in_dim]` weights, e.g. loaded
    /// from a PyTorch checkpoint via the weight bridge.
    pub fn from_weights(in_dim: usize, out_dim: usize, w: Vec<f32>, b: Vec<f32>) -> Self {
        Linear { in_dim, out_dim, w, b }
    }
}

/// A small MLP: ReLU between hidden layers, linear output.
#[derive(Debug, Clone)]
pub struct Mlp {
    pub layers: Vec<Linear>,
    /// Cached per-layer input activations from the last `forward_train`.
    acts: Vec<Vec<f32>>,
    /// Accumulated gradients (zeroed by `forward_train`, applied by
    /// `apply_update`).
    grad_w: Vec<Vec<f32>>,
    grad_b: Vec<Vec<f32>>,
}

impl Mlp {
    pub fn new(widths: &[usize], rng: &mut Rng) -> Self {
        let mut layers = Vec::new();
        for w in widths.windows(2) {
            layers.push(Linear::new(w[0], w[1], rng));
        }
        let n = layers.len();
        Mlp {
            layers,
            acts: Vec::new(),
            grad_w: vec![vec![0.0; 0]; n],
            grad_b: vec![vec![0.0; 0]; n],
        }
    }

    /// Build from pre-built layers (checkpoint-loaded weights). The gradient
    /// caches are initialised lazily by [`Mlp::forward_train`].
    pub fn from_layers(layers: Vec<Linear>) -> Self {
        let n = layers.len();
        Mlp {
            layers,
            acts: Vec::new(),
            grad_w: vec![Vec::new(); n],
            grad_b: vec![Vec::new(); n],
        }
    }

    /// Randomly initialised MLP with He-uniform layers (see [`Linear::new_he`]).
    /// Use for deep stacks where [`Mlp::new`]'s 1/sqrt(in_dim) scale would
    /// explode; shallow stub nets keep `new` for checkpoint-compat stability.
    pub fn new_he(widths: &[usize], rng: &mut Rng) -> Self {
        let mut layers = Vec::new();
        for w in widths.windows(2) {
            layers.push(Linear::new_he(w[0], w[1], rng));
        }
        let n = layers.len();
        Mlp {
            layers,
            acts: Vec::new(),
            grad_w: vec![vec![0.0; 0]; n],
            grad_b: vec![vec![0.0; 0]; n],
        }
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut v = x.to_vec();
        for (i, layer) in self.layers.iter().enumerate() {
            v = layer.forward(&v);
            if i + 1 < self.layers.len() {
                for e in v.iter_mut() {
                    *e = relu(*e);
                }
            }
        }
        v
    }

    /// Forward pass that caches activations and zeroes gradients, in preparation
    /// for [`backward_train`].
    pub fn forward_train(&mut self, x: &[f32]) -> Vec<f32> {
        self.acts.clear();
        self.acts.push(x.to_vec());
        self.grad_w = self
            .layers
            .iter()
            .map(|l| vec![0.0f32; l.w.len()])
            .collect();
        self.grad_b = self
            .layers
            .iter()
            .map(|l| vec![0.0f32; l.b.len()])
            .collect();
        let mut v = x.to_vec();
        for (i, layer) in self.layers.iter().enumerate() {
            v = layer.forward(&v);
            if i + 1 < self.layers.len() {
                for e in v.iter_mut() {
                    *e = relu(*e);
                }
            }
            self.acts.push(v.clone());
        }
        v
    }

    /// Backpropagate `delta_out` (∂loss/∂output) through the cached activations,
    /// accumulating weight/bias gradients.
    pub fn backward_train(&mut self, delta_out: &[f32]) {
        let last = self.layers.last().expect("Mlp has no layers");
        debug_assert_eq!(delta_out.len(), last.out_dim, "delta/output dim mismatch");
        let mut delta = delta_out.to_vec();
        for l in (0..self.layers.len()).rev() {
            let layer = &self.layers[l];
            let act_in = &self.acts[l];
            for o in 0..layer.out_dim {
                let d = delta[o];
                if d == 0.0 {
                    continue;
                }
                let gw = &mut self.grad_w[l];
                let row = o * layer.in_dim;
                for i in 0..layer.in_dim {
                    gw[row + i] += d * act_in[i];
                }
                self.grad_b[l][o] += d;
            }
            if l > 0 {
                let prev_out = self.layers[l - 1].out_dim;
                let mut delta_prev = vec![0.0f32; prev_out];
                for o in 0..layer.out_dim {
                    let d = delta[o];
                    if d == 0.0 {
                        continue;
                    }
                    let row = o * layer.in_dim;
                    for i in 0..layer.in_dim {
                        delta_prev[i] += layer.w[row + i] * d;
                    }
                }
                // ReLU' mask: only active (pre-activation > 0) neurons propagate.
                for i in 0..delta_prev.len() {
                    if self.acts[l][i] <= 0.0 {
                        delta_prev[i] = 0.0;
                    }
                }
                delta = delta_prev;
            }
        }
    }

    /// One SGD step with the accumulated gradients, then clear them.
    pub fn apply_update(&mut self, lr: f32) {
        for l in 0..self.layers.len() {
            let layer = &mut self.layers[l];
            for (i, g) in self.grad_w[l].iter().enumerate() {
                layer.w[i] -= lr * g;
            }
            for (o, g) in self.grad_b[l].iter().enumerate() {
                layer.b[o] -= lr * g;
            }
        }
        for g in self.grad_w.iter_mut() {
            g.fill(0.0);
        }
        for g in self.grad_b.iter_mut() {
            g.fill(0.0);
        }
    }

    /// One outer-loop meta step (Algorithm 8 line 24): move the *last layer's
    /// biases* along a unit direction by `lr` (sign included in `direction`).
    /// The preference-space drift between an adapted π_task and the
    /// initialisation is the meta-gradient's direction; only the output bias
    /// is touched so a single bad task cannot reshape the policy's features.
    pub fn meta_bias_step(&mut self, direction: &[f32], lr: f32) {
        let last = self.layers.last_mut().expect("Mlp has no layers");
        debug_assert_eq!(direction.len(), last.out_dim, "meta direction dim mismatch");
        for (b, &d) in last.b.iter_mut().zip(direction.iter()) {
            *b += lr * d;
        }
    }

    pub fn param_count(&self) -> usize {
        self.layers.iter().map(|l| l.param_count()).sum()
    }
}

pub fn relu(x: f32) -> f32 {
    x.max(0.0)
}

/// Stable softmax over a slice.
pub fn softmax(x: &[f32]) -> Vec<f32> {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = x.iter().map(|v| (v - m).exp()).sum();
    x.iter().map(|v| (v - m).exp() / sum).collect()
}

/// Normalise non-negative counts to a distribution summing to 1.
pub fn normalize(x: &[f32]) -> Vec<f32> {
    let sum: f32 = x.iter().sum();
    if sum <= 0.0 {
        return vec![1.0 / x.len().max(1) as f32; x.len()];
    }
    x.iter().map(|v| v / sum).collect()
}

/// KL divergence KL(p || q); both are expected to be distributions.
pub fn kl_divergence(p: &[f32], q: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (a, b) in p.iter().zip(q.iter()) {
        if *a > 1e-9 {
            acc += a * (a.max(1e-9) / b.max(1e-9)).ln();
        }
    }
    acc
}

/// Mean squared error between two same-length slices.
pub fn mse(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().max(1);
    let s: f32 = a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum();
    s / n as f32
}

pub fn scalar_mse(a: f32, b: f32) -> f32 {
    (a - b) * (a - b)
}

/// Binary cross-entropy for a sigmoid output `p` and label `y` in [0,1].
pub fn bce(p: f32, y: f32) -> f32 {
    let eps = 1e-7;
    let p = p.clamp(eps, 1.0 - eps);
    -(y * p.ln() + (1.0 - y) * (1.0 - p).ln())
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Cosine similarity.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na * nb)
}

fn ranks(x: &[f32]) -> Vec<f32> {
    let mut idx: Vec<usize> = (0..x.len()).collect();
    idx.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap_or(std::cmp::Ordering::Equal));
    let mut r = vec![0.0f32; x.len()];
    for (rank, &pos) in idx.iter().enumerate() {
        r[pos] = rank as f32;
    }
    r
}

/// Spearman rank correlation in [-1, 1] (Pearson on ranks).
pub fn spearman(a: &[f32], b: &[f32]) -> f32 {
    if a.len() < 2 {
        return 0.0;
    }
    let ra = ranks(a);
    let rb = ranks(b);
    let n = ra.len() as f32;
    let ma: f32 = ra.iter().sum::<f32>() / n;
    let mb: f32 = rb.iter().sum::<f32>() / n;
    let mut cov = 0.0;
    let mut va = 0.0;
    let mut vb = 0.0;
    for i in 0..ra.len() {
        let da = ra[i] - ma;
        let db = rb[i] - mb;
        cov += da * db;
        va += da * da;
        vb += db * db;
    }
    if va == 0.0 || vb == 0.0 {
        return 0.0;
    }
    cov / (va.sqrt() * vb.sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    /// loss = |out|², so the ground-truth output gradient is 2·out. Verify the
    /// hand-written f32 backprop against an **f64** central finite-difference
    /// reference (f64 roundoff is negligible, so the tolerance can be tight and
    /// a genuine bug — wrong index / sign / O(1) — is caught cleanly). Weights
    /// of a hidden unit sitting at a ReLU kink (|pre-activation| < 1e-6) are
    /// skipped: a central difference straddling the kink averages the on/off
    /// subgradients while backprop reports the one-sided value.
    #[test]
    fn backprop_matches_finite_differences() {
        let mut rng = Rng::new(7);
        let mut net = Mlp::new(&[3, 4, 2], &mut rng);
        let x = [0.3f32, -0.5, 0.8];

        let out = net.forward_train(&x);
        net.backward_train(&[2.0 * out[0], 2.0 * out[1]]);

        // f64 mirror of the net for an accurate finite-difference reference.
        let n = net.layers.len();
        let dims: Vec<(usize, usize)> = net
            .layers
            .iter()
            .map(|l| (l.in_dim, l.out_dim))
            .collect();
        let x64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let mut w64: Vec<Vec<f64>> = net
            .layers
            .iter()
            .map(|l| l.w.iter().map(|&v| v as f64).collect())
            .collect();
        let mut b64: Vec<Vec<f64>> = net
            .layers
            .iter()
            .map(|l| l.b.iter().map(|&v| v as f64).collect())
            .collect();

        // Per-layer raw (pre-activation) outputs in f64.
        let layer_outs = |w: &Vec<Vec<f64>>, b: &Vec<Vec<f64>>| -> Vec<Vec<f64>> {
            let mut v = x64.clone();
            let mut outs = Vec::new();
            for l in 0..n {
                let (in_d, out_d) = dims[l];
                let raw = (0..out_d)
                    .map(|o| {
                        let mut acc = b[l][o];
                        for k in 0..in_d {
                            acc += w[l][o * in_d + k] * v[k];
                        }
                        acc
                    })
                    .collect::<Vec<f64>>();
                outs.push(raw.clone());
                v = if l + 1 < n {
                    raw.into_iter().map(|e| e.max(0.0)).collect()
                } else {
                    raw
                };
            }
            outs
        };
        let preact64 = layer_outs(&w64, &b64);
        let loss64 = |w: &Vec<Vec<f64>>, b: &Vec<Vec<f64>>| -> f64 {
            let outs = layer_outs(w, b);
            let o = outs.last().unwrap();
            o[0] * o[0] + o[1] * o[1]
        };

        let num = 1e-6f64;
        let tol = |fd: f64| 1e-5 * (1.0 + fd.abs());
        for l in 0..n {
            for i in 0..w64[l].len() {
                // Weight i feeds hidden unit j = i / in_dim; skip if at a kink.
                if l + 1 < preact64.len() && preact64[l][i / dims[l].0].abs() < 1e-6 {
                    continue;
                }
                let save = w64[l][i];
                w64[l][i] = save + num;
                let hi = loss64(&w64, &b64);
                w64[l][i] = save - num;
                let lo = loss64(&w64, &b64);
                w64[l][i] = save;
                let fd = (hi - lo) / (2.0 * num);
                let ana = net.grad_w[l][i] as f64;
                assert!(
                    (fd - ana).abs() < tol(fd),
                    "layer {l} w[{i}]: analytic {ana} != f64 finite-diff {fd}"
                );
            }
            for i in 0..b64[l].len() {
                // Bias i shifts hidden unit i's pre-activation; skip if kink-fragile.
                if l + 1 < preact64.len() && preact64[l][i].abs() < num {
                    continue;
                }
                let save = b64[l][i];
                b64[l][i] = save + num;
                let hi = loss64(&w64, &b64);
                b64[l][i] = save - num;
                let lo = loss64(&w64, &b64);
                b64[l][i] = save;
                let fd = (hi - lo) / (2.0 * num);
                let ana = net.grad_b[l][i] as f64;
                assert!(
                    (fd - ana).abs() < tol(fd),
                    "layer {l} b[{i}]: analytic {ana} != f64 finite-diff {fd}"
                );
            }
        }
    }

    /// A learnable Mlp must drive its own MSE loss down under SGD.
    #[test]
    fn sgd_reduces_loss() {
        let mut rng = Rng::new(1);
        let mut net = Mlp::new(&[4, 8, 4], &mut rng);
        let x = [0.1f32, 0.2, -0.3, 0.4];
        let target = [0.5f32, -0.5, 0.25, 0.75];

        let loss = mse(&net.forward(&x), &target);
        for _ in 0..300 {
            let out = net.forward_train(&x);
            let delta: Vec<f32> =
                out.iter().zip(target.iter()).map(|(a, b)| 2.0 * (a - b) / 4.0).collect();
            net.backward_train(&delta);
            net.apply_update(0.05);
        }
        let final_loss = mse(&net.forward(&x), &target);
        assert!(final_loss < loss, "SGD must reduce loss: {loss} -> {final_loss}");
    }
}
