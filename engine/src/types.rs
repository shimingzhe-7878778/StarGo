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

//! Data-flow types: the concrete structures that pass between modules.
//!
//! Defining these crisply is what makes the "module interaction" requirement real —
//! every module's output is another module's input, all typed here.

use crate::data::sample::Sample;

/// Dimension of the final feature `F_final` (paper §3.2/§3.4: 512). The
/// prototype's raw sample features are far smaller and are zero-padded up to
/// this width; the stub backbone honours the paper's I/O contract until the
/// real CNN+Swin forward lands in Rust.
pub const FEATURE_DIM: usize = 512;

/// Dimension of the search-tree state vector concatenated with `F_final` into
/// the f_θ input (paper §3.4: normalised encodings of node visit count N,
/// average Q, parent visit count, depth, and child-Q variance).
pub const TREE_STATE_DIM: usize = 128;

/// f_θ input width: `F_final ⊕ tree state` (paper §3.4: 512 + 128 = 640).
pub const F_THETA_INPUT_DIM: usize = FEATURE_DIM + TREE_STATE_DIM;

/// Feature vector plus a weight-version tag (the `tau` in the routing design).
/// The version tag is what makes cross-version gating possible.
#[derive(Debug, Clone)]
pub struct Features {
    pub data: Vec<f32>,
    pub version: u64,
}

impl Features {
    pub fn new(data: Vec<f32>, version: u64) -> Self {
        Features { data, version }
    }
}

/// A single style branch's output after its (simplified) look-ahead search.
#[derive(Debug, Clone)]
pub struct BranchResult {
    pub branch: usize,
    /// Best candidate move (a board point 0..=360 or PASS).
    pub move_: usize,
    /// Beta-distribution parameters for the branch's value estimate.
    pub alpha: f32,
    pub beta: f32,
    /// Mean value in [-1, 1].
    pub value: f32,
    /// Search policy distribution over the 362 moves.
    pub policy: Vec<f32>,
    /// Whether the rule-expert gate accepted this branch's candidate.
    pub compliant: bool,
}

/// Aggregated search statistics consumed by the decision network `d_ψ`.
#[derive(Debug, Clone)]
pub struct TreeSummary {
    /// Per-branch mean values.
    pub branch_values: Vec<f32>,
    /// Cross-branch value variance (uncertainty signal).
    pub uncertainty: f32,
    /// Feature-coverage sparsity coefficient in [0, 1] (paper §3.9).
    pub lambda_sparse: f32,
    /// Total simulations run this position.
    pub simulations: usize,
}

impl TreeSummary {
    /// Flatten into a fixed-size vector for the decision network input.
    ///
    /// Features are normalised to O(1): the raw simulation count (tens–hundreds)
    /// would otherwise drive the tanh output head into saturation and kill the
    /// gradient, so it is log-scaled into [0, 1].
    pub fn to_vec(&self) -> Vec<f32> {
        let mut v = Vec::with_capacity(4 + self.branch_values.len());
        v.push(self.uncertainty);
        v.push(self.lambda_sparse);
        v.push((self.simulations as f32).ln_1p() / 1024.0f32.ln_1p());
        let mean = self
            .branch_values
            .iter()
            .sum::<f32>()
            / self.branch_values.len().max(1) as f32;
        v.push(mean);
        v.extend_from_slice(&self.branch_values);
        v
    }
}

/// Result of the dual-layer weighted-product fusion (+ DFPN override).
#[derive(Debug, Clone)]
pub struct FusionResult {
    pub p_win: f32,
    pub move_: usize,
}

/// A budget request from search / sparsity detection to the meta-controller.
#[derive(Debug, Clone)]
pub struct BudgetRequest {
    pub urgency: f32,
    pub extra_simulations: usize,
}

/// The meta-controller's response (approved + allocated budget).
#[derive(Debug, Clone)]
pub struct BudgetResponse {
    pub approved: bool,
    pub allocated: usize,
}

/// A snapshot of simulated hardware state (the meta-controller's input).
///
/// In the prototype this is synthesised, since real cgroups/PSI reads are an
/// OS-specific detail deferred to the hardware adapter.
#[derive(Debug, Clone)]
pub struct HardwareState {
    pub free_frac: f32,
    pub psi_level: u8,
    pub load: f32,
}

/// Losses accumulated across all trainable modules for one sample/round.
#[derive(Debug, Default, Clone)]
pub struct ModuleLosses {
    pub f_theta: f32,
    pub g_phi: f32,
    pub d_psi: f32,
    pub routing: f32,
    pub rule_expert: f32,
    pub titans: f32,
    pub meta: f32,
    pub cognition: f32,
}

impl ModuleLosses {
    pub fn total(&self) -> f32 {
        self.f_theta
            + self.g_phi
            + self.d_psi
            + self.routing
            + self.rule_expert
            + self.titans
            + self.meta
            + self.cognition
    }

    /// Accumulate another sample's losses into `self`.
    pub fn add(&mut self, o: &ModuleLosses) {
        self.f_theta += o.f_theta;
        self.g_phi += o.g_phi;
        self.d_psi += o.d_psi;
        self.routing += o.routing;
        self.rule_expert += o.rule_expert;
        self.titans += o.titans;
        self.meta += o.meta;
        self.cognition += o.cognition;
    }

    /// Scale all losses in place (e.g. to average over a batch).
    pub fn scale(&mut self, s: f32) {
        self.f_theta *= s;
        self.g_phi *= s;
        self.d_psi *= s;
        self.routing *= s;
        self.rule_expert *= s;
        self.titans *= s;
        self.meta *= s;
        self.cognition *= s;
    }
}

/// Statistics from one inference-path pass over a live position.
#[derive(Debug, Clone, Default)]
pub struct InferencePassStats {
    pub activated: usize,
    pub compliant: usize,
    pub p_win: f32,
}

/// Normalise a `(2, 362)` int16 policy-target row into a 362-dim visit
/// distribution (the EI label shape `f_θ` trains on).
///
/// KataGo semantics (`cpp/dataio/trainingwrite.h`): C0 = policy target for
/// the current turn, C1 = for the next turn — the head trains on C0 only
/// (the previous implementation summed both rows, mixing the two targets).
pub fn normalize_policy(policy_target: &[i16]) -> Vec<f32> {
    use crate::nn::normalize;
    use crate::data::sample::MOVES;
    let mut v = vec![0.0f32; MOVES];
    for (i, &x) in policy_target.iter().take(MOVES).enumerate() {
        v[i] = x.max(0) as f32;
    }
    normalize(&v)
}

/// Build the prototype's fixed-dim [`FEATURE_DIM`] feature vector from a real
/// sample. This is the single place where raw data fields meet the neural path.
pub fn extract_raw_feature(s: &Sample) -> Vec<f32> {
    let mut v: Vec<f32> = Vec::with_capacity(FEATURE_DIM);

    // 1) global input (19 f32), normalised to ~[-1, 1].
    let g = &s.global_input;
    v.extend(g.iter().take(19).cloned());

    // 2) Per-plane activity proxy: sum of the packed bytes (bit-order
    // independent). KataGo packs the planes big-endian within each byte
    // (`packBits`, cpp/dataio/trainingwrite.cpp: point i -> bit 7 - i%8);
    // true bit-level unpacking arrives with the real Rust backbone, which
    // will consume the planes spatially.
    for plane in 0..22 {
        let bytes = &s.binary_input[plane * 46..(plane + 1) * 46];
        let sum: u32 = bytes.iter().map(|&b| b as u32).sum();
        v.push((sum as f32 / 46.0 / 255.0) * 2.0 - 1.0);
    }

    // 3) scalar statistics (23 values) derived from the targets.
    let pol: Vec<f32> = s
        .policy_target
        .iter()
        .map(|&x| x.max(0) as f32)
        .collect();
    let pol_norm = crate::nn::normalize(&pol);
    let entropy = -pol_norm.iter().filter(|&&p| p > 0.0).map(|&p| p * p.ln()).sum::<f32>();
    v.push(entropy / 6.0); // normalised policy entropy

    let vt: Vec<f32> = s.value_target.iter().map(|&x| x as f32).collect();
    let vt_mean = vt.iter().sum::<f32>() / vt.len().max(1) as f32;
    let vt_var = vt.iter().map(|x| (x - vt_mean) * (x - vt_mean)).sum::<f32>() / vt.len().max(1) as f32;
    v.push(vt_mean / 120.0); // value mean, range ~[-120, 120]
    v.push((vt_var.sqrt()) / 120.0);

    let qv: Vec<f32> = s.q_value_target.iter().map(|&x| x as f32).collect();
    let qv_mean = qv.iter().sum::<f32>() / qv.len().max(1) as f32;
    v.push(qv_mean / 32000.0); // Q target scale ~ +/-32000

    let sd: Vec<f32> = s.score_distr.iter().map(|&x| x as f32).collect();
    let sd_sum: f32 = sd.iter().sum();
    // score-centroid proxy: sum(idx * mass) / total mass
    let centroid: f32 = sd
        .iter()
        .enumerate()
        .map(|(i, &m)| i as f32 * m)
        .sum::<f32>()
        / sd_sum.max(1.0);
    v.push(centroid / sd.len() as f32);
    // argmax bucket
    let argmax = sd
        .iter()
        .cloned()
        .enumerate()
        .fold((0usize, f32::MIN), |best: (usize, f32), (i, m): (usize, f32)| {
            if m > best.1 {
                (i, m)
            } else {
                best
            }
        });
    v.push(argmax.0 as f32 / sd.len() as f32);

    // top-3 score mass (concentration)
    let mut top = sd.clone();
    top.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    v.push(top.iter().take(3).sum::<f32>() / sd_sum.max(1.0));

    // Zero-pad deterministically up to FEATURE_DIM (the paper's 512-dim
    // F_final contract); the stub backbone maps this to the same width.
    while v.len() < FEATURE_DIM {
        v.push(0.0);
    }
    v
}

/// Build the search-tree state vector (paper §3.4) that concatenates with
/// `F_final` into the f_θ input: normalised encodings of the node visit count
/// N, current average Q, parent visit count, current depth, and child-Q
/// variance (stored as its std for an O(1) range), plus visit-distribution
/// statistics (normalised entropy, top-1 share) when a visit vector is
/// available. Remaining dimensions are zero-padded to [`TREE_STATE_DIM`].
pub fn build_tree_state(
    visits: &[f32],
    mean_q: f32,
    q_var: f32,
    depth: usize,
    n_visits: f32,
    parent_visits: f32,
) -> Vec<f32> {
    let mut v = vec![0.0f32; TREE_STATE_DIM];
    v[0] = (n_visits / 1024.0).min(1.0);
    v[1] = mean_q.clamp(-1.0, 1.0);
    v[2] = (parent_visits / 1024.0).min(1.0);
    v[3] = (depth as f32 / 64.0).min(1.0);
    v[4] = q_var.max(0.0).sqrt().min(1.0);
    if !visits.is_empty() {
        let total: f32 = visits.iter().sum();
        if total > 0.0 {
            let p: Vec<f32> = visits.iter().map(|&x| x / total).collect();
            let entropy = -p
                .iter()
                .filter(|&&x| x > 0.0)
                .map(|&x| x * x.ln())
                .sum::<f32>();
            v[5] = (entropy / (visits.len() as f32).ln()).clamp(0.0, 1.0);
            v[6] = p.iter().cloned().fold(0.0f32, f32::max);
            v[7] = (total / 1024.0).min(1.0);
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::sample::MOVES;

    #[test]
    fn tree_state_encodes_paper_fields() {
        // Scalar fields (§3.4): N, mean Q, parent visits, depth, child-Q var.
        let t = build_tree_state(&[], 0.5, 0.25, 8, 64.0, 32.0);
        assert_eq!(t.len(), TREE_STATE_DIM);
        assert!((t[0] - 64.0 / 1024.0).abs() < 1e-6);
        assert!((t[1] - 0.5).abs() < 1e-6);
        assert!((t[2] - 32.0 / 1024.0).abs() < 1e-6);
        assert!((t[3] - 8.0 / 64.0).abs() < 1e-6);
        assert!((t[4] - 0.5).abs() < 1e-6); // std of the variance
        // Without visits the distribution stats stay 0 and the tail is padding.
        assert!(t[5..].iter().all(|&x| x == 0.0));

        // With a visit vector: entropy + top-1 share get encoded.
        let mut visits = vec![0.0f32; MOVES];
        visits[3] = 10.0;
        visits[7] = 30.0;
        let t2 = build_tree_state(&visits, 0.0, 0.0, 0, 40.0, 0.0);
        assert!((t2[6] - 0.75).abs() < 1e-6); // top-1 share = 30/40
        assert!(t2[5] > 0.0 && t2[5] <= 1.0); // normalised entropy in (0, 1]
        assert!(t2.iter().all(|&x| (-1.0..=1.0).contains(&x)));
    }

    #[test]
    fn paper_dimension_contract() {
        assert_eq!(FEATURE_DIM, 512);
        assert_eq!(TREE_STATE_DIM, 128);
        assert_eq!(F_THETA_INPUT_DIM, 640);
    }

    #[test]
    fn normalize_policy_uses_current_turn_channel() {
        // KataGo policyTargetsNCMove (trainingwrite.h): C0 = this turn,
        // C1 = next turn. The f_θ EI label must come from C0 only.
        let mut row = vec![0i16; 2 * MOVES];
        row[10] = 8; // C0 peaked at move 10
        row[MOVES + 20] = 99; // C1 peaked at move 20
        let p = normalize_policy(&row);
        assert_eq!(p.len(), MOVES);
        let argmax = p
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert_eq!(argmax, 10, "must train on C0 (this turn), not C1");
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    }
}
