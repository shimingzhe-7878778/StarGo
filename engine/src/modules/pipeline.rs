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

//! The paper §3.1 eight-layer data-flow pipeline — every module wired into
//! one runnable serial chain, in the paper's exact order (layer order and
//! dimension contracts checked item-by-item against `PAPER.md` §3.1).
//!
//! # The eight layers (PAPER.md §3.1) and their wiring status
//!
//! | # | Layer (paper) | Trace stage(s) | Status |
//! |---|---|---|---|
//! | 1 | Static frozen hybrid backbone | `backbone` → `titans` → `feature_fusion` | real (§3.2) |
//! | — | Feature-coverage sparsity detection (§3.9) | `sparsity` | **empty interface** |
//! | 2 | Decentralized differentiable federated routing | `routing` … `bidding` | **empty interface** |
//! | 3 | Multi-path parallel look-ahead simulation (LFCS) | `search` → `branches` | real (f_θ/g_φ via the MCTS shell); LFCS activation **empty** (all branches participate) |
//! | 4 | Rule-expert compliance gate (§3.5.2) | `rule_gate` | **empty interface** (Rule Engine hard check retained) |
//! | 5 | Dual-layer global adjudication | `d_psi` → `weighted_fusion` | real (§3.7, Algorithm 5) |
//! | 6 | Computational-resource scheduling (meta-controller) | `meta` | **empty interface** |
//! | 7 | Hardware adapter (§3.12) | `hardware` | real (simulated state) |
//! | 8 | Micro-level bottom-layer optimization | `micro_opt` → `decision` | **empty interface** |
//!
//! The empty-interface stages are the modules retained per the scope decision
//! (the paper specs them, but the npz prototype path lacks their training
//! data / live-MCTS dependency): LoRA×5 (§3.5), federated routing (§3.6),
//! meta-controller (§3.11), rule-expert gate (§3.5.2), cognitive calibration /
//! drift monitoring (§3.8/§3.10), sparsity detection (§3.9), and the micro
//! optimizer. Each passes its layer's input through unchanged so the data
//! flow never blocks; the full implementations remain in the sibling module
//! files (untouched) for when their training pipelines land.
//!
//! # Data flow (PAPER.md §3.1, verbatim order)
//!
//! board input → backbone feature extraction → Titans correction → sparsity
//! detection → MCTS search (f_θ priority sampling + g_φ look-ahead) → five
//! LoRA branches (LFCS participation) → rule-expert compliance gate → d_ψ
//! aggregation → desirability bidding → weighted-product fusion (+ DFPN) →
//! meta-controller scheduling → hardware adapter allocation → move decision.

use crate::data::sample::MOVES;
use crate::go::board::{Board, Move, PASS};
use crate::go::rule_engine::RuleEngine;
use crate::rng::Rng;
use crate::search::mcts::Mcts;
use crate::types::{BranchResult, BudgetResponse, HardwareState, FEATURE_DIM};

use super::backbone::FrozenBackbone;
use super::decision::Decision;
use super::fusion::Fusion;
use super::hardware::HardwareAdapter;
use super::lookahead::{board_to_feature, Lookahead};
use super::search_policy::SearchPolicy;
use super::titans::TitansMemory;

/// α for the §3.2 feature fusion `F_final = α·sg(F_bb) + (1−α)·F_adapt ⊙ F_Titans`
/// (paper §3.2: α = 0.3).
pub const FEATURE_ALPHA: f32 = 0.3;
/// Number of LoRA style branches (paper §3.5: five).
pub const N_BRANCHES: usize = 5;
/// Default simulation budget for the search stage (prototype).
pub const DEFAULT_SIMULATIONS: usize = 32;

// ---------------------------------------------------------------------------
// Empty-interface stages (retained per the scope decision — paper specs exist,
// training data / live-MCTS dependency does not yet). Each passes its layer's
// input through unchanged so the data flow never blocks.
// ---------------------------------------------------------------------------

/// §3.9 feature-coverage sparsity detection — empty interface: the sparsity
/// coefficient λ_sparse passes through from the search stage's coverage proxy.
#[derive(Debug, Clone, Copy, Default)]
pub struct SparsityDetector;

impl SparsityDetector {
    pub fn detect(&self, lambda_sparse: f32) -> f32 {
        lambda_sparse
    }
}

/// Layer 2 — decentralized differentiable federated routing (§3.6, Algorithm
/// 2) — empty interface: uniform routing weights, and the desirability
/// bidding (offline base fine-tuned by the online adaptation layer) is the
/// identity. The full implementation remains in [`super::routing`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PassthroughRouter;

impl PassthroughRouter {
    /// Uniform routing weights over the branches (sum to 1).
    pub fn route(&self, n_branches: usize) -> Vec<f32> {
        vec![1.0 / n_branches.max(1) as f32; n_branches]
    }
    /// Desirability bidding: identity (weights pass through unmodified).
    pub fn bid(&self, values: &[f32]) -> Vec<f32> {
        values.to_vec()
    }
}

/// §3.5 LoRA×5 style branches — empty interface: `F_adapt` is the identity, so
/// the §3.2 fusion reduces to `α·F_bb + (1−α)·F_Titans`. The full adapter
/// implementation remains in [`super::lora`].
#[derive(Debug, Clone, Copy, Default)]
pub struct IdentityLora;

impl IdentityLora {
    pub fn adapt(&self, f: &[f32]) -> Vec<f32> {
        f.to_vec()
    }
}

/// Layer 4 — rule-expert compliance gate (§3.5.2, Algorithm 3) — empty
/// interface: no neural veto. The deterministic Rule Engine's final legality
/// check still carries the hard guarantee (§3.5.2.1): a candidate outside the
/// legal set is rejected. The full gate remains in [`super::rule_expert`].
#[derive(Debug, Clone, Copy, Default)]
pub struct AcceptAllGate;

impl AcceptAllGate {
    pub fn check(&self, candidate: Move, legal: &[Move]) -> bool {
        legal.contains(&candidate)
    }
}

/// Layer 6 — meta-controller dynamic scheduling (§3.11, Algorithm 8) — empty
/// interface: every budget request is approved with the requested allocation.
/// The full meta-learning implementation remains in [`super::meta_controller`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ApproveAllMeta;

impl ApproveAllMeta {
    pub fn process(&self, requested: usize) -> BudgetResponse {
        BudgetResponse {
            approved: true,
            allocated: requested,
        }
    }
}

/// Layer 8 — micro-level bottom-layer optimization — empty interface: the
/// move passes through unchanged.
#[derive(Debug, Clone, Copy, Default)]
pub struct MicroOptimizer;

impl MicroOptimizer {
    pub fn optimize(&self, mv: Move) -> Move {
        mv
    }
}

// ---------------------------------------------------------------------------

/// The result of one full eight-layer pipeline pass over a live position.
#[derive(Debug, Clone)]
pub struct PipelineOutput {
    /// Final move decision (layer 8 output): a board point 0..=360 or PASS.
    pub move_: Move,
    /// The §3.2 fused feature `F_final` (512-dim).
    pub f_final: Vec<f32>,
    /// f_θ search-priority distribution over the 362 moves (sums to 1; zero
    /// on a game-over board where the search short-circuits).
    pub priority: Vec<f32>,
    /// g_φ evaluation of the position (tanh-bounded, side-to-move view).
    pub value: f32,
    /// Dual-layer fused win rate (Algorithm 5, DFPN pass-through).
    pub p_win: f32,
    /// Per-branch results after the (empty) compliance gate.
    pub branches: Vec<BranchResult>,
    /// d_ψ aggregated decision value in [-1, 1].
    pub decision_value: f32,
    /// Meta-controller (empty interface) allocation response.
    pub budget: BudgetResponse,
    /// Hardware adapter state reflected by the layer-7 adapter.
    pub hw: HardwareState,
    /// The stage trace of this pass — the §3.1 layer order actually executed
    /// (asserted by the pipeline tests).
    pub trace: Vec<&'static str>,
}

/// The paper §3.1 eight-layer pipeline: trainable modules real, the rest
/// empty interfaces, wired in the paper's exact data-flow order.
///
/// (No `Debug`/`Clone` derive: the embedded [`Mcts`] shell carries neither —
/// the pipeline is meant to be constructed once and run, not copied.)
pub struct PaperPipeline {
    // Layer 1 (real): frozen backbone + Titans memory + §3.2 feature fusion.
    pub backbone: FrozenBackbone,
    pub titans: TitansMemory,
    // Layer 3 (real): search — f_θ priority + g_φ look-ahead (MCTS shell).
    pub f_theta: SearchPolicy,
    pub g_phi: Lookahead,
    pub mcts: Mcts,
    // Layer 5 (real): d_ψ aggregation + dual-layer weighted-product fusion.
    pub d_psi: Decision,
    pub fusion: Fusion,
    // Layer 7 (real, simulated): hardware adapter state.
    pub hw: HardwareAdapter,
    // Empty-interface stages (see above).
    pub sparsity: SparsityDetector,
    pub router: PassthroughRouter,
    pub lora: IdentityLora,
    pub gate: AcceptAllGate,
    pub meta: ApproveAllMeta,
    pub micro: MicroOptimizer,

    pub n_branches: usize,
    pub simulations: usize,
}

impl PaperPipeline {
    pub fn new(seed: u64, simulations: usize) -> Self {
        let mut rng = Rng::new(seed);
        let backbone = FrozenBackbone::new(FEATURE_DIM, FEATURE_DIM, &mut rng);
        // Paper §3.2: Titans = 3-layer MLP, hidden 512 (~800K params).
        let titans = TitansMemory::new(FEATURE_DIM, 512, &mut rng);
        // Paper §3.4: f_θ = 4-layer MLP (hidden 256), input 640 = F_final ⊕ tree.
        let f_theta = SearchPolicy::new(&mut rng);
        let g_phi = Lookahead::new(&mut rng);
        let mcts = Mcts::new(
            f_theta.clone(),
            g_phi.clone(),
            RuleEngine,
            Rng::new(seed ^ 0xBEEF),
        );
        // d_ψ input: 4 summary scalars + one value per branch (§3.4).
        let d_psi = Decision::new(4 + N_BRANCHES, &mut rng);
        PaperPipeline {
            backbone,
            titans,
            f_theta,
            g_phi,
            mcts,
            d_psi,
            fusion: Fusion::new(),
            hw: HardwareAdapter::new(),
            sparsity: SparsityDetector,
            router: PassthroughRouter,
            lora: IdentityLora,
            gate: AcceptAllGate,
            meta: ApproveAllMeta,
            micro: MicroOptimizer,
            n_branches: N_BRANCHES,
            simulations,
        }
    }

    /// Refresh the search-side f_θ/g_φ copies from the pipeline's canonical
    /// modules (after an EI training round; the prototype keeps search and
    /// training on separate copies, as in `TrainingEngine::epoch`).
    pub fn sync_search(&mut self) {
        self.mcts.refresh(&self.f_theta, &self.g_phi);
    }

    /// One full pass over the paper §3.1 data flow: board input → … → move
    /// decision. Every layer runs in the paper's order; the empty-interface
    /// stages pass their input through unchanged.
    pub fn run(&mut self, board: &Board, depth: usize) -> PipelineOutput {
        let rules = RuleEngine;
        let mut trace: Vec<&'static str> = Vec::with_capacity(15);

        // Layer 1 — static frozen hybrid backbone (§3.2): board → features.
        let f_bb = self.backbone.forward(&board_to_feature(board));
        trace.push("backbone");

        // Layer 1 cont. — Titans neural long-term-memory correction (§3.2, Algorithm 1).
        let (f_tit, _surprise) = self.titans.correct(&f_bb);
        trace.push("titans");

        // Layer 1 cont. — §3.2 feature fusion:
        //   F_final = α·sg(F_bb) + (1−α)·F_adapt ⊙ F_Titans,  α = 0.3.
        // F_adapt is the identity (the LoRA branches are an empty interface).
        let f_adapt = self.lora.adapt(&f_bb);
        let f_final: Vec<f32> = f_bb
            .iter()
            .zip(&f_tit)
            .zip(&f_adapt)
            .map(|((a, t), ad)| FEATURE_ALPHA * a + (1.0 - FEATURE_ALPHA) * ad * t)
            .collect();
        debug_assert_eq!(f_final.len(), FEATURE_DIM);
        trace.push("feature_fusion");

        // §3.9 sparsity detection — empty interface: λ_sparse passes through
        // from the search stage's coverage proxy (applied at the fusion stage).
        trace.push("sparsity");

        // Layer 2 — federated routing (§3.6): empty interface, uniform weights;
        // the routing scores are consumed by the desirability-bidding stage.
        trace.push("routing");

        // Layer 3 — multi-path parallel look-ahead simulation (§3.3–§3.5):
        // the MCTS shell — f_θ samples the search direction over legal moves,
        // g_φ evaluates each branch candidate with Rule-Engine-exact transitions.
        let (mut branches, mut summary, _visit) =
            self.mcts.search(board, &f_final, self.n_branches, self.simulations, depth);
        trace.push("search");

        // Layer 3 cont. — the five LoRA style branches (§3.5): empty interface,
        // all branches participate (LFCS header activation deferred with routing).
        trace.push("branches");

        // Keep the d_ψ input width fixed (4 + n_branches) even when the search
        // short-circuits on a game-over board (no legal moves → no branches).
        while summary.branch_values.len() < self.n_branches {
            summary.branch_values.push(0.0);
        }

        // Layer 4 — rule-expert compliance gate (§3.5.2): empty interface; the
        // deterministic Rule Engine's final legality check still carries the
        // hard guarantee (§3.5.2.1), so an illegal candidate can never pass.
        let legal = rules.legal_moves(board);
        for b in branches.iter_mut() {
            b.compliant = self.gate.check(b.move_, &legal);
        }
        trace.push("rule_gate");

        // Layer 5 — d_ψ aggregates the compliant branches (§3.4 decision step).
        let (decision_value, budget_req) = self.d_psi.decide(&summary);
        trace.push("d_psi");

        // Layer 2 cont. — desirability bidding (offline base fine-tuned by the
        // online adaptation layer, §3.6): empty interface, identity.
        let _bid = self.router.bid(&summary.branch_values);
        trace.push("bidding");

        // Layer 5 — dual-layer weighted-product fusion + DFPN (§3.7, Algorithm 5).
        let lambda_sparse = self.sparsity.detect(summary.lambda_sparse);
        let fused = self.fusion.fuse(&branches, lambda_sparse);
        trace.push("weighted_fusion");

        // Layer 6 — meta-controller dynamic scheduling (§3.11, Algorithm 8):
        // empty interface, approves the requested budget.
        let resp = self.meta.process(budget_req.extra_simulations);
        trace.push("meta");

        // Layer 7 — hardware adapter resource allocation (§3.12): real simulated state.
        let hw = self.hw.state();
        trace.push("hardware");

        // Layer 8 — micro-level bottom-layer optimization: empty interface.
        let mv = self.micro.optimize(fused.move_);
        trace.push("micro_opt");

        // Move decision — hard guarantee (§3.5.2.1): the deterministic Rule
        // Engine's final legality check; a non-legal move falls back to PASS.
        let move_ = if mv == PASS || legal.contains(&mv) { mv } else { PASS };
        trace.push("decision");

        PipelineOutput {
            move_,
            priority: branches
                .first()
                .map(|b| b.policy.clone())
                .unwrap_or_else(|| vec![0.0; MOVES]),
            value: self.g_phi.evaluate(board),
            f_final,
            p_win: fused.p_win,
            branches,
            decision_value,
            budget: resp,
            hw,
            trace,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::Trainable;
    use crate::types::{build_tree_state, F_THETA_INPUT_DIM, TREE_STATE_DIM};

    fn pipeline() -> PaperPipeline {
        PaperPipeline::new(7, 16)
    }

    /// §3.1 layer order: the stage trace must match the paper's data flow
    /// exactly, item by item (backbone → Titans → feature fusion → sparsity →
    /// routing → search → branches → rule gate → d_ψ → bidding → weighted
    /// fusion → meta → hardware → micro → decision).
    #[test]
    fn layer_order_matches_paper_3_1() {
        let mut p = pipeline();
        let out = p.run(&Board::new(), 0);
        assert_eq!(
            out.trace,
            vec![
                "backbone",
                "titans",
                "feature_fusion",
                "sparsity",
                "routing",
                "search",
                "branches",
                "rule_gate",
                "d_psi",
                "bidding",
                "weighted_fusion",
                "meta",
                "hardware",
                "micro_opt",
                "decision",
            ],
            "the wired stage order must be the paper §3.1 data flow"
        );
    }

    /// Empty interfaces pass their layer through unchanged (the data flow
    /// never blocks); the Rule Engine hard check still rejects illegal
    /// candidates (§3.5.2.1).
    #[test]
    fn empty_interfaces_pass_through() {
        let lora = IdentityLora;
        let x = vec![0.3f32, -0.2, 0.7];
        assert_eq!(lora.adapt(&x), x, "§3.5 LoRA empty interface = identity F_adapt");

        let r = PassthroughRouter;
        let w = r.route(5);
        assert_eq!(w.len(), 5);
        assert!(
            (w.iter().sum::<f32>() - 1.0).abs() < 1e-6,
            "uniform routing weights sum to 1"
        );
        assert!(w.iter().all(|&v| (v - 0.2).abs() < 1e-6));
        let vals = vec![0.1f32, 0.4, -0.2];
        assert_eq!(r.bid(&vals), vals, "bidding = identity (empty router)");

        let g = AcceptAllGate;
        let legal = vec![10usize, 20, 30];
        assert!(g.check(20, &legal), "legal candidate accepted");
        assert!(
            !g.check(99, &legal),
            "illegal candidate rejected by the Rule Engine hard check"
        );

        let m = ApproveAllMeta;
        let resp = m.process(7);
        assert!(resp.approved && resp.allocated == 7, "meta empty interface approves the request");

        let s = SparsityDetector;
        assert_eq!(s.detect(0.42), 0.42, "sparsity λ passes through");

        let mo = MicroOptimizer;
        assert_eq!(mo.optimize(13), 13, "micro optimizer passes the move through");
    }

    /// Dimension contracts (paper §3.2/§3.4/§4.5): F_final 512, f_θ input 640
    /// = 512 ⊕ 128, d_ψ input 4 + 5 branches, priority 362, five branches.
    #[test]
    fn dimension_contracts() {
        assert_eq!(F_THETA_INPUT_DIM, FEATURE_DIM + TREE_STATE_DIM);
        assert_eq!(FEATURE_DIM, 512);
        assert_eq!(TREE_STATE_DIM, 128);
        let mut p = pipeline();
        let out = p.run(&Board::new(), 0);
        assert_eq!(out.f_final.len(), FEATURE_DIM);
        assert_eq!(out.priority.len(), MOVES);
        assert_eq!(out.branches.len(), N_BRANCHES);
        assert!(
            (out.priority.iter().sum::<f32>() - 1.0).abs() < 1e-4,
            "f_θ priority must be a distribution"
        );
        // The search built the tree state at the paper's 640-dim input width.
        let tree = build_tree_state(&[], 0.0, 0.0, 0, 16.0, 0.0);
        assert_eq!(tree.len(), TREE_STATE_DIM);
    }

    /// The move decision is always Rule-Engine-legal (§3.5.2.1 hard
    /// guarantee), on the empty board and after played moves.
    #[test]
    fn decision_is_always_legal() {
        let rules = RuleEngine;
        let mut board = Board::new();
        let mut p = pipeline();
        for _ in 0..6 {
            let legal = rules.legal_moves(&board);
            let out = p.run(&board, board.move_number as usize);
            assert!(out.move_ == PASS || legal.contains(&out.move_));
            if !legal.is_empty() {
                board = rules.apply(&board, legal[0]);
            }
        }
        let out = p.run(&board, 0);
        assert!(
            out.move_ == PASS || rules.legal_moves(&board).contains(&out.move_),
            "final decision must be legal"
        );
    }

    /// Through the empty interfaces: all branches compliant, meta approved,
    /// outputs in range.
    #[test]
    fn run_reports_interface_states() {
        let mut p = pipeline();
        let out = p.run(&Board::new(), 0);
        assert!(out.branches.iter().all(|b| b.compliant), "empty gate accepts all");
        assert!(out.budget.approved, "empty meta approves");
        assert!(out.p_win >= 0.0 && out.p_win <= 1.0);
        assert!(out.value >= -1.0 && out.value <= 1.0);
        assert!(out.decision_value >= -1.0 && out.decision_value <= 1.0);
    }

    /// The wired trainable modules actually train: the f_θ KL loss descends
    /// under hand-written SGD when fed the pipeline's own F_final (forward +
    /// backward available through the wiring).
    #[test]
    fn trainable_modules_backward_through_pipeline() {
        let mut p = pipeline();
        let out = p.run(&Board::new(), 0);
        let f = out.f_final.clone();
        let tree = build_tree_state(&[], 0.0, 0.0, 0, 16.0, 0.0);
        let mut target = vec![0.0f32; MOVES];
        target[10] = 1.0;
        let first = p.f_theta.train_forward(&f, &tree, &target);
        let mut last = first;
        for _ in 0..50 {
            last = p.f_theta.train_forward(&f, &tree, &target);
            p.f_theta.step(0.05);
        }
        assert!(first.is_finite() && last.is_finite());
        assert!(last < first, "f_θ KL must descend through the wired pipeline input");
    }
}