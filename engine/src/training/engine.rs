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

//! The training engine: assembles every module and drives the two data flows.
//!
//! * **Training path** (`train_on_sample`) — real npz features → backbone →
//!   Titans → LoRA → routing → {f_θ, g_φ, d_ψ, rule experts}, each computing a
//!   real loss against the sample's targets. The core networks (f_θ, g_φ, d_ψ,
//!   router) apply **real hand-written SGD**; auxiliary modules take placeholder
//!   steps.
//! * **Inference path** (`inference_pass`) — a live rule-engine position →
//!   features → routing/LFCS activation → MCTS (f_θ selection + g_φ look-ahead)
//!   → rule-expert compliance gate → fusion → d_ψ decision + budget negotiation.
//!   This is where the search-side modules actually interact.

use crate::backbone::HybridBackboneNet;
use crate::config::Config;
use crate::data::sample::Sample;
use crate::go::board::Board;
use crate::go::game::RandomGame;
use crate::go::rule_engine::RuleEngine;
use crate::go::scoring::{score, winner, DEFAULT_KOMI, ScoringRule};
use crate::modules::lookahead::board_to_feature;
use crate::modules::{
    CognitiveCalibrator, Decision, DriftMonitor, FederatedRouter, FrozenBackbone, Fusion,
    HardwareAdapter, LoraBranches, Lookahead, MetaController, RuleExpertGate, SearchPolicy,
    TitansMemory, Trainable,
};
use crate::rng::Rng;
use crate::search::lfcs::LfcsScheduler;
use crate::search::mcts::Mcts;
use crate::types::{build_tree_state, extract_raw_feature, normalize_policy, BranchResult, InferencePassStats, ModuleLosses, TreeSummary, FEATURE_DIM};
use super::report::EpochStats;

/// Alpha for the frozen/adapted feature combination (matches the training log).
const FEATURE_ALPHA: f32 = 0.3;
/// Number of LoRA branches (paper: five style branches).
const N_BRANCHES: usize = 5;
/// Number of rule experts in the compliance gate.
const N_RULE_EXPERTS: usize = 4;
/// Feedback vector dimension for the router (short-term winrate etc.).
const FEEDBACK_DIM: usize = 8;

/// Algorithm 8 outer-loop scale: π_meta moves at this fraction of the module
/// learning rate per closed task (meta-updates must be gentler than inner).
const META_OUTER_LR_SCALE: f32 = 0.001;
/// Number of depth terms in the §3.4 depth-consistency loss (Algorithm 3
/// line 17); the prototype evaluates root + one deeper tree state.
const DEPTH_CONSISTENCY_TERMS: usize = 2;

pub struct TrainingEngine {
    pub cfg: Config,
    pub rng: Rng,

    // neural modules
    pub backbone: FrozenBackbone,
    /// The real CNN+Swin backbone body (paper §3.2), loaded from an exported
    /// safetensors file via `--backbone-weights`. When absent, the training
    /// path falls back to the frozen linear stub. Frozen: never stepped.
    pub trunk: Option<HybridBackboneNet>,
    pub titans: TitansMemory,
    pub lora: LoraBranches,
    pub router: FederatedRouter,
    pub f_theta: SearchPolicy,
    pub g_phi: Lookahead,
    pub d_psi: Decision,
    pub rule_gate: RuleExpertGate,
    pub fusion: Fusion,
    pub meta: MetaController,
    pub hw: HardwareAdapter,
    pub drift: DriftMonitor,
    pub cognition: CognitiveCalibrator,

    // search / scheduling
    pub mcts: Mcts,
    pub lfcs: LfcsScheduler,

    pub version: u64,
}

impl TrainingEngine {
    pub fn new(cfg: Config) -> Self {
        let mut rng = Rng::new(cfg.seed);

        let backbone = FrozenBackbone::new(FEATURE_DIM, FEATURE_DIM, &mut rng);
        // Paper §3.2: Titans = 3-layer MLP, hidden 512 (~800K params).
        let titans = TitansMemory::new(FEATURE_DIM, 512, &mut rng);
        let lora = LoraBranches::new(N_BRANCHES, FEATURE_DIM, 8, &mut rng);
        let router = FederatedRouter::new(FEATURE_DIM, FEEDBACK_DIM, N_BRANCHES, &mut rng);
        // Paper §3.4: f_θ = 4-layer MLP (hidden 256), input 640 = F_final ⊕ tree state.
        let f_theta = SearchPolicy::new(&mut rng);
        let g_phi = Lookahead::new(&mut rng);
        let d_psi = Decision::new(4 + N_BRANCHES, &mut rng);
        let rule_gate = RuleExpertGate::new(N_RULE_EXPERTS, FEATURE_DIM, &mut rng);
        let fusion = Fusion::new();
        let meta = MetaController::new(&mut rng, 1024);
        let hw = HardwareAdapter::new();
        let drift = DriftMonitor::new(8);
        let cognition = CognitiveCalibrator::new();

        // The MCTS shell carries its own search-side copies of f_θ / g_φ.
        let mcts = Mcts::new(
            f_theta.clone(),
            g_phi.clone(),
            RuleEngine,
            Rng::new(cfg.seed ^ 0xBEEF),
        );
        let lfcs = LfcsScheduler::new(8);

        TrainingEngine {
            cfg,
            rng,
            backbone,
            trunk: None,
            titans,
            lora,
            router,
            f_theta,
            g_phi,
            d_psi,
            rule_gate,
            fusion,
            meta,
            hw,
            drift,
            cognition,
            mcts,
            lfcs,
            version: 1,
        }
    }

    /// Compose the final feature `F_final = α·F_bb + (1-α)·(F_adapt ⊙ F_Titans)`.
    /// `planes` (22 × board² unpacked) selects the real CNN+Swin backbone
    /// when loaded; otherwise the frozen linear stub consumes `raw`.
    fn compose_final_feature(&mut self, raw: &[f32], planes: Option<&[f32]>) -> (Vec<f32>, f32) {
        let f_bb = match (planes, self.trunk.as_mut()) {
            (Some(p), Some(trunk)) => trunk.forward(p),
            _ => self.backbone.forward(raw),
        };
        let (f_tit, surprise) = self.titans.correct(&f_bb);
        let f_adapt = self.lora.adapt(0, &f_bb);
        let f_final: Vec<f32> = f_bb
            .iter()
            .zip(&f_tit)
            .zip(&f_adapt)
            .map(|((a, t), ad)| FEATURE_ALPHA * a + (1.0 - FEATURE_ALPHA) * ad * t)
            .collect();
        (f_final, surprise)
    }

    /// Build the router feedback vector (a proxy for short-term branch winrates).
    fn feedback(&self, wr: f32) -> Vec<f32> {
        let rates = self.lora.win_rates();
        let mut fb = Vec::with_capacity(FEEDBACK_DIM);
        fb.push(wr);
        fb.extend(rates.iter().take(3).cloned());
        fb.push(self.meta.net.forward(&[wr, 0.5, 0.5])[0]);
        while fb.len() < FEEDBACK_DIM {
            fb.push(0.0);
        }
        fb.truncate(FEEDBACK_DIM);
        fb
    }

    /// Training path: one npz sample drives every trainable module and
    /// accumulates its real loss into `losses`.
    pub fn train_on_sample(&mut self, s: &Sample, losses: &mut ModuleLosses) {
        let raw = extract_raw_feature(s);
        // Real backbone path: unpack the KataGo-packed planes (big-endian
        // within byte, point i → bit 7 − i%8) and run the CNN+Swin body.
        let planes = self.trunk.as_ref().map(|_| s.unpacked_planes());
        let (f_final, surprise) = self.compose_final_feature(&raw, planes.as_deref());
        losses.titans += surprise;

        let wr = s
            .global_target
            .first()
            .copied()
            .unwrap_or(0.5)
            .clamp(0.0, 1.0);
        let fb = self.feedback(wr);
        let w = self.router.route(&f_final, &fb);

        // f_θ: KL against the normalised visit distribution (Pipeline 2).
        // Tree state (§3.4): root-node encoding from the sample's search
        // budget; per-node visit/Q statistics arrive with the full MCTS tree.
        let tree = build_tree_state(&[], 0.0, 0.0, 0, self.cfg.simulations as f32, 0.0);
        let visit = normalize_policy(&s.policy_target);
        losses.f_theta += self.f_theta.train_forward(&f_final, &tree, &visit);

        // g_φ: hybrid supervision (Pipeline 3). Anchor is a rule-engine proxy.
        let anchor = s.global_target.get(0).copied().unwrap_or(0.5) * 2.0 - 1.0;
        losses.g_phi += self.g_phi.train_forward(&f_final, &s.value_target, anchor);

        // d_ψ: supervised against a decision-flip proxy (Pipeline 4).
        let branch_vals: Vec<f32> = w.iter().take(N_BRANCHES).map(|x| x * 2.0 - 1.0).collect();
        let summary = TreeSummary {
            branch_values: branch_vals,
            uncertainty: 0.25,
            lambda_sparse: 0.5,
            simulations: self.cfg.simulations,
        };
        let flip = s.global_target.get(1).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
        losses.d_psi += self.d_psi.train_forward(&summary, flip);

        // rule experts: BCE against a legality label (Algorithm 3).
        let legal_label = true;
        losses.rule_expert += self
            .rule_gate
            .experts
            .iter()
            .map(|e| e.train_forward(&f_final, legal_label))
            .sum::<f32>()
            / self.rule_gate.count() as f32;

        // routing: differentiable win-rate alignment (Algorithm 2, line 11; the
        // paper's Spearman bid objective is non-differentiable, cross-entropy
        // against the normalised win rates is its smooth prototype surrogate).
        losses.routing += self.router.train_forward(&f_final, &fb, &self.lora.win_rates());

        // meta-controller: Algorithm 8 inner loop — (re)sample a hardware
        // task (an active one is closed with its outer update first), act,
        // and consume this sample's physical feedback (win rate vs the 0.5
        // baseline as the prototype's consequence signal).
        self.meta.begin_task(&mut self.rng, self.cfg.learning_rate * META_OUTER_LR_SCALE);
        let _ = self.meta.act();
        let fb = ((wr - 0.5) * 2.0).clamp(-1.0, 1.0);
        losses.meta += self.meta.feedback_update(fb, Self::lr_meta_inner()) * 0.01;

        // cognition: L_calib on (proxy) novel positions (Algorithm 9).
        let g_pred = self.g_phi.value_head.forward(&f_final)[0].tanh();
        let g_frozen = self.g_phi.frozen_value(&f_final);
        let novel = self.cognition.is_novel(0.1, 0.9);
        losses.cognition += self.cognition.calibrate(g_pred, g_frozen, novel);

        // EI updates. The core networks (f_θ, g_φ, d_ψ, router) apply the
        // gradients their `train_forward` accumulated — real SGD, scaled by the
        // previous round's drift monitor. The rest keep placeholder steps.
        let lr = self.cfg.learning_rate;
        let ds = |i: usize| self.drift.lr_scale.get(i).copied().unwrap_or(1.0);
        self.f_theta.step(lr * ds(0));

        // f_θ §3.4 residual pieces (Algorithm 3), run *after* the KL SGD step
        // because their per-term `forward_train` would zero the cached KL
        // gradient otherwise.
        // Depth consistency (line 17): π̃^(ℓ) vs the stop-gradient search
        // target, λ_depth = 0.1 folded inside the module.
        losses.f_theta +=
            self.f_theta.depth_consistency(&f_final, 0, DEPTH_CONSISTENCY_TERMS, &visit, lr * ds(0));
        // γ_θ EI (line 5): drive the backpropagated anchored value toward the
        // sample's value target (territory mean / 120). The shell exercises a
        // single aggregated edge (q = 0, n = 1); depth/q_var inputs are root
        // placeholders until the full MCTS tree lands.
        let vt = s.value_target.iter().map(|&x| x as f32).sum::<f32>()
            / s.value_target.len().max(1) as f32
            / 120.0;
        losses.f_theta +=
            self.f_theta.train_decay(0.0, 0.25, 0.0, 1.0, anchor, vt.clamp(-1.0, 1.0), lr * ds(0));
        self.g_phi.step(lr * ds(1));
        self.d_psi.step(lr * ds(2));
        self.router.step(lr * ds(3));
        self.titans.step(lr);
        self.rule_gate.step(lr);
        self.meta.step(lr);
        for b in self.lora.branches.iter_mut() {
            b.step(lr);
        }
    }

    /// Inner-loop learning rate for the meta-controller's immediate-feedback
    /// updates (π_task), kept below the module lr so one bad sample cannot
    /// overwrite the meta-initialisation's structure.
    fn lr_meta_inner() -> f32 {
        0.01
    }

    /// Inference path: exercise the search-side modules on one live position
    /// at the given game `depth` (feeds the §3.4 tree-state encoding).
    /// `last_moves` are the moves that led to this position, newest first
    /// (KataGo V7 planes 9–13); `prev`/`prev2` are the boards one and two
    /// plies ago (ladder planes 15/16). Both only feed the real backbone.
    pub fn inference_pass(
        &mut self,
        board: &Board,
        depth: usize,
        last_moves: &[crate::go::board::Move],
        prev: &Board,
        prev2: &Board,
    ) -> InferencePassStats {
        let f = board_to_feature(board);
        // Real backbone path: decode the live board into the KataGo V7
        // 22-plane input (go::features); the stub path keeps the coarse
        // board_to_feature vector.
        let planes = self.trunk.as_ref().map(|_| {
            crate::go::features::board_to_planes_v7(board, last_moves, prev, prev2)
        });
        let (f_final, _) = self.compose_final_feature(&f, planes.as_deref());
        let wr = self.lora.win_rates().iter().sum::<f32>() / N_BRANCHES as f32;
        let fb = self.feedback(wr);
        let w = self.router.route(&f_final, &fb);
        let header_scores = self.router.header_scores(&f_final);

        // LFCS: activate modules by routing header, stage a pinned slot.
        let activated = self.lfcs.activate(&header_scores, 0.1);
        self.lfcs.pin_slot(0, w.clone());

        // MCTS shell: f_θ selection + g_φ look-ahead per branch.
        let (branches, summary, _visit) = self.mcts.search(
            board,
            &f_final,
            self.lora.count(),
            self.cfg.simulations,
            depth,
        );

        // Rule-expert compliance gate (one-vote veto) over the candidates.
        // The gate activates on its own routing headers (§3.5.2.2), not the
        // branches' — `header_scores` above feeds LFCS branch activation only.
        let compliant = self.rule_gate.check(&f_final);
        let results: Vec<BranchResult> =
            branches.into_iter().map(|mut b| {
                b.compliant = compliant;
                b
            }).collect();
        let n_compliant = results.iter().filter(|b| b.compliant).count();

        // LFCS: stage the fused summary into a second pinned slot.
        self.lfcs.pin_slot(1, summary.to_vec());

        // Fusion (weighted product + DFPN override).
        let fused = self.fusion.fuse(&results, summary.lambda_sparse);

        // Decision + proactive budget negotiation.
        let (_, budget) = self.d_psi.decide(&summary);
        let hw = self.hw.state();
        let resp = self.meta.process(&budget, &hw);

        // Reflect the hardware/PSI feedback into the adapter + meta-controller.
        self.hw.set_psi_level(if resp.approved { 0 } else { 1 });
        let _ = activated.len();

        InferencePassStats {
            activated: self.lfcs.activated_count(),
            compliant: n_compliant,
            p_win: fused.p_win,
        }
    }

    /// One full Algorithm-11 round over a training batch + a synthetic game.
    pub fn epoch(&mut self, samples: &[Sample], game: &RandomGame, epoch_idx: usize) -> EpochStats {
        // Phase 1: re-extract routing headers at the start of the round
        // (Algorithm 11: all expert blocks, including the rule experts).
        self.router.reextract_headers(&mut self.rng);
        self.rule_gate.reextract_headers(&mut self.rng);
        self.drift.reset_scales();

        // Phase 2: independent EI training on real data.
        let mut acc = ModuleLosses::default();
        for s in samples {
            let mut l = ModuleLosses::default();
            self.train_on_sample(s, &mut l);
            acc.add(&l);
        }
        acc.scale(1.0 / samples.len().max(1) as f32);

        // Phase 3/3.5/3.6: inference path over early game positions. The
        // search-side f_θ/g_φ are refreshed from the just-trained networks so
        // the inference path uses the current weights.
        self.mcts.refresh(&self.f_theta, &self.g_phi);
        let mut activated_total = 0usize;
        for (depth, pos) in game.positions.iter().take(8).enumerate() {
            // positions[depth] was reached by moves[..depth]; the V7 plane
            // history wants them newest-first, capped at five.
            let last_moves: Vec<crate::go::board::Move> =
                game.moves[..depth].iter().rev().take(5).copied().collect();
            // KataGo's prevBoard/prevPrevBoard for ladder planes 15/16: the
            // boards one and two plies ago (the current board when the
            // history is shorter).
            let prev = if depth >= 1 { &game.positions[depth - 1] } else { pos };
            let prev2 = if depth >= 2 { &game.positions[depth - 2] } else { prev };
            let stats = self.inference_pass(pos, depth, &last_moves, prev, prev2);
            activated_total += stats.activated;
        }

        // Rule engine scores the synthetic game's final position (Chinese area
        // scoring, no agreed dead stones for a random pass-ended game).
        let final_pos = game.positions.last().unwrap();
        let game_score = score(final_pos, &[], ScoringRule::Area, DEFAULT_KOMI);
        let game_winner = winner(final_pos, &[], ScoringRule::Area, DEFAULT_KOMI);

        // Phase 4: distribution-drift monitor.
        let module_outputs = vec![
            vec![acc.f_theta],
            vec![acc.g_phi],
            vec![acc.d_psi],
            vec![acc.routing],
            vec![acc.rule_expert],
            vec![acc.titans],
            vec![acc.meta],
            vec![acc.cognition],
        ];
        let lr_scale = self.drift.evaluate(&module_outputs).to_vec();
        let _ = lr_scale; // (would scale each module's next-round lr)

        // Phase 6: frozen-evaluator snapshot.
        self.g_phi.snapshot_frozen();

        // Phase 7: Algorithm 8 line 23-24 — close the task left open by the
        // round's samples with its accumulated feedback as the adaptation
        // signal, meta-updating π_meta (the round's outer-loop step).
        self.meta.end_task(self.cfg.learning_rate * META_OUTER_LR_SCALE);
        self.meta.temperature = 1.0; // re-raise exploration for the next round

        let steps = self.f_theta.steps()
            + self.g_phi.steps()
            + self.d_psi.steps()
            + self.router.steps()
            + self.titans.steps()
            + self.rule_gate.steps()
            + self.meta.steps();

        EpochStats {
            epoch: epoch_idx,
            samples: samples.len(),
            losses: acc,
            steps,
            activated: activated_total,
            game_score: Some(game_score),
            game_winner,
        }
    }

    /// Total parameters across the trainable modules (including the real
    /// backbone body when loaded — it replaces the stub in the dataflow).
    pub fn total_params(&self) -> usize {
        let stub = match &self.trunk {
            Some(t) => t.param_count(),
            None => self.backbone.param_count(),
        };
        stub
            + self.titans.param_count()
            + self.router.param_count()
            + self.f_theta.param_count()
            + self.g_phi.param_count()
            + self.d_psi.param_count()
            + self.rule_gate.param_count()
            + self.meta.param_count()
            + self.lora.branches.iter().map(|b| b.param_count()).sum::<usize>()
    }

    /// Count of distinct top-level module units in the engine.
    pub fn module_count(&self) -> usize {
        // backbone, titans, lora, router, f_θ, g_φ, d_ψ, rule_gate, fusion,
        // meta, hw, drift, cognition, mcts, lfcs
        15
    }
}
