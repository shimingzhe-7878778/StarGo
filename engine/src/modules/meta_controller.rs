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

//! Meta-controller (paper §3.11, Algorithm 8): meta-learned physical-feedback
//! scheduler over randomized hardware tasks.
//!
//! Two loops, per the 2026-12-11 paper revision:
//!
//! - **Inner loop** — immediate-feedback RL: each meta-episode samples a
//!   hardware task (quota `α ~ U[α_min, α_max]`, line 2); the policy π_task
//!   starts as a *copy* of the meta-initialisation (line 6). Every scheduling
//!   action is updated by its own physical consequence — cross-entropy
//!   reinforcement (+1) or suppression (−1) on the sampled action (lines
//!   12-16) — **not** a cumulative-return policy gradient. Actions are
//!   sampled from a softmax at a decaying temperature (line 9), floored so
//!   exploration never locks into an early suboptimal schedule.
//! - **Outer loop** — fast-adaptation objective: after the inner loop ends,
//!   the task's adaptation score (line 23) drives a meta-gradient on the
//!   *initialisation* (line 24), in π_task's preference space: well-adapted
//!   tasks reinforce the init's direction, poorly-adapted ones dampen it, so
//!   the init converges toward states that adapt quickly on new quotas.
//!
//! Also implements the buffer pool management (lines 5, 17-21: PSI shrinking
//! by δ = 10% of the current pool, circuit breaker at the worst level) and
//! the live arbitration path ([`MetaController::process`]) used by inference.
//!
//! Hardware-task proxy: the prototype has no real cgroups quota
//! randomisation, so a task's "environment" is a deterministic pseudo-random
//! state vector seeded from the sampled α (reproducible per paper P5).
//! Swapping in the real `crate::hardware::HardwareState` replaces only
//! [`MetaController::task_state`].

use crate::nn::Mlp;
use crate::rng::Rng;
use crate::types::{BudgetRequest, BudgetResponse, HardwareState};

use super::{StepTracker, Trainable};

/// Scheduling actions (Algorithm 8 line 8): approve the budget request,
/// defer it, deny it, or escalate (request more compute from the pool).
pub const N_ACTIONS: usize = 4;
pub const ACTION_APPROVE: usize = 0;
pub const ACTION_DEFER: usize = 1;
pub const ACTION_DENY: usize = 2;
pub const ACTION_ESCALATE: usize = 3;

#[derive(Debug, Clone)]
pub struct MetaController {
    /// Meta-initialisation π_meta — the only network the outer loop edits.
    pub net: Mlp,
    /// Shared buffer pool size (search).
    pub buffer_pool: usize,
    /// δ: fraction of the pool shrunk on a PSI warning (paper: 10%).
    pub pool_delta_frac: f32,
    /// Quota range [α_min, α_max] for the meta-training task distribution
    /// (Principle 3 / Algorithm 8 line 2).
    pub alpha_range: (f32, f32),
    /// Softmax temperature for action sampling; decays by `tau_decay` per
    /// inner update, floored at `tau_min` (Algorithm 8 line 9).
    pub temperature: f32,
    pub tau_min: f32,
    pub tau_decay: f32,
    /// Inner-loop policy π_task (Algorithm 8 line 6): a copy of π_meta.
    pi_task: Option<Mlp>,
    /// Per-task bookkeeping (lines 2-3, 12-16, 23).
    task: Option<TaskState>,
    tracker: StepTracker,
}

#[derive(Debug, Clone)]
struct TaskState {
    /// Sampled quota α defining this hardware task (line 2).
    alpha: f32,
    /// Environment state vector derived from α (the cgroups proxy).
    state: [f32; 3],
    /// The π_task state from which the last action was sampled (needed by
    /// the inner-loop cross-entropy update and the outer-loop meta-gradient).
    last_state: [f32; 3],
    /// Index of the last sampled action (line 9).
    last_action: usize,
    /// Accumulated immediate feedback over the task's steps (lines 12-16).
    feedback_sum: f32,
    feedback_n: usize,
}

impl MetaController {
    pub fn new(rng: &mut Rng, pool_size: usize) -> Self {
        MetaController {
            // §4.5: 4-layer MLP, hidden dimension 256 (input: hardware state;
            // output: N_ACTIONS scheduling preferences). He init: the deep
            // 256-wide stack would explode under the generic Mlp::new scale
            // and saturate the action softmax.
            net: Mlp::new_he(&[3, 256, 256, 256, N_ACTIONS], rng),
            buffer_pool: pool_size,
            pool_delta_frac: 0.1,
            alpha_range: (0.1, 0.9),
            temperature: 1.0,
            tau_min: 0.2,
            tau_decay: 0.9,
            pi_task: None,
            task: None,
            tracker: StepTracker::default(),
        }
    }

    /// The hardware-task environment proxy (line 8): a deterministic
    /// pseudo-random state vector seeded from the quota α, so a given α always
    /// yields the same "machine" (reproducibility, paper P5). Replaced by the
    /// real hardware projection when cgroups integration lands.
    fn task_state(alpha: f32) -> [f32; 3] {
        let bits = (alpha.clamp(0.0, 1.0) * 4096.0) as u64;
        let h = bits
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(23)
            ^ (bits >> 7);
        [
            ((h & 0xFF) as f32 / 255.0),         // utilisation proxy
            (((h >> 8) & 0xFF) as f32 / 255.0),  // contention proxy
            (((h >> 16) & 0xFF) as f32 / 255.0), // PSI pressure proxy
        ]
    }

    // ------------------------------------------------------------------
    // Algorithm 8 meta-training loop (prototype: per training round)
    // ------------------------------------------------------------------

    /// Lines 2-6: sample a hardware task and start the inner loop — π_task
    /// becomes a fresh copy of the meta-initialisation. If a task is already
    /// active (the prototype's per-sample call pattern), it is closed first
    /// via [`Self::end_task`] so no feedback is silently dropped.
    pub fn begin_task(&mut self, rng: &mut Rng, meta_lr: f32) {
        if self.task.is_some() {
            self.end_task(meta_lr);
        }
        let alpha = rng.range_f32(self.alpha_range.0, self.alpha_range.1);
        let state = Self::task_state(alpha);
        self.pi_task = Some(self.net.clone());
        self.task = Some(TaskState {
            alpha,
            state,
            last_state: state,
            last_action: ACTION_DEFER,
            feedback_sum: 0.0,
            feedback_n: 0,
        });
    }

    /// Lines 8-9: sample an action from π_task at the current (decaying)
    /// temperature. Returns the action index.
    pub fn act(&mut self) -> usize {
        let (state, action) = {
            let Some(pi) = self.pi_task.as_ref() else {
                return ACTION_DEFER; // no active task: safe default
            };
            let Some(task) = self.task.as_ref() else {
                return ACTION_DEFER;
            };
            let prefs = pi.forward(&task.state);
            (task.state, softmax_sample(&prefs, self.temperature, task.alpha))
        };
        if let Some(task) = self.task.as_mut() {
            task.last_state = state;
            task.last_action = action;
        }
        action
    }

    /// Lines 12-16: immediate-feedback update of π_task. `feedback > 0`
    /// reinforces the sampled action (cross-entropy pull toward its
    /// preference); `feedback ≤ 0` suppresses it. Each action is updated by
    /// its own physical consequence — no cumulative return, no trajectory
    /// discounting. Returns the applied loss magnitude for reporting.
    pub fn feedback_update(&mut self, feedback: f32, lr: f32) -> f32 {
        let Some(task) = self.task.as_mut() else {
            return 0.0;
        };
        let Some(pi) = self.pi_task.as_mut() else {
            return 0.0;
        };
        let state = task.last_state;
        let action = task.last_action;
        // Forward through π_task to cache activations, then push the
        // preference-space gradient: reinforce -> toward the sampled action's
        // preference, suppress -> away. Cross-entropy form:
        //   dL/dprefs = -sign(feedback) * (e_a - softmax(prefs))
        let prefs = pi.forward_train(&state);
        let prob = softmax_vec(&prefs, self.temperature.max(self.tau_min));
        let sign = if feedback > 0.0 { 1.0 } else { -1.0 };
        let mut delta = vec![0.0f32; prefs.len()];
        for (i, p) in prob.iter().enumerate() {
            let target = if i == action { 1.0 } else { 0.0 };
            delta[i] = -sign * (target - p);
        }
        let norm: f32 = delta.iter().map(|d| d * d).sum::<f32>().sqrt().max(1e-8);
        for d in delta.iter_mut() {
            *d *= lr / norm;
        }
        pi.backward_train(&delta);
        pi.apply_update(1.0);
        task.feedback_sum += feedback;
        task.feedback_n += 1;
        // Line 9 (temperature schedule): decay after every inner update.
        self.temperature = (self.temperature * self.tau_decay).max(self.tau_min);
        norm
    }

    /// Lines 18-21: PSI warning handling — shrink the pool by δ of the
    /// *current* size; at the worst level the circuit breaker trips and
    /// freezes approvals (pool emptied -> `process` denies everything).
    pub fn on_psi_warning(&mut self, level: u8) {
        if level == 0 {
            return;
        }
        self.buffer_pool =
            (self.buffer_pool as f32 * (1.0 - self.pool_delta_frac)).max(0.0) as usize;
        if level >= 2 {
            self.buffer_pool = 0;
        }
    }

    /// Lines 23-24: end the task and run the outer loop. The adaptation
    /// score is the prototype's per-task feedback mean, amplified for tight
    /// quotas (a hard task that still earned positive feedback adapted well).
    /// The meta-gradient direction is the π_task-vs-π_meta preference drift
    /// on the task's state: positive score reinforces the init along that
    /// drift (it adapts well from here), negative score dampens it.
    /// Returns the adaptation score.
    pub fn end_task(&mut self, meta_lr: f32) -> f32 {
        let Some(task) = self.task.take() else {
            return 0.0;
        };
        let Some(pi) = self.pi_task.take() else {
            return 0.0;
        };
        let adapted = if task.feedback_n > 0 {
            task.feedback_sum / task.feedback_n as f32
        } else {
            0.0
        };
        let score = adapted * (1.0 - 0.5 * task.alpha);

        if meta_lr > 0.0 && score != 0.0 {
            // Outer-loop meta-gradient in preference space (Algorithm 8 line
            // 24): the drift between the adapted π_task and the init tells
            // which way preferences moved when the task adapted; a positive
            // score reinforces that direction on π_meta, a negative one
            // dampens it. Implemented as one SGD step on the *last layer's*
            // bias along the (sign-scaled, unit-normalised) drift vector.
            let adapted_prefs = pi.forward(&task.state);
            let init_prefs = self.net.forward(&task.state);
            let drift: Vec<f32> = adapted_prefs
                .iter()
                .zip(init_prefs.iter())
                .map(|(a, b)| a - b)
                .collect();
            let norm: f32 = drift.iter().map(|d| d * d).sum::<f32>().sqrt().max(1e-8);
            let dir: Vec<f32> = drift.iter().map(|d| score.signum() * d / norm).collect();
            self.net.meta_bias_step(&dir, meta_lr);
        }
        self.tracker.tick();
        score
    }

    // ------------------------------------------------------------------
    // Live inference path (policy-aware arbitration)
    // ------------------------------------------------------------------

    /// Arbitrate a budget request against hardware state, the learned policy,
    /// and the buffer pool. The action is sampled from π_meta's softmax at a
    /// conservative temperature (§3.11: deployment keeps exploring).
    pub fn process(&mut self, req: &BudgetRequest, hw: &HardwareState) -> BudgetResponse {
        let need = req.extra_simulations;
        // State layout matches the task proxy: [PSI pressure, idle capacity,
        // load] — the three dims the 3-input network was shaped for.
        let state = [hw.psi_level as f32 / 2.0, 1.0 - hw.free_frac, hw.load];
        let prefs = self.net.forward(&state);
        let action = softmax_sample(&prefs, 0.5, (hw.psi_level as u64 * 7919 + 13) as f32);
        let approved = match action {
            ACTION_APPROVE => need > 0 && need <= self.buffer_pool && hw.psi_level < 2,
            ACTION_ESCALATE => {
                // Escalation: try to grow the pool within the quota headroom.
                let grow = (self.buffer_pool / 10).max(1);
                self.buffer_pool = self.buffer_pool.saturating_add(grow);
                need > 0 && need <= self.buffer_pool && hw.psi_level < 2
            }
            _ => false, // DEFER / DENY
        };
        if approved {
            self.buffer_pool -= need;
        }
        BudgetResponse {
            approved,
            allocated: if approved { need } else { 0 },
        }
    }
}

/// Cross-entropy-free categorical sampler: temperature-scaled softmax over
/// `prefs`, sampled with the task's α as the entropy source (deterministic
/// per task — paper P5). Degenerate inputs fall back to argmax.
fn softmax_sample(prefs: &[f32], temperature: f32, seed: f32) -> usize {
    if prefs.is_empty() {
        return 0;
    }
    if temperature <= 0.0 || !seed.is_finite() {
        return argmax(prefs);
    }
    let t = temperature.max(1e-6);
    let m = prefs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = prefs.iter().map(|&p| ((p - m) / t).exp()).collect();
    let total: f32 = exps.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        return argmax(prefs);
    }
    // Golden-ratio low-discrepancy sequence in (0, 1): deterministic per seed.
    let u = {
        let mut x = (seed * 1000.0).abs() + 0.5;
        x = x.fract();
        (x * 0.618_033_988_75 + 0.381_966_011_25) % 1.0
    };
    let mut r = u * total;
    for (i, e) in exps.iter().enumerate() {
        r -= e;
        if r <= 0.0 {
            return i;
        }
    }
    prefs.len() - 1
}

fn softmax_vec(prefs: &[f32], temperature: f32) -> Vec<f32> {
    if prefs.is_empty() {
        return Vec::new();
    }
    let t = temperature.max(1e-6);
    let m = prefs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = prefs.iter().map(|&p| ((p - m) / t).exp()).collect();
    let total: f32 = exps.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        return vec![1.0 / prefs.len() as f32; prefs.len()];
    }
    exps.iter().map(|e| e / total).collect()
}

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mc(seed: u64) -> MetaController {
        let mut rng = Rng::new(seed);
        MetaController::new(&mut rng, 1024)
    }

    /// Algorithm 8 lines 2-6: begin_task samples α in range and copies π_meta
    /// into π_task (identical preferences at task start).
    #[test]
    fn task_starts_from_meta_copy() {
        let mut rng = Rng::new(1);
        let mut m = mc(7);
        m.begin_task(&mut rng, 0.0);
        let (alpha, state) = {
            let t = m.task.as_ref().unwrap();
            (t.alpha, t.state)
        };
        let init_prefs = m.net.forward(&state);
        let task_prefs = m.pi_task.as_ref().unwrap().forward(&state);
        for (a, b) in init_prefs.iter().zip(task_prefs.iter()) {
            assert!((a - b).abs() < 1e-6, "π_task must start as a copy of π_meta");
        }
        let (lo, hi) = m.alpha_range;
        assert!(
            alpha >= lo && alpha <= hi,
            "sampled α {alpha} outside quota range [{lo}, {hi}]"
        );
    }

    /// Lines 9 + temperature schedule: act() samples within range and the
    /// temperature decays toward the floor after each feedback update.
    #[test]
    fn action_sampling_and_tau_decay() {
        let mut rng = Rng::new(2);
        let mut m = mc(9);
        m.begin_task(&mut rng, 0.0);
        let t0 = m.temperature;
        let a = m.act();
        assert!(a < N_ACTIONS);
        m.feedback_update(1.0, 0.01);
        assert!(
            m.temperature < t0 && m.temperature >= m.tau_min,
            "temperature must decay within [tau_min, 1): {} vs {}",
            m.temperature,
            t0
        );
        // Floor holds even after many updates.
        for _ in 0..50 {
            m.act();
            m.feedback_update(-1.0, 0.01);
        }
        assert!((m.temperature - m.tau_min).abs() < 1e-6);
    }

    /// Lines 12-16: positive feedback raises the sampled action's preference
    /// in π_task; negative feedback lowers it (immediate, single-step).
    #[test]
    fn feedback_reinforces_and_suppresses() {
        let mut rng = Rng::new(3);
        let mut m = mc(11);
        m.begin_task(&mut rng, 0.0);
        // Pin the task's own state so both directions are measured on the
        // same input (the environment the feedback describes).
        let state = m.task.as_ref().unwrap().state;
        let a = m.act();

        let pref_of = |mc: &MetaController, act: usize| mc.pi_task.as_ref().unwrap().forward(&state)[act];

        // Reinforce: feed back +1 on the sampled action; its preference rises.
        let before = pref_of(&m, a);
        for _ in 0..5 {
            m.task.as_mut().unwrap().last_state = state;
            m.task.as_mut().unwrap().last_action = a;
            m.feedback_update(1.0, 0.05);
        }
        let after = pref_of(&m, a);
        assert!(after > before, "reinforced preference must rise: {before} -> {after}");

        // Suppress: a fresh copy of the same init, feedback -1; falls.
        let mut m2 = mc(11);
        m2.begin_task(&mut rng, 0.0);
        m2.task.as_mut().unwrap().last_state = state;
        m2.task.as_mut().unwrap().last_action = a;
        let before2 = pref_of(&m2, a);
        for _ in 0..5 {
            m2.task.as_mut().unwrap().last_state = state;
            m2.task.as_mut().unwrap().last_action = a;
            m2.feedback_update(-1.0, 0.05);
        }
        let after2 = pref_of(&m2, a);
        assert!(after2 < before2, "suppressed preference must fall: {before2} -> {after2}");
    }

    /// Lines 18-21: PSI shrinks the pool by δ of the current size; level ≥ 2
    /// trips the circuit breaker (pool emptied -> process denies).
    #[test]
    fn psi_shrink_and_breaker() {
        let mut m = mc(13);
        m.on_psi_warning(1);
        assert_eq!(m.buffer_pool, (1024.0 * 0.9) as usize);
        m.on_psi_warning(2);
        assert_eq!(m.buffer_pool, 0, "circuit breaker must empty the pool");
        let req = BudgetRequest {
            urgency: 0.5,
            extra_simulations: 10,
        };
        let hw = HardwareState {
            free_frac: 0.5,
            psi_level: 0,
            load: 0.5,
        };
        let resp = m.process(&req, &hw);
        assert!(!resp.approved, "empty pool must deny regardless of action");
    }

    /// Lines 23-24: end_task meta-updates π_meta — a strongly positive task
    /// must move the initialisation's preferences away from their start.
    #[test]
    fn outer_loop_moves_init() {
        let mut rng = Rng::new(4);
        let mut m = mc(17);
        let state = MetaController::task_state(0.3);
        let before = m.net.forward(&state);
        m.begin_task(&mut rng, 0.0);
        // Drive the inner loop hard with positive feedback.
        for _ in 0..10 {
            m.act();
            let a = m.task.as_ref().unwrap().last_action;
            m.task.as_mut().unwrap().last_state = state;
            m.task.as_mut().unwrap().last_action = a;
            m.feedback_update(1.0, 0.05);
        }
        let score = m.end_task(0.5);
        assert!(score != 0.0, "feedback-driven task must produce a score");
        let after = m.net.forward(&state);
        let moved = before
            .iter()
            .zip(after.iter())
            .any(|(b, a)| (a - b).abs() > 1e-6);
        assert!(moved, "outer loop must move π_meta's preferences");
        assert!(m.pi_task.is_none() && m.task.is_none(), "task must be closed");
    }

    /// Re-entrancy: begin_task while a task is active closes it (no panic,
    /// no dropped feedback) — the per-sample call pattern in train_on_sample.
    #[test]
    fn begin_task_closes_previous() {
        let mut rng = Rng::new(5);
        let mut m = mc(19);
        m.begin_task(&mut rng, 0.0);
        m.feedback_update(1.0, 0.01);
        m.begin_task(&mut rng, 0.001); // must auto-close the first task
        assert!(m.task.is_some());
        assert_eq!(m.task.as_ref().unwrap().feedback_n, 0);
    }

    /// The task-state proxy is deterministic per α (paper P5) and varies
    /// across α values.
    #[test]
    fn task_state_deterministic_and_varied() {
        let a = MetaController::task_state(0.42);
        let b = MetaController::task_state(0.42);
        assert_eq!(a, b);
        let c = MetaController::task_state(0.77);
        assert_ne!(a, c);
        for v in a.iter().chain(c.iter()) {
            assert!((0.0..=1.0).contains(v), "state components must be in [0,1]");
        }
    }
}

impl Trainable for MetaController {
    fn name(&self) -> &'static str {
        "meta_controller"
    }
    fn param_count(&self) -> usize {
        self.net.param_count()
    }
    fn step(&mut self, _lr: f32) {
        // The meta-controller's real updates flow through the Algorithm 8
        // loop (feedback_update / end_task); `step` only advances the counter.
        self.tracker.tick();
    }
    fn steps(&self) -> u64 {
        self.tracker.get()
    }
}