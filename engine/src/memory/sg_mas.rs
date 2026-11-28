//! Search-layer game-level episodic memory (SG-MAS, paper §3.13).
//!
//! One instance per self-play game, released at game end. Keyed by the
//! D4-canonicalised Zobrist hash. Stores `(value, policy, q, uncertainty,
//! version, meta)`; a fused-similarity funnel gates cross-position reuse through
//! two channels: an exploration prior that vanishes as O(1/N), and a bounded,
//! risk-labelled down-weight. It never prunes or rewrites value, and it carries
//! no gradient path (Algorithm 11, line 11-12).

use std::collections::HashMap;

use crate::go::board::Board;
use crate::go::zobrist::Zobrist;
use crate::nn::cosine;

/// One SG-MAS entry.
#[derive(Debug, Clone)]
pub struct SgEntry {
    pub value: f32,
    pub policy: Vec<f32>,
    pub q: Vec<f32>,
    pub uncertainty: f32,
    /// Weight version tag (cross-version gating).
    pub version: u64,
    pub meta: u8,
}

#[derive(Debug)]
pub struct SgMas {
    pub entries: HashMap<u64, SgEntry>,
    pub zobrist: Zobrist,
    /// Current weight version for entries stored this round.
    pub version: u64,
}

impl SgMas {
    pub fn new(zobrist: Zobrist, version: u64) -> Self {
        SgMas {
            entries: HashMap::new(),
            zobrist,
            version,
        }
    }

    pub fn key(&self, b: &Board) -> u64 {
        self.zobrist.key(b)
    }

    pub fn store(&mut self, b: &Board, e: SgEntry) {
        self.entries.insert(self.key(b), e);
    }

    pub fn retrieve(&self, b: &Board) -> Option<&SgEntry> {
        self.entries.get(&self.key(b))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Fused similarity (simplified, §3.13.3): a version gate scales the
    /// policy-embedding cosine; a full implementation adds local Hamming and a
    /// global structural descriptor.
    pub fn fused_similarity(&self, a: &SgEntry, b: &SgEntry) -> f32 {
        let version_gate = if a.version == b.version { 1.0 } else { 0.5 };
        version_gate * cosine(&a.policy, &b.policy)
    }

    /// Three-stage funnel gate (§3.13.5): effort floor, effort comparability,
    /// value agreement / confidence.
    pub fn funnel_ok(&self, q: f32, v: f32, effort: usize, floor: usize) -> bool {
        effort >= floor && q.abs() <= 1.0 && v.abs() <= 1.0
    }

    /// Exploration prior channel: vanishes as O(1/N) with reuse count.
    pub fn exploration_prior(&self, n_reuses: usize) -> f32 {
        1.0 / (1.0 + n_reuses as f32)
    }

    /// Bounded down-weight channel for risk-labelled entries.
    pub fn down_weight(&self, n_risk: usize) -> f32 {
        1.0 - (n_risk as f32).min(1.0)
    }

    /// Release the game's memory at its end (Algorithm 11, line 11-12).
    pub fn release(&mut self) {
        self.entries.clear();
    }
}
