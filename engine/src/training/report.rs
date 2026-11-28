//! Aggregated training results.

use crate::go::Color;
use crate::types::ModuleLosses;

/// Per-round (epoch) statistics.
#[derive(Debug, Clone)]
pub struct EpochStats {
    pub epoch: usize,
    pub samples: usize,
    pub losses: ModuleLosses,
    /// Total training steps taken across all modules this round (the core
    /// networks do real SGD; auxiliary modules count placeholder steps).
    pub steps: u64,
    /// SG-MAS entries live after the inference path of this round.
    pub sgmas_entries: usize,
    /// Sum of modules activated by LFCS across the inference positions.
    pub activated: usize,
    /// Chinese-rule area score `(black, white)` of the synthetic game's final
    /// position (the rule engine participating in the data flow).
    pub game_score: Option<(f32, f32)>,
    /// Winner of that final position, if decisive.
    pub game_winner: Option<Color>,
}

/// The full run report.
#[derive(Debug, Clone)]
pub struct TrainingReport {
    pub epochs: Vec<EpochStats>,
    /// Total trainable parameters across all modules.
    pub total_params: usize,
    pub module_count: usize,
    pub samples_total: usize,
}

impl std::fmt::Display for TrainingReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "STARGO prototype — {} modules, {} params, {} samples over {} rounds\n",
            self.module_count, self.total_params, self.samples_total, self.epochs.len()
        )?;
        for e in &self.epochs {
            write!(
                f,
                "  round {:>2}: f_θ={:.4} g_φ={:.4} d_ψ={:.4} route={:.4} rule={:.4} titans={:.4} | steps={} sgmas={} activated={}\n",
                e.epoch,
                e.losses.f_theta,
                e.losses.g_phi,
                e.losses.d_psi,
                e.losses.routing,
                e.losses.rule_expert,
                e.losses.titans,
                e.steps,
                e.sgmas_entries,
                e.activated,
            )?;
            if let Some((b, w)) = e.game_score {
                let win = match e.game_winner {
                    Some(Color::Black) => "B",
                    Some(Color::White) => "W",
                    None => "=",
                };
                write!(f, "         game: area {b:.1} : {w:.1} ({win})\n")?;
            }
        }
        Ok(())
    }
}
