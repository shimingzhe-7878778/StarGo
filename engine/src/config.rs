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

//! Runtime configuration, parsed from command-line arguments.

use std::fmt::Write as _;

#[derive(Debug, Clone)]
pub struct Config {
    /// Path to a daily `.tgz` self-play archive to train on.
    pub archive: String,
    /// How many `.npz` files to stream from the archive (0 = all; a small
    /// number keeps prototype runs fast on the ~900 MB archives).
    pub max_npz: usize,
    /// Number of training rounds (Algorithm 11 epochs).
    pub epochs: usize,
    /// Learning rate for the core networks' hand-written SGD (f_θ, g_φ, d_ψ,
    /// router). 0.1 suits the small prototype nets; the full-size CNN+Swin
    /// reference implementation would use ~1e-3 with Adam.
    pub learning_rate: f32,
    /// Deterministic seed for the prototype PRNG (routing, MCTS, sampling).
    pub seed: u64,
    /// Number of self-play playouts simulated per sample during a round.
    pub simulations: usize,
    /// Path to a PyTorch-exported safetensors weight file (weight bridge).
    pub weights: Option<String>,
    /// Verify the weight bridge (load heads, replay the golden vector) and exit.
    pub verify_weights: bool,
    /// Path to an exported backbone safetensors file (CNN+Swin body). When
    /// set, the training path feeds real plane inputs through the Rust
    /// backbone instead of the linear stub.
    pub backbone_weights: Option<String>,
    /// Verify the backbone bridge (replay the golden plane vectors) and exit.
    pub verify_backbone: bool,
    /// GTP play-server mode (`--gtp`): serve the exported model to a GUI
    /// (Sabaki & co.) over stdin/stdout. Requires `inference_weights`.
    pub gtp: bool,
    /// Path to the unified inference safetensors file exported by
    /// `trainer/export_inference.py` (backbone + Titans + three heads).
    pub inference_weights: Option<String>,
    /// Verify the inference bridge (replay the golden plane+globals vectors
    /// through the full play network) and exit.
    pub verify_inference: bool,
    /// GTP: let `pass` compete as a genmove candidate (default: the policy's
    /// pass logit is suppressed unless no point move is legal — keeps games
    /// going while the model is weak).
    pub allow_pass: bool,
    /// GTP: default komi for a new board (7.5 = standard).
    pub komi: f32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            archive: "data/2026-01-01npzs.tgz".into(),
            max_npz: 4,
            epochs: 5,
            learning_rate: 0.1,
            seed: 42,
            simulations: 32,
            weights: None,
            verify_weights: false,
            backbone_weights: None,
            verify_backbone: false,
            gtp: false,
            inference_weights: None,
            verify_inference: false,
            allow_pass: false,
            komi: 7.5,
        }
    }
}

impl Config {
    pub fn from_args<I: Iterator<Item = String>>(args: I) -> Self {
        let mut c = Config::default();
        let mut it = args.peekable();
        while let Some(a) = it.next() {
            match a.as_str() {
                "--archive" | "-a" => {
                    if let Some(v) = it.next() {
                        c.archive = v;
                    }
                }
                "--max-npz" | "-n" => {
                    if let Some(v) = it.next() {
                        c.max_npz = v.parse().unwrap_or(0);
                    }
                }
                "--epochs" | "-e" => {
                    if let Some(v) = it.next() {
                        c.epochs = v.parse().unwrap_or(1);
                    }
                }
                "--lr" => {
                    if let Some(v) = it.next() {
                        c.learning_rate = v.parse().unwrap_or(1e-3);
                    }
                }
                "--seed" => {
                    if let Some(v) = it.next() {
                        c.seed = v.parse().unwrap_or(42);
                    }
                }
                "--simulations" | "-s" => {
                    if let Some(v) = it.next() {
                        c.simulations = v.parse().unwrap_or(32);
                    }
                }
                "--weights" | "-w" => {
                    if let Some(v) = it.next() {
                        c.weights = Some(v);
                    }
                }
                "--verify-weights" => {
                    c.verify_weights = true;
                }
                "--backbone-weights" => {
                    if let Some(v) = it.next() {
                        c.backbone_weights = Some(v);
                    }
                }
                "--verify-backbone" => {
                    c.verify_backbone = true;
                }
                "--gtp" => {
                    c.gtp = true;
                }
                "--inference-weights" => {
                    if let Some(v) = it.next() {
                        c.inference_weights = Some(v);
                    }
                }
                "--verify-inference" => {
                    c.verify_inference = true;
                }
                "--allow-pass" => {
                    c.allow_pass = true;
                }
                "--komi" => {
                    if let Some(v) = it.next() {
                        c.komi = v.parse().unwrap_or(7.5);
                    }
                }
                "--help" | "-h" => {
                    print_help();
                    std::process::exit(0);
                }
                other => log::warn!("config: ignoring unknown argument '{other}'"),
            }
        }
        c
    }

    pub fn summary(&self) -> String {
        let mut s = String::new();
        let _ = write!(
            s,
            "archive={} max_npz={} epochs={} lr={:.1e} seed={} simulations={}",
            self.archive, self.max_npz, self.epochs, self.learning_rate, self.seed, self.simulations
        );
        s
    }
}

fn print_help() {
    println!("stargo — STARGO training-program prototype\n\nUsage:\n  stargo [OPTIONS]\n\nOptions:\n  -a, --archive <PATH>      daily .tgz self-play archive (default: data/2026-01-01npzs.tgz)\n  -n, --max-npz <N>         number of .npz to stream, 0=all (default: 4)\n  -e, --epochs <N>          training rounds (default: 5)\n      --lr <F>              learning rate for core-net SGD (default: 0.1)\n      --seed <N>            PRNG seed (default: 42)\n  -s, --simulations <N>     self-play playouts per sample (default: 32)\n  -w, --weights <PATH>      PyTorch-exported safetensors weight file (weight bridge)\n      --verify-weights      load heads from --weights, replay the golden vector, compare against Python reference outputs, then exit\n      --backbone-weights <PATH>  exported CNN+Swin backbone safetensors (replaces the linear stub in the training path)\n      --verify-backbone     replay the golden plane vectors through the Rust backbone, then exit\n      --gtp                 GTP play server: serve the exported model to a GUI (Sabaki & co.) over stdin/stdout\n      --inference-weights <PATH>  unified inference safetensors from trainer/export_inference.py (backbone+Titans+heads; required by --gtp / --verify-inference)\n      --verify-inference    replay the golden (planes, globals) vectors through the full play network, then exit\n      --allow-pass          GTP: let pass compete as a genmove candidate (default: suppressed while point moves exist)\n      --komi <F>            GTP default komi (default: 7.5)\n  -h, --help                show this help\n");
}
