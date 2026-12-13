//! STARGO — modular computer-Go training-program prototype (Rust).
//!
//! This crate implements the module skeleton of the architecture described in
//! `../论文.txt`: every module is present with its real input/output contract and
//! the data actually flows through all of them, but the heavy neural computation
//! is intentionally simplified (small linear/MLP stubs, no CNN+Swin, no
//! autodiff, no GPU). The data pipeline (`.tgz` -> `.npz` -> `.npy` -> typed
//! samples) and the Go rule core are implemented for real.

pub mod backbone;
pub mod config;
pub mod data;
pub mod go;
pub mod modules;
pub mod nn;
pub mod play;
pub mod rng;
pub mod search;
pub mod training;
pub mod types;
pub mod weights;
