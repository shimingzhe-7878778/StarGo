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

//! STARGO — modular computer-Go training-program prototype (Rust).
//!
//! This crate implements the module skeleton of the architecture described in
//! `../PAPER.md`: every module is present with its real input/output contract and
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
