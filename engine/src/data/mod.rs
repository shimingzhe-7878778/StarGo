//! Real data pipeline: `.tgz` (tar+gzip) -> `.npz` (zip) -> `.npy` (numpy)
//! -> typed [`sample::Sample`] batches. This layer is fully functional and
//! parses the actual STARGO self-play archives.

pub mod dataset;
pub mod npy;
pub mod npz;
pub mod sample;
pub mod tgz;
