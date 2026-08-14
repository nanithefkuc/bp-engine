//! # Belief Propagation
//!
//! Soft-decision, iterative message-passing decoding over a Tanner graph. The
//! shared decoder that low-density and lattice codes (`gldpc`, `gldlc`,
//! `sc-ldpc`) keep re-implementing: channel log-likelihood ratios in,
//! variable-node and check-node updates run to a schedule, a-posteriori LLRs
//! and hard decisions out.
//!
//! `bp-engine` is a soft-decision decoder, not a codec and not a graph. It
//! receives a Tanner-graph adjacency and a vector of channel log-likelihood
//! ratios, runs iterative message passing to a schedule, and returns
//! a-posteriori LLRs and hard decisions. Graph topology, neighbour generation,
//! and hard-decision erasure peeling belong to [`sgraph`]; field arithmetic and
//! packed-buffer kernels belong to `fgf`; dense and hybrid linear algebra
//! belong to `gfm`; wire formats, matrix design, degree distributions,
//! puncturing, and codec shells belong to consumers. This crate owns the
//! message-passing schedules and the LLR/message-buffer SIMD kernels, and
//! nothing else.
//!
//! [`sgraph`]: https://github.com/nanithefkuc/sgraph
//!
//! ## Status
//!
//! Binary message passing is implemented with portable scalar kernels:
//! sum-product and corrected min-sum checks, fixed-point and floating LLRs,
//! flooding, layered, shuffled, and windowed schedules, and ordered frame-batch
//! decoding over independent resident decoder states.
//!
//! ## Feature flags
//!
//! - `std` (default) — `simdispatch` runtime CPU detection and its
//!   process-wide backend cache. Without it the crate is `no_std` + `alloc`.
//! - `simd` (default, implies `std`) — the crate's runtime-dispatched LLR
//!   message-passing kernels. Without it, portable scalar.
//! - `parallel` — frame-axis (batched-codeword) parallelism via `rayon`. Off
//!   by default.
//! - `internals` — unstable implementation APIs, exempt from this crate's
//!   compatibility guarantees.

#![cfg_attr(not(feature = "std"), no_std)]
// Kernel-owner lint posture (matching `butterfly-fft`): this crate carries its
// own `#[target_feature]` LLR kernels, so `unsafe` is warned, not forbidden,
// and every unsafe operation inside an unsafe fn must be explicit.
#![warn(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs, missing_debug_implementations)]
#![warn(clippy::pedantic)]
#![allow(
    // Arch intrinsics are imported wholesale by universal convention across the
    // per-backend kernel modules; naming each one would be unmaintainable.
    clippy::wildcard_imports,
    clippy::inline_always,
    clippy::module_name_repetitions
)]

// Message and adjacency buffers allocate; the std-less configuration still
// needs `Vec`.
extern crate alloc;

pub mod decode;
pub mod error;
pub mod graph;
#[cfg(feature = "internals")]
pub mod kernel;
#[cfg(not(feature = "internals"))]
mod kernel;
pub mod llr;
pub mod nonbinary;

pub use crate::decode::{
    CheckNode, Decoder, OMS_BETA_F32, OMS_BETA_I8, OMS_BETA_I16, Outcome, Schedule, SingleParity,
    SingleParityAlgorithm, decode_batch,
};
pub use crate::graph::{GraphBuildScratch, MessageGraph};
pub use crate::llr::{
    I8_SCALE, I16_SCALE, Llr, QUASI_GROWTH, QUASI_THRESHOLD, QuasiUniformQuantizer,
    UniformQuantizer, awgn_llr, bec_llr, bsc_llr,
};
#[cfg(feature = "internals")]
pub use crate::nonbinary::naive_sum_product_check;
pub use crate::nonbinary::{
    NonBinaryAlgorithm, NonBinaryDecoder, NonBinaryOutcome, QaryMessage, WeightedMessageGraph,
    extended_min_sum_check, sum_product_check,
};

pub use crate::error::DecodeError;
