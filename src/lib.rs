//! Belief propagation: binary and non-binary soft-decision message-passing
//! decoders over [`fgraph`](https://docs.rs/fgraph) Tanner graphs.
//!
//! `bp-engine` composes sparse graph topology from `fgraph`, finite-field
//! arithmetic from `fgf`, and LLR / q-ary metric primitives from `softmetric`
//! without duplicating kernels or using `unsafe` code:
//!
//! - [`binary`]: prepared binary `Decoder`, structurally reusable
//!   `Workspace<L>`, open `CheckNode` / `SingleParity` rules, and flat
//!   serial/parallel batch decoding.
//! - [`nonbinary`]: generic `GF(2^m)` `Decoder` and standalone `CheckPlan` over
//!   [`fgraph::topology::WeightedTannerGraph`].
//! - `continuous`: *(feature `continuous`)* continuous Gaussian-mixture
//!   message passing over real-valued factor graphs with an open `CheckNode` seam.

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

pub mod binary;
#[cfg(feature = "continuous")]
#[cfg_attr(docsrs, doc(cfg(feature = "continuous")))]
pub mod continuous;
mod error;
#[cfg(feature = "internals")]
#[cfg_attr(docsrs, doc(cfg(feature = "internals")))]
pub mod internals;
pub mod nonbinary;
mod report;
mod schedule;

pub use error::DecodeError;
pub use report::DecodeReport;
pub use schedule::Schedule;
