//! Non-binary GF(2^m) belief propagation.
//!
//! Scalar binary LLRs and length-`q` symbol vectors are deliberately separate
//! inner-loop domains. They share graph topology, schedules, errors, and API
//! shape without forcing either representation through the other's hot path.

mod decoder;
mod ems;
mod graph;
mod outcome;
mod vector;
mod wht;

pub use decoder::{NonBinaryAlgorithm, NonBinaryDecoder};
pub use ems::extended_min_sum_check;
pub use graph::WeightedMessageGraph;
pub use outcome::NonBinaryOutcome;
pub use vector::QaryMessage;
#[cfg(feature = "internals")]
pub use wht::naive_sum_product_check;
pub use wht::sum_product_check;
