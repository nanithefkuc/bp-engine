//! Error types.
//!
//! Hand-rolled, following `sgraph` and `fgf`: no `thiserror`, small
//! `#[non_exhaustive]` enums whose struct variants carry both the offending
//! value and the limit it violated. A fourth error convention in the stack is
//! worse than the boilerplate.

use core::fmt;
use sgraph::GraphError;

/// A belief-propagation decode could not be set up or run.
///
/// Only *structural* faults are errors. A decode that runs its full iteration
/// budget without every parity check being satisfied is not an error: it is a
/// non-convergence report the caller reads, exactly as a rank-deficient linear
/// system is a fact rather than a failure.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeError {
    /// The topology generator rejected a row or emitted invalid adjacency.
    Graph {
        /// Original graph-domain error.
        source: GraphError,
    },
    /// The channel LLR vector length does not match the graph's variable count.
    LlrLenMismatch {
        /// Length the caller supplied.
        got: usize,
        /// Length the graph requires (its variable-node count).
        expected: usize,
    },
    /// The number of channel vectors does not match the decoder count.
    BatchLenMismatch {
        /// Number of channel vectors supplied.
        channels: usize,
        /// Number of independent decoder states supplied.
        decoders: usize,
    },
    /// A geometry product overflowed `usize` while sizing message storage.
    GeometryOverflow {
        /// The dimension whose product overflowed.
        rows: usize,
        /// The dimension whose product overflowed.
        cols: usize,
    },
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph { source } => write!(f, "message graph construction failed: {source}"),
            Self::LlrLenMismatch { got, expected } => write!(
                f,
                "channel LLR length {got} does not match graph variable count {expected}"
            ),
            Self::BatchLenMismatch { channels, decoders } => write!(
                f,
                "channel batch length {channels} does not match decoder count {decoders}"
            ),
            Self::GeometryOverflow { rows, cols } => {
                write!(f, "message storage geometry {rows}x{cols} overflows usize")
            }
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for DecodeError {}
