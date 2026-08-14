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
    /// A q-ary channel vector count does not match the graph variable count.
    MessageCountMismatch {
        /// Number of channel messages supplied.
        got: usize,
        /// Number of variable nodes expected.
        expected: usize,
    },
    /// A reliability vector does not contain exactly one entry per field element.
    MessageLenMismatch {
        /// Number of reliability entries supplied.
        got: usize,
        /// Field order and required entry count.
        expected: usize,
    },
    /// A reliability entry is NaN, positive infinity, or every symbol is impossible.
    InvalidReliability {
        /// Index at which validation failed.
        index: usize,
    },
    /// A direct q-ary check description supplied a zero edge coefficient.
    ZeroCoefficient {
        /// Edge position containing zero.
        edge: usize,
    },
    /// An EMS active-set size is zero or exceeds the field order.
    RetainedCountOutOfRange {
        /// Requested active symbol count.
        retained: usize,
        /// Number of symbols in the field.
        order: usize,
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
            Self::MessageCountMismatch { got, expected } => write!(
                f,
                "channel message count {got} does not match graph variable count {expected}"
            ),
            Self::MessageLenMismatch { got, expected } => write!(
                f,
                "reliability vector length {got} does not match field order {expected}"
            ),
            Self::InvalidReliability { index } => {
                write!(f, "invalid q-ary reliability at index {index}")
            }
            Self::ZeroCoefficient { edge } => {
                write!(f, "q-ary check coefficient at edge {edge} is zero")
            }
            Self::RetainedCountOutOfRange { retained, order } => {
                write!(f, "EMS retained count {retained} is outside 1..={order}")
            }
            Self::GeometryOverflow { rows, cols } => {
                write!(f, "message storage geometry {rows}x{cols} overflows usize")
            }
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for DecodeError {}
