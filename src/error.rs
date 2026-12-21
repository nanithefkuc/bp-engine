//! Structural, validation, and numerical failure error types.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;
use softmetric::MetricError;

/// A belief-propagation setup, validation, or numerical error.
///
/// Only faults that prevent or invalidate message passing return `Err`.
/// Exhausting the iteration budget without all parity checks converging returns
/// `Ok(DecodeReport { converged: false, .. })`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeError {
    /// A slice, batch, or check vector length did not match expected geometry.
    LengthMismatch {
        /// Length supplied by the caller.
        got: usize,
        /// Length required by the graph, batch, or check plan.
        expected: usize,
    },
    /// A reusable `Workspace` does not match the decoder's graph or scratch shape.
    IncompatibleWorkspace {
        /// Variable count required by the decoder.
        expected_variables: usize,
        /// Edge count required by the decoder.
        expected_edges: usize,
        /// Variable count recorded in the workspace.
        got_variables: usize,
        /// Edge count recorded in the workspace.
        got_edges: usize,
    },
    /// A non-binary workspace or check scratch was built for another algorithm.
    AlgorithmMismatch,
    /// `Schedule::LayeredWindow` was constructed with `span == 0`.
    InvalidScheduleSpan,
    /// A message or geometry size calculation overflowed platform bounds.
    GeometryOverflow {
        /// First dimension in the overflowing calculation.
        rows: usize,
        /// Second dimension in the overflowing calculation.
        cols: usize,
    },
    /// Heap reservation failed while sizing decoder storage.
    ReserveFailed {
        /// Requested byte reservation that failed.
        bytes: usize,
    },
    /// An EMS retained active count lies outside `1..=order`.
    RetainedCountOutOfRange {
        /// Requested retained symbol count.
        retained: usize,
        /// Field order `q`.
        order: usize,
    },
    /// A non-binary check or graph edge carried a zero coefficient.
    ZeroCoefficient {
        /// Zero-weighted edge index.
        edge: usize,
    },
    /// Contradictory `±INFINITY` binary evidence or zero-support q-ary posterior.
    EmptySupport {
        /// Variable index at which support collapsed.
        variable: usize,
    },
    /// A non-finite (`NaN` or `+∞`) reliability surfaced during q-ary propagation.
    NumericalFailure {
        /// Variable index at which propagation failed.
        variable: usize,
    },
    /// A continuous belief-propagation noise variance was non-finite or non-positive.
    InvalidNoiseVariance,
    /// A continuous Gaussian-mixture configuration parameter was outside valid bounds.
    InvalidMixtureConfig,
    /// Metric validation or slab error propagated from `softmetric`.
    Metric(MetricError),
}

impl From<MetricError> for DecodeError {
    #[inline]
    fn from(value: MetricError) -> Self {
        Self::Metric(value)
    }
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { got, expected } => {
                write!(f, "slice length {got} does not match expected {expected}")
            }
            Self::IncompatibleWorkspace {
                expected_variables,
                expected_edges,
                got_variables,
                got_edges,
            } => write!(
                f,
                "workspace ({got_variables} variables, {got_edges} edges) is incompatible with decoder ({expected_variables} variables, {expected_edges} edges)"
            ),
            Self::AlgorithmMismatch => {
                write!(f, "non-binary workspace or scratch algorithm mismatch")
            }
            Self::InvalidScheduleSpan => {
                write!(f, "layered window schedule span must be non-zero")
            }
            Self::GeometryOverflow { rows, cols } => {
                write!(f, "message storage geometry {rows}x{cols} overflows")
            }
            Self::ReserveFailed { bytes } => {
                write!(f, "failed to reserve {bytes} bytes for decoder storage")
            }
            Self::RetainedCountOutOfRange { retained, order } => {
                write!(f, "EMS retained count {retained} is outside 1..={order}")
            }
            Self::ZeroCoefficient { edge } => {
                write!(f, "q-ary check coefficient at edge {edge} is zero")
            }
            Self::EmptySupport { variable } => {
                write!(
                    f,
                    "empty support / contradictory evidence at variable {variable}"
                )
            }
            Self::NumericalFailure { variable } => {
                write!(f, "non-finite q-ary message at variable {variable}")
            }
            Self::InvalidNoiseVariance => {
                write!(
                    f,
                    "continuous belief-propagation noise variance must be finite and positive"
                )
            }
            Self::InvalidMixtureConfig => {
                write!(f, "invalid continuous Gaussian-mixture configuration")
            }
            Self::Metric(err) => write!(f, "metric error: {err}"),
        }
    }
}

impl core::error::Error for DecodeError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Metric(err) => Some(err),
            _ => None,
        }
    }
}

pub(crate) fn alloc_slice<T: Clone>(len: usize, value: T) -> Result<Box<[T]>, DecodeError> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|_| DecodeError::ReserveFailed {
            bytes: len.saturating_mul(core::mem::size_of::<T>()),
        })?;
    vec.resize(len, value);
    Ok(vec.into_boxed_slice())
}

pub(crate) fn map_metric_err(err: MetricError, variable: usize) -> DecodeError {
    match err {
        MetricError::ImpossibleRow { .. } => DecodeError::EmptySupport { variable },
        MetricError::InvalidReliability { .. } => DecodeError::NumericalFailure { variable },
        other => DecodeError::Metric(other),
    }
}
