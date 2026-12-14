//! Completion metadata returned by belief-propagation decoders.

/// Outcome summary of a single belief-propagation decode invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeReport {
    /// Number of message-passing iterations completed.
    pub iterations: u32,
    /// Number of check equations satisfied by the final hard decisions.
    pub satisfied_checks: u32,
    /// Whether every check equation in the graph was satisfied.
    pub converged: bool,
}
