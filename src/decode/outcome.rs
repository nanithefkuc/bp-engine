//! Borrowed decode results.

/// Result of one bounded iterative decode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outcome<'a, L> {
    /// Final a-posteriori LLR for each variable.
    pub aposteriori: &'a [L],
    /// One hard decision byte per variable (`0` or `1`).
    pub hard: &'a [u8],
    /// Completed message-passing iterations.
    pub iterations: u32,
    /// Number of currently satisfied checks.
    pub satisfied_checks: u32,
    /// Whether every check is satisfied.
    pub converged: bool,
}
