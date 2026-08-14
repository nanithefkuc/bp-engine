//! Message-update schedules.

/// Ordering of variable and check message updates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Schedule {
    /// Update all checks from the previous variable sweep, then all variables.
    ///
    /// This remains the general-CSR default: it measured 1.652x layered on V2
    /// and 1.669x on V3 for the standard QC graph; see `BENCHMARKS.md`.
    #[default]
    Flooding,
    /// Process check rows in order and update posterior LLRs in place.
    Layered,
    /// Process variables in order and immediately refresh incident checks.
    Shuffled,
    /// Process consecutive check rows in layered windows of `span` rows.
    LayeredWindow {
        /// Number of check rows held in one sliding window.
        span: u32,
    },
}
