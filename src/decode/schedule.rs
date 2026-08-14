//! Message-update schedules.

/// Ordering of variable and check message updates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Schedule {
    /// Update all checks from the previous variable sweep, then all variables.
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
