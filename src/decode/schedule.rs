//! Message-update schedules.

/// Ordering of variable and check message updates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Schedule {
    /// Update all checks from the previous variable sweep, then all variables.
    #[default]
    Flooding,
}
