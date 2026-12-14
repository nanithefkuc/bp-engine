//! Message-passing activation order.

/// Activation order within each belief-propagation iteration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Schedule {
    /// Update all check nodes in parallel, then all variable nodes.
    Flooding,
    /// Visit check nodes sequentially, updating incident posteriors immediately.
    Layered,
    /// Visit variable nodes sequentially, updating incident checks immediately.
    Shuffled,
    /// Visit check nodes sequentially in non-zero windows of `span` checks.
    LayeredWindow {
        /// Number of checks processed per window (`span >= 1`).
        span: usize,
    },
}
