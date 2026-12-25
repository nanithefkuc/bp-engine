//! Message-passing activation order.

use crate::DecodeError;
use crate::error::alloc_slice;
use alloc::boxed::Box;
use fgraph::topology::TannerGraph;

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

pub(crate) fn build_shuffled_var_check(graph: &TannerGraph) -> Result<Box<[u32]>, DecodeError> {
    let edges = graph.edge_count() as usize;
    if edges == 0 {
        return Ok(Box::new([]));
    }
    let mut edge_check = alloc_slice(edges, 0u32)?;
    for check in 0..graph.check_count() {
        let range = graph.check_edge_range(check).expect("validated check");
        edge_check[range].fill(check);
    }
    let mut var_check = alloc_slice(edges, 0u32)?;
    let mut pos = 0usize;
    for var in 0..graph.variable_count() {
        let var_edges = graph.variable_edges(var).expect("validated variable");
        for &edge in var_edges {
            var_check[pos] = edge_check[edge.get() as usize];
            pos += 1;
        }
    }
    debug_assert_eq!(pos, edges);
    Ok(var_check)
}
