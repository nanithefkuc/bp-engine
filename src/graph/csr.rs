//! The two-CSR resident message graph.

use alloc::boxed::Box;
use core::ops::Range;

/// A binary Tanner graph laid out for edge-indexed message passing.
///
/// Edges are numbered in check-row order. The check CSR stores the variable at
/// each edge; the variable CSR stores the corresponding edge numbers. This
/// keeps each message in one location while permitting contiguous check and
/// variable sweeps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MessageGraph {
    pub(crate) check_ptr: Box<[u32]>,
    pub(crate) check_var: Box<[u32]>,
    pub(crate) var_ptr: Box<[u32]>,
    pub(crate) var_edge: Box<[u32]>,
    pub(crate) variables: u32,
    pub(crate) checks: u32,
    pub(crate) max_check_degree: u32,
    pub(crate) max_var_degree: u32,
}

impl MessageGraph {
    /// Number of variable nodes.
    #[inline]
    #[must_use]
    pub const fn variable_count(&self) -> u32 {
        self.variables
    }

    /// Number of check nodes.
    #[inline]
    #[must_use]
    pub const fn check_count(&self) -> u32 {
        self.checks
    }

    /// Number of graph edges and resident messages.
    #[inline]
    #[must_use]
    pub fn edge_count(&self) -> u32 {
        self.check_ptr.last().copied().unwrap_or(0)
    }

    /// Largest check-node degree.
    #[inline]
    #[must_use]
    pub const fn max_check_degree(&self) -> u32 {
        self.max_check_degree
    }

    /// Largest variable-node degree.
    #[inline]
    #[must_use]
    pub const fn max_variable_degree(&self) -> u32 {
        self.max_var_degree
    }

    /// Variables adjacent to check `check`, in ascending order.
    #[must_use]
    pub fn check_neighbors(&self, check: u32) -> Option<&[u32]> {
        let range = self.check_range(check)?;
        Some(&self.check_var[range])
    }

    /// Edge indices incident to variable `variable`, in ascending check order.
    #[must_use]
    pub fn variable_edges(&self, variable: u32) -> Option<&[u32]> {
        let range = self.variable_range(variable)?;
        Some(&self.var_edge[range])
    }

    /// Variable touched by `edge`.
    #[inline]
    #[must_use]
    pub fn edge_variable(&self, edge: u32) -> Option<u32> {
        self.check_var.get(usize::try_from(edge).ok()?).copied()
    }

    pub(crate) fn edge_check(&self, edge: u32) -> Option<u32> {
        if edge >= self.edge_count() {
            return None;
        }
        let boundary = self.check_ptr.partition_point(|&start| start <= edge);
        u32::try_from(boundary - 1).ok()
    }

    pub(crate) fn check_range(&self, check: u32) -> Option<Range<usize>> {
        let check = usize::try_from(check).ok()?;
        let end = usize::try_from(*self.check_ptr.get(check.checked_add(1)?)?).ok()?;
        let start = usize::try_from(self.check_ptr[check]).ok()?;
        Some(start..end)
    }

    pub(crate) fn variable_range(&self, variable: u32) -> Option<Range<usize>> {
        let variable = usize::try_from(variable).ok()?;
        let end = usize::try_from(*self.var_ptr.get(variable.checked_add(1)?)?).ok()?;
        let start = usize::try_from(self.var_ptr[variable]).ok()?;
        Some(start..end)
    }
}
