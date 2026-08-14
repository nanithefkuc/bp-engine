//! Materialization from `sgraph` neighbor generators.

use super::MessageGraph;
use crate::DecodeError;
use alloc::vec;
use alloc::vec::Vec;
use sgraph::{Binary, CheckId, ExplicitMatrix, GraphError, NeighborBuf, NeighborGen};

/// Reusable per-row storage for constructing message graphs.
///
/// Size this once from [`NeighborGen::max_degree`]. Reusing it prevents a graph
/// build from allocating while visiting individual check rows.
#[derive(Debug)]
pub struct GraphBuildScratch {
    neighbors: NeighborBuf<Binary>,
    row: Vec<u32>,
}

impl GraphBuildScratch {
    /// Create scratch for rows of at most `max_degree` edges.
    #[must_use]
    pub fn new(max_degree: usize) -> Self {
        Self {
            neighbors: NeighborBuf::with_capacity(max_degree),
            row: Vec::with_capacity(max_degree),
        }
    }
}

impl MessageGraph {
    /// Materialize a binary message graph from a deterministic neighbor
    /// generator.
    ///
    /// `variables` and `checks` describe the finite graph domain to visit.
    /// Check rows are sorted, and the inverse variable CSR is constructed by a
    /// counting-sort pass over the same edge set.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::GeometryOverflow`] when a node or edge count does
    /// not fit the graph's `u32` indices, or [`DecodeError::Graph`] when the
    /// generator rejects a row or emits an invalid variable.
    pub fn from_generator<G>(
        generator: &G,
        variables: u64,
        checks: u64,
    ) -> Result<Self, DecodeError>
    where
        G: NeighborGen<Weight = Binary>,
    {
        let max_degree =
            usize::try_from(generator.max_degree()).map_err(|_| DecodeError::GeometryOverflow {
                rows: usize::MAX,
                cols: 1,
            })?;
        let mut scratch = GraphBuildScratch::new(max_degree);
        Self::from_generator_with_scratch(generator, variables, checks, &mut scratch)
    }

    /// Materialize a binary message graph while reusing caller-owned row
    /// scratch.
    ///
    /// # Errors
    ///
    /// As [`MessageGraph::from_generator`]. On error, `scratch` remains reusable.
    ///
    /// # Panics
    ///
    /// Panics if `generator` violates [`NeighborGen`]'s determinism contract by
    /// changing a row's geometry between the counting and filling passes.
    #[allow(clippy::too_many_lines)]
    pub fn from_generator_with_scratch<G>(
        generator: &G,
        variables: u64,
        checks: u64,
        scratch: &mut GraphBuildScratch,
    ) -> Result<Self, DecodeError>
    where
        G: NeighborGen<Weight = Binary>,
    {
        let variable_count = u32::try_from(variables).map_err(|_| geometry(variables, 1))?;
        let check_count = u32::try_from(checks).map_err(|_| geometry(checks, 1))?;
        let variables_usize =
            usize::try_from(variable_count).map_err(|_| geometry(variables, 1))?;
        let checks_usize = usize::try_from(check_count).map_err(|_| geometry(checks, 1))?;

        let mut edge_count = 0u64;
        let mut max_check_degree = 0u32;
        for check in 0..check_count {
            generator
                .neighbors(CheckId::new(u64::from(check)), &mut scratch.neighbors)
                .map_err(graph_error)?;
            let degree = u32::try_from(scratch.neighbors.len()).map_err(|_| {
                geometry(
                    checks,
                    u64::try_from(scratch.neighbors.len()).unwrap_or(u64::MAX),
                )
            })?;
            edge_count = edge_count
                .checked_add(u64::from(degree))
                .ok_or_else(|| geometry(checks, u64::from(degree)))?;
            if edge_count > u64::from(u32::MAX) {
                return Err(geometry(checks, edge_count));
            }
            max_check_degree = max_check_degree.max(degree);
        }

        let edge_count_u32 = u32::try_from(edge_count).map_err(|_| geometry(checks, edge_count))?;
        let edges_usize =
            usize::try_from(edge_count_u32).map_err(|_| geometry(checks, edge_count))?;
        let check_ptr_len = checks_usize
            .checked_add(1)
            .ok_or_else(|| geometry(checks, 1))?;
        let var_ptr_len = variables_usize
            .checked_add(1)
            .ok_or_else(|| geometry(variables, 1))?;

        let mut check_ptr = vec![0u32; check_ptr_len];
        let mut check_var = vec![0u32; edges_usize];
        let mut var_ptr = vec![0u32; var_ptr_len];
        let mut cursor = 0usize;

        for check in 0..check_count {
            generator
                .neighbors(CheckId::new(u64::from(check)), &mut scratch.neighbors)
                .map_err(graph_error)?;
            scratch.row.clear();
            for variable in scratch.neighbors.support() {
                let raw = variable.get();
                if raw >= variables {
                    return Err(graph_error(GraphError::CsrColumnOutOfRange {
                        row: usize::try_from(check).expect("u32 check fits usize"),
                        column: raw,
                        columns: variables,
                    }));
                }
                scratch
                    .row
                    .push(u32::try_from(raw).map_err(|_| geometry(raw, 1))?);
            }
            scratch.row.sort_unstable();
            if let Some(pair) = scratch.row.windows(2).find(|pair| pair[0] == pair[1]) {
                return Err(graph_error(GraphError::DuplicateVariable {
                    var: u64::from(pair[0]),
                }));
            }

            let check_index = usize::try_from(check).expect("u32 check fits usize");
            check_ptr[check_index] = u32::try_from(cursor).expect("validated edge count");
            let end = cursor + scratch.row.len();
            check_var[cursor..end].copy_from_slice(&scratch.row);
            for &variable in &scratch.row {
                let slot = usize::try_from(variable).expect("u32 variable fits usize") + 1;
                var_ptr[slot] = var_ptr[slot]
                    .checked_add(1)
                    .ok_or_else(|| geometry(variables, u64::from(variable)))?;
            }
            cursor = end;
        }
        check_ptr[checks_usize] = edge_count_u32;
        debug_assert_eq!(cursor, edges_usize);

        let mut max_var_degree = 0u32;
        for variable in 0..variables_usize {
            max_var_degree = max_var_degree.max(var_ptr[variable + 1]);
            var_ptr[variable + 1] = var_ptr[variable + 1]
                .checked_add(var_ptr[variable])
                .ok_or_else(|| geometry(variables, edge_count))?;
        }

        let mut var_edge = vec![0u32; edges_usize];
        for (edge, &variable) in check_var.iter().enumerate() {
            let variable = usize::try_from(variable).expect("u32 variable fits usize");
            let destination =
                usize::try_from(var_ptr[variable]).expect("validated edge offset fits usize");
            var_edge[destination] = u32::try_from(edge).expect("validated edge index");
            var_ptr[variable] += 1;
        }
        for variable in (1..=variables_usize).rev() {
            var_ptr[variable] = var_ptr[variable - 1];
        }
        var_ptr[0] = 0;

        Ok(Self {
            check_ptr: check_ptr.into_boxed_slice(),
            check_var: check_var.into_boxed_slice(),
            var_ptr: var_ptr.into_boxed_slice(),
            var_edge: var_edge.into_boxed_slice(),
            variables: variable_count,
            checks: check_count,
            max_check_degree,
            max_var_degree,
        })
    }

    /// Materialize a graph from an explicit parity-check matrix.
    ///
    /// # Errors
    ///
    /// As [`MessageGraph::from_generator`].
    pub fn from_explicit(matrix: &ExplicitMatrix) -> Result<Self, DecodeError> {
        let checks = u64::try_from(matrix.rows()).map_err(|_| geometry(u64::MAX, 1))?;
        Self::from_generator(matrix, matrix.columns(), checks)
    }

    /// Transactionally replace this graph from a generator.
    ///
    /// # Errors
    ///
    /// As [`MessageGraph::from_generator`]. The existing graph is unchanged on
    /// failure.
    pub fn rebuild_from_generator<G>(
        &mut self,
        generator: &G,
        variables: u64,
        checks: u64,
        scratch: &mut GraphBuildScratch,
    ) -> Result<(), DecodeError>
    where
        G: NeighborGen<Weight = Binary>,
    {
        let replacement = Self::from_generator_with_scratch(generator, variables, checks, scratch)?;
        *self = replacement;
        Ok(())
    }
}

fn geometry(rows: u64, cols: u64) -> DecodeError {
    DecodeError::GeometryOverflow {
        rows: usize::try_from(rows).unwrap_or(usize::MAX),
        cols: usize::try_from(cols).unwrap_or(usize::MAX),
    }
}

fn graph_error(source: GraphError) -> DecodeError {
    DecodeError::Graph { source }
}
