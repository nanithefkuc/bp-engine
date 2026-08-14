//! Weighted Tanner-graph storage for q-ary decoding.

use crate::{DecodeError, MessageGraph};
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::marker::PhantomData;
use core::ops::Range;
use fgf::FieldKernels;
use sgraph::{Binary, CheckId, GraphError, NeighborBuf, NeighborGen, Weighted};

/// A resident Tanner graph with one non-zero GF(2^m) coefficient per edge.
///
/// Topology is the same two-CSR [`MessageGraph`] used by binary decoding.
/// Coefficients follow its check-row edge order; the binary engine remains a
/// separate scalar-message domain and pays no coefficient or vector-message cost.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightedMessageGraph<F: FieldKernels> {
    topology: MessageGraph,
    coefficients: Box<[F::Elem]>,
    field: PhantomData<F>,
}

impl<F: FieldKernels> WeightedMessageGraph<F> {
    /// Materialize a weighted graph from an `sgraph` neighbor generator.
    ///
    /// Rows are sorted by variable identifier exactly as in [`MessageGraph`],
    /// with each coefficient moving with its variable.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::GeometryOverflow`] for topology that does not fit
    /// the resident `u32` indices, or [`DecodeError::Graph`] when the generator
    /// rejects a row or emits invalid adjacency.
    ///
    /// # Panics
    ///
    /// Panics if `generator` violates [`NeighborGen`]'s determinism contract by
    /// changing a row between topology materialization and coefficient capture.
    pub fn from_generator<G>(
        generator: &G,
        variables: u64,
        checks: u64,
    ) -> Result<Self, DecodeError>
    where
        G: NeighborGen<Weight = Weighted<F>>,
    {
        let capacity =
            usize::try_from(generator.max_degree()).map_err(|_| DecodeError::GeometryOverflow {
                rows: usize::MAX,
                cols: 1,
            })?;
        let adapter = BinaryTopology {
            generator,
            row: RefCell::new(NeighborBuf::with_capacity(capacity)),
        };
        let topology = MessageGraph::from_generator(&adapter, variables, checks)?;
        let check_count = usize::try_from(topology.check_count()).expect("u32 fits usize");
        let edge_count = usize::try_from(topology.edge_count()).expect("u32 fits usize");
        let mut generated = NeighborBuf::with_capacity(capacity);
        let mut row = Vec::with_capacity(capacity);
        let mut coefficients = Vec::with_capacity(edge_count);

        for check in 0..check_count {
            generator
                .neighbors(
                    CheckId::new(u64::try_from(check).expect("validated check count")),
                    &mut generated,
                )
                .map_err(graph_error)?;
            row.clear();
            row.extend(generated.support().iter().zip(generated.weights()).map(
                |(variable, weight)| {
                    (
                        u32::try_from(variable.get()).expect("topology validated variable"),
                        weight.get(),
                    )
                },
            ));
            row.sort_unstable_by_key(|&(variable, _)| variable);
            let actual = topology
                .check_neighbors(u32::try_from(check).expect("validated check count"))
                .expect("validated check");
            assert!(
                row.iter()
                    .map(|&(variable, _)| variable)
                    .eq(actual.iter().copied()),
                "neighbor generator changed a row between passes"
            );
            coefficients.extend(row.iter().map(|&(_, coefficient)| coefficient));
        }
        debug_assert_eq!(coefficients.len(), edge_count);

        Ok(Self {
            topology,
            coefficients: coefficients.into_boxed_slice(),
            field: PhantomData,
        })
    }

    /// Borrow the shared resident topology.
    #[inline]
    #[must_use]
    pub const fn topology(&self) -> &MessageGraph {
        &self.topology
    }

    /// Number of variable nodes.
    #[inline]
    #[must_use]
    pub const fn variable_count(&self) -> u32 {
        self.topology.variable_count()
    }

    /// Number of check nodes.
    #[inline]
    #[must_use]
    pub const fn check_count(&self) -> u32 {
        self.topology.check_count()
    }

    /// Number of edges and resident vector messages.
    #[inline]
    #[must_use]
    pub fn edge_count(&self) -> u32 {
        self.topology.edge_count()
    }

    /// Largest check-node degree.
    #[inline]
    #[must_use]
    pub const fn max_check_degree(&self) -> u32 {
        self.topology.max_check_degree()
    }

    /// Coefficient attached to `edge` in check-row order.
    #[inline]
    #[must_use]
    pub fn edge_coefficient(&self, edge: u32) -> Option<F::Elem> {
        self.coefficients.get(usize::try_from(edge).ok()?).copied()
    }

    pub(crate) fn coefficients(&self) -> &[F::Elem] {
        &self.coefficients
    }

    pub(crate) fn check_range(&self, check: u32) -> Option<Range<usize>> {
        self.topology.check_range(check)
    }

    pub(crate) fn variable_edges(&self, variable: u32) -> Option<&[u32]> {
        self.topology.variable_edges(variable)
    }

    pub(crate) fn edge_variable(&self, edge: u32) -> Option<u32> {
        self.topology.edge_variable(edge)
    }

    pub(crate) fn edge_check(&self, edge: u32) -> Option<u32> {
        self.topology.edge_check(edge)
    }
}

struct BinaryTopology<'a, G, F>
where
    F: FieldKernels,
    G: NeighborGen<Weight = Weighted<F>>,
{
    generator: &'a G,
    row: RefCell<NeighborBuf<Weighted<F>>>,
}

impl<G, F> NeighborGen for BinaryTopology<'_, G, F>
where
    F: FieldKernels,
    G: NeighborGen<Weight = Weighted<F>>,
{
    type Weight = Binary;

    fn neighbors(
        &self,
        id: CheckId,
        out: &mut NeighborBuf<Self::Weight>,
    ) -> Result<(), GraphError> {
        let mut row = self.row.borrow_mut();
        self.generator.neighbors(id, &mut row)?;
        out.clear();
        for &variable in row.support() {
            out.push(variable, Binary);
        }
        Ok(())
    }

    #[inline]
    fn max_degree(&self) -> u32 {
        self.generator.max_degree()
    }
}

fn graph_error(source: GraphError) -> DecodeError {
    DecodeError::Graph { source }
}
