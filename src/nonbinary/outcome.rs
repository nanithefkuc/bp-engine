//! Borrowed q-ary decode results.

use core::marker::PhantomData;
use fgf::FieldKernels;

/// Result of one non-binary message-passing decode.
#[derive(Debug)]
pub struct NonBinaryOutcome<'a, F: FieldKernels> {
    /// Variable-major normalized log-likelihood vectors, each `order` entries.
    pub aposteriori: &'a [f32],
    /// One most-likely field element per variable.
    pub hard: &'a [F::Elem],
    /// Number of completed message-passing iterations.
    pub iterations: u32,
    /// Number of parity checks currently satisfied.
    pub satisfied_checks: u32,
    /// Whether every parity check is satisfied.
    pub converged: bool,
    order: usize,
    field: PhantomData<F>,
}

impl<'a, F: FieldKernels> NonBinaryOutcome<'a, F> {
    pub(crate) fn new(
        aposteriori: &'a [f32],
        hard: &'a [F::Elem],
        iterations: u32,
        satisfied_checks: u32,
        converged: bool,
        order: usize,
    ) -> Self {
        Self {
            aposteriori,
            hard,
            iterations,
            satisfied_checks,
            converged,
            order,
            field: PhantomData,
        }
    }

    /// Number of field elements represented by each reliability vector.
    #[inline]
    #[must_use]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// A-posteriori log likelihoods for `variable`, or `None` when out of range.
    #[must_use]
    pub fn message(&self, variable: usize) -> Option<&'a [f32]> {
        let start = variable.checked_mul(self.order)?;
        let end = start.checked_add(self.order)?;
        self.aposteriori.get(start..end)
    }
}
