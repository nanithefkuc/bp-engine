//! Algorithm selection and algorithm-specific reusable workspaces for non-binary BP.

use crate::DecodeError;
use crate::error::alloc_slice;
use alloc::boxed::Box;
use fgf::Elem;
use fgf::binary::BinaryField;
use softmetric::qary::{QarySlab, QaryView};

/// Non-binary parity-check update rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Algorithm {
    /// Exact q-ary sum-product using Walsh–Hadamard domain XOR convolution.
    SumProduct,
    /// Declercq–Fossorier Extended Min-Sum with top-`retained` active symbols.
    ///
    /// `retained == q` yields untruncated max-plus min-sum, not sum-product.
    ExtendedMinSum {
        /// Maximum active symbols retained after each elementary convolution.
        retained: usize,
    },
}

/// Reusable scratch storage scoped to one check update algorithm (`SumProduct` or `ExtendedMinSum`).
#[derive(Debug, Clone)]
pub struct CheckScratch {
    pub(crate) order: usize,
    pub(crate) max_degree: usize,
    pub(crate) kind: ScratchKind,
}

#[derive(Debug, Clone)]
pub(crate) enum ScratchKind {
    Wht {
        transformed: Box<[f32]>,
        product: Box<[f32]>,
        zero_count: Box<[u32]>,
        state: Box<[f32]>,
        row_buf: Box<[f32]>,
    },
    Ems {
        state: Box<[f32]>,
        next: Box<[f32]>,
        selected_a: Box<[usize]>,
        selected_b: Box<[usize]>,
        sort_scratch: Box<[usize]>,
        row_buf: Box<[f32]>,
    },
}

pub(crate) fn field_order<F: BinaryField>() -> Result<usize, DecodeError> {
    let _ = QarySlab::<F>::uniform(0)?;
    Ok(F::ORDER as usize)
}

pub(crate) fn checked_geometry(rows: usize, cols: usize) -> Result<usize, DecodeError> {
    rows.checked_mul(cols)
        .ok_or(DecodeError::GeometryOverflow { rows, cols })
}

impl CheckScratch {
    /// Allocate scratch tailored for [`Algorithm::SumProduct`] up to `max_degree`.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Metric`] if the field order exceeds `softmetric`
    /// limits, [`DecodeError::GeometryOverflow`], or [`DecodeError::ReserveFailed`].
    pub fn for_sum_product<F: BinaryField>(max_degree: usize) -> Result<Self, DecodeError> {
        let order = field_order::<F>()?;
        let transformed_len = checked_geometry(max_degree, order)?;
        Ok(Self {
            order,
            max_degree,
            kind: ScratchKind::Wht {
                transformed: alloc_slice(transformed_len, 0.0)?,
                product: alloc_slice(order, 0.0)?,
                zero_count: alloc_slice(order, 0)?,
                state: alloc_slice(order, 0.0)?,
                row_buf: alloc_slice(order, 0.0)?,
            },
        })
    }

    /// Allocate scratch tailored for [`Algorithm::ExtendedMinSum`].
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::Metric`] if the field order exceeds `softmetric`
    /// limits or [`DecodeError::ReserveFailed`].
    pub fn for_extended_min_sum<F: BinaryField>(max_degree: usize) -> Result<Self, DecodeError> {
        let order = field_order::<F>()?;
        Ok(Self {
            order,
            max_degree,
            kind: ScratchKind::Ems {
                state: alloc_slice(order, f32::NEG_INFINITY)?,
                next: alloc_slice(order, f32::NEG_INFINITY)?,
                selected_a: alloc_slice(order, 0)?,
                selected_b: alloc_slice(order, 0)?,
                sort_scratch: alloc_slice(order, 0)?,
                row_buf: alloc_slice(order, f32::NEG_INFINITY)?,
            },
        })
    }

    /// Allocate scratch matching `algorithm` up to `max_degree`.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::RetainedCountOutOfRange`], [`DecodeError::Metric`],
    /// [`DecodeError::GeometryOverflow`], or [`DecodeError::ReserveFailed`].
    pub fn for_algorithm<F: BinaryField>(
        algorithm: Algorithm,
        max_degree: usize,
    ) -> Result<Self, DecodeError> {
        let order = field_order::<F>()?;
        match algorithm {
            Algorithm::SumProduct => Self::for_sum_product::<F>(max_degree),
            Algorithm::ExtendedMinSum { retained } => {
                if retained == 0 || retained > order {
                    return Err(DecodeError::RetainedCountOutOfRange { retained, order });
                }
                Self::for_extended_min_sum::<F>(max_degree)
            }
        }
    }

    /// Field order `q` this scratch was sized for.
    #[inline]
    #[must_use]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// Maximum check degree accommodated without reallocation.
    #[inline]
    #[must_use]
    pub const fn max_degree(&self) -> usize {
        self.max_degree
    }
}

/// Reusable resident workspace for non-binary [`Decoder`](super::Decoder).
///
/// Allocates only scratch needed by the configured [`Algorithm`] and maintains
/// clean validity across pre-decode or mid-decode failures.
#[derive(Debug, Clone)]
pub struct Workspace<F: BinaryField> {
    pub(crate) variables: usize,
    pub(crate) edges: usize,
    pub(crate) max_check_degree: usize,
    pub(crate) order: usize,
    pub(crate) algorithm: Algorithm,
    pub(crate) check_message: Box<[f32]>,
    pub(crate) variable_message: Box<[f32]>,
    pub(crate) aposteriori: Box<[f32]>,
    pub(crate) hard: Box<[Elem<F>]>,
    pub(crate) scratch: CheckScratch,
    pub(crate) valid_output: bool,
}

impl<F: BinaryField> Workspace<F> {
    pub(crate) fn new(
        variables: usize,
        edges: usize,
        max_check_degree: usize,
        algorithm: Algorithm,
    ) -> Result<Self, DecodeError> {
        let order = field_order::<F>()?;
        let edge_geometry = checked_geometry(edges, order)?;
        let variable_geometry = checked_geometry(variables, order)?;
        let scratch = CheckScratch::for_algorithm::<F>(algorithm, max_check_degree)?;
        Ok(Self {
            variables,
            edges,
            max_check_degree,
            order,
            algorithm,
            check_message: alloc_slice(edge_geometry, 0.0)?,
            variable_message: alloc_slice(edge_geometry, 0.0)?,
            aposteriori: alloc_slice(variable_geometry, 0.0)?,
            hard: alloc_slice(variables, Elem::<F>::ZERO)?,
            scratch,
            valid_output: false,
        })
    }

    /// Clear resident buffers while retaining heap allocations.
    pub fn reset(&mut self) {
        self.check_message.fill(0.0);
        self.variable_message.fill(0.0);
        self.aposteriori.fill(0.0);
        self.hard.fill(Elem::<F>::ZERO);
        self.valid_output = false;
    }

    /// Borrow normalized variable-major a-posteriori log-likelihoods if a decode succeeded.
    ///
    /// Returns `None` before the first successful decode or after any mid-decode failure.
    #[must_use]
    pub fn aposteriori(&self) -> Option<QaryView<'_, F>> {
        if !self.valid_output {
            return None;
        }
        QaryView::from_normalized(&self.aposteriori).ok()
    }

    /// Most recent hard symbol decisions if a decode succeeded.
    #[inline]
    #[must_use]
    pub fn hard_decisions(&self) -> Option<&[Elem<F>]> {
        self.valid_output.then_some(&self.hard)
    }

    /// Configured variable count capacity.
    #[inline]
    #[must_use]
    pub const fn variables(&self) -> usize {
        self.variables
    }

    /// Configured edge count capacity.
    #[inline]
    #[must_use]
    pub const fn edges(&self) -> usize {
        self.edges
    }

    /// Maximum check degree accommodated without reallocation.
    #[inline]
    #[must_use]
    pub const fn max_check_degree(&self) -> usize {
        self.max_check_degree
    }

    /// Field order `q`.
    #[inline]
    #[must_use]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// Algorithm this workspace was constructed for.
    #[inline]
    #[must_use]
    pub const fn algorithm(&self) -> Algorithm {
        self.algorithm
    }
}
