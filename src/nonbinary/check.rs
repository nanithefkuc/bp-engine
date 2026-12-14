//! Standalone and shared check-node kernels for `GF(2^m)` belief propagation.

use super::workspace::{Algorithm, CheckScratch, ScratchKind, checked_geometry, field_order};
use crate::DecodeError;
use crate::error::map_metric_err;
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::marker::PhantomData;
use fgf::binary::BinaryField;
use fgf::{Elem, FieldElem};
use softmetric::ops;
use softmetric::qary::{QarySlab, QaryView, QaryViewMut};

/// Build flat `(edge, sym) -> (coeff * sym).to_index()` lookup tables generically over `F: BinaryField`.
pub(crate) fn build_permutations<F: BinaryField>(
    coefficients: impl Iterator<Item = Elem<F>>,
    count: usize,
    order: usize,
) -> Result<Box<[u32]>, DecodeError> {
    let output_len = checked_geometry(count, order)?;
    let mut permutations = Vec::new();
    permutations
        .try_reserve_exact(output_len)
        .map_err(|_| DecodeError::ReserveFailed {
            bytes: output_len.saturating_mul(core::mem::size_of::<u32>()),
        })?;
    for (edge, coeff) in coefficients.enumerate() {
        if coeff.is_zero() {
            return Err(DecodeError::ZeroCoefficient { edge });
        }
        for sym in 0..order {
            let elem = Elem::<F>::from_index(sym as u128).expect("sym < F::ORDER");
            let product = coeff.mul(elem);
            permutations.push(product.to_index() as u32);
        }
    }
    Ok(permutations.into_boxed_slice())
}

/// Prepared non-binary single parity-check equation `sum(h_i * x_i) = 0`.
///
/// Shares the exact same WHT / EMS check update core used inside [`Decoder`](super::Decoder)
/// without allocating per-check permutations inside full graph decoders.
#[derive(Debug, Clone)]
pub struct CheckPlan<F: BinaryField> {
    degree: usize,
    order: usize,
    algorithm: Algorithm,
    permutations: Box<[u32]>,
    _field: PhantomData<fn() -> F>,
}

impl<F: BinaryField> CheckPlan<F> {
    /// Prepare a check plan for non-zero edge `coefficients` and update `algorithm`.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::ZeroCoefficient`], [`DecodeError::RetainedCountOutOfRange`],
    /// [`DecodeError::Metric`] (`OrderTooLarge`), [`DecodeError::GeometryOverflow`],
    /// or [`DecodeError::ReserveFailed`].
    pub fn new(coefficients: &[Elem<F>], algorithm: Algorithm) -> Result<Self, DecodeError> {
        let order = field_order::<F>()?;
        validate_algorithm(algorithm, order)?;
        let permutations =
            build_permutations::<F>(coefficients.iter().copied(), coefficients.len(), order)?;
        Ok(Self {
            degree: coefficients.len(),
            order,
            algorithm,
            permutations,
            _field: PhantomData,
        })
    }

    /// Number of incident check edges.
    #[inline]
    #[must_use]
    pub const fn degree(&self) -> usize {
        self.degree
    }

    /// Field order `q`.
    #[inline]
    #[must_use]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// Configured update algorithm.
    #[inline]
    #[must_use]
    pub const fn algorithm(&self) -> Algorithm {
        self.algorithm
    }

    /// Compute extrinsic outgoing messages into `outgoing` using caller `scratch`.
    ///
    /// Handles `degree == 0` and `degree == 1` explicitly without transforms and
    /// preserves valid normalized rows in `outgoing` even if validation fails.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::LengthMismatch`], [`DecodeError::IncompatibleWorkspace`],
    /// [`DecodeError::AlgorithmMismatch`], [`DecodeError::EmptySupport`],
    /// [`DecodeError::NumericalFailure`], or [`DecodeError::Metric`].
    pub fn update_into(
        &self,
        incoming: QaryView<'_, F>,
        mut outgoing: QaryViewMut<'_, F>,
        scratch: &mut CheckScratch,
    ) -> Result<(), DecodeError> {
        if incoming.rows() != self.degree {
            return Err(DecodeError::LengthMismatch {
                got: incoming.rows(),
                expected: self.degree,
            });
        }
        if outgoing.rows() != self.degree {
            return Err(DecodeError::LengthMismatch {
                got: outgoing.rows(),
                expected: self.degree,
            });
        }
        if scratch.order != self.order || scratch.max_degree < self.degree {
            return Err(DecodeError::IncompatibleWorkspace {
                expected_variables: self.degree,
                expected_edges: self.order,
                got_variables: scratch.max_degree,
                got_edges: scratch.order,
            });
        }
        match (self.algorithm, &scratch.kind) {
            (Algorithm::SumProduct, ScratchKind::Wht { .. })
            | (Algorithm::ExtendedMinSum { .. }, ScratchKind::Ems { .. }) => {}
            _ => return Err(DecodeError::AlgorithmMismatch),
        }

        if self.degree == 0 {
            return Ok(());
        }
        if self.degree == 1 {
            outgoing.set_row_certain(0, Elem::<F>::ZERO);
            return Ok(());
        }

        update_check_with_sink(
            incoming.as_slice(),
            &self.permutations,
            CheckShape {
                degree: self.degree,
                order: self.order,
                algorithm: self.algorithm,
                zero_index: usize::try_from(Elem::<F>::ZERO.to_index())
                    .expect("ZERO index fits usize"),
            },
            scratch,
            |target, row| {
                outgoing.set_row_log_likelihoods(target, row)?;
                Ok(())
            },
        )
    }
}

/// Allocating convenience wrapper for one exact q-ary sum-product check update.
///
/// # Errors
///
/// Returns the same structural or numerical errors as [`CheckPlan::update_into`].
pub fn sum_product_check<F: BinaryField>(
    incoming: QaryView<'_, F>,
    coefficients: &[Elem<F>],
) -> Result<QarySlab<F>, DecodeError> {
    let plan = CheckPlan::<F>::new(coefficients, Algorithm::SumProduct)?;
    let mut scratch = CheckScratch::for_sum_product::<F>(coefficients.len())?;
    let mut out = QarySlab::<F>::uniform(coefficients.len())?;
    plan.update_into(incoming, out.as_view_mut(), &mut scratch)?;
    Ok(out)
}

/// Allocating convenience wrapper for one Extended Min-Sum check update.
///
/// # Errors
///
/// Returns [`DecodeError::RetainedCountOutOfRange`] unless `1 <= retained <= q`,
/// or the structural/numerical errors of [`CheckPlan::update_into`].
pub fn extended_min_sum_check<F: BinaryField>(
    incoming: QaryView<'_, F>,
    coefficients: &[Elem<F>],
    retained: usize,
) -> Result<QarySlab<F>, DecodeError> {
    let plan = CheckPlan::<F>::new(coefficients, Algorithm::ExtendedMinSum { retained })?;
    let mut scratch = CheckScratch::for_extended_min_sum::<F>(coefficients.len())?;
    let mut out = QarySlab::<F>::uniform(coefficients.len())?;
    plan.update_into(incoming, out.as_view_mut(), &mut scratch)?;
    Ok(out)
}

#[derive(Clone, Copy)]
pub(crate) struct CheckShape {
    pub(crate) degree: usize,
    pub(crate) order: usize,
    pub(crate) algorithm: Algorithm,
    pub(crate) zero_index: usize,
}

pub(crate) fn validate_algorithm(algorithm: Algorithm, order: usize) -> Result<(), DecodeError> {
    if let Algorithm::ExtendedMinSum { retained } = algorithm
        && (retained == 0 || retained > order)
    {
        return Err(DecodeError::RetainedCountOutOfRange { retained, order });
    }
    Ok(())
}

pub(crate) fn update_check_with_sink<F>(
    incoming: &[f32],
    permutations: &[u32],
    shape: CheckShape,
    scratch: &mut CheckScratch,
    mut emit_row: F,
) -> Result<(), DecodeError>
where
    F: FnMut(usize, &[f32]) -> Result<(), DecodeError>,
{
    debug_assert_eq!(incoming.len(), shape.degree * shape.order);
    debug_assert_eq!(permutations.len(), shape.degree * shape.order);

    match shape.algorithm {
        Algorithm::SumProduct => {
            wht_update_core(incoming, permutations, shape, scratch, &mut emit_row)
        }
        Algorithm::ExtendedMinSum { retained } => ems_update_core(
            incoming,
            permutations,
            shape,
            retained,
            scratch,
            &mut emit_row,
        ),
    }
}

fn wht_update_core<F>(
    incoming: &[f32],
    permutations: &[u32],
    shape: CheckShape,
    scratch: &mut CheckScratch,
    emit_row: &mut F,
) -> Result<(), DecodeError>
where
    F: FnMut(usize, &[f32]) -> Result<(), DecodeError>,
{
    let CheckShape {
        degree,
        order,
        zero_index,
        ..
    } = shape;
    let ScratchKind::Wht {
        transformed,
        product,
        zero_count,
        state,
        row_buf,
    } = &mut scratch.kind
    else {
        return Err(DecodeError::AlgorithmMismatch);
    };

    if degree == 0 {
        return Ok(());
    }
    if degree == 1 {
        row_buf[..order].fill(f32::NEG_INFINITY);
        row_buf[zero_index] = 0.0;
        return emit_row(0, &row_buf[..order]);
    }

    for edge in 0..degree {
        let range = edge * order..(edge + 1) * order;
        ops::log_to_probabilities(&incoming[range.clone()], &mut row_buf[..order])
            .map_err(|err| map_metric_err(err, edge))?;
        let t_slice = &mut transformed[range.clone()];
        let p_slice = &permutations[range];
        for sym in 0..order {
            t_slice[p_slice[sym] as usize] = row_buf[sym];
        }
        ops::hadamard_in_place(t_slice);
    }

    for frequency in 0..order {
        let mut prod = 1.0f32;
        let mut zeros = 0u32;
        for edge in 0..degree {
            let value = transformed[edge * order + frequency];
            if value == 0.0 {
                zeros += 1;
            } else {
                prod *= value;
            }
        }
        product[frequency] = prod;
        zero_count[frequency] = zeros;
    }

    for target in 0..degree {
        for frequency in 0..order {
            let own = transformed[target * order + frequency];
            let zeros = zero_count[frequency];
            state[frequency] = match (zeros, own == 0.0) {
                (0, false) => product[frequency] / own,
                (1, true) => product[frequency],
                _ => 0.0,
            };
        }
        ops::inverse_hadamard_in_place(&mut state[..order]);
        let p_slice = &permutations[target * order..(target + 1) * order];
        for sym in 0..order {
            let val = state[p_slice[sym] as usize];
            row_buf[sym] = if val.is_finite() && val < 0.0 {
                0.0
            } else {
                val
            };
        }
        ops::probabilities_to_log(&row_buf[..order], &mut state[..order])
            .map_err(|err| map_metric_err(err, target))?;
        emit_row(target, &state[..order])?;
    }
    Ok(())
}

fn ems_update_core<F>(
    incoming: &[f32],
    permutations: &[u32],
    shape: CheckShape,
    retained: usize,
    scratch: &mut CheckScratch,
    emit_row: &mut F,
) -> Result<(), DecodeError>
where
    F: FnMut(usize, &[f32]) -> Result<(), DecodeError>,
{
    let CheckShape {
        degree,
        order,
        zero_index,
        ..
    } = shape;
    let ScratchKind::Ems {
        state,
        next,
        selected_a,
        selected_b,
        sort_scratch,
        row_buf,
    } = &mut scratch.kind
    else {
        return Err(DecodeError::AlgorithmMismatch);
    };

    if degree == 0 {
        return Ok(());
    }
    if degree == 1 {
        row_buf[..order].fill(f32::NEG_INFINITY);
        row_buf[zero_index] = 0.0;
        return emit_row(0, &row_buf[..order]);
    }

    // Validate all incoming entries before emitting any outgoing row.
    for edge in 0..degree {
        let row = &incoming[edge * order..(edge + 1) * order];
        if row.iter().any(|v| v.is_nan() || *v == f32::INFINITY) {
            return Err(DecodeError::NumericalFailure { variable: edge });
        }
        if row.iter().all(|&v| v == f32::NEG_INFINITY) {
            return Err(DecodeError::EmptySupport { variable: edge });
        }
    }

    for target in 0..degree {
        state[..order].fill(f32::NEG_INFINITY);
        state[zero_index] = 0.0;

        for edge in 0..degree {
            if edge == target {
                continue;
            }
            let left_count = ops::select_top_indices(
                &state[..order],
                retained,
                &mut selected_a[..retained],
                &mut sort_scratch[..order],
            );
            let in_row = &incoming[edge * order..(edge + 1) * order];
            let right_count = ops::select_top_indices(
                in_row,
                retained,
                &mut selected_b[..retained],
                &mut sort_scratch[..order],
            );
            next[..order].fill(f32::NEG_INFINITY);
            let perm_row = &permutations[edge * order..(edge + 1) * order];

            for &left in &selected_a[..left_count] {
                let left_score = state[left];
                for &sym in &selected_b[..right_count] {
                    let score = in_row[sym];
                    let weighted = perm_row[sym] as usize;
                    let destination = left ^ weighted;
                    next[destination] = next[destination].max(left_score + score);
                }
            }

            let keep_count = ops::select_top_indices(
                &next[..order],
                retained,
                &mut selected_a[..retained],
                &mut sort_scratch[..order],
            );
            state[..order].fill(f32::NEG_INFINITY);
            for &sym in &selected_a[..keep_count] {
                state[sym] = next[sym];
            }
        }

        let target_perm = &permutations[target * order..(target + 1) * order];
        for sym in 0..order {
            row_buf[sym] = state[target_perm[sym] as usize];
        }
        let keep_count = ops::select_top_indices(
            &row_buf[..order],
            retained,
            &mut selected_a[..retained],
            &mut sort_scratch[..order],
        );
        next[..order].fill(f32::NEG_INFINITY);
        for &sym in &selected_a[..keep_count] {
            next[sym] = row_buf[sym];
        }
        ops::normalize_log(&mut next[..order]).map_err(|err| map_metric_err(err, target))?;
        emit_row(target, &next[..order])?;
    }
    Ok(())
}
