//! Unstable verification oracles and internal edge-message inspection (`internals` feature).

use crate::DecodeError;
use crate::binary::Workspace;
use crate::error::map_metric_err;
use alloc::vec;
use fgf::binary::BinaryField;
use fgf::{Elem, FieldElem};
use softmetric::llr::Llr;
use softmetric::ops;
use softmetric::qary::{QarySlab, QaryView};

fn build_oracle_permutations<F: BinaryField>(
    coefficients: &[Elem<F>],
    order: usize,
) -> Result<alloc::vec::Vec<usize>, DecodeError> {
    let mut perms = alloc::vec::Vec::with_capacity(coefficients.len() * order);
    for (edge, &coeff) in coefficients.iter().enumerate() {
        if coeff.is_zero() {
            return Err(DecodeError::ZeroCoefficient { edge });
        }
        for sym in 0..order {
            let elem = Elem::<F>::from_index(sym as u128).expect("sym < F::ORDER");
            perms.push(coeff.mul(elem).to_index() as usize);
        }
    }
    Ok(perms)
}

/// Naive `O(d q^2)` sum-product oracle for one parity check over `GF(2^m)`.
///
/// # Errors
///
/// Returns [`DecodeError::LengthMismatch`], [`DecodeError::ZeroCoefficient`],
/// [`DecodeError::EmptySupport`], [`DecodeError::NumericalFailure`], or
/// [`DecodeError::Metric`].
pub fn naive_sum_product_check<F: BinaryField>(
    incoming: QaryView<'_, F>,
    coefficients: &[Elem<F>],
) -> Result<QarySlab<F>, DecodeError> {
    let degree = incoming.rows();
    if coefficients.len() != degree {
        return Err(DecodeError::LengthMismatch {
            got: coefficients.len(),
            expected: degree,
        });
    }
    let mut out = QarySlab::<F>::uniform(degree)?;
    let order = out.order();
    if degree == 0 {
        return Ok(out);
    }
    if degree == 1 {
        out.as_view_mut().set_row_certain(0, Elem::<F>::ZERO);
        return Ok(out);
    }

    let perms = build_oracle_permutations::<F>(coefficients, order)?;
    let mut weighted = vec![0.0f32; degree * order];
    let mut row_probs = vec![0.0f32; order];
    for edge in 0..degree {
        let in_row = incoming.row(edge).expect("validated degree").as_slice();
        ops::log_to_probabilities(in_row, &mut row_probs)?;
        let dst = &mut weighted[edge * order..(edge + 1) * order];
        for sym in 0..order {
            dst[perms[edge * order + sym]] = row_probs[sym];
        }
    }

    let zero_idx = usize::try_from(Elem::<F>::ZERO.to_index()).expect("ZERO index fits usize");
    let mut state = vec![0.0f32; order];
    let mut next = vec![0.0f32; order];
    for target in 0..degree {
        state.fill(0.0);
        state[zero_idx] = 1.0;
        for edge in 0..degree {
            if edge == target {
                continue;
            }
            next.fill(0.0);
            let rhs = &weighted[edge * order..(edge + 1) * order];
            for (left, &lp) in state.iter().enumerate() {
                if lp == 0.0 {
                    continue;
                }
                for (right, &rp) in rhs.iter().enumerate() {
                    next[left ^ right] += lp * rp;
                }
            }
            core::mem::swap(&mut state, &mut next);
        }

        let target_perm = &perms[target * order..(target + 1) * order];
        for sym in 0..order {
            row_probs[sym] = state[target_perm[sym]].max(0.0);
        }
        out.as_view_mut()
            .set_row_probabilities(target, &row_probs)
            .map_err(|err| map_metric_err(err, target))?;
    }
    Ok(out)
}

/// Naive `O(d q^2)` untruncated max-plus min-sum oracle over `GF(2^m)`.
///
/// Matches `extended_min_sum_check` with `retained == order`.
///
/// # Errors
///
/// Returns [`DecodeError::LengthMismatch`], [`DecodeError::ZeroCoefficient`],
/// [`DecodeError::EmptySupport`], [`DecodeError::NumericalFailure`], or
/// [`DecodeError::Metric`].
pub fn naive_max_plus_check<F: BinaryField>(
    incoming: QaryView<'_, F>,
    coefficients: &[Elem<F>],
) -> Result<QarySlab<F>, DecodeError> {
    let degree = incoming.rows();
    if coefficients.len() != degree {
        return Err(DecodeError::LengthMismatch {
            got: coefficients.len(),
            expected: degree,
        });
    }
    let mut out = QarySlab::<F>::uniform(degree)?;
    let order = out.order();
    if degree == 0 {
        return Ok(out);
    }
    if degree == 1 {
        out.as_view_mut().set_row_certain(0, Elem::<F>::ZERO);
        return Ok(out);
    }

    let perms = build_oracle_permutations::<F>(coefficients, order)?;
    let zero_idx = usize::try_from(Elem::<F>::ZERO.to_index()).expect("ZERO index fits usize");
    let mut state = vec![f32::NEG_INFINITY; order];
    let mut next = vec![f32::NEG_INFINITY; order];
    let mut row_out = vec![f32::NEG_INFINITY; order];

    for target in 0..degree {
        state.fill(f32::NEG_INFINITY);
        state[zero_idx] = 0.0;
        for edge in 0..degree {
            if edge == target {
                continue;
            }
            next.fill(f32::NEG_INFINITY);
            let rhs = incoming.row(edge).expect("validated degree").as_slice();
            for (left, &ls) in state.iter().enumerate() {
                if ls == f32::NEG_INFINITY {
                    continue;
                }
                for (sym, &rs) in rhs.iter().enumerate() {
                    if rs == f32::NEG_INFINITY {
                        continue;
                    }
                    let dst = left ^ perms[edge * order + sym];
                    next[dst] = next[dst].max(ls + rs);
                }
            }
            core::mem::swap(&mut state, &mut next);
        }

        let target_perm = &perms[target * order..(target + 1) * order];
        for sym in 0..order {
            row_out[sym] = state[target_perm[sym]];
        }
        ops::normalize_log(&mut row_out)?;
        out.as_view_mut()
            .set_row_log_likelihoods(target, &row_out)?;
    }
    Ok(out)
}

/// Inspect check-to-variable edge messages stored inside a binary `Workspace`.
#[inline]
#[must_use]
pub fn check_messages<L: Llr>(workspace: &Workspace<L>) -> &[L] {
    workspace.check_messages()
}

/// Inspect variable-to-check edge messages stored inside a binary `Workspace`.
#[inline]
#[must_use]
pub fn variable_messages<L: Llr>(workspace: &Workspace<L>) -> &[L] {
    workspace.variable_messages()
}
