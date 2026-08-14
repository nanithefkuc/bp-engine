//! Sum-product check updates diagonalized by the Walsh-Hadamard transform.

#[cfg(feature = "internals")]
use super::vector::normalize_log;
use super::vector::{QaryMessage, field_order};
use crate::DecodeError;
use alloc::vec;
use alloc::vec::Vec;
use fgf::FieldKernels;
use fgf::field::Elem as _;

/// Compute all extrinsic q-ary sum-product messages for one parity check.
///
/// `incoming[i]` describes edge variable `x_i`, and `coefficients[i]` is the
/// corresponding non-zero `h_i` in `sum(h_i * x_i) = 0`. The returned messages
/// follow the same edge order. This allocating convenience wrapper uses the
/// same WHT implementation as [`NonBinaryDecoder`](super::NonBinaryDecoder).
///
/// # Errors
///
/// Returns [`DecodeError::MessageLenMismatch`] when the coefficient count does
/// not match the message count, [`DecodeError::ZeroCoefficient`] for a zero
/// edge coefficient, or [`DecodeError::GeometryOverflow`] when the field order
/// or workspace geometry does not fit this platform.
pub fn sum_product_check<F: FieldKernels>(
    incoming: &[QaryMessage<F>],
    coefficients: &[F::Elem],
) -> Result<Vec<QaryMessage<F>>, DecodeError> {
    if coefficients.len() != incoming.len() {
        return Err(DecodeError::MessageLenMismatch {
            got: coefficients.len(),
            expected: incoming.len(),
        });
    }
    let order = field_order::<F>()?;
    let geometry = incoming
        .len()
        .checked_mul(order)
        .ok_or(DecodeError::GeometryOverflow {
            rows: incoming.len(),
            cols: order,
        })?;
    let mut flat = Vec::with_capacity(geometry);
    for message in incoming {
        flat.extend_from_slice(message.log_likelihoods());
    }
    let permutations = build_permutations::<F>(coefficients, order)?;
    let mut output = vec![f32::NEG_INFINITY; geometry];
    let mut workspace = CheckWorkspace::new(order, incoming.len())?;
    wht_update(
        &flat,
        &permutations,
        incoming.len(),
        order,
        &mut output,
        &mut workspace,
    );
    output
        .chunks_exact(order)
        .map(QaryMessage::from_log_likelihoods)
        .collect()
}

/// Naive `O(d q^2)` field-convolution oracle for one sum-product check.
///
/// This is exposed only by the unstable `internals` feature. Production code
/// uses [`sum_product_check`].
///
/// # Errors
///
/// Returns the same structural errors as [`sum_product_check`].
#[cfg(feature = "internals")]
pub fn naive_sum_product_check<F: FieldKernels>(
    incoming: &[QaryMessage<F>],
    coefficients: &[F::Elem],
) -> Result<Vec<QaryMessage<F>>, DecodeError> {
    naive_sum_product_check_impl(incoming, coefficients)
}

#[cfg(feature = "internals")]
pub(crate) fn naive_sum_product_check_impl<F: FieldKernels>(
    incoming: &[QaryMessage<F>],
    coefficients: &[F::Elem],
) -> Result<Vec<QaryMessage<F>>, DecodeError> {
    if coefficients.len() != incoming.len() {
        return Err(DecodeError::MessageLenMismatch {
            got: coefficients.len(),
            expected: incoming.len(),
        });
    }
    let order = field_order::<F>()?;
    let permutations = build_permutations::<F>(coefficients, order)?;
    let mut weighted = vec![0.0f32; incoming.len() * order];
    for (edge, message) in incoming.iter().enumerate() {
        log_to_weighted_probability(
            message.log_likelihoods(),
            &permutations[edge * order..(edge + 1) * order],
            &mut weighted[edge * order..(edge + 1) * order],
        );
    }

    let mut result = Vec::with_capacity(incoming.len());
    let mut state = vec![0.0f32; order];
    let mut next = vec![0.0f32; order];
    let mut outgoing = vec![f32::NEG_INFINITY; order];
    for target in 0..incoming.len() {
        state.fill(0.0);
        state[0] = 1.0;
        for edge in 0..incoming.len() {
            if edge == target {
                continue;
            }
            next.fill(0.0);
            let rhs = &weighted[edge * order..(edge + 1) * order];
            for (left, &left_probability) in state.iter().enumerate() {
                for (right, &right_probability) in rhs.iter().enumerate() {
                    next[left ^ right] += left_probability * right_probability;
                }
            }
            core::mem::swap(&mut state, &mut next);
        }
        let permutation = &permutations[target * order..(target + 1) * order];
        for (symbol, destination) in outgoing.iter_mut().enumerate() {
            let probability = state[usize::try_from(permutation[symbol]).expect("index fits")];
            *destination = if probability > 0.0 {
                probability.ln()
            } else {
                f32::NEG_INFINITY
            };
        }
        normalize_log(&mut outgoing)?;
        result.push(QaryMessage::from_log_likelihoods(&outgoing)?);
    }
    Ok(result)
}

#[derive(Debug)]
pub(crate) struct CheckWorkspace {
    transformed: Vec<f32>,
    product: Vec<f32>,
    zero_count: Vec<u32>,
    pub(crate) state: Vec<f32>,
    pub(crate) next: Vec<f32>,
    pub(crate) order_indices: Vec<u32>,
    pub(crate) selected_indices: Vec<u32>,
}

impl CheckWorkspace {
    pub(crate) fn new(order: usize, max_degree: usize) -> Result<Self, DecodeError> {
        let transformed_len =
            order
                .checked_mul(max_degree)
                .ok_or(DecodeError::GeometryOverflow {
                    rows: max_degree,
                    cols: order,
                })?;
        let order_indices = (0..order)
            .map(|index| {
                u32::try_from(index).map_err(|_| DecodeError::GeometryOverflow {
                    rows: order,
                    cols: 1,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            transformed: vec![0.0; transformed_len],
            product: vec![0.0; order],
            zero_count: vec![0; order],
            state: vec![f32::NEG_INFINITY; order],
            next: vec![f32::NEG_INFINITY; order],
            order_indices,
            selected_indices: vec![0; order],
        })
    }
}

pub(crate) fn wht_update(
    incoming: &[f32],
    permutations: &[u32],
    degree: usize,
    order: usize,
    outgoing: &mut [f32],
    workspace: &mut CheckWorkspace,
) {
    debug_assert_eq!(incoming.len(), degree * order);
    debug_assert_eq!(permutations.len(), degree * order);
    debug_assert_eq!(outgoing.len(), degree * order);
    let transformed = &mut workspace.transformed[..degree * order];
    for edge in 0..degree {
        let range = edge * order..(edge + 1) * order;
        log_to_weighted_probability(
            &incoming[range.clone()],
            &permutations[range.clone()],
            &mut transformed[range.clone()],
        );
        hadamard(&mut transformed[range]);
    }

    workspace.product[..order].fill(1.0);
    workspace.zero_count[..order].fill(0);
    for frequency in 0..order {
        let mut product = 1.0f32;
        let mut zeros = 0u32;
        for edge in 0..degree {
            let value = transformed[edge * order + frequency];
            if value == 0.0 {
                zeros += 1;
            } else {
                product *= value;
            }
        }
        workspace.product[frequency] = product;
        workspace.zero_count[frequency] = zeros;
    }
    let mut inverse_scale = 1.0f32;
    let mut width = order;
    while width > 1 {
        inverse_scale *= 0.5;
        width /= 2;
    }

    for target in 0..degree {
        let target_range = target * order..(target + 1) * order;
        for frequency in 0..order {
            let own = transformed[target * order + frequency];
            let zeros = workspace.zero_count[frequency];
            outgoing[target * order + frequency] = match (zeros, own == 0.0) {
                (0, false) => workspace.product[frequency] / own,
                (1, true) => workspace.product[frequency],
                _ => 0.0,
            };
        }
        hadamard(&mut outgoing[target_range.clone()]);
        for value in &mut outgoing[target_range.clone()] {
            *value *= inverse_scale;
        }

        workspace.state[..order].fill(f32::NEG_INFINITY);
        for symbol in 0..order {
            let weighted = usize::try_from(permutations[target * order + symbol])
                .expect("validated field order");
            let probability = outgoing[target * order + weighted].max(0.0);
            workspace.state[symbol] = if probability > 0.0 {
                probability.ln()
            } else {
                f32::NEG_INFINITY
            };
        }
        normalize_unchecked(&mut workspace.state[..order]);
        outgoing[target_range].copy_from_slice(&workspace.state[..order]);
    }
}

pub(crate) fn build_permutations<F: FieldKernels>(
    coefficients: &[F::Elem],
    order: usize,
) -> Result<Vec<u32>, DecodeError> {
    let byte_len = order
        .checked_mul(F::BYTES)
        .ok_or(DecodeError::GeometryOverflow {
            rows: order,
            cols: F::BYTES,
        })?;
    let output_len =
        coefficients
            .len()
            .checked_mul(order)
            .ok_or(DecodeError::GeometryOverflow {
                rows: coefficients.len(),
                cols: order,
            })?;
    let mut symbols = vec![0u8; byte_len];
    for index in 0..order {
        let element = super::vector::element_from_index::<F>(index);
        F::write(
            &mut symbols[index * F::BYTES..(index + 1) * F::BYTES],
            element,
        );
    }
    let mut scaled = vec![0u8; byte_len];
    let mut permutations = Vec::with_capacity(output_len);
    for (edge, &coefficient) in coefficients.iter().enumerate() {
        if coefficient.is_zero() {
            return Err(DecodeError::ZeroCoefficient { edge });
        }
        fgf::ops::mul_into::<F>(&mut scaled, coefficient, &symbols);
        for bytes in scaled.chunks_exact(F::BYTES) {
            let element = F::read(bytes);
            let index = super::vector::element_index::<F>(element)?;
            permutations.push(
                u32::try_from(index).map_err(|_| DecodeError::GeometryOverflow {
                    rows: order,
                    cols: 1,
                })?,
            );
        }
    }
    Ok(permutations)
}

fn log_to_weighted_probability(log: &[f32], permutation: &[u32], output: &mut [f32]) {
    output.fill(0.0);
    let mut sum = 0.0f32;
    for &value in log {
        sum += value.exp();
    }
    debug_assert!(sum > 0.0);
    for (symbol, &value) in log.iter().enumerate() {
        let weighted = usize::try_from(permutation[symbol]).expect("validated field order");
        output[weighted] = value.exp() / sum;
    }
}

fn hadamard(values: &mut [f32]) {
    debug_assert!(values.len().is_power_of_two());
    let mut width = 1usize;
    while width < values.len() {
        for block in values.chunks_exact_mut(width * 2) {
            for index in 0..width {
                let left = block[index];
                let right = block[index + width];
                block[index] = left + right;
                block[index + width] = left - right;
            }
        }
        width *= 2;
    }
}

pub(crate) fn normalize_unchecked(values: &mut [f32]) {
    let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    debug_assert!(maximum.is_finite());
    for value in values {
        *value -= maximum;
    }
}
