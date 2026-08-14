//! Extended Min-Sum check updates with deterministic top-`n_m` truncation.

use super::vector::{QaryMessage, field_order};
use super::wht::{CheckWorkspace, build_permutations, normalize_unchecked};
use crate::DecodeError;
use alloc::vec;
use alloc::vec::Vec;
use fgf::FieldKernels;

/// Compute all extrinsic Extended Min-Sum messages for one parity check.
///
/// At most `retained` symbols survive each elementary max-plus convolution.
/// `retained == q` is the untruncated q-ary min-sum algorithm; it is not
/// sum-product, whose marginalization uses addition rather than `max`.
///
/// # Errors
///
/// Returns [`DecodeError::MessageLenMismatch`] when the coefficient count does
/// not match the message count, [`DecodeError::ZeroCoefficient`] for a zero
/// edge coefficient, [`DecodeError::RetainedCountOutOfRange`] unless
/// `1 <= retained <= q`, or [`DecodeError::GeometryOverflow`] when workspace
/// geometry does not fit this platform.
pub fn extended_min_sum_check<F: FieldKernels>(
    incoming: &[QaryMessage<F>],
    coefficients: &[F::Elem],
    retained: usize,
) -> Result<Vec<QaryMessage<F>>, DecodeError> {
    if coefficients.len() != incoming.len() {
        return Err(DecodeError::MessageLenMismatch {
            got: coefficients.len(),
            expected: incoming.len(),
        });
    }
    let order = field_order::<F>()?;
    validate_retained(retained, order)?;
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
    ems_update(
        &flat,
        &permutations,
        incoming.len(),
        order,
        retained,
        &mut output,
        &mut workspace,
    );
    output
        .chunks_exact(order)
        .map(QaryMessage::from_log_likelihoods)
        .collect()
}

pub(crate) fn validate_retained(retained: usize, order: usize) -> Result<(), DecodeError> {
    if retained == 0 || retained > order {
        return Err(DecodeError::RetainedCountOutOfRange { retained, order });
    }
    Ok(())
}

pub(crate) fn ems_update(
    incoming: &[f32],
    permutations: &[u32],
    degree: usize,
    order: usize,
    retained: usize,
    outgoing: &mut [f32],
    workspace: &mut CheckWorkspace,
) {
    debug_assert_eq!(incoming.len(), degree * order);
    debug_assert_eq!(permutations.len(), degree * order);
    debug_assert_eq!(outgoing.len(), degree * order);
    debug_assert!((1..=order).contains(&retained));

    for target in 0..degree {
        workspace.state[..order].fill(f32::NEG_INFINITY);
        workspace.state[0] = 0.0;
        for edge in 0..degree {
            if edge == target {
                continue;
            }
            let range = edge * order..(edge + 1) * order;
            select_top(
                &incoming[range.clone()],
                retained,
                &mut workspace.order_indices[..order],
                &mut workspace.selected_indices[..retained],
            );
            workspace.next[..order].fill(f32::NEG_INFINITY);
            for left in 0..order {
                let left_score = workspace.state[left];
                if left_score == f32::NEG_INFINITY {
                    continue;
                }
                for &symbol in &workspace.selected_indices[..retained] {
                    let symbol = usize::try_from(symbol).expect("validated field order");
                    let score = incoming[edge * order + symbol];
                    if score == f32::NEG_INFINITY {
                        continue;
                    }
                    let weighted = usize::try_from(permutations[edge * order + symbol])
                        .expect("validated field order");
                    let destination = left ^ weighted;
                    workspace.next[destination] =
                        workspace.next[destination].max(left_score + score);
                }
            }
            truncate(
                &mut workspace.next[..order],
                retained,
                &mut workspace.order_indices[..order],
            );
            core::mem::swap(&mut workspace.state, &mut workspace.next);
        }

        let target_range = target * order..(target + 1) * order;
        for symbol in 0..order {
            let weighted = usize::try_from(permutations[target * order + symbol])
                .expect("validated field order");
            outgoing[target * order + symbol] = workspace.state[weighted];
        }
        truncate(
            &mut outgoing[target_range.clone()],
            retained,
            &mut workspace.order_indices[..order],
        );
        normalize_unchecked(&mut outgoing[target_range]);
    }
}

fn select_top(values: &[f32], retained: usize, order: &mut [u32], selected: &mut [u32]) {
    debug_assert_eq!(values.len(), order.len());
    for (index, destination) in order.iter_mut().enumerate() {
        *destination = u32::try_from(index).expect("validated field order");
    }
    order.sort_unstable_by(|&left, &right| {
        let left_index = usize::try_from(left).expect("validated field order");
        let right_index = usize::try_from(right).expect("validated field order");
        values[right_index]
            .total_cmp(&values[left_index])
            .then_with(|| left.cmp(&right))
    });
    if !selected.is_empty() {
        selected.copy_from_slice(&order[..retained]);
    }
}

fn truncate(values: &mut [f32], retained: usize, order: &mut [u32]) {
    select_top(values, retained, order, &mut []);
    for &index in &order[retained..] {
        values[usize::try_from(index).expect("validated field order")] = f32::NEG_INFINITY;
    }
}
