//! AArch64 NEON integer message kernels.

#![allow(unsafe_code)]

use core::arch::aarch64::*;

use super::scalar::{adjusted_i8_magnitude, i8_check_state, write_i8_from_state};

const LANES: [i8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Compressed min-sum with 16-byte NEON output lanes.
pub fn min_sum_neon(inbox: &mut [i8], normalization: f32, offset: f32) {
    if inbox.len() < 2 {
        super::scalar::min_sum_i8(inbox, normalization, offset);
        return;
    }
    // SAFETY: selection of the Neon backend proves NEON support.
    unsafe { min_sum_neon_impl(inbox, normalization, offset) }
}

#[cfg(feature = "internals")]
pub(super) fn min_sum_neon_forced(inbox: &mut [i8], normalization: f32, offset: f32) {
    // SAFETY: the Neon dispatch arm proves NEON support.
    unsafe { min_sum_neon_impl(inbox, normalization, offset) }
}

#[target_feature(enable = "neon")]
unsafe fn min_sum_neon_impl(inbox: &mut [i8], normalization: f32, offset: f32) {
    let state = i8_check_state(inbox);
    let minimum_index = state.minimum_index();
    let minimum = adjusted_i8_magnitude(state.minimum, normalization, offset);
    let second = adjusted_i8_magnitude(state.second, normalization, offset);
    let vector_len = inbox.len() & !15;
    let pointer = inbox.as_mut_ptr();
    let mut position = 0usize;
    while position < vector_len {
        // SAFETY: every load/store stays within this 16-byte chunk.
        unsafe {
            let input = vld1q_s8(pointer.add(position));
            let negative = vcltq_s8(input, vdupq_n_s8(0));
            let parity = vdupq_n_u8(if state.negative_parity { u8::MAX } else { 0 });
            let output_sign = veorq_u8(negative, parity);
            let argmin = if (position..position + 16).contains(&minimum_index) {
                vceqq_s8(
                    vld1q_s8(LANES.as_ptr()),
                    vdupq_n_s8(i8::try_from(minimum_index - position).expect("NEON lane offset")),
                )
            } else {
                vdupq_n_u8(0)
            };
            let magnitudes = vbslq_s8(argmin, vdupq_n_s8(second), vdupq_n_s8(minimum));
            let signed = vsubq_u8(
                veorq_u8(vreinterpretq_u8_s8(magnitudes), output_sign),
                output_sign,
            );
            vst1q_s8(pointer.add(position), vreinterpretq_s8_u8(signed));
        }
        position += 16;
    }
    write_i8_from_state(
        &mut inbox[vector_len..],
        vector_len,
        state,
        normalization,
        offset,
    );
}

/// Saturating `i8` extrinsic subtraction with 16-byte NEON lanes.
pub fn extrinsic_sub_neon(posterior: &mut [i8], incoming: &[i8]) {
    assert_eq!(posterior.len(), incoming.len());
    // SAFETY: selection of the Neon backend proves NEON support.
    unsafe { extrinsic_sub_neon_impl(posterior, incoming) }
}

#[target_feature(enable = "neon")]
unsafe fn extrinsic_sub_neon_impl(posterior: &mut [i8], incoming: &[i8]) {
    let vector_len = posterior.len() & !15;
    let maximum = vdupq_n_s8(63);
    let minimum = vdupq_n_s8(-63);
    let mut position = 0usize;
    while position < vector_len {
        // SAFETY: every load/store stays within this 16-byte chunk.
        unsafe {
            let destination = vld1q_s8(posterior.as_ptr().add(position));
            let source = vld1q_s8(incoming.as_ptr().add(position));
            let difference = vqsubq_s8(destination, source);
            let clamped = vmaxq_s8(minimum, vminq_s8(maximum, difference));
            vst1q_s8(posterior.as_mut_ptr().add(position), clamped);
        }
        position += 16;
    }
    super::scalar::extrinsic_sub(&mut posterior[vector_len..], &incoming[vector_len..]);
}

/// Test `i8` lanes for known-bit sentinels with NEON.
#[must_use]
pub fn all_finite_neon(values: &[i8]) -> bool {
    // SAFETY: selection of the Neon backend proves NEON support.
    unsafe { all_finite_neon_impl(values) }
}

#[target_feature(enable = "neon")]
unsafe fn all_finite_neon_impl(values: &[i8]) -> bool {
    let vector_len = values.len() & !15;
    let positive = vdupq_n_s8(127);
    let negative = vdupq_n_s8(-127);
    let mut position = 0usize;
    while position < vector_len {
        // SAFETY: `position + 16 <= vector_len <= values.len()`.
        let lanes = unsafe { vld1q_s8(values.as_ptr().add(position)) };
        let sentinel = vorrq_u8(vceqq_s8(lanes, positive), vceqq_s8(lanes, negative));
        if vmaxvq_u8(sentinel) != 0 {
            return false;
        }
        position += 16;
    }
    values[vector_len..]
        .iter()
        .all(|value| value.unsigned_abs() != 127)
}
