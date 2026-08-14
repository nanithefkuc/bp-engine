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

#[target_feature(enable = "neon")]
unsafe fn min_sum_neon_impl(inbox: &mut [i8], normalization: f32, offset: f32) {
    let state = i8_check_state(inbox);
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
            let argmin = if (position..position + 16).contains(&state.minimum_index) {
                vceqq_s8(
                    vld1q_s8(LANES.as_ptr()),
                    vdupq_n_s8(
                        i8::try_from(state.minimum_index - position).expect("NEON lane offset"),
                    ),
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
