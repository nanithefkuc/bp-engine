//! WebAssembly `simd128` integer message kernels.

#![allow(unsafe_code)]

use core::arch::wasm32::*;

use super::scalar::{adjusted_i8_magnitude, i8_check_state, write_i8_from_state};

const LANES: [i8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Compressed min-sum with 16-byte WebAssembly SIMD lanes.
pub fn min_sum_simd128(inbox: &mut [i8], normalization: f32, offset: f32) {
    if inbox.len() < 2 {
        super::scalar::min_sum_i8(inbox, normalization, offset);
        return;
    }
    // SAFETY: this module is reachable only in a `+simd128` build.
    unsafe { min_sum_simd128_impl(inbox, normalization, offset) }
}

#[target_feature(enable = "simd128")]
unsafe fn min_sum_simd128_impl(inbox: &mut [i8], normalization: f32, offset: f32) {
    let state = i8_check_state(inbox);
    let minimum = adjusted_i8_magnitude(state.minimum, normalization, offset);
    let second = adjusted_i8_magnitude(state.second, normalization, offset);
    let vector_len = inbox.len() & !15;
    let pointer = inbox.as_mut_ptr();
    let mut position = 0usize;
    while position < vector_len {
        // SAFETY: every load/store stays within this 16-byte chunk.
        unsafe {
            let input = v128_load(pointer.add(position).cast());
            let negative = i8x16_lt(input, i8x16_splat(0));
            let parity = i8x16_splat(if state.negative_parity { -1 } else { 0 });
            let output_sign = v128_xor(negative, parity);
            let argmin = if (position..position + 16).contains(&state.minimum_index) {
                i8x16_eq(
                    v128_load(LANES.as_ptr().cast()),
                    i8x16_splat(
                        i8::try_from(state.minimum_index - position).expect("Wasm lane offset"),
                    ),
                )
            } else {
                i8x16_splat(0)
            };
            let magnitudes = v128_bitselect(i8x16_splat(second), i8x16_splat(minimum), argmin);
            let signed = i8x16_sub(v128_xor(magnitudes, output_sign), output_sign);
            v128_store(pointer.add(position).cast(), signed);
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
