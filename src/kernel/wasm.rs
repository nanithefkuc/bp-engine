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

#[cfg(feature = "internals")]
pub(super) fn min_sum_simd128_forced(inbox: &mut [i8], normalization: f32, offset: f32) {
    // SAFETY: this module is reachable only in a `+simd128` build.
    unsafe { min_sum_simd128_impl(inbox, normalization, offset) }
}

#[target_feature(enable = "simd128")]
unsafe fn min_sum_simd128_impl(inbox: &mut [i8], normalization: f32, offset: f32) {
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
            let input = v128_load(pointer.add(position).cast());
            let negative = i8x16_lt(input, i8x16_splat(0));
            let parity = i8x16_splat(if state.negative_parity { -1 } else { 0 });
            let output_sign = v128_xor(negative, parity);
            let argmin = if (position..position + 16).contains(&minimum_index) {
                i8x16_eq(
                    v128_load(LANES.as_ptr().cast()),
                    i8x16_splat(i8::try_from(minimum_index - position).expect("Wasm lane offset")),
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

/// Saturating `i8` extrinsic subtraction with 16-byte WebAssembly SIMD lanes.
pub fn extrinsic_sub_simd128(posterior: &mut [i8], incoming: &[i8]) {
    assert_eq!(posterior.len(), incoming.len());
    // SAFETY: this module is reachable only in a `+simd128` build.
    unsafe { extrinsic_sub_simd128_impl(posterior, incoming) }
}

#[target_feature(enable = "simd128")]
unsafe fn extrinsic_sub_simd128_impl(posterior: &mut [i8], incoming: &[i8]) {
    let vector_len = posterior.len() & !15;
    let maximum = i8x16_splat(63);
    let minimum = i8x16_splat(-63);
    let mut position = 0usize;
    while position < vector_len {
        // SAFETY: every load/store stays within this 16-byte chunk.
        unsafe {
            let destination = v128_load(posterior.as_ptr().add(position).cast());
            let source = v128_load(incoming.as_ptr().add(position).cast());
            let difference = i8x16_sub_sat(destination, source);
            let clamped = i8x16_max(minimum, i8x16_min(maximum, difference));
            v128_store(posterior.as_mut_ptr().add(position).cast(), clamped);
        }
        position += 16;
    }
    super::scalar::extrinsic_sub(&mut posterior[vector_len..], &incoming[vector_len..]);
}

/// Test `i8` lanes for known-bit sentinels with WebAssembly SIMD.
#[must_use]
pub fn all_finite_simd128(values: &[i8]) -> bool {
    // SAFETY: this module is reachable only in a `+simd128` build.
    unsafe { all_finite_simd128_impl(values) }
}

#[target_feature(enable = "simd128")]
unsafe fn all_finite_simd128_impl(values: &[i8]) -> bool {
    let vector_len = values.len() & !15;
    let positive = i8x16_splat(127);
    let negative = i8x16_splat(-127);
    let mut position = 0usize;
    while position < vector_len {
        // SAFETY: `position + 16 <= vector_len <= values.len()`.
        let lanes = unsafe { v128_load(values.as_ptr().add(position).cast()) };
        let sentinel = v128_or(i8x16_eq(lanes, positive), i8x16_eq(lanes, negative));
        if v128_any_true(sentinel) {
            return false;
        }
        position += 16;
    }
    values[vector_len..]
        .iter()
        .all(|value| value.unsigned_abs() != 127)
}
