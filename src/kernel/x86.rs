//! x86 and x86-64 integer message kernels.

#![allow(unsafe_code)]

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use super::scalar::{adjusted_i8_magnitude, i8_check_state, write_i8_from_state};

const LANES_32: [i8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31,
];
const LANES_16: [i8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Compressed min-sum with 32-byte AVX2 output lanes.
pub fn min_sum_avx2(inbox: &mut [i8], normalization: f32, offset: f32) {
    if inbox.len() < 2 {
        super::scalar::min_sum_i8(inbox, normalization, offset);
        return;
    }
    // SAFETY: selection of the V3 backend proves AVX2 support.
    unsafe { min_sum_avx2_impl(inbox, normalization, offset) }
}

#[target_feature(enable = "avx2")]
unsafe fn min_sum_avx2_impl(inbox: &mut [i8], normalization: f32, offset: f32) {
    let state = i8_check_state(inbox);
    let minimum = adjusted_i8_magnitude(state.minimum, normalization, offset);
    let second = adjusted_i8_magnitude(state.second, normalization, offset);
    let vector_len = inbox.len() & !31;
    let pointer = inbox.as_mut_ptr();
    let mut position = 0usize;
    while position < vector_len {
        // SAFETY: every load/store stays within this 32-byte chunk.
        unsafe {
            let input = _mm256_loadu_si256(pointer.add(position).cast());
            let negative = _mm256_cmpgt_epi8(_mm256_setzero_si256(), input);
            let parity = _mm256_set1_epi8(if state.negative_parity { -1 } else { 0 });
            let output_sign = _mm256_xor_si256(negative, parity);
            let argmin = if (position..position + 32).contains(&state.minimum_index) {
                let lanes = _mm256_loadu_si256(LANES_32.as_ptr().cast());
                _mm256_cmpeq_epi8(
                    lanes,
                    _mm256_set1_epi8(
                        i8::try_from(state.minimum_index - position).expect("AVX2 lane offset"),
                    ),
                )
            } else {
                _mm256_setzero_si256()
            };
            let magnitudes =
                _mm256_blendv_epi8(_mm256_set1_epi8(minimum), _mm256_set1_epi8(second), argmin);
            let signed = _mm256_sub_epi8(_mm256_xor_si256(magnitudes, output_sign), output_sign);
            _mm256_storeu_si256(pointer.add(position).cast(), signed);
        }
        position += 32;
    }
    write_i8_from_state(
        &mut inbox[vector_len..],
        vector_len,
        state,
        normalization,
        offset,
    );
}

/// Compressed min-sum with 16-byte SSE4.1 output lanes.
pub fn min_sum_sse41(inbox: &mut [i8], normalization: f32, offset: f32) {
    if inbox.len() < 2 {
        super::scalar::min_sum_i8(inbox, normalization, offset);
        return;
    }
    // SAFETY: selection of the V2 backend proves SSE4.2 and therefore SSE4.1.
    unsafe { min_sum_sse41_impl(inbox, normalization, offset) }
}

#[target_feature(enable = "sse4.1")]
unsafe fn min_sum_sse41_impl(inbox: &mut [i8], normalization: f32, offset: f32) {
    let state = i8_check_state(inbox);
    let minimum = adjusted_i8_magnitude(state.minimum, normalization, offset);
    let second = adjusted_i8_magnitude(state.second, normalization, offset);
    let vector_len = inbox.len() & !15;
    let pointer = inbox.as_mut_ptr();
    let mut position = 0usize;
    while position < vector_len {
        // SAFETY: every load/store stays within this 16-byte chunk.
        unsafe {
            let input = _mm_loadu_si128(pointer.add(position).cast());
            let negative = _mm_cmpgt_epi8(_mm_setzero_si128(), input);
            let parity = _mm_set1_epi8(if state.negative_parity { -1 } else { 0 });
            let output_sign = _mm_xor_si128(negative, parity);
            let argmin = if (position..position + 16).contains(&state.minimum_index) {
                let lanes = _mm_loadu_si128(LANES_16.as_ptr().cast());
                _mm_cmpeq_epi8(
                    lanes,
                    _mm_set1_epi8(
                        i8::try_from(state.minimum_index - position).expect("SSE lane offset"),
                    ),
                )
            } else {
                _mm_setzero_si128()
            };
            let magnitudes = _mm_blendv_epi8(_mm_set1_epi8(minimum), _mm_set1_epi8(second), argmin);
            let signed = _mm_sub_epi8(_mm_xor_si128(magnitudes, output_sign), output_sign);
            _mm_storeu_si128(pointer.add(position).cast(), signed);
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

/// Compressed min-sum with baseline 16-byte SSE2 output lanes.
pub fn min_sum_sse2(inbox: &mut [i8], normalization: f32, offset: f32) {
    if inbox.len() < 2 {
        super::scalar::min_sum_i8(inbox, normalization, offset);
        return;
    }
    // SAFETY: selection of V1 proves SSE2 (also baseline on x86-64).
    unsafe { min_sum_sse2_impl(inbox, normalization, offset) }
}

#[target_feature(enable = "sse2")]
unsafe fn min_sum_sse2_impl(inbox: &mut [i8], normalization: f32, offset: f32) {
    let state = i8_check_state(inbox);
    let minimum = adjusted_i8_magnitude(state.minimum, normalization, offset);
    let second = adjusted_i8_magnitude(state.second, normalization, offset);
    let vector_len = inbox.len() & !15;
    let pointer = inbox.as_mut_ptr();
    let mut position = 0usize;
    while position < vector_len {
        // SAFETY: every load/store stays within this 16-byte chunk.
        unsafe {
            let input = _mm_loadu_si128(pointer.add(position).cast());
            let negative = _mm_cmpgt_epi8(_mm_setzero_si128(), input);
            let parity = _mm_set1_epi8(if state.negative_parity { -1 } else { 0 });
            let output_sign = _mm_xor_si128(negative, parity);
            let argmin = if (position..position + 16).contains(&state.minimum_index) {
                let lanes = _mm_loadu_si128(LANES_16.as_ptr().cast());
                _mm_cmpeq_epi8(
                    lanes,
                    _mm_set1_epi8(
                        i8::try_from(state.minimum_index - position).expect("SSE lane offset"),
                    ),
                )
            } else {
                _mm_setzero_si128()
            };
            let min_vector = _mm_set1_epi8(minimum);
            let second_vector = _mm_set1_epi8(second);
            let magnitudes = _mm_or_si128(
                _mm_and_si128(argmin, second_vector),
                _mm_andnot_si128(argmin, min_vector),
            );
            let signed = _mm_sub_epi8(_mm_xor_si128(magnitudes, output_sign), output_sign);
            _mm_storeu_si128(pointer.add(position).cast(), signed);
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
