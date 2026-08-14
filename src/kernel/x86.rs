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
    // The forced V3 twin is 1.030x scalar at degree 2; see BENCHMARKS.md.
    if inbox.len() < 2 {
        super::scalar::min_sum_i8(inbox, normalization, offset);
        return;
    }
    // SAFETY: selection of the V3 backend proves AVX2 support.
    unsafe { min_sum_avx2_impl(inbox, normalization, offset) }
}

#[cfg(feature = "internals")]
pub(super) fn min_sum_avx2_forced(inbox: &mut [i8], normalization: f32, offset: f32) {
    // SAFETY: the V3 dispatch arm proves AVX2 support.
    unsafe { min_sum_avx2_impl(inbox, normalization, offset) }
}

#[target_feature(enable = "avx2")]
unsafe fn min_sum_avx2_impl(inbox: &mut [i8], normalization: f32, offset: f32) {
    let state = i8_check_state(inbox);
    let minimum_index = state.minimum_index();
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
            let argmin = if (position..position + 32).contains(&minimum_index) {
                let lanes = _mm256_loadu_si256(LANES_32.as_ptr().cast());
                _mm256_cmpeq_epi8(
                    lanes,
                    _mm256_set1_epi8(
                        i8::try_from(minimum_index - position).expect("AVX2 lane offset"),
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
    // A degree-16 cutoff is 1.049x the degree-4 twin on the standard QC graph;
    // see BENCHMARKS.md.
    if inbox.len() < 16 {
        super::scalar::min_sum_i8(inbox, normalization, offset);
        return;
    }
    // SAFETY: selection of the V2 backend proves SSE4.2 and therefore SSE4.1.
    unsafe { min_sum_sse41_impl(inbox, normalization, offset) }
}

#[cfg(feature = "internals")]
pub(super) fn min_sum_sse41_forced(inbox: &mut [i8], normalization: f32, offset: f32) {
    // SAFETY: the V2 dispatch arm proves SSE4.1 support.
    unsafe { min_sum_sse41_impl(inbox, normalization, offset) }
}

#[target_feature(enable = "sse4.1")]
unsafe fn min_sum_sse41_impl(inbox: &mut [i8], normalization: f32, offset: f32) {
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
            let input = _mm_loadu_si128(pointer.add(position).cast());
            let negative = _mm_cmpgt_epi8(_mm_setzero_si128(), input);
            let parity = _mm_set1_epi8(if state.negative_parity { -1 } else { 0 });
            let output_sign = _mm_xor_si128(negative, parity);
            let argmin = if (position..position + 16).contains(&minimum_index) {
                let lanes = _mm_loadu_si128(LANES_16.as_ptr().cast());
                _mm_cmpeq_epi8(
                    lanes,
                    _mm_set1_epi8(i8::try_from(minimum_index - position).expect("SSE lane offset")),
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
    // The forced V1 twin is 1.053x scalar at degree 16; see BENCHMARKS.md.
    if inbox.len() < 16 {
        super::scalar::min_sum_i8(inbox, normalization, offset);
        return;
    }
    // SAFETY: selection of V1 proves SSE2 (also baseline on x86-64).
    unsafe { min_sum_sse2_impl(inbox, normalization, offset) }
}

#[cfg(feature = "internals")]
pub(super) fn min_sum_sse2_forced(inbox: &mut [i8], normalization: f32, offset: f32) {
    // SAFETY: the V1 dispatch arm proves SSE2 support.
    unsafe { min_sum_sse2_impl(inbox, normalization, offset) }
}

#[target_feature(enable = "sse2")]
unsafe fn min_sum_sse2_impl(inbox: &mut [i8], normalization: f32, offset: f32) {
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
            let input = _mm_loadu_si128(pointer.add(position).cast());
            let negative = _mm_cmpgt_epi8(_mm_setzero_si128(), input);
            let parity = _mm_set1_epi8(if state.negative_parity { -1 } else { 0 });
            let output_sign = _mm_xor_si128(negative, parity);
            let argmin = if (position..position + 16).contains(&minimum_index) {
                let lanes = _mm_loadu_si128(LANES_16.as_ptr().cast());
                _mm_cmpeq_epi8(
                    lanes,
                    _mm_set1_epi8(i8::try_from(minimum_index - position).expect("SSE lane offset")),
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

/// Saturating `i8` extrinsic subtraction with 32-byte AVX2 lanes.
pub fn extrinsic_sub_avx2(posterior: &mut [i8], incoming: &[i8]) {
    assert_eq!(posterior.len(), incoming.len());
    // SAFETY: selection of the V3 backend proves AVX2 support.
    unsafe { extrinsic_sub_avx2_impl(posterior, incoming) }
}

#[target_feature(enable = "avx2")]
unsafe fn extrinsic_sub_avx2_impl(posterior: &mut [i8], incoming: &[i8]) {
    let vector_len = posterior.len() & !31;
    let maximum = _mm256_set1_epi8(63);
    let minimum = _mm256_set1_epi8(-63);
    let mut position = 0usize;
    while position < vector_len {
        // SAFETY: `position + 32 <= vector_len <= len`; unaligned loads and
        // stores accept every valid slice address.
        unsafe {
            let destination = _mm256_loadu_si256(posterior.as_ptr().add(position).cast());
            let source = _mm256_loadu_si256(incoming.as_ptr().add(position).cast());
            let difference = _mm256_subs_epi8(destination, source);
            let clamped = _mm256_max_epi8(minimum, _mm256_min_epi8(maximum, difference));
            _mm256_storeu_si256(posterior.as_mut_ptr().add(position).cast(), clamped);
        }
        position += 32;
    }
    super::scalar::extrinsic_sub(&mut posterior[vector_len..], &incoming[vector_len..]);
}

/// Saturating `i8` extrinsic subtraction with 16-byte SSE4.1 lanes.
pub fn extrinsic_sub_sse41(posterior: &mut [i8], incoming: &[i8]) {
    assert_eq!(posterior.len(), incoming.len());
    // SAFETY: selection of the V2 backend proves SSE4.1 support.
    unsafe { extrinsic_sub_sse41_impl(posterior, incoming) }
}

#[target_feature(enable = "sse4.1")]
unsafe fn extrinsic_sub_sse41_impl(posterior: &mut [i8], incoming: &[i8]) {
    let vector_len = posterior.len() & !15;
    let maximum = _mm_set1_epi8(63);
    let minimum = _mm_set1_epi8(-63);
    let mut position = 0usize;
    while position < vector_len {
        // SAFETY: `position + 16 <= vector_len <= len`; unaligned loads and
        // stores accept every valid slice address.
        unsafe {
            let destination = _mm_loadu_si128(posterior.as_ptr().add(position).cast());
            let source = _mm_loadu_si128(incoming.as_ptr().add(position).cast());
            let difference = _mm_subs_epi8(destination, source);
            let clamped = _mm_max_epi8(minimum, _mm_min_epi8(maximum, difference));
            _mm_storeu_si128(posterior.as_mut_ptr().add(position).cast(), clamped);
        }
        position += 16;
    }
    super::scalar::extrinsic_sub(&mut posterior[vector_len..], &incoming[vector_len..]);
}

/// Saturating `i8` extrinsic subtraction with 16-byte SSE2 lanes.
pub fn extrinsic_sub_sse2(posterior: &mut [i8], incoming: &[i8]) {
    assert_eq!(posterior.len(), incoming.len());
    // SAFETY: SSE2 is baseline on x86-64 and selection of V1 proves it on x86.
    unsafe { extrinsic_sub_sse2_impl(posterior, incoming) }
}

#[target_feature(enable = "sse2")]
unsafe fn extrinsic_sub_sse2_impl(posterior: &mut [i8], incoming: &[i8]) {
    let vector_len = posterior.len() & !15;
    let maximum = _mm_set1_epi8(63);
    let minimum = _mm_set1_epi8(-63);
    let mut position = 0usize;
    while position < vector_len {
        // SAFETY: `position + 16 <= vector_len <= len`; unaligned loads and
        // stores accept every valid slice address.
        unsafe {
            let destination = _mm_loadu_si128(posterior.as_ptr().add(position).cast());
            let source = _mm_loadu_si128(incoming.as_ptr().add(position).cast());
            let difference = _mm_subs_epi8(destination, source);
            let above = _mm_cmpgt_epi8(difference, maximum);
            let upper = _mm_or_si128(
                _mm_and_si128(above, maximum),
                _mm_andnot_si128(above, difference),
            );
            let below = _mm_cmpgt_epi8(minimum, upper);
            let clamped = _mm_or_si128(
                _mm_and_si128(below, minimum),
                _mm_andnot_si128(below, upper),
            );
            _mm_storeu_si128(posterior.as_mut_ptr().add(position).cast(), clamped);
        }
        position += 16;
    }
    super::scalar::extrinsic_sub(&mut posterior[vector_len..], &incoming[vector_len..]);
}

/// Test `i8` lanes for known-bit sentinels with AVX2.
#[must_use]
pub fn all_finite_avx2(values: &[i8]) -> bool {
    // SAFETY: selection of the V3 backend proves AVX2 support.
    unsafe { all_finite_avx2_impl(values) }
}

#[target_feature(enable = "avx2")]
unsafe fn all_finite_avx2_impl(values: &[i8]) -> bool {
    let vector_len = values.len() & !31;
    let sentinel = _mm256_set1_epi8(127);
    let mut position = 0usize;
    while position < vector_len {
        // SAFETY: `position + 32 <= vector_len <= values.len()`.
        let lanes = unsafe { _mm256_loadu_si256(values.as_ptr().add(position).cast()) };
        if _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_abs_epi8(lanes), sentinel)) != 0 {
            return false;
        }
        position += 32;
    }
    values[vector_len..]
        .iter()
        .all(|value| value.unsigned_abs() != 127)
}

/// Test `i8` lanes for known-bit sentinels with SSE.
#[must_use]
pub fn all_finite_sse(values: &[i8]) -> bool {
    // SAFETY: selection of V1 or V2 proves SSE2 support.
    unsafe { all_finite_sse_impl(values) }
}

#[target_feature(enable = "sse2")]
unsafe fn all_finite_sse_impl(values: &[i8]) -> bool {
    let vector_len = values.len() & !15;
    let positive = _mm_set1_epi8(127);
    let negative = _mm_set1_epi8(-127);
    let mut position = 0usize;
    while position < vector_len {
        // SAFETY: `position + 16 <= vector_len <= values.len()`.
        let lanes = unsafe { _mm_loadu_si128(values.as_ptr().add(position).cast()) };
        let sentinel = _mm_or_si128(
            _mm_cmpeq_epi8(lanes, positive),
            _mm_cmpeq_epi8(lanes, negative),
        );
        if _mm_movemask_epi8(sentinel) != 0 {
            return false;
        }
        position += 16;
    }
    values[vector_len..]
        .iter()
        .all(|value| value.unsigned_abs() != 127)
}
