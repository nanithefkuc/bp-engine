//! Message-update kernels and runtime backend selection.

mod layout;
#[cfg(feature = "internals")]
pub mod scalar;
#[cfg(not(feature = "internals"))]
pub(crate) mod scalar;

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
mod aarch64;
#[cfg(all(feature = "simd", target_arch = "wasm32"))]
mod wasm;
#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
mod x86;

pub(crate) use layout::AlignedBuffer;
#[cfg(not(feature = "internals"))]
use simdispatch::Backend;
#[cfg(feature = "internals")]
pub use simdispatch::{Backend, ParseBackendError};

#[cfg(feature = "simd")]
use simdispatch::Selection;

#[cfg(any(feature = "simd", feature = "internals"))]
/// SIMD tiers implemented by the binary LLR kernels.
pub const BP_ENGINE_TIERS: &[Backend] = &[
    Backend::V3,
    Backend::V2,
    Backend::V1,
    Backend::Neon,
    Backend::Wasm128,
    Backend::Scalar,
];

/// Backend selected once for this process.
#[inline]
#[must_use]
pub fn backend() -> Backend {
    #[cfg(feature = "simd")]
    {
        *BACKEND
    }
    #[cfg(not(feature = "simd"))]
    {
        Backend::Scalar
    }
}

#[cfg(feature = "simd")]
static BACKEND: std::sync::LazyLock<Backend> = std::sync::LazyLock::new(|| {
    Selection::new("SIMD_BACKEND")
        .supports(BP_ENGINE_TIERS)
        .resolve()
});

/// Dispatch an `i8` compressed min-sum check update.
pub fn min_sum_i8(inbox: &mut [i8], normalization: f32, offset: f32) {
    match backend() {
        #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
        Backend::V3 => x86::min_sum_avx2(inbox, normalization, offset),
        #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
        Backend::V2 => x86::min_sum_sse41(inbox, normalization, offset),
        #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
        Backend::V1 => x86::min_sum_sse2(inbox, normalization, offset),
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        Backend::Neon => aarch64::min_sum_neon(inbox, normalization, offset),
        #[cfg(all(feature = "simd", target_arch = "wasm32"))]
        Backend::Wasm128 => wasm::min_sum_simd128(inbox, normalization, offset),
        _ => scalar::min_sum_i8(inbox, normalization, offset),
    }
}

/// Dispatch the selected compressed min-sum kernel without its scalar crossover.
#[cfg(feature = "internals")]
#[doc(hidden)]
pub fn forced_min_sum_i8(inbox: &mut [i8], normalization: f32, offset: f32) {
    if inbox.len() < 2 {
        scalar::min_sum_i8(inbox, normalization, offset);
        return;
    }
    match backend() {
        #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
        Backend::V3 => x86::min_sum_avx2_forced(inbox, normalization, offset),
        #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
        Backend::V2 => x86::min_sum_sse41_forced(inbox, normalization, offset),
        #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
        Backend::V1 => x86::min_sum_sse2_forced(inbox, normalization, offset),
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        Backend::Neon => aarch64::min_sum_neon_forced(inbox, normalization, offset),
        #[cfg(all(feature = "simd", target_arch = "wasm32"))]
        Backend::Wasm128 => wasm::min_sum_simd128_forced(inbox, normalization, offset),
        _ => scalar::min_sum_i8(inbox, normalization, offset),
    }
}

/// Subtract finite incoming `i8` messages from finite posterior messages.
#[doc(hidden)]
pub fn finite_extrinsic_sub_i8(posterior: &mut [i8], incoming: &[i8]) {
    assert_eq!(posterior.len(), incoming.len());
    debug_assert!(posterior.iter().all(|value| value.unsigned_abs() <= 63));
    debug_assert!(incoming.iter().all(|value| value.unsigned_abs() <= 63));
    match backend() {
        #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
        Backend::V3 => x86::extrinsic_sub_avx2(posterior, incoming),
        #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
        Backend::V2 => x86::extrinsic_sub_sse41(posterior, incoming),
        #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
        Backend::V1 => x86::extrinsic_sub_sse2(posterior, incoming),
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        Backend::Neon => aarch64::extrinsic_sub_neon(posterior, incoming),
        #[cfg(all(feature = "simd", target_arch = "wasm32"))]
        Backend::Wasm128 => wasm::extrinsic_sub_simd128(posterior, incoming),
        _ => scalar::extrinsic_sub(posterior, incoming),
    }
}

/// Test whether an `i8` message slice contains no known-bit sentinels.
#[doc(hidden)]
#[must_use]
pub fn all_finite_i8(values: &[i8]) -> bool {
    match backend() {
        #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
        Backend::V3 => x86::all_finite_avx2(values),
        #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
        Backend::V2 | Backend::V1 => x86::all_finite_sse(values),
        #[cfg(all(feature = "simd", target_arch = "aarch64"))]
        Backend::Neon => aarch64::all_finite_neon(values),
        #[cfg(all(feature = "simd", target_arch = "wasm32"))]
        Backend::Wasm128 => wasm::all_finite_simd128(values),
        _ => values.iter().all(|value| value.unsigned_abs() != 127),
    }
}
