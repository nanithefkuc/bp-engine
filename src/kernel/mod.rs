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
pub use simdispatch::{Backend, ParseBackendError};

#[cfg(feature = "simd")]
use simdispatch::Selection;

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
