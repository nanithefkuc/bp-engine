//! Channel LLR conversion and fixed-point quantization.

use super::Llr;
use core::marker::PhantomData;

/// Frozen channel scale for the `i8` decoder.
pub const I8_SCALE: f32 = 4.0;
/// Frozen channel scale for the `i16` decoder.
pub const I16_SCALE: f32 = 256.0;
/// Frozen finite-code threshold where quasi-uniform spacing widens.
pub const QUASI_THRESHOLD: f32 = 16.0;
/// Frozen spacing multiplier above [`QUASI_THRESHOLD`].
pub const QUASI_GROWTH: f32 = 4.0;

/// Uniform real-to-fixed LLR quantization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UniformQuantizer<L> {
    scale: f32,
    marker: PhantomData<fn() -> L>,
}

impl<L: Llr> UniformQuantizer<L> {
    /// Construct a quantizer with `scale` fixed-point units per real LLR unit.
    ///
    /// # Panics
    ///
    /// Panics if `scale` is not finite and positive.
    #[must_use]
    pub fn new(scale: f32) -> Self {
        assert!(
            scale.is_finite() && scale > 0.0,
            "quantization scale must be finite and positive"
        );
        Self {
            scale,
            marker: PhantomData,
        }
    }

    /// Fixed-point units per real LLR unit.
    #[inline]
    #[must_use]
    pub const fn scale(self) -> f32 {
        self.scale
    }

    /// Quantize one real channel LLR.
    #[inline]
    #[must_use]
    pub fn quantize(self, llr: f32) -> L {
        L::from_f32(llr * self.scale)
    }

    /// Quantize a channel vector into caller-owned storage.
    ///
    /// # Panics
    ///
    /// Panics when the input and output lengths differ.
    pub fn quantize_into(self, input: &[f32], output: &mut [L]) {
        assert_eq!(input.len(), output.len(), "quantization length mismatch");
        for (source, destination) in input.iter().zip(output) {
            *destination = self.quantize(*source);
        }
    }
}

impl Default for UniformQuantizer<i8> {
    fn default() -> Self {
        Self::new(I8_SCALE)
    }
}

/// Two-range quasi-uniform quantization.
///
/// Low magnitudes use uniform spacing. Above `threshold`, one fixed-point step
/// represents `growth` times as much channel reliability, extending dynamic
/// range without sacrificing resolution around the decision boundary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuasiUniformQuantizer<L> {
    scale: f32,
    threshold: f32,
    growth: f32,
    marker: PhantomData<fn() -> L>,
}

impl<L: Llr> QuasiUniformQuantizer<L> {
    /// Construct a two-range quantizer.
    ///
    /// # Panics
    ///
    /// Panics unless all parameters are finite and positive.
    #[must_use]
    pub fn new(scale: f32, threshold: f32, growth: f32) -> Self {
        assert!(
            scale.is_finite() && scale > 0.0,
            "quantization scale must be finite and positive"
        );
        assert!(
            threshold.is_finite() && threshold > 0.0,
            "quasi-uniform threshold must be finite and positive"
        );
        assert!(
            growth.is_finite() && growth > 0.0,
            "quasi-uniform growth must be finite and positive"
        );
        Self {
            scale,
            threshold,
            growth,
            marker: PhantomData,
        }
    }

    /// Fixed-point units per real LLR unit in the uniform region.
    #[inline]
    #[must_use]
    pub const fn scale(self) -> f32 {
        self.scale
    }

    /// Last uniformly spaced magnitude.
    #[inline]
    #[must_use]
    pub const fn threshold(self) -> f32 {
        self.threshold
    }

    /// High-range spacing relative to uniform spacing.
    #[inline]
    #[must_use]
    pub const fn growth(self) -> f32 {
        self.growth
    }

    /// Quantize one real channel LLR.
    #[must_use]
    pub fn quantize(self, llr: f32) -> L {
        if llr.is_infinite() {
            return L::from_f32(llr);
        }
        let sign = if llr.is_sign_negative() { -1.0 } else { 1.0 };
        let scaled = llr.abs() * self.scale;
        let magnitude = if scaled <= self.threshold {
            scaled
        } else {
            self.threshold + (scaled - self.threshold) / self.growth
        };
        L::from_f32(sign * magnitude)
    }

    /// Quantize a channel vector into caller-owned storage.
    ///
    /// # Panics
    ///
    /// Panics when the input and output lengths differ.
    pub fn quantize_into(self, input: &[f32], output: &mut [L]) {
        assert_eq!(input.len(), output.len(), "quantization length mismatch");
        for (source, destination) in input.iter().zip(output) {
            *destination = self.quantize(*source);
        }
    }
}

impl Default for QuasiUniformQuantizer<i8> {
    fn default() -> Self {
        Self::new(I8_SCALE, QUASI_THRESHOLD, QUASI_GROWTH)
    }
}

/// BI-AWGN channel LLR for BPSK (`0 → +1`, `1 → -1`).
///
/// # Panics
///
/// Panics unless `noise_variance` is finite and positive.
#[inline]
#[must_use]
pub fn awgn_llr(received: f32, noise_variance: f32) -> f32 {
    assert!(
        noise_variance.is_finite() && noise_variance > 0.0,
        "noise variance must be finite and positive"
    );
    2.0 * received / noise_variance
}

/// BSC channel LLR for one received hard bit.
///
/// # Panics
///
/// Panics unless `crossover` lies strictly between zero and one.
#[must_use]
pub fn bsc_llr(received_one: bool, crossover: f32) -> f32 {
    assert!(
        crossover.is_finite() && crossover > 0.0 && crossover < 1.0,
        "BSC crossover must lie in (0, 1)"
    );
    let magnitude = ((1.0 - crossover) / crossover).ln();
    if received_one { -magnitude } else { magnitude }
}

/// BEC channel LLR: `None` is erased, known bits map to signed infinity.
#[inline]
#[must_use]
pub fn bec_llr<L: Llr>(bit: Option<bool>) -> L {
    match bit {
        Some(false) => L::INFINITY,
        Some(true) => L::from_f32(f32::NEG_INFINITY),
        None => L::default(),
    }
}
