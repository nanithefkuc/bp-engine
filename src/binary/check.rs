//! Check-node update rules for binary belief propagation.

use core::fmt::Debug;
use fgraph::topology::TannerGraph;
use softmetric::llr::Llr;
use softmetric::ops;

/// Frozen offset for the default `i8` offset-min-sum decoder.
pub const OMS_BETA_I8: f32 = 1.0;
/// Frozen offset for the default `i16` offset-min-sum decoder.
pub const OMS_BETA_I16: f32 = 64.0;
/// Frozen real-domain offset for the default `f32` offset-min-sum decoder.
pub const OMS_BETA_F32: f32 = 0.25;

/// Consumer-supplied component check-node rule.
pub trait CheckNode<L: Llr>: Debug {
    /// Replace incoming variable-to-check messages with outgoing
    /// check-to-variable messages in the same edge order.
    fn update(&self, inbox: &mut [L]);

    /// Scratch-reusing variant of [`update`](Self::update).
    ///
    /// Consumers only need to implement [`update`](Self::update); built-in
    /// rules override this hook to reuse [`Workspace`](super::Workspace) scratch
    /// without heap allocation.
    #[inline]
    fn update_with_scratch(&self, inbox: &mut [L], _scratch: &mut [f64]) {
        self.update(inbox);
    }

    /// Whether this rule needs per-edge `f64` scratch sized by max check degree.
    #[inline]
    fn needs_sum_product_scratch(&self) -> bool {
        false
    }

    /// Whether the component constraint yields canonical LLRs without post-pass normalization.
    #[inline]
    fn output_is_canonical(&self) -> bool {
        false
    }

    /// Whether the variable step suppresses messages whose signs oscillate.
    #[inline]
    fn self_corrected(&self) -> bool {
        false
    }

    /// Test the component constraint against incident hard bits (`false = 0`, `true = 1`).
    fn satisfied(&self, hard_bits: &mut dyn Iterator<Item = bool>) -> bool;

    /// Count satisfied checks across `graph` for packed-byte hard decisions (`0 | 1`).
    ///
    /// Overriding this method avoids dynamic iterator dispatch on hot inner
    /// syndrome checks while keeping the open trait simple.
    fn satisfied_checks(&self, graph: &TannerGraph, hard: &[u8]) -> u32 {
        let mut count = 0u32;
        for check in 0..graph.check_count() {
            if let Some(neighbors) = graph.check_neighbors(check) {
                let mut bits = neighbors.iter().map(|&var| (hard[var as usize] & 1) != 0);
                if self.satisfied(&mut bits) {
                    count += 1;
                }
            }
        }
        count
    }

    #[doc(hidden)]
    #[inline]
    fn single_parity_algorithm(&self) -> Option<SingleParityAlgorithm> {
        None
    }
}

/// Update rule for a binary single-parity check.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum SingleParityAlgorithm {
    /// Exact LLR-domain sum-product with representation scale `scale`.
    SumProduct {
        /// Representation units per natural LLR unit (`1.0` for `f32`).
        scale: f32,
    },
    /// Uncorrected min-sum.
    MinSum,
    /// Min-sum with outgoing magnitudes multiplied by `alpha`.
    NormalizedMinSum {
        /// Magnitude multiplier in `(0, 1]`.
        alpha: f32,
    },
    /// Min-sum with `beta` subtracted from outgoing magnitudes.
    OffsetMinSum {
        /// Non-negative offset in the representation's units.
        beta: f32,
    },
    /// Offset min-sum plus variable-message sign-flip suppression.
    SelfCorrectedMinSum {
        /// Non-negative offset in the representation's units.
        beta: f32,
    },
}

/// Binary single even-parity check node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SingleParity {
    algorithm: SingleParityAlgorithm,
}

impl SingleParity {
    /// Unscaled exact sum-product check updates (`scale = 1.0`).
    #[inline]
    #[must_use]
    pub const fn sum_product() -> Self {
        Self {
            algorithm: SingleParityAlgorithm::SumProduct { scale: 1.0 },
        }
    }

    /// Scaled exact sum-product check updates for fixed-point LLR formats.
    ///
    /// # Panics
    ///
    /// Panics unless `scale` is finite and strictly positive.
    #[must_use]
    #[track_caller]
    pub fn sum_product_scaled(scale: f32) -> Self {
        assert!(
            scale.is_finite() && scale > 0.0,
            "sum-product scale must be finite and positive"
        );
        Self {
            algorithm: SingleParityAlgorithm::SumProduct { scale },
        }
    }

    /// Uncorrected min-sum check updates.
    #[inline]
    #[must_use]
    pub const fn min_sum() -> Self {
        Self {
            algorithm: SingleParityAlgorithm::MinSum,
        }
    }

    /// Normalized min-sum check updates.
    ///
    /// # Panics
    ///
    /// Panics unless `alpha` lies in `(0, 1]`.
    #[must_use]
    #[track_caller]
    pub fn normalized_min_sum(alpha: f32) -> Self {
        assert!(
            alpha.is_finite() && alpha > 0.0 && alpha <= 1.0,
            "NMS alpha must lie in (0, 1]"
        );
        Self {
            algorithm: SingleParityAlgorithm::NormalizedMinSum { alpha },
        }
    }

    /// Offset min-sum check updates.
    ///
    /// # Panics
    ///
    /// Panics unless `beta` is finite and non-negative.
    #[must_use]
    #[track_caller]
    pub fn offset_min_sum(beta: f32) -> Self {
        assert!(
            beta.is_finite() && beta >= 0.0,
            "OMS beta must be finite and non-negative"
        );
        Self {
            algorithm: SingleParityAlgorithm::OffsetMinSum { beta },
        }
    }

    /// Self-corrected offset min-sum check updates.
    ///
    /// # Panics
    ///
    /// Panics unless `beta` is finite and non-negative.
    #[must_use]
    #[track_caller]
    pub fn self_corrected_min_sum(beta: f32) -> Self {
        assert!(
            beta.is_finite() && beta >= 0.0,
            "OMS beta must be finite and non-negative"
        );
        Self {
            algorithm: SingleParityAlgorithm::SelfCorrectedMinSum { beta },
        }
    }

    /// Configured update rule.
    #[inline]
    #[must_use]
    pub const fn algorithm(self) -> SingleParityAlgorithm {
        self.algorithm
    }
}

impl<L: Llr> CheckNode<L> for SingleParity {
    fn update(&self, inbox: &mut [L]) {
        match self.algorithm {
            SingleParityAlgorithm::SumProduct { scale } => {
                ops::sum_product_extrinsic_scaled(inbox, scale);
            }
            SingleParityAlgorithm::MinSum => ops::min_sum_extrinsic(inbox, 1.0, 0.0),
            SingleParityAlgorithm::NormalizedMinSum { alpha } => {
                ops::min_sum_extrinsic(inbox, alpha, 0.0);
            }
            SingleParityAlgorithm::OffsetMinSum { beta }
            | SingleParityAlgorithm::SelfCorrectedMinSum { beta } => {
                ops::min_sum_extrinsic(inbox, 1.0, beta);
            }
        }
    }

    fn update_with_scratch(&self, inbox: &mut [L], scratch: &mut [f64]) {
        match self.algorithm {
            SingleParityAlgorithm::SumProduct { scale } => {
                ops::sum_product_extrinsic_scaled_with_scratch(inbox, scale, scratch);
            }
            _ => self.update(inbox),
        }
    }

    #[inline]
    fn needs_sum_product_scratch(&self) -> bool {
        matches!(self.algorithm, SingleParityAlgorithm::SumProduct { .. })
    }

    #[inline]
    fn output_is_canonical(&self) -> bool {
        true
    }

    #[inline]
    fn self_corrected(&self) -> bool {
        matches!(
            self.algorithm,
            SingleParityAlgorithm::SelfCorrectedMinSum { .. }
        )
    }

    #[inline]
    fn single_parity_algorithm(&self) -> Option<SingleParityAlgorithm> {
        Some(self.algorithm)
    }

    fn satisfied(&self, hard_bits: &mut dyn Iterator<Item = bool>) -> bool {
        !hard_bits.fold(false, |parity, bit| parity ^ bit)
    }

    fn satisfied_checks(&self, graph: &TannerGraph, hard: &[u8]) -> u32 {
        let mut count = 0u32;
        for check in 0..graph.check_count() {
            if let Some(neighbors) = graph.check_neighbors(check) {
                let mut parity = 0u8;
                for &var in neighbors {
                    parity ^= hard[var as usize] & 1;
                }
                if parity == 0 {
                    count += 1;
                }
            }
        }
        count
    }
}

#[cold]
#[inline(never)]
fn spa_f32_fallback(inbox: &mut [f32], scale: f32, scratch: &mut [f64]) {
    ops::sum_product_extrinsic_scaled_with_scratch(inbox, scale, scratch);
}

#[inline]
fn fast_exp_neg_f64(x: f64) -> f64 {
    const MAGIC: f64 = 6_755_399_441_055_744.0;
    const LOG2_E: f64 = core::f64::consts::LOG2_E;
    const LN2_HI: f64 = core::f64::consts::LN_2;
    const LN2_LO: f64 = 2.319_046_813_846_299e-17;

    debug_assert!((0.0..=36.0).contains(&x));
    let nx = -x;
    let shifted = nx * LOG2_E + MAGIC;
    let k = shifted - MAGIC;
    let r = (nx - k * LN2_HI) - k * LN2_LO;

    let r2 = r * r;
    let r4 = r2 * r2;
    let r8 = r4 * r4;
    let p01 = 1.0 + r;
    let p23 = 0.5 + r * (1.0 / 6.0);
    let p45 = (1.0 / 24.0) + r * (1.0 / 120.0);
    let p67 = (1.0 / 720.0) + r * (1.0 / 5_040.0);
    let p89 = (1.0 / 40_320.0) + r * (1.0 / 362_880.0);
    let p10 = 1.0 / 3_628_800.0;
    let poly = ((p01 + r2 * p23) + r4 * (p45 + r2 * p67)) + r8 * (p89 + r2 * p10);
    let pow2_bits = shifted.to_bits().wrapping_add(1023) << 52;
    poly * f64::from_bits(pow2_bits)
}

#[inline]
fn fast_tanh_half_f64(abs: f64) -> f64 {
    let clamped = if abs < 36.0 { abs } else { 36.0 };
    let e = fast_exp_neg_f64(clamped);
    (1.0 - e) / (1.0 + e)
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn fast_ln_f64(z: f64) -> f64 {
    const FOUR_THIRDS_ADJ: u64 = 0x000a_aaaa_aaaa_aaab;
    const LN_2: f64 = core::f64::consts::LN_2;

    debug_assert!(z.is_finite() && z >= 1.0);
    let bits = z.to_bits();
    let adj = bits.wrapping_add(FOUR_THIRDS_ADJ);
    let exp = (adj >> 52) - 1023;
    let m = f64::from_bits(bits - (exp << 52));
    let t = m - 1.0;
    let t2 = t * t;
    let t4 = t2 * t2;
    let t8 = t4 * t4;

    let q01 = -0.500_000_003_531_995_7 + t * 0.333_333_336_602_629_5;
    let q23 = -0.249_998_413_644_663_52 + t * 0.199_998_531_660_452_48;
    let q45 = -0.166_779_736_627_755_7 + t * 0.142_961_789_946_490_25;
    let q67 = -0.122_213_591_862_480_47 + t * 0.108_532_879_303_541_98;
    let q89 = -0.127_262_890_621_223 + t * 0.116_121_644_909_895_43;

    let poly = ((q01 + t2 * q23) + t4 * (q45 + t2 * q67)) + t8 * q89;
    (t + t2 * poly) + f64::from(exp as u32) * LN_2
}

#[inline]
pub(crate) fn spa_f32_check(inbox: &mut [f32], scale: f32, scratch: &mut [f64]) {
    // tanh(24.0 / 2.0): checks with fewer than two edges at |x| <= 24.0
    // fall back to exact boxplus_f64 to avoid near-1.0 cancellation.
    // Inline polynomial evaluation is retained here because softmetric 0.1.1's
    // SIMD spa_fast_f64 guards on [0.02, 18.0] and dispatches slower than this
    // loop on short Wi-Fi check degrees.
    const TANH_12: f64 = 0.999_999_999_924_497_3;

    let n = inbox.len();
    if n < 2 || scratch.len() < 2 * n {
        spa_f32_fallback(inbox, scale, scratch);
        return;
    }

    let (th, prefix) = scratch[..2 * n].split_at_mut(n);
    let scale_f64 = f64::from(scale);
    let inv_scale = 1.0 / scale_f64;
    for (&raw, t_slot) in inbox.iter().zip(th.iter_mut()) {
        let x = f64::from(raw) * inv_scale;
        let abs = x.abs();
        let t_mag = fast_tanh_half_f64(abs);
        *t_slot = t_mag.copysign(x);
    }

    let mut acc = 1.0f64;
    let mut small = 0usize;
    for (&t, p_slot) in th.iter().zip(prefix.iter_mut()) {
        *p_slot = acc;
        acc *= t;
        small += usize::from(t.abs() <= TANH_12);
    }
    if small < 2 {
        spa_f32_fallback(inbox, scale, scratch);
        return;
    }
    let mut suffix = 1.0f64;
    for (&t, p_slot) in th.iter().rev().zip(prefix.iter_mut().rev()) {
        *p_slot *= suffix;
        suffix *= t;
    }

    let bound = f64::from(<f32 as Llr>::MAX);
    for (&prod, out_slot) in prefix.iter().zip(inbox.iter_mut()) {
        let p_abs = prod.abs();
        let p = if p_abs < 1.0 - 1.0e-15 {
            p_abs
        } else {
            1.0 - 1.0e-15
        };
        let mag = fast_ln_f64((1.0 + p) / (1.0 - p));
        let s = mag * scale_f64;
        let scaled = if s < bound { s } else { bound };
        #[allow(clippy::cast_possible_truncation)]
        let out = (scaled.copysign(prod) as f32) + 0.0;
        *out_slot = out;
    }
}
