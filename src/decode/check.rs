//! Check-node update rules.

use crate::Llr;
use crate::kernel::scalar;
use core::fmt::Debug;

/// Frozen offset for the default `i8` offset-min-sum decoder.
pub const OMS_BETA_I8: f32 = 1.0;
/// Frozen offset for the default `i16` offset-min-sum decoder.
pub const OMS_BETA_I16: f32 = 64.0;
/// Frozen real-domain offset for the default `f32` offset-min-sum decoder.
pub const OMS_BETA_F32: f32 = 0.25;

/// A consumer-supplied check-node message update.
pub trait CheckNode<L: Llr>: Debug {
    /// Replace incoming variable-to-check messages with outgoing
    /// check-to-variable messages in the same edge order.
    fn update(&self, inbox: &mut [L]);

    /// Whether the variable step suppresses messages whose signs oscillate.
    #[inline]
    fn self_corrected(&self) -> bool {
        false
    }

    /// Test the component constraint against incident hard bits.
    fn satisfied(&self, hard_bits: &mut dyn Iterator<Item = bool>) -> bool;
}

/// Update rule for a binary single-parity check.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SingleParityAlgorithm {
    /// Exact LLR-domain sum-product.
    SumProduct,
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

/// An ordinary even-parity check node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SingleParity {
    algorithm: SingleParityAlgorithm,
}

impl SingleParity {
    /// Exact sum-product check updates.
    #[inline]
    #[must_use]
    pub const fn sum_product() -> Self {
        Self {
            algorithm: SingleParityAlgorithm::SumProduct,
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
            SingleParityAlgorithm::SumProduct => scalar::sum_product(inbox),
            SingleParityAlgorithm::MinSum => L::min_sum_update(inbox, 1.0, 0.0),
            SingleParityAlgorithm::NormalizedMinSum { alpha } => {
                L::min_sum_update(inbox, alpha, 0.0);
            }
            SingleParityAlgorithm::OffsetMinSum { beta }
            | SingleParityAlgorithm::SelfCorrectedMinSum { beta } => {
                L::min_sum_update(inbox, 1.0, beta);
            }
        }
    }

    fn self_corrected(&self) -> bool {
        matches!(
            self.algorithm,
            SingleParityAlgorithm::SelfCorrectedMinSum { .. }
        )
    }

    fn satisfied(&self, hard_bits: &mut dyn Iterator<Item = bool>) -> bool {
        !hard_bits.fold(false, |parity, bit| parity ^ bit)
    }
}
