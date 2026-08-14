//! Scalar LLR representations.

use core::fmt::Debug;

/// Arithmetic required by the binary message-passing engine.
///
/// Fixed-point implementations reserve a value beyond [`MAX`](Self::MAX) as a
/// sticky known-bit sentinel. Ordinary arithmetic saturates at `±MAX`; the
/// sentinel propagates unless opposite known values cancel.
pub trait Llr: Copy + Default + Debug + PartialEq + Send + Sync + 'static {
    /// Largest finite message magnitude.
    const MAX: Self;
    /// Positive known-zero sentinel. Its negation is a known one.
    const INFINITY: Self;

    /// Convert a real LLR into this representation, rounding and saturating.
    #[must_use]
    fn from_f32(value: f32) -> Self;
    /// Convert this representation to a real LLR.
    #[must_use]
    fn to_f32(self) -> f32;
    /// Saturating addition with sticky known-bit sentinels.
    #[must_use]
    fn saturating_add(self, rhs: Self) -> Self;
    /// Saturating subtraction with sticky known-bit sentinels.
    #[must_use]
    fn saturating_sub(self, rhs: Self) -> Self;
    /// Absolute magnitude, preserving the known-bit sentinel.
    #[must_use]
    fn abs(self) -> Self;
    /// Whether the represented LLR has negative sign.
    #[must_use]
    fn is_negative(self) -> bool;
    /// Whether this is either known-bit sentinel.
    #[must_use]
    fn is_infinite(self) -> bool;
    /// Apply the representation's min-sum kernel in place.
    #[doc(hidden)]
    fn min_sum_update(inbox: &mut [Self], normalization: f32, offset: f32);
    /// Subtract incoming messages from repeated posterior messages in place.
    #[doc(hidden)]
    fn extrinsic_sub_update(posterior: &mut [Self], incoming: &[Self]) {
        crate::kernel::scalar::extrinsic_sub(posterior, incoming);
    }
    /// Test whether a slice contains no known-bit sentinels.
    #[doc(hidden)]
    #[must_use]
    fn all_finite(values: &[Self]) -> bool {
        crate::kernel::scalar::all_finite(values)
    }
}

macro_rules! impl_integer_llr {
    ($ty:ty, $max:expr, $infinity:expr, $update:expr, $extrinsic:expr, $finite:expr) => {
        impl Llr for $ty {
            const MAX: Self = $max;
            const INFINITY: Self = $infinity;

            #[inline]
            // The value is finite and clamped to this integer type's exact
            // representable range before the quantizing cast.
            #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
            fn from_f32(value: f32) -> Self {
                if value.is_nan() {
                    return 0;
                }
                if value == f32::INFINITY {
                    return Self::INFINITY;
                }
                if value == f32::NEG_INFINITY {
                    return -Self::INFINITY;
                }
                value.round().clamp(-($max as f32), $max as f32) as Self
            }

            #[inline]
            fn to_f32(self) -> f32 {
                if self == Self::INFINITY {
                    f32::INFINITY
                } else if self == -Self::INFINITY {
                    f32::NEG_INFINITY
                } else {
                    f32::from(self)
                }
            }

            #[inline]
            fn saturating_add(self, rhs: Self) -> Self {
                match (self, rhs) {
                    (x, y) if x == Self::INFINITY && y == -Self::INFINITY => 0,
                    (x, y) if x == -Self::INFINITY && y == Self::INFINITY => 0,
                    (x, _) if x == Self::INFINITY || x == -Self::INFINITY => x,
                    (_, y) if y == Self::INFINITY || y == -Self::INFINITY => y,
                    _ => self.saturating_add(rhs).clamp(-($max), $max),
                }
            }

            #[inline]
            fn saturating_sub(self, rhs: Self) -> Self {
                if rhs == Self::INFINITY {
                    return <Self as Llr>::saturating_add(self, -Self::INFINITY);
                }
                if rhs == -Self::INFINITY {
                    return <Self as Llr>::saturating_add(self, Self::INFINITY);
                }
                <Self as Llr>::saturating_add(self, -rhs)
            }

            #[inline]
            fn abs(self) -> Self {
                self.saturating_abs()
            }

            #[inline]
            fn is_negative(self) -> bool {
                self < 0
            }

            #[inline]
            fn is_infinite(self) -> bool {
                self == Self::INFINITY || self == -Self::INFINITY
            }

            #[inline]
            fn min_sum_update(inbox: &mut [Self], normalization: f32, offset: f32) {
                ($update)(inbox, normalization, offset);
            }

            #[inline]
            fn extrinsic_sub_update(posterior: &mut [Self], incoming: &[Self]) {
                ($extrinsic)(posterior, incoming);
            }

            #[inline]
            fn all_finite(values: &[Self]) -> bool {
                ($finite)(values)
            }
        }
    };
}

// Six finite bits plus sign; ±127 remain distinguishable known-bit sentinels.
impl_integer_llr!(
    i8,
    63,
    127,
    crate::kernel::min_sum_i8,
    crate::kernel::finite_extrinsic_sub_i8,
    crate::kernel::all_finite_i8
);
// Fourteen finite bits plus sign; ±32767 remain known-bit sentinels.
impl_integer_llr!(
    i16,
    16_383,
    32_767,
    crate::kernel::scalar::min_sum::<i16>,
    crate::kernel::scalar::extrinsic_sub::<i16>,
    crate::kernel::scalar::all_finite::<i16>
);

impl Llr for f32 {
    const MAX: Self = 1.0e6;
    const INFINITY: Self = f32::INFINITY;

    #[inline]
    fn from_f32(value: f32) -> Self {
        if value.is_nan() {
            0.0
        } else if value.is_infinite() {
            value
        } else {
            value.clamp(-<Self as Llr>::MAX, <Self as Llr>::MAX)
        }
    }

    #[inline]
    fn to_f32(self) -> f32 {
        self
    }

    #[inline]
    fn saturating_add(self, rhs: Self) -> Self {
        if self.is_infinite()
            && rhs.is_infinite()
            && self.is_sign_negative() != rhs.is_sign_negative()
        {
            0.0
        } else if self.is_infinite() {
            self
        } else if rhs.is_infinite() {
            rhs
        } else {
            (self + rhs).clamp(-<Self as Llr>::MAX, <Self as Llr>::MAX)
        }
    }

    #[inline]
    fn saturating_sub(self, rhs: Self) -> Self {
        <Self as Llr>::saturating_add(self, -rhs)
    }

    #[inline]
    fn abs(self) -> Self {
        self.abs()
    }

    #[inline]
    fn is_negative(self) -> bool {
        self.is_sign_negative() && self != 0.0
    }

    #[inline]
    fn is_infinite(self) -> bool {
        self.is_infinite()
    }

    #[inline]
    fn min_sum_update(inbox: &mut [Self], normalization: f32, offset: f32) {
        crate::kernel::scalar::min_sum(inbox, normalization, offset);
    }
}
