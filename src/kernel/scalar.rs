//! Portable reference check-node kernels.

use crate::Llr;

pub(crate) fn min_sum<L: Llr>(inbox: &mut [L], normalization: f32, offset: f32) {
    if inbox.is_empty() {
        return;
    }
    if inbox.len() == 1 {
        inbox[0] = L::INFINITY;
        return;
    }

    let mut minimum = f32::INFINITY;
    let mut second = f32::INFINITY;
    let mut minimum_index = 0usize;
    let mut negative_parity = false;
    for (index, value) in inbox.iter().copied().enumerate() {
        negative_parity ^= value.is_negative();
        let magnitude = value.abs().to_f32();
        if magnitude < minimum {
            second = minimum;
            minimum = magnitude;
            minimum_index = index;
        } else if magnitude < second {
            second = magnitude;
        }
    }

    for (index, output) in inbox.iter_mut().enumerate() {
        let source = if index == minimum_index {
            second
        } else {
            minimum
        };
        let magnitude = ((source - offset).max(0.0) * normalization).min(L::MAX.to_f32());
        let negative = negative_parity ^ output.is_negative();
        *output = if source.is_infinite() {
            if negative {
                L::from_f32(f32::NEG_INFINITY)
            } else {
                L::INFINITY
            }
        } else {
            L::from_f32(if negative { -magnitude } else { magnitude })
        };
    }
}

pub(crate) fn sum_product<L: Llr>(inbox: &mut [L]) {
    if inbox.is_empty() {
        return;
    }
    if inbox.len() == 1 {
        inbox[0] = L::INFINITY;
        return;
    }

    let mut product = 1.0f32;
    let mut zero_count = 0usize;
    let mut negative_parity = false;
    let mut finite_count = 0usize;
    for value in inbox.iter().copied() {
        negative_parity ^= value.is_negative();
        finite_count += usize::from(!value.is_infinite());
        let transformed = tanh_half(value.abs().to_f32());
        if transformed == 0.0 {
            zero_count += 1;
        } else {
            product *= transformed;
        }
    }

    for output in inbox {
        let transformed = tanh_half(output.abs().to_f32());
        let excluded_all_infinite = finite_count == usize::from(!output.is_infinite());
        let excluded_product = if transformed == 0.0 {
            if zero_count == 1 { product } else { 0.0 }
        } else if zero_count == 0 {
            product / transformed
        } else {
            0.0
        };
        let negative = negative_parity ^ output.is_negative();
        let magnitude = if excluded_product >= 1.0 - 1.0e-7 {
            if excluded_all_infinite {
                f32::INFINITY
            } else {
                20.0f32.min(L::MAX.to_f32())
            }
        } else if excluded_product <= 0.0 {
            0.0
        } else {
            natural_log((1.0 + excluded_product) / (1.0 - excluded_product))
        };
        *output = L::from_f32(if negative { -magnitude } else { magnitude });
    }
}

fn tanh_half(magnitude: f32) -> f32 {
    if magnitude.is_infinite() || magnitude >= 20.0 {
        return 1.0;
    }
    if magnitude <= 0.0 {
        return 0.0;
    }
    let exponential = exponential(-magnitude);
    (1.0 - exponential) / (1.0 + exponential)
}

// Range checks above the casts constrain the exponent to a small exact integer.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn exponential(value: f32) -> f32 {
    const LN_2: f32 = core::f32::consts::LN_2;
    const INV_LN_2: f32 = core::f32::consts::LOG2_E;
    if value <= -87.0 {
        return 0.0;
    }
    if value >= 88.0 {
        return f32::INFINITY;
    }
    let scaled = value * INV_LN_2;
    let exponent = if scaled >= 0.0 {
        (scaled + 0.5) as i32
    } else {
        (scaled - 0.5) as i32
    };
    let reduced = value - exponent as f32 * LN_2;
    let polynomial = 1.0
        + reduced
            * (1.0
                + reduced
                    * (0.5
                        + reduced
                            * (1.0 / 6.0 + reduced * (1.0 / 24.0 + reduced * (1.0 / 120.0)))));
    let power = f32::from_bits(u32::try_from(exponent + 127).unwrap_or(0) << 23);
    polynomial * power
}

// IEEE-754 extraction constrains the exponent to `-127..=128`, exactly in f32.
#[allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]
fn natural_log(value: f32) -> f32 {
    debug_assert!(value > 0.0);
    if value.is_infinite() {
        return f32::INFINITY;
    }
    let bits = value.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127;
    let mantissa = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    let y = (mantissa - 1.0) / (mantissa + 1.0);
    let y2 = y * y;
    let series =
        y * (1.0 + y2 * (1.0 / 3.0 + y2 * (1.0 / 5.0 + y2 * (1.0 / 7.0 + y2 * (1.0 / 9.0)))));
    2.0 * series + exponent as f32 * core::f32::consts::LN_2
}
