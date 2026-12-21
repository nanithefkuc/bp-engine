//! Normalized Gaussian-mixture representations, Runnalls KL reduction, periodic
//! convolution, and division-free log-sum-exp variable updates.

use crate::DecodeError;
use crate::error::alloc_slice;
use alloc::boxed::Box;
use core::cmp::Ordering;

/// `-0.5 * ln(2 * pi)`.
const NEG_HALF_LOG_2PI: f64 = -0.918_938_533_204_672_7;

/// Hard upper bound on components retained per Gaussian mixture (`16`).
pub const MAX_MIXTURE_COMPONENTS: usize = 16;

/// Hard upper bound on periodic comb shift radius (`16`, evaluating at most `33` teeth).
pub const MAX_PERIODIC_RADIUS: usize = 16;

/// Lower variance clamp preventing degenerate Dirac delta collapse.
pub(crate) const MIN_VARIANCE: f64 = 1e-12;

/// Upper variance clamp preventing numerical overflow.
pub(crate) const MAX_VARIANCE: f64 = 1e12;

/// Normalized variance threshold above which a periodic Gaussian comb is uniform mod 1 to `f64`.
pub(crate) const FLAT_COMB_THRESHOLD: f64 = 2.0;

/// Relative component pruning cutoff (`1e-15 * w_max`).
pub(crate) const PRUNE_RATIO: f64 = 1e-15;

/// Log-weight threshold for `sqrt(72.0) ≈ 8.485` sigma adaptive comb windowing (`e^-36 ≈ 2.3e-16`).
const TWO_LOG_TAIL: f64 = 72.0;

/// Cap on surviving components fed directly into `O(K^2)` greedy Runnalls merging.
const MAX_RAW_COMPONENTS: usize = 64;

/// One weighted scalar Gaussian component `weight * N(mean, variance)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gaussian {
    pub(crate) weight: f64,
    pub(crate) mean: f64,
    pub(crate) variance: f64,
}

impl Gaussian {
    /// Construct a validated Gaussian component with strictly positive finite weight and variance.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::InvalidMixtureConfig`] if any field is non-finite or
    /// `weight <= 0.0` or `variance <= 0.0`.
    pub fn new(weight: f64, mean: f64, variance: f64) -> Result<Self, DecodeError> {
        if !weight.is_finite()
            || weight <= 0.0
            || !mean.is_finite()
            || !variance.is_finite()
            || variance <= 0.0
        {
            return Err(DecodeError::InvalidMixtureConfig);
        }
        Ok(Self {
            weight,
            mean: if mean == 0.0 { 0.0 } else { mean },
            variance,
        })
    }

    #[inline]
    pub(crate) const fn new_unchecked(weight: f64, mean: f64, variance: f64) -> Self {
        Self {
            weight,
            mean,
            variance,
        }
    }

    /// Component mixture weight (`> 0`).
    #[inline]
    #[must_use]
    pub const fn weight(self) -> f64 {
        self.weight
    }

    /// Component mean.
    #[inline]
    #[must_use]
    pub const fn mean(self) -> f64 {
        self.mean
    }

    /// Component variance (`> 0`).
    #[inline]
    #[must_use]
    pub const fn variance(self) -> f64 {
        self.variance
    }
}

/// Configuration controlling mixture reduction accuracy and early convergence checks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MixtureConfig {
    max_components: usize,
    max_periodic_radius: usize,
    syndrome_tolerance: f64,
    step_tolerance: f64,
}

impl Default for MixtureConfig {
    fn default() -> Self {
        Self {
            max_components: 6,
            max_periodic_radius: 4,
            syndrome_tolerance: 1e-3,
            step_tolerance: 1e-4,
        }
    }
}

impl MixtureConfig {
    /// Construct a validated [`MixtureConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::InvalidMixtureConfig`] unless:
    /// - `1 <= max_components <= MAX_MIXTURE_COMPONENTS`,
    /// - `1 <= max_periodic_radius <= MAX_PERIODIC_RADIUS`,
    /// - `syndrome_tolerance` and `step_tolerance` are finite and non-negative.
    pub fn new(
        max_components: usize,
        max_periodic_radius: usize,
        syndrome_tolerance: f64,
        step_tolerance: f64,
    ) -> Result<Self, DecodeError> {
        if !(1..=MAX_MIXTURE_COMPONENTS).contains(&max_components)
            || !(1..=MAX_PERIODIC_RADIUS).contains(&max_periodic_radius)
            || !syndrome_tolerance.is_finite()
            || syndrome_tolerance < 0.0
            || !step_tolerance.is_finite()
            || step_tolerance < 0.0
        {
            return Err(DecodeError::InvalidMixtureConfig);
        }
        Ok(Self {
            max_components,
            max_periodic_radius,
            syndrome_tolerance,
            step_tolerance,
        })
    }

    /// Return a copy with updated `max_components`.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::InvalidMixtureConfig`] if outside `1..=MAX_MIXTURE_COMPONENTS`.
    pub fn with_max_components(mut self, max_components: usize) -> Result<Self, DecodeError> {
        if !(1..=MAX_MIXTURE_COMPONENTS).contains(&max_components) {
            return Err(DecodeError::InvalidMixtureConfig);
        }
        self.max_components = max_components;
        Ok(self)
    }

    /// Return a copy with updated `max_periodic_radius`.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::InvalidMixtureConfig`] if outside `1..=MAX_PERIODIC_RADIUS`.
    pub fn with_max_periodic_radius(
        mut self,
        max_periodic_radius: usize,
    ) -> Result<Self, DecodeError> {
        if !(1..=MAX_PERIODIC_RADIUS).contains(&max_periodic_radius) {
            return Err(DecodeError::InvalidMixtureConfig);
        }
        self.max_periodic_radius = max_periodic_radius;
        Ok(self)
    }

    /// Return a copy with updated check residual and hard-step convergence tolerances.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::InvalidMixtureConfig`] if either tolerance is non-finite or `< 0.0`.
    pub fn with_tolerances(
        mut self,
        syndrome_tolerance: f64,
        step_tolerance: f64,
    ) -> Result<Self, DecodeError> {
        if !syndrome_tolerance.is_finite()
            || syndrome_tolerance < 0.0
            || !step_tolerance.is_finite()
            || step_tolerance < 0.0
        {
            return Err(DecodeError::InvalidMixtureConfig);
        }
        self.syndrome_tolerance = syndrome_tolerance;
        self.step_tolerance = step_tolerance;
        Ok(self)
    }

    /// Maximum components preserved per edge or posterior mixture.
    #[inline]
    #[must_use]
    pub const fn max_components(self) -> usize {
        self.max_components
    }

    /// Maximum shift half-width evaluated per tooth of a periodic check comb.
    #[inline]
    #[must_use]
    pub const fn max_periodic_radius(self) -> usize {
        self.max_periodic_radius
    }

    /// Residual threshold on `|(H * x_hat)_c - round((H * x_hat)_c)|` for early stop.
    #[inline]
    #[must_use]
    pub const fn syndrome_tolerance(self) -> f64 {
        self.syndrome_tolerance
    }

    /// Variable step change threshold `max_v |x_hat_v^(t) - x_hat_v^(t-1)|` for early stop.
    #[inline]
    #[must_use]
    pub const fn step_tolerance(self) -> f64 {
        self.step_tolerance
    }
}

/// Spatial repetition semantics of a check-to-variable mixture along an edge.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CheckEnvelope {
    /// Uninitialized uniform improper identity `1` (acts as pass-through on multiply).
    Identity,
    /// Periodic comb repeated at all integer shifts `z * period`.
    Periodic {
        /// Fundamental period `1 / |h_e|` (`> 0`).
        period: f64,
    },
    /// Non-periodic single-period density (used for pinned-zero constraints `H_c x = 0`).
    Localized,
}

/// Read-only view of one normalized Gaussian mixture.
#[derive(Debug, Clone, Copy)]
pub struct MixtureView<'a> {
    components: &'a [Gaussian],
}

impl<'a> MixtureView<'a> {
    /// Wrap a validated non-empty slice of normalized [`Gaussian`] components.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::InvalidMixtureConfig`] if `components` is empty,
    /// exceeds [`MAX_MIXTURE_COMPONENTS`], or has a weight sum that is not
    /// strictly positive and finite.
    pub fn new(components: &'a [Gaussian]) -> Result<Self, DecodeError> {
        if components.is_empty() || components.len() > MAX_MIXTURE_COMPONENTS {
            return Err(DecodeError::InvalidMixtureConfig);
        }
        let mut sum = 0.0;
        for g in components {
            sum += g.weight;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return Err(DecodeError::InvalidMixtureConfig);
        }
        Ok(Self { components })
    }

    #[inline]
    pub(crate) const fn from_slice_unchecked(components: &'a [Gaussian]) -> Self {
        Self { components }
    }

    /// Underlying component slice.
    #[inline]
    #[must_use]
    pub const fn as_slice(self) -> &'a [Gaussian] {
        self.components
    }

    /// Number of active components (`>= 1`).
    #[inline]
    #[must_use]
    pub const fn len(self) -> usize {
        self.components.len()
    }

    /// Always `false` for valid mixtures (`len >= 1`).
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.components.is_empty()
    }

    /// Component at `index`, if present.
    #[inline]
    #[must_use]
    pub fn get(self, index: usize) -> Option<Gaussian> {
        self.components.get(index).copied()
    }

    /// Compute the MAP mode point estimate (`argmax w_m / sqrt(v_m)` + 2 mode-refinement steps).
    #[must_use]
    pub fn map_estimate(self) -> f64 {
        map_mode_estimate(self.components)
    }
}

/// Read-only view of `degree` contiguous incoming edge mixtures for one check.
#[derive(Debug, Clone, Copy)]
pub struct MixtureSlabView<'a> {
    stride: usize,
    degree: usize,
    data: &'a [Gaussian],
    lengths: &'a [u8],
}

impl<'a> MixtureSlabView<'a> {
    /// Wrap pre-packed contiguous edge mixture storage.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::LengthMismatch`] when slice lengths disagree with `stride * degree`.
    pub fn from_parts(
        stride: usize,
        degree: usize,
        data: &'a [Gaussian],
        lengths: &'a [u8],
    ) -> Result<Self, DecodeError> {
        if !(1..=MAX_MIXTURE_COMPONENTS).contains(&stride) {
            return Err(DecodeError::InvalidMixtureConfig);
        }
        let expected_data = degree
            .checked_mul(stride)
            .ok_or(DecodeError::GeometryOverflow {
                rows: degree,
                cols: stride,
            })?;
        if lengths.len() != degree || data.len() != expected_data {
            return Err(DecodeError::LengthMismatch {
                got: data.len(),
                expected: expected_data,
            });
        }
        for (pos, &len) in lengths.iter().enumerate() {
            let l = usize::from(len);
            if l == 0 || l > stride {
                return Err(DecodeError::LengthMismatch {
                    got: l,
                    expected: stride,
                });
            }
            let _ = pos;
        }
        Ok(Self {
            stride,
            degree,
            data,
            lengths,
        })
    }

    #[inline]
    pub(crate) const fn from_raw(
        stride: usize,
        degree: usize,
        data: &'a [Gaussian],
        lengths: &'a [u8],
    ) -> Self {
        Self {
            stride,
            degree,
            data,
            lengths,
        }
    }

    /// Number of incident edges (`degree`).
    #[inline]
    #[must_use]
    pub const fn degree(&self) -> usize {
        self.degree
    }

    /// Component slab stride (`max_components`).
    #[inline]
    #[must_use]
    pub const fn max_components(&self) -> usize {
        self.stride
    }

    /// Incoming mixture view for edge position `pos` (`0..degree`).
    #[inline]
    #[must_use]
    pub fn get(&self, pos: usize) -> Option<MixtureView<'a>> {
        if pos >= self.degree {
            return None;
        }
        let len = usize::from(self.lengths[pos]);
        let start = pos * self.stride;
        Some(MixtureView::from_slice_unchecked(
            &self.data[start..start + len],
        ))
    }
}

/// Mutable view of `degree` outgoing check-to-variable mixture slots.
#[derive(Debug)]
pub struct CheckSlabViewMut<'a> {
    stride: usize,
    degree: usize,
    data: &'a mut [Gaussian],
    lengths: &'a mut [u8],
    envelopes: &'a mut [CheckEnvelope],
}

impl<'a> CheckSlabViewMut<'a> {
    /// Wrap pre-packed mutable check-to-variable storage.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::LengthMismatch`] when buffer dimensions disagree.
    pub fn from_parts(
        stride: usize,
        degree: usize,
        data: &'a mut [Gaussian],
        lengths: &'a mut [u8],
        envelopes: &'a mut [CheckEnvelope],
    ) -> Result<Self, DecodeError> {
        if !(1..=MAX_MIXTURE_COMPONENTS).contains(&stride) {
            return Err(DecodeError::InvalidMixtureConfig);
        }
        let expected_data = degree
            .checked_mul(stride)
            .ok_or(DecodeError::GeometryOverflow {
                rows: degree,
                cols: stride,
            })?;
        if lengths.len() != degree || envelopes.len() != degree || data.len() != expected_data {
            return Err(DecodeError::LengthMismatch {
                got: data.len(),
                expected: expected_data,
            });
        }
        Ok(Self {
            stride,
            degree,
            data,
            lengths,
            envelopes,
        })
    }

    #[inline]
    pub(crate) fn from_raw(
        stride: usize,
        degree: usize,
        data: &'a mut [Gaussian],
        lengths: &'a mut [u8],
        envelopes: &'a mut [CheckEnvelope],
    ) -> Self {
        Self {
            stride,
            degree,
            data,
            lengths,
            envelopes,
        }
    }

    /// Number of incident edges (`degree`).
    #[inline]
    #[must_use]
    pub const fn degree(&self) -> usize {
        self.degree
    }

    /// Maximum components per edge (`stride`).
    #[inline]
    #[must_use]
    pub const fn max_components(&self) -> usize {
        self.stride
    }

    /// Read back an already-written outgoing message slice and envelope for `pos`.
    #[inline]
    #[must_use]
    pub fn get(&self, pos: usize) -> Option<(CheckEnvelope, MixtureView<'_>)> {
        if pos >= self.degree {
            return None;
        }
        let len = usize::from(self.lengths[pos]);
        let start = pos * self.stride;
        Some((
            self.envelopes[pos],
            MixtureView::from_slice_unchecked(&self.data[start..start + len]),
        ))
    }

    /// Write normalized components and envelope into edge slot `pos`.
    ///
    /// # Errors
    ///
    /// - [`DecodeError::LengthMismatch`] if `pos >= degree` or `components` is empty /
    ///   exceeds `max_components()`.
    /// - [`DecodeError::InvalidMixtureConfig`] if `envelope` carries a non-positive/non-finite
    ///   period or components have non-positive/non-finite weights or variances.
    pub fn set(
        &mut self,
        pos: usize,
        envelope: CheckEnvelope,
        components: &[Gaussian],
    ) -> Result<(), DecodeError> {
        if pos >= self.degree {
            return Err(DecodeError::LengthMismatch {
                got: pos,
                expected: self.degree,
            });
        }
        if components.is_empty() || components.len() > self.stride {
            return Err(DecodeError::LengthMismatch {
                got: components.len(),
                expected: self.stride,
            });
        }
        if let CheckEnvelope::Periodic { period } = envelope
            && (!period.is_finite() || period <= 0.0)
        {
            return Err(DecodeError::InvalidMixtureConfig);
        }
        let mut sum = 0.0;
        for g in components {
            if !g.weight.is_finite()
                || g.weight <= 0.0
                || !g.mean.is_finite()
                || !g.variance.is_finite()
                || g.variance <= 0.0
            {
                return Err(DecodeError::InvalidMixtureConfig);
            }
            sum += g.weight;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return Err(DecodeError::InvalidMixtureConfig);
        }
        let start = pos * self.stride;
        let dst = &mut self.data[start..start + components.len()];
        let inv = 1.0 / sum;
        for (slot, g) in dst.iter_mut().zip(components) {
            *slot = Gaussian {
                weight: g.weight * inv,
                mean: if g.mean == 0.0 { 0.0 } else { g.mean },
                variance: g.variance.clamp(MIN_VARIANCE, MAX_VARIANCE),
            };
        }
        self.lengths[pos] = u8::try_from(components.len()).expect("len <= 16 fits u8");
        self.envelopes[pos] = envelope;
        Ok(())
    }
}

/// Disjoint mutable scratch slices used by linear-periodic check updates.
pub(crate) struct PrefixScratchMut<'a> {
    pub(crate) stride: usize,
    pub(crate) scaled: &'a mut [Gaussian],
    pub(crate) scaled_len: &'a mut [u8],
    pub(crate) prefix: &'a mut [Gaussian],
    pub(crate) prefix_len: &'a mut [u8],
    pub(crate) suffix: &'a mut [Gaussian],
    pub(crate) suffix_len: &'a mut [u8],
    pub(crate) raw: &'a mut [Gaussian],
}

/// Reusable scratch storage for check-node convolution and mixture reduction.
#[derive(Debug, Clone)]
pub struct CheckScratch {
    max_degree: usize,
    stride: usize,
    scaled: Box<[Gaussian]>,
    scaled_len: Box<[u8]>,
    prefix: Box<[Gaussian]>,
    prefix_len: Box<[u8]>,
    suffix: Box<[Gaussian]>,
    suffix_len: Box<[u8]>,
    pub(crate) raw: Box<[Gaussian]>,
    pub(crate) log_raw: Box<[(f64, f64, f64)]>,
}

impl CheckScratch {
    /// Allocate scratch sized for check degrees up to `max_check_degree` and
    /// component limits from `config`.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::ReserveFailed`] or [`DecodeError::GeometryOverflow`]
    /// if sizes cannot be allocated cleanly.
    pub fn new(max_check_degree: usize, config: &MixtureConfig) -> Result<Self, DecodeError> {
        let stride = config.max_components();
        let edge_slots =
            max_check_degree
                .checked_mul(stride)
                .ok_or(DecodeError::GeometryOverflow {
                    rows: max_check_degree,
                    cols: stride,
                })?;
        let prefix_count = max_check_degree.saturating_sub(1);
        let prefix_slots =
            prefix_count
                .checked_mul(stride)
                .ok_or(DecodeError::GeometryOverflow {
                    rows: prefix_count,
                    cols: stride,
                })?;
        let raw_cap = stride
            .checked_mul(stride)
            .and_then(|sq| sq.checked_mul(2 * config.max_periodic_radius() + 1))
            .ok_or(DecodeError::GeometryOverflow {
                rows: stride * stride,
                cols: 2 * config.max_periodic_radius() + 1,
            })?;
        let dummy = Gaussian::new_unchecked(1.0, 0.0, 1.0);
        Ok(Self {
            max_degree: max_check_degree,
            stride,
            scaled: alloc_slice(edge_slots, dummy)?,
            scaled_len: alloc_slice(max_check_degree, 0)?,
            prefix: alloc_slice(prefix_slots, dummy)?,
            prefix_len: alloc_slice(prefix_count, 0)?,
            suffix: alloc_slice(prefix_slots, dummy)?,
            suffix_len: alloc_slice(prefix_count, 0)?,
            raw: alloc_slice(raw_cap.max(stride * stride), dummy)?,
            log_raw: alloc_slice(raw_cap.max(stride * stride), (0.0, 0.0, 0.0))?,
        })
    }

    #[inline]
    pub(crate) const fn supports(&self, degree: usize, stride: usize) -> bool {
        self.max_degree >= degree && self.stride >= stride
    }

    #[inline]
    pub(crate) const fn max_degree(&self) -> usize {
        self.max_degree
    }

    #[inline]
    pub(crate) const fn max_components(&self) -> usize {
        self.stride
    }

    #[inline]
    pub(crate) fn prefix_parts_mut(&mut self) -> PrefixScratchMut<'_> {
        PrefixScratchMut {
            stride: self.stride,
            scaled: &mut self.scaled,
            scaled_len: &mut self.scaled_len,
            prefix: &mut self.prefix,
            prefix_len: &mut self.prefix_len,
            suffix: &mut self.suffix,
            suffix_len: &mut self.suffix_len,
            raw: &mut self.raw,
        }
    }
}

/// Round ties away from zero without fused multiply-add.
#[inline]
pub(crate) fn round_away(x: f64) -> f64 {
    let r = x.round();
    if r == 0.0 { 0.0 } else { r }
}

/// Wrap `x` into `[-0.5, 0.5)` without branches.
#[inline]
pub(crate) fn wrap_unit(x: f64) -> f64 {
    let w = x - x.round();
    let w = w - f64::from(u8::from(w >= 0.5)) + f64::from(u8::from(w < -0.5));
    w + 0.0
}

/// Wrap `x` into `[-0.5 * period, 0.5 * period)` using precomputed `inv_period = 1.0 / period`.
#[inline]
pub(crate) fn wrap_period_inv(x: f64, period: f64, inv_period: f64) -> f64 {
    let half = 0.5 * period;
    let w = x - (x * inv_period).round() * period;
    let adj = if w >= half {
        -period
    } else if w < -half {
        period
    } else {
        0.0
    };
    (w + adj) + 0.0
}

#[cfg(test)]
#[inline]
pub(crate) fn wrap_period(x: f64, period: f64) -> f64 {
    wrap_period_inv(x, period, 1.0 / period)
}

#[inline]
fn runnalls_pair_cost(
    a: Gaussian,
    term_a: f64,
    b: Gaussian,
    term_b: f64,
    periodic_unit: bool,
) -> f64 {
    let w_ij = a.weight + b.weight;
    let inv_w = 1.0 / w_ij;
    let delta_raw = b.mean - a.mean;
    let delta = if periodic_unit {
        wrap_unit(delta_raw)
    } else {
        delta_raw
    };
    let v_ij_raw = (a.weight * a.variance
        + b.weight * b.variance
        + a.weight * b.weight * inv_w * delta * delta)
        * inv_w;
    (0.5 * (w_ij * v_ij_raw.ln() - term_a - term_b)).max(0.0)
}

#[inline]
fn merge_runnalls_pair(a: Gaussian, b: Gaussian, periodic_unit: bool) -> Gaussian {
    let w_ij = a.weight + b.weight;
    let inv_w = 1.0 / w_ij;
    let delta_raw = b.mean - a.mean;
    let delta = if periodic_unit {
        wrap_unit(delta_raw)
    } else {
        delta_raw
    };
    let mu_raw = a.mean + (b.weight * inv_w) * delta;
    let mu_ij = if periodic_unit {
        wrap_unit(mu_raw)
    } else {
        mu_raw
    };
    let v_ij_raw = (a.weight * a.variance
        + b.weight * b.variance
        + a.weight * b.weight * inv_w * delta * delta)
        * inv_w;
    Gaussian {
        weight: w_ij,
        mean: if mu_ij == 0.0 { 0.0 } else { mu_ij },
        variance: v_ij_raw.clamp(MIN_VARIANCE, MAX_VARIANCE),
    }
}

/// Runnalls KL upper-bound greedy reduction on `items[..count]`.
///
/// Mutates `items[..count]` in place and writes `<= max_components` normalized
/// [`Gaussian`] entries into `out[..new_len]`, returning `new_len >= 1`.
pub(crate) fn reduce_mixture_runnalls(
    items: &mut [Gaussian],
    mut count: usize,
    max_components: usize,
    periodic_unit: bool,
    out: &mut [Gaussian],
) -> usize {
    debug_assert!(count >= 1);
    debug_assert!(out.len() >= max_components);

    let cap = (max_components * 4).clamp(24, MAX_RAW_COMPONENTS);
    if count > cap {
        let cmp = |a: &Gaussian, b: &Gaussian| match b.weight.total_cmp(&a.weight) {
            Ordering::Equal => match a.mean.total_cmp(&b.mean) {
                Ordering::Equal => a.variance.total_cmp(&b.variance),
                other => other,
            },
            other => other,
        };
        items[..count].select_nth_unstable_by(cap - 1, cmp);
        count = cap;
        items[..count].sort_unstable_by(cmp);
    }

    // Prune negligible components relative to peak weight.
    let mut w_max = 0.0_f64;
    for g in &items[..count] {
        if g.weight > w_max {
            w_max = g.weight;
        }
    }
    let cutoff = w_max * PRUNE_RATIO;
    let mut kept = 0usize;
    for idx in 0..count {
        if items[idx].weight >= cutoff {
            items[kept] = items[idx];
            kept += 1;
        }
    }
    count = kept.max(1);

    if count > max_components {
        let mut terms = [0.0_f64; MAX_RAW_COMPONENTS];
        for (slot, g) in terms[..count].iter_mut().zip(&items[..count]) {
            *slot = g.weight * g.variance.ln();
        }
        let mut best_partner = [0_u8; MAX_RAW_COMPONENTS];
        let mut best_cost = [f64::INFINITY; MAX_RAW_COMPONENTS];

        for i in 0..count - 1 {
            let a = items[i];
            let term_a = terms[i];
            for j in (i + 1)..count {
                let cost = runnalls_pair_cost(a, term_a, items[j], terms[j], periodic_unit);
                if cost < best_cost[i] {
                    best_cost[i] = cost;
                    best_partner[i] = u8::try_from(j).expect("j < MAX_RAW_COMPONENTS <= 255");
                }
                if cost < best_cost[j] {
                    best_cost[j] = cost;
                    best_partner[j] = u8::try_from(i).expect("i < MAX_RAW_COMPONENTS <= 255");
                }
            }
        }

        loop {
            let mut best_a = 0usize;
            let mut global_min = best_cost[0];
            for (i, &c) in best_cost[..count].iter().enumerate().skip(1) {
                if c < global_min {
                    global_min = c;
                    best_a = i;
                }
            }
            let b = usize::from(best_partner[best_a]);
            let (best_i, best_j) = if best_a < b { (best_a, b) } else { (b, best_a) };

            let merged = merge_runnalls_pair(items[best_i], items[best_j], periodic_unit);
            items[best_i] = merged;
            terms[best_i] = merged.weight * merged.variance.ln();

            let last = count - 1;
            if best_j != last {
                items[best_j] = items[last];
                terms[best_j] = terms[last];
                best_cost[best_j] = best_cost[last];
                best_partner[best_j] = best_partner[last];
            }
            count = last;
            if count <= max_components {
                break;
            }

            let mut dirty = [false; MAX_RAW_COMPONENTS];
            dirty[best_i] = true;
            for k in 0..count {
                if k == best_i {
                    continue;
                }
                let p = usize::from(best_partner[k]);
                if p == best_i || p == best_j {
                    dirty[k] = true;
                } else if best_j != last && p == last {
                    best_partner[k] = u8::try_from(best_j).expect("best_j < MAX_RAW_COMPONENTS");
                }
            }

            let a_bi = items[best_i];
            let t_bi = terms[best_i];
            let mut min_bi = f64::INFINITY;
            let mut partner_bi = 0usize;
            for m in 0..count {
                if m == best_i {
                    continue;
                }
                let c = runnalls_pair_cost(a_bi, t_bi, items[m], terms[m], periodic_unit);
                if c < min_bi {
                    min_bi = c;
                    partner_bi = m;
                }
                if !dirty[m] && c < best_cost[m] {
                    best_cost[m] = c;
                    best_partner[m] = u8::try_from(best_i).expect("best_i < MAX_RAW_COMPONENTS");
                }
            }
            best_cost[best_i] = min_bi;
            best_partner[best_i] =
                u8::try_from(partner_bi).expect("partner_bi < MAX_RAW_COMPONENTS");
            dirty[best_i] = false;

            for k in 0..count {
                if !dirty[k] {
                    continue;
                }
                let ak = items[k];
                let tk = terms[k];
                let mut min_k = f64::INFINITY;
                let mut partner_k = 0usize;
                for m in 0..count {
                    if m == k {
                        continue;
                    }
                    let c = runnalls_pair_cost(ak, tk, items[m], terms[m], periodic_unit);
                    if c < min_k {
                        min_k = c;
                        partner_k = m;
                    }
                }
                best_cost[k] = min_k;
                best_partner[k] = u8::try_from(partner_k).expect("partner_k < MAX_RAW_COMPONENTS");
            }
        }
    }

    // Normalize final weights so their sum is 1.0 and order descending by weight for determinism.
    let mut sum = 0.0;
    for g in &items[..count] {
        sum += g.weight;
    }
    let inv = if sum > 0.0 && sum.is_finite() {
        1.0 / sum
    } else {
        1.0 / f64::from(u32::try_from(count).unwrap_or(1))
    };
    out[..count].copy_from_slice(&items[..count]);
    for g in &mut out[..count] {
        g.weight = if sum > 0.0 && sum.is_finite() {
            g.weight * inv
        } else {
            inv
        };
        g.variance = g.variance.clamp(MIN_VARIANCE, MAX_VARIANCE);
        if periodic_unit {
            g.mean = wrap_unit(g.mean);
        }
    }
    out[..count].sort_by(|a, b| match b.weight.total_cmp(&a.weight) {
        Ordering::Equal => a.mean.total_cmp(&b.mean),
        other => other,
    });
    count
}

/// Convolve two normalized edge mixtures (`Y = X_A + X_B`), wrapping mod 1 when
/// `periodic_unit` holds and short-circuiting to `[N(0, 2.0)]` when every periodic
/// sum component has variance `>= 2.0`.
pub(crate) fn convolve_mixtures(
    a: &[Gaussian],
    b: &[Gaussian],
    max_components: usize,
    periodic_unit: bool,
    raw_buf: &mut [Gaussian],
    out: &mut [Gaussian],
) -> usize {
    debug_assert!(!a.is_empty() && !b.is_empty());
    let mut idx = 0usize;
    let mut all_flat = periodic_unit;
    for ga in a {
        for gb in b {
            let w = ga.weight * gb.weight;
            let sum_mu = ga.mean + gb.mean;
            let mu = if periodic_unit {
                wrap_unit(sum_mu)
            } else {
                sum_mu
            };
            let var = (ga.variance + gb.variance).clamp(MIN_VARIANCE, MAX_VARIANCE);
            if var < FLAT_COMB_THRESHOLD {
                all_flat = false;
            }
            raw_buf[idx] = Gaussian::new_unchecked(w, mu, var);
            idx += 1;
        }
    }
    if all_flat {
        out[0] = Gaussian::new_unchecked(1.0, 0.0, FLAT_COMB_THRESHOLD);
        return 1;
    }
    reduce_mixture_runnalls(raw_buf, idx, max_components, periodic_unit, out)
}

/// Multiply a localized mixture `loc` by a check message `chk` (under `envelope`).
///
/// When `period_cache` is `Some((inv_period, neg_ln_period))`, avoids recomputing
/// `1.0 / period` and `-period.ln()` per update.
#[allow(clippy::too_many_arguments)]
pub(crate) fn multiply_localized_with_check(
    loc: &[Gaussian],
    chk: &[Gaussian],
    envelope: CheckEnvelope,
    period_cache: Option<(f64, f64)>,
    config: &MixtureConfig,
    log_raw: &mut [(f64, f64, f64)],
    raw_buf: &mut [Gaussian],
    out: &mut [Gaussian],
) -> usize {
    debug_assert!(!loc.is_empty() && !chk.is_empty());

    let period = match envelope {
        CheckEnvelope::Identity => {
            let k = loc.len().min(config.max_components());
            out[..k].copy_from_slice(&loc[..k]);
            return k;
        }
        CheckEnvelope::Periodic { period } => Some(period),
        CheckEnvelope::Localized => None,
    };

    let mut log_wm_buf = [0.0_f64; MAX_MIXTURE_COMPONENTS];
    for (slot, m) in log_wm_buf[..chk.len()].iter_mut().zip(chk) {
        *slot = m.weight.ln();
    }
    let log_wm_slice = &log_wm_buf[..chk.len()];
    let mut count = 0usize;
    let mut max_log_w = f64::NEG_INFINITY;

    match period {
        Some(period) => {
            let (inv_period, log_inv_period) =
                period_cache.unwrap_or_else(|| (1.0 / period, -period.ln()));
            let flat_var_cutoff = FLAT_COMB_THRESHOLD * period * period;
            let b_max = config.max_periodic_radius();

            for a in loc {
                let log_wa = a.weight.ln();
                for (m, &log_wm) in chk.iter().zip(log_wm_slice) {
                    if m.variance >= flat_var_cutoff {
                        let log_w = log_wa + log_wm + log_inv_period;
                        if log_w > max_log_w {
                            max_log_w = log_w;
                        }
                        if count < log_raw.len() {
                            log_raw[count] =
                                (log_w, a.mean, a.variance.clamp(MIN_VARIANCE, MAX_VARIANCE));
                            count += 1;
                        }
                        continue;
                    }

                    let v_sum = a.variance + m.variance;
                    let inv_vsum = 1.0 / v_sum;
                    let half_log_vsum = 0.5 * v_sum.ln();
                    let inv_2vsum = 0.5 * inv_vsum;
                    let ratio_a = a.variance * inv_vsum;
                    let v_post =
                        (a.variance * m.variance * inv_vsum).clamp(MIN_VARIANCE, MAX_VARIANCE);

                    let z_star = round_away((a.mean - m.mean) * inv_period);
                    let raw_rad = ((TWO_LOG_TAIL * v_sum).sqrt() * inv_period).ceil();
                    let b_eff = if raw_rad.is_finite() && raw_rad >= 1.0 {
                        let r_usize = if raw_rad >= b_max as f64 {
                            b_max
                        } else {
                            usize::from(raw_rad as u8)
                        };
                        b_max.min(r_usize).max(1)
                    } else {
                        1
                    };

                    let base_log_w = log_wa + log_wm + NEG_HALF_LOG_2PI - half_log_vsum;
                    let b_i32 = i32::try_from(b_eff).expect("b_eff <= 16");
                    for delta in -b_i32..=b_i32 {
                        let z = z_star + f64::from(delta);
                        let nu_z = m.mean + z * period;
                        let diff = nu_z - a.mean;
                        let log_w = base_log_w - diff * diff * inv_2vsum;
                        if log_w > max_log_w {
                            max_log_w = log_w;
                        }
                        let mu_post = a.mean + ratio_a * diff;
                        if count < log_raw.len() {
                            log_raw[count] = (log_w, mu_post, v_post);
                            count += 1;
                        }
                    }
                }
            }
        }
        None => {
            for a in loc {
                let log_wa = a.weight.ln();
                for (m, &log_wm) in chk.iter().zip(log_wm_slice) {
                    let v_sum = a.variance + m.variance;
                    let inv_vsum = 1.0 / v_sum;
                    let diff = m.mean - a.mean;
                    let log_w = log_wa + log_wm + NEG_HALF_LOG_2PI
                        - 0.5 * v_sum.ln()
                        - diff * diff * (0.5 * inv_vsum);
                    if log_w > max_log_w {
                        max_log_w = log_w;
                    }
                    let mu_post = a.mean + (a.variance * inv_vsum) * diff;
                    let v_post =
                        (a.variance * m.variance * inv_vsum).clamp(MIN_VARIANCE, MAX_VARIANCE);
                    if count < log_raw.len() {
                        log_raw[count] = (log_w, mu_post, v_post);
                        count += 1;
                    }
                }
            }
        }
    }

    finish_log_product(
        log_raw,
        count,
        max_log_w,
        config.max_components(),
        raw_buf,
        out,
    )
}

/// Exact product of two localized Gaussian mixtures (`a * b`).
pub(crate) fn multiply_localized_pair(
    a: &[Gaussian],
    b: &[Gaussian],
    max_components: usize,
    log_raw: &mut [(f64, f64, f64)],
    raw_buf: &mut [Gaussian],
    out: &mut [Gaussian],
) -> usize {
    let mut log_wb_buf = [0.0_f64; MAX_MIXTURE_COMPONENTS];
    for (slot, gb) in log_wb_buf[..b.len()].iter_mut().zip(b) {
        *slot = gb.weight.ln();
    }
    let log_wb_slice = &log_wb_buf[..b.len()];
    let mut count = 0usize;
    let mut max_log_w = f64::NEG_INFINITY;
    for ga in a {
        let log_wa = ga.weight.ln();
        for (gb, &log_wb) in b.iter().zip(log_wb_slice) {
            let v_sum = ga.variance + gb.variance;
            let inv_vsum = 1.0 / v_sum;
            let diff = gb.mean - ga.mean;
            let log_w = log_wa + log_wb + NEG_HALF_LOG_2PI
                - 0.5 * v_sum.ln()
                - diff * diff * (0.5 * inv_vsum);
            if log_w > max_log_w {
                max_log_w = log_w;
            }
            let mu_post = ga.mean + (ga.variance * inv_vsum) * diff;
            let v_post = (ga.variance * gb.variance * inv_vsum).clamp(MIN_VARIANCE, MAX_VARIANCE);
            log_raw[count] = (log_w, mu_post, v_post);
            count += 1;
        }
    }
    finish_log_product(log_raw, count, max_log_w, max_components, raw_buf, out)
}

fn finish_log_product(
    log_raw: &[(f64, f64, f64)],
    count: usize,
    max_log_w: f64,
    max_components: usize,
    raw_buf: &mut [Gaussian],
    out: &mut [Gaussian],
) -> usize {
    let mut n_kept = 0usize;
    let mut sum_w = 0.0;
    for &(log_w, mu, var) in &log_raw[..count] {
        let rel = log_w - max_log_w;
        if rel < -36.0 {
            continue;
        }
        let w = rel.exp();
        if w > 0.0 && w.is_finite() {
            raw_buf[n_kept] = Gaussian::new_unchecked(w, mu, var);
            sum_w += w;
            n_kept += 1;
        }
    }
    if n_kept == 0 || !sum_w.is_finite() || sum_w <= 0.0 {
        let best_mu = log_raw[..count]
            .iter()
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(0.0, |x| x.1);
        out[0] = Gaussian::new_unchecked(1.0, best_mu, MIN_VARIANCE);
        return 1;
    }
    let inv = 1.0 / sum_w;
    for g in &mut raw_buf[..n_kept] {
        g.weight *= inv;
    }
    reduce_mixture_runnalls(raw_buf, n_kept, max_components, false, out)
}

/// MAP peak mode selection (`argmax w_m / sqrt(v_m)`) plus 2 fixed-point refinement steps.
#[must_use]
pub(crate) fn map_mode_estimate(items: &[Gaussian]) -> f64 {
    debug_assert!(!items.is_empty());
    let mut best_score = f64::NEG_INFINITY;
    let mut x = items[0].mean;
    for g in items {
        let score = g.weight / g.variance.sqrt();
        if score > best_score {
            best_score = score;
            x = g.mean;
        }
    }
    if items.len() == 1 {
        return x;
    }
    let n = items.len();
    let mut base_log = [0.0_f64; MAX_MIXTURE_COMPONENTS];
    let mut inv_var = [0.0_f64; MAX_MIXTURE_COMPONENTS];
    for i in 0..n {
        let g = items[i];
        base_log[i] = g.weight.ln() - 0.5 * g.variance.ln();
        inv_var[i] = 1.0 / g.variance;
    }
    for _ in 0..2 {
        let mut max_log = f64::NEG_INFINITY;
        let mut logs = [0.0_f64; MAX_MIXTURE_COMPONENTS];
        for i in 0..n {
            let d = x - items[i].mean;
            let l = base_log[i] - 0.5 * d * d * inv_var[i];
            logs[i] = l;
            if l > max_log {
                max_log = l;
            }
        }
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..n {
            let rel = logs[i] - max_log;
            if rel < -36.0 {
                continue;
            }
            let r = rel.exp() * inv_var[i];
            num += r * items[i].mean;
            den += r;
        }
        if den > 0.0 && num.is_finite() {
            x = num / den;
        }
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_away_and_wrap_helpers_handle_boundaries() {
        assert_eq!(round_away(0.5), 1.0);
        assert_eq!(round_away(-0.5), -1.0);
        assert_eq!(round_away(0.499_999_999_999_999_94), 0.0);
        assert_eq!(round_away(-0.0), 0.0);

        assert!((wrap_unit(-0.5) - (-0.5)).abs() < 1e-15);
        assert!((wrap_unit(0.5) - (-0.5)).abs() < 1e-15);
        assert!((wrap_unit(1.25) - 0.25).abs() < 1e-15);
        assert!((wrap_period(3.0, 2.0) - (-1.0)).abs() < 1e-15);
        assert!((wrap_period(-3.0, 2.0) - (-1.0)).abs() < 1e-15);
    }

    #[test]
    fn gaussian_and_config_validation_rejects_bad_inputs() {
        assert_eq!(
            Gaussian::new(0.0, 0.0, 1.0),
            Err(DecodeError::InvalidMixtureConfig)
        );
        assert_eq!(
            Gaussian::new(1.0, f64::NAN, 1.0),
            Err(DecodeError::InvalidMixtureConfig)
        );
        assert_eq!(
            Gaussian::new(1.0, 0.0, 0.0),
            Err(DecodeError::InvalidMixtureConfig)
        );
        let g = Gaussian::new(1.0, -0.0, 0.25).unwrap();
        assert_eq!(g.weight(), 1.0);
        assert_eq!(g.mean(), 0.0);
        assert_eq!(g.variance(), 0.25);

        assert_eq!(
            MixtureConfig::new(0, 4, 1e-3, 1e-4),
            Err(DecodeError::InvalidMixtureConfig)
        );
        assert_eq!(
            MixtureConfig::new(6, 0, 1e-3, 1e-4),
            Err(DecodeError::InvalidMixtureConfig)
        );
        assert_eq!(
            MixtureConfig::new(6, 4, -1.0, 1e-4),
            Err(DecodeError::InvalidMixtureConfig)
        );
        assert_eq!(
            MixtureConfig::default().with_max_components(17),
            Err(DecodeError::InvalidMixtureConfig)
        );
        assert_eq!(
            MixtureConfig::default().with_max_periodic_radius(17),
            Err(DecodeError::InvalidMixtureConfig)
        );
        assert_eq!(
            MixtureConfig::default().with_tolerances(1e-3, -0.1),
            Err(DecodeError::InvalidMixtureConfig)
        );
    }

    #[test]
    fn reduce_runnalls_truncates_huge_raw_arrays_and_handles_modes() {
        let mut raw = [Gaussian::new_unchecked(1.0, 0.0, 0.05); 300];
        for (i, slot) in raw.iter_mut().enumerate() {
            slot.weight = if i < 3 { 1.0 } else { 0.001 };
            slot.mean = f64::from(u16::try_from(i).unwrap()) * 0.01;
        }
        let mut out = [Gaussian::new_unchecked(1.0, 0.0, 1.0); MAX_MIXTURE_COMPONENTS];
        let k = reduce_mixture_runnalls(&mut raw, 300, 4, false, &mut out);
        assert_eq!(k, 4);
        let view = MixtureView::new(&out[..k]).unwrap();
        assert!(!view.is_empty());
        assert_eq!(view.len(), 4);
        assert!(view.get(0).is_some());
        assert!(view.get(4).is_none());
        let mode = view.map_estimate();
        assert!(mode.is_finite());

        // Bimodal symmetric mixture must lock onto a true peak rather than midpoint 0.5.
        let bimodal = [
            Gaussian::new(0.5, 0.0, 1e-4).unwrap(),
            Gaussian::new(0.5, 1.0, 1e-4).unwrap(),
        ];
        let mv = MixtureView::new(&bimodal).unwrap();
        assert!((mv.map_estimate() - 0.0).abs() < 1e-6);
    }

    fn naive_reduce_oracle(
        src: &[Gaussian],
        max_components: usize,
        periodic_unit: bool,
    ) -> alloc::vec::Vec<Gaussian> {
        let mut items = src.to_vec();
        let mut count = items.len();
        while count > max_components {
            let mut best_i = 0usize;
            let mut best_j = 1usize;
            let mut best_cost = f64::INFINITY;
            for i in 0..count - 1 {
                let ta = items[i].weight * items[i].variance.ln();
                for j in (i + 1)..count {
                    let tb = items[j].weight * items[j].variance.ln();
                    let c = runnalls_pair_cost(items[i], ta, items[j], tb, periodic_unit);
                    if c < best_cost {
                        best_cost = c;
                        best_i = i;
                        best_j = j;
                    }
                }
            }
            items[best_i] = merge_runnalls_pair(items[best_i], items[best_j], periodic_unit);
            items[best_j] = items[count - 1];
            count -= 1;
        }
        let sum: f64 = items[..count].iter().map(|g| g.weight).sum();
        for g in &mut items[..count] {
            g.weight /= sum;
            g.variance = g.variance.clamp(MIN_VARIANCE, MAX_VARIANCE);
            if periodic_unit {
                g.mean = wrap_unit(g.mean);
            }
        }
        items[..count].sort_by(|a, b| match b.weight.total_cmp(&a.weight) {
            Ordering::Equal => a.mean.total_cmp(&b.mean),
            other => other,
        });
        items.truncate(count);
        items
    }

    #[test]
    fn reduce_runnalls_matches_naive_oracle_periodic_and_localized() {
        let mut inputs = alloc::vec::Vec::new();
        for i in 0..24usize {
            let f = f64::from(u16::try_from(i).unwrap());
            let w = 0.01 * (1.0 + ((i * 7 + 3) % 13) as f64);
            let mu = -0.45 + 0.039 * f;
            let var = 0.01 + 0.004 * f64::from(u16::try_from(i % 5).unwrap());
            inputs.push(Gaussian::new_unchecked(w, mu, var));
        }

        for periodic_unit in [false, true] {
            let mut work = inputs.clone();
            let n_in = work.len();
            let mut out = [Gaussian::new_unchecked(1.0, 0.0, 1.0); MAX_MIXTURE_COMPONENTS];
            let k = reduce_mixture_runnalls(&mut work, n_in, 6, periodic_unit, &mut out);
            let ref_out = naive_reduce_oracle(&inputs, 6, periodic_unit);
            assert_eq!(k, ref_out.len());
            for (a, b) in out[..k].iter().zip(&ref_out) {
                assert!((a.weight - b.weight).abs() < 1e-12);
                assert!((a.mean - b.mean).abs() < 1e-12);
                assert!((a.variance - b.variance).abs() < 1e-12);
            }
        }
    }
}
