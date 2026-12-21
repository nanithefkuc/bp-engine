//! Continuous parity-check node trait and scalar linear periodic constraint.

use super::mixture::{
    CheckEnvelope, CheckScratch, CheckSlabViewMut, Gaussian, MAX_MIXTURE_COMPONENTS, MAX_VARIANCE,
    MIN_VARIANCE, MixtureConfig, MixtureSlabView, PrefixScratchMut, convolve_mixtures, round_away,
    wrap_period_inv, wrap_unit,
};
use crate::DecodeError;
use alloc::boxed::Box;
use core::fmt::Debug;
use fgraph::EdgeId;
use fgraph::topology::TannerGraph;

/// Consumer-extensible continuous check-node update rule over a [`TannerGraph`].
///
/// The check index `check` is supplied on every update so generalized LDLC checks
/// (supporting heterogeneous per-check local constraints or variable degrees)
/// can inspect per-check parameters cleanly without workspace reallocation.
pub trait CheckNode: Debug {
    /// Update every check-to-variable mixture in `outbox` from incoming
    /// variable-to-check mixtures in `inbox` (`0..degree`).
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError`] on geometry mismatch, insufficient scratch capacity,
    /// or numerical invalidation.
    fn update(
        &self,
        check: u32,
        config: &MixtureConfig,
        inbox: MixtureSlabView<'_>,
        outbox: &mut CheckSlabViewMut<'_>,
        scratch: &mut CheckScratch,
    ) -> Result<(), DecodeError>;

    /// Return whether constraint `check` is satisfied within `tolerance` at
    /// coordinate estimate `hard`.
    fn check_satisfied(
        &self,
        check: u32,
        graph: &TannerGraph,
        hard: &[f64],
        tolerance: f64,
    ) -> bool;

    /// Count all checks in `graph` satisfied by `hard` within `tolerance`.
    fn satisfied_checks(&self, graph: &TannerGraph, hard: &[f64], tolerance: f64) -> u32 {
        let mut count = 0u32;
        for check in 0..graph.check_count() {
            if self.check_satisfied(check, graph, hard, tolerance) {
                count += 1;
            }
        }
        count
    }
}

/// Scalar real-valued linear lattice check constraint `(H x)_c ∈ Z` (periodic)
/// or `(H x)_c = 0` (`pinned_zero`).
#[derive(Debug, Clone)]
pub struct LinearPeriodicCheck {
    check_offsets: Box<[usize]>,
    weights: Box<[f64]>,
    weight_sq: Box<[f64]>,
    inv_weights: Box<[f64]>,
    inv_weight_sq: Box<[f64]>,
    abs_weights: Box<[f64]>,
    periods: Box<[f64]>,
    pinned_zero: Box<[bool]>,
}

impl LinearPeriodicCheck {
    /// Construct periodic checks `(H x)_c ∈ Z` with edge weights aligned to
    /// `graph`'s canonical check-row [`EdgeId`] ordering.
    ///
    /// # Errors
    ///
    /// - [`DecodeError::LengthMismatch`] when `weights.len() != graph.edge_count()`.
    /// - [`DecodeError::ZeroCoefficient`] when any entry in `weights` is zero.
    /// - [`DecodeError::NumericalFailure`] when any weight is `NaN` or infinite.
    pub fn new(graph: &TannerGraph, weights: Box<[f64]>) -> Result<Self, DecodeError> {
        let pinned = alloc::vec![false; graph.check_count() as usize].into_boxed_slice();
        Self::with_pinned_checks(graph, weights, pinned)
    }

    /// Construct checks where `pinned_zero[c] == true` enforces `(H x)_c = 0`
    /// without modulo-1 wrapping and `false` enforces `(H x)_c ∈ Z`.
    ///
    /// # Errors
    ///
    /// - [`DecodeError::LengthMismatch`] when `weights.len() != graph.edge_count()`
    ///   or `pinned_zero.len() != graph.check_count()`.
    /// - [`DecodeError::ZeroCoefficient`] when any weight is `0.0`.
    /// - [`DecodeError::NumericalFailure`] when any weight is `NaN` or infinite.
    pub fn with_pinned_checks(
        graph: &TannerGraph,
        weights: Box<[f64]>,
        pinned_zero: Box<[bool]>,
    ) -> Result<Self, DecodeError> {
        let edge_count = graph.edge_count() as usize;
        if weights.len() != edge_count {
            return Err(DecodeError::LengthMismatch {
                got: weights.len(),
                expected: edge_count,
            });
        }
        let check_count = graph.check_count() as usize;
        if pinned_zero.len() != check_count {
            return Err(DecodeError::LengthMismatch {
                got: pinned_zero.len(),
                expected: check_count,
            });
        }
        for (edge, &w) in weights.iter().enumerate() {
            if !w.is_finite() {
                let edge_id = EdgeId::new(u32::try_from(edge).expect("edge fits u32"));
                let variable = graph.edge_variable(edge_id).unwrap_or(0) as usize;
                return Err(DecodeError::NumericalFailure { variable });
            }
            if w == 0.0 {
                return Err(DecodeError::ZeroCoefficient { edge });
            }
        }
        let mut weight_sq = alloc::vec::Vec::with_capacity(edge_count);
        let mut inv_weights = alloc::vec::Vec::with_capacity(edge_count);
        let mut inv_weight_sq = alloc::vec::Vec::with_capacity(edge_count);
        let mut abs_weights = alloc::vec::Vec::with_capacity(edge_count);
        let mut periods = alloc::vec::Vec::with_capacity(edge_count);
        for &w in &*weights {
            let h_sq = w * w;
            let inv_h = 1.0 / w;
            let abs_h = w.abs();
            weight_sq.push(h_sq);
            inv_weights.push(inv_h);
            inv_weight_sq.push(1.0 / h_sq);
            abs_weights.push(abs_h);
            periods.push(1.0 / abs_h);
        }
        let mut check_offsets = alloc::vec::Vec::with_capacity(check_count + 1);
        check_offsets.push(0);
        for check in 0..graph.check_count() {
            let end = graph.check_edge_range(check).map_or(0, |r| r.end);
            check_offsets.push(end);
        }
        Ok(Self {
            check_offsets: check_offsets.into_boxed_slice(),
            weights,
            weight_sq: weight_sq.into_boxed_slice(),
            inv_weights: inv_weights.into_boxed_slice(),
            inv_weight_sq: inv_weight_sq.into_boxed_slice(),
            abs_weights: abs_weights.into_boxed_slice(),
            periods: periods.into_boxed_slice(),
            pinned_zero,
        })
    }

    /// Canonical edge weights slice (`edge_count` entries).
    #[inline]
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Per-check pinned-zero flags (`check_count` entries).
    #[inline]
    #[must_use]
    pub fn pinned_zero(&self) -> &[bool] {
        &self.pinned_zero
    }

    /// Total number of checks covered by this instance.
    #[inline]
    #[must_use]
    pub fn check_count(&self) -> usize {
        self.pinned_zero.len()
    }
}

impl CheckNode for LinearPeriodicCheck {
    fn update(
        &self,
        check: u32,
        config: &MixtureConfig,
        inbox: MixtureSlabView<'_>,
        outbox: &mut CheckSlabViewMut<'_>,
        scratch: &mut CheckScratch,
    ) -> Result<(), DecodeError> {
        let check_idx = check as usize;
        if check_idx >= self.pinned_zero.len() {
            return Err(DecodeError::LengthMismatch {
                got: check_idx,
                expected: self.pinned_zero.len(),
            });
        }
        let start = self.check_offsets[check_idx];
        let end = self.check_offsets[check_idx + 1];
        let degree = end - start;
        let max_comp = config.max_components();

        if inbox.degree() != degree {
            return Err(DecodeError::LengthMismatch {
                got: inbox.degree(),
                expected: degree,
            });
        }
        if outbox.degree() != degree {
            return Err(DecodeError::LengthMismatch {
                got: outbox.degree(),
                expected: degree,
            });
        }
        if inbox.max_components() < max_comp || outbox.max_components() < max_comp {
            return Err(DecodeError::IncompatibleWorkspace {
                expected_variables: 0,
                expected_edges: self.weights.len(),
                got_variables: 0,
                got_edges: 0,
            });
        }
        if !scratch.supports(degree, max_comp) {
            return Err(DecodeError::IncompatibleWorkspace {
                expected_variables: degree,
                expected_edges: self.weights.len(),
                got_variables: scratch.max_degree(),
                got_edges: scratch.max_components(),
            });
        }

        if degree == 0 {
            return Ok(());
        }

        let pinned = self.pinned_zero[check_idx];
        let periodic = !pinned;
        let check_weights = &self.weights[start..end];

        if degree == 1 {
            let envelope = if pinned {
                CheckEnvelope::Localized
            } else {
                CheckEnvelope::Periodic {
                    period: self.periods[start],
                }
            };
            let spike = [Gaussian::new_unchecked(1.0, 0.0, MIN_VARIANCE)];
            return outbox.set(0, envelope, &spike);
        }

        let PrefixScratchMut {
            stride,
            scaled,
            scaled_len,
            prefix,
            prefix_len,
            suffix,
            suffix_len,
            raw: raw_buf,
        } = scratch.prefix_parts_mut();

        // Scale each variable-to-check mixture by `h_j`.
        let check_weight_sq = &self.weight_sq[start..end];
        let check_inv_weights = &self.inv_weights[start..end];
        let check_inv_weight_sq = &self.inv_weight_sq[start..end];
        let check_abs_weights = &self.abs_weights[start..end];
        let check_periods = &self.periods[start..end];
        for (j, (&h_j, &h_sq)) in check_weights.iter().zip(check_weight_sq).enumerate() {
            let view = inbox.get(j).ok_or(DecodeError::LengthMismatch {
                got: j,
                expected: degree,
            })?;
            let src = view.as_slice();
            let k = src.len();
            scaled_len[j] = u8::try_from(k).expect("k <= 16 fits u8");
            let dst = &mut scaled[j * stride..j * stride + k];
            for (slot, g) in dst.iter_mut().zip(src) {
                let raw_mu = h_j * g.mean;
                let mu = if periodic { wrap_unit(raw_mu) } else { raw_mu };
                let var = (h_sq * g.variance).clamp(MIN_VARIANCE, MAX_VARIANCE);
                *slot = Gaussian::new_unchecked(g.weight, mu, var);
            }
        }

        // Forward prefix sums `prefix[0..degree - 1]`.
        let len0 = usize::from(scaled_len[0]);
        prefix[0..len0].copy_from_slice(&scaled[0..len0]);
        prefix_len[0] = scaled_len[0];
        for j in 1..(degree - 1) {
            let prev_len = usize::from(prefix_len[j - 1]);
            let prev_off = (j - 1) * stride;
            let cur_len = usize::from(scaled_len[j]);
            let cur_off = j * stride;
            let (left, right) = prefix.split_at_mut(j * stride);
            let a = &left[prev_off..prev_off + prev_len];
            let b = &scaled[cur_off..cur_off + cur_len];
            let dst = &mut right[0..stride];
            let new_len = convolve_mixtures(a, b, max_comp, periodic, raw_buf, dst);
            prefix_len[j] = u8::try_from(new_len).expect("new_len <= 16 fits u8");
        }

        // Backward suffix sums `suffix[0..degree - 1]` where slot `j` holds `scaled[j + 1] + ... + scaled[degree - 1]`.
        let last_src_len = usize::from(scaled_len[degree - 1]);
        let last_dst_idx = degree - 2;
        suffix[last_dst_idx * stride..last_dst_idx * stride + last_src_len]
            .copy_from_slice(&scaled[(degree - 1) * stride..(degree - 1) * stride + last_src_len]);
        suffix_len[last_dst_idx] = scaled_len[degree - 1];
        for j in (1..(degree - 1)).rev() {
            let next_len = usize::from(suffix_len[j]);
            let next_off = j * stride;
            let cur_len = usize::from(scaled_len[j]);
            let cur_off = j * stride;
            let (left, right) = suffix.split_at_mut(j * stride);
            let a = &scaled[cur_off..cur_off + cur_len];
            let b = &right[next_off - j * stride..next_off - j * stride + next_len];
            let dst = &mut left[(j - 1) * stride..j * stride];
            let new_len = convolve_mixtures(a, b, max_comp, periodic, raw_buf, dst);
            suffix_len[j - 1] = u8::try_from(new_len).expect("new_len <= 16 fits u8");
        }

        // Combine and unscale each extrinsic outgoing message.
        let mut combined = [Gaussian::new_unchecked(1.0, 0.0, 1.0); MAX_MIXTURE_COMPONENTS];
        let mut unscaled = [Gaussian::new_unchecked(1.0, 0.0, 1.0); MAX_MIXTURE_COMPONENTS];
        for k in 0..degree {
            let comb_len = if k == 0 {
                let l = usize::from(suffix_len[0]);
                combined[..l].copy_from_slice(&suffix[0..l]);
                l
            } else if k == degree - 1 {
                let off = (degree - 2) * stride;
                let l = usize::from(prefix_len[degree - 2]);
                combined[..l].copy_from_slice(&prefix[off..off + l]);
                l
            } else {
                let p_off = (k - 1) * stride;
                let p_len = usize::from(prefix_len[k - 1]);
                let s_off = k * stride;
                let s_len = usize::from(suffix_len[k]);
                convolve_mixtures(
                    &prefix[p_off..p_off + p_len],
                    &suffix[s_off..s_off + s_len],
                    max_comp,
                    periodic,
                    raw_buf,
                    &mut combined,
                )
            };

            let period_k = check_periods[k];
            let inv_period_k = check_abs_weights[k];
            let inv_h_k = check_inv_weights[k];
            let inv_h_sq = check_inv_weight_sq[k];
            let envelope = if pinned {
                CheckEnvelope::Localized
            } else {
                CheckEnvelope::Periodic { period: period_k }
            };
            for (dst, g) in unscaled[..comb_len].iter_mut().zip(&combined[..comb_len]) {
                let raw_nu = (-g.mean * inv_h_k) + 0.0;
                let nu = if periodic {
                    wrap_period_inv(raw_nu, period_k, inv_period_k)
                } else {
                    raw_nu
                };
                let tau = (g.variance * inv_h_sq).clamp(MIN_VARIANCE, MAX_VARIANCE);
                *dst = Gaussian::new_unchecked(g.weight, nu, tau);
            }
            outbox.set(k, envelope, &unscaled[..comb_len])?;
        }
        Ok(())
    }

    fn check_satisfied(
        &self,
        check: u32,
        graph: &TannerGraph,
        hard: &[f64],
        tolerance: f64,
    ) -> bool {
        let Some(range) = graph.check_edge_range(check) else {
            return false;
        };
        let mut acc = 0.0_f64;
        for edge_idx in range {
            let edge = EdgeId::new(u32::try_from(edge_idx).expect("edge fits u32"));
            let Some(var) = graph.edge_variable(edge) else {
                return false;
            };
            let Some(&val) = hard.get(var as usize) else {
                return false;
            };
            acc += self.weights[edge_idx] * val;
        }
        if self.pinned_zero[check as usize] {
            acc.abs() <= tolerance
        } else {
            (acc - round_away(acc)).abs() <= tolerance
        }
    }
}
