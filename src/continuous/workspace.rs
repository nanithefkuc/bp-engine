//! Reusable scratch workspace for continuous Gaussian-mixture belief propagation.

use super::mixture::{
    CheckEnvelope, CheckScratch, Gaussian, MAX_MIXTURE_COMPONENTS, MixtureConfig, MixtureView,
};
use crate::DecodeError;
use crate::error::alloc_slice;
use alloc::boxed::Box;

/// Preallocated reusable buffers for [`Decoder`](super::Decoder).
///
/// Once allocated, decode calls allocate zero heap memory regardless of iteration
/// count, schedule, or observation values (`A4`).
#[derive(Debug, Clone)]
pub struct Workspace {
    pub(crate) variables: usize,
    pub(crate) edges: usize,
    pub(crate) max_check_degree: usize,
    pub(crate) max_var_degree: usize,
    pub(crate) max_components: usize,
    pub(crate) max_periodic_radius: usize,
    pub(crate) var_msg: Box<[Gaussian]>,
    pub(crate) var_len: Box<[u8]>,
    pub(crate) chk_msg: Box<[Gaussian]>,
    pub(crate) chk_len: Box<[u8]>,
    pub(crate) chk_env: Box<[CheckEnvelope]>,
    pub(crate) chk_cached_period: Box<[f64]>,
    pub(crate) chk_inv_period: Box<[f64]>,
    pub(crate) chk_neg_ln_period: Box<[f64]>,
    pub(crate) posterior: Box<[Gaussian]>,
    pub(crate) posterior_len: Box<[u8]>,
    pub(crate) hard: Box<[f64]>,
    pub(crate) prev_hard: Box<[f64]>,
    pub(crate) var_prefix: Box<[Gaussian]>,
    pub(crate) var_prefix_len: Box<[u8]>,
    pub(crate) var_suffix: Box<[Gaussian]>,
    pub(crate) var_suffix_len: Box<[u8]>,
    pub(crate) touched_epoch: Box<[u32]>,
    pub(crate) epoch: u32,
    pub(crate) check_scratch: CheckScratch,
    pub(crate) has_output: bool,
}

impl Workspace {
    pub(crate) fn new(
        variables: usize,
        edges: usize,
        max_check_degree: usize,
        max_var_degree: usize,
        config: &MixtureConfig,
    ) -> Result<Self, DecodeError> {
        let stride = config.max_components();
        let edge_slots = edges
            .checked_mul(stride)
            .ok_or(DecodeError::GeometryOverflow {
                rows: edges,
                cols: stride,
            })?;
        let var_slots = variables
            .checked_mul(stride)
            .ok_or(DecodeError::GeometryOverflow {
                rows: variables,
                cols: stride,
            })?;
        let chain_len = max_var_degree + 1;
        let chain_slots = chain_len
            .checked_mul(stride)
            .ok_or(DecodeError::GeometryOverflow {
                rows: chain_len,
                cols: stride,
            })?;
        let dummy = Gaussian::new_unchecked(1.0, 0.0, 1.0);
        let check_scratch = CheckScratch::new(max_check_degree, config)?;

        Ok(Self {
            variables,
            edges,
            max_check_degree,
            max_var_degree,
            max_components: stride,
            max_periodic_radius: config.max_periodic_radius(),
            var_msg: alloc_slice(edge_slots, dummy)?,
            var_len: alloc_slice(edges, 1)?,
            chk_msg: alloc_slice(edge_slots, dummy)?,
            chk_len: alloc_slice(edges, 1)?,
            chk_env: alloc_slice(edges, CheckEnvelope::Identity)?,
            chk_cached_period: alloc_slice(edges, 0.0)?,
            chk_inv_period: alloc_slice(edges, 0.0)?,
            chk_neg_ln_period: alloc_slice(edges, 0.0)?,
            posterior: alloc_slice(var_slots, dummy)?,
            posterior_len: alloc_slice(variables, 1)?,
            hard: alloc_slice(variables, 0.0)?,
            prev_hard: alloc_slice(variables, 0.0)?,
            var_prefix: alloc_slice(chain_slots, dummy)?,
            var_prefix_len: alloc_slice(chain_len, 1)?,
            var_suffix: alloc_slice(chain_slots, dummy)?,
            var_suffix_len: alloc_slice(chain_len, 1)?,
            touched_epoch: alloc_slice(variables, 0)?,
            epoch: 0,
            check_scratch,
            has_output: false,
        })
    }

    /// Clear all message, posterior, and epoch state while retaining heap allocations.
    pub fn reset(&mut self) {
        let dummy = Gaussian::new_unchecked(1.0, 0.0, 1.0);
        self.var_msg.fill(dummy);
        self.var_len.fill(1);
        self.chk_msg.fill(dummy);
        self.chk_len.fill(1);
        self.chk_env.fill(CheckEnvelope::Identity);
        self.chk_cached_period.fill(0.0);
        self.chk_inv_period.fill(0.0);
        self.chk_neg_ln_period.fill(0.0);
        self.posterior.fill(dummy);
        self.posterior_len.fill(1);
        self.hard.fill(0.0);
        self.prev_hard.fill(0.0);
        self.var_prefix.fill(dummy);
        self.var_prefix_len.fill(1);
        self.var_suffix.fill(dummy);
        self.var_suffix_len.fill(1);
        self.touched_epoch.fill(0);
        self.epoch = 0;
        self.has_output = false;
    }

    /// Most recent continuous posterior mixture for `variable`, if a decode succeeded cleanly.
    #[inline]
    #[must_use]
    pub fn posterior(&self, variable: usize) -> Option<MixtureView<'_>> {
        if !self.has_output || variable >= self.variables {
            return None;
        }
        let len = usize::from(self.posterior_len[variable]);
        let start = variable * self.max_components;
        Some(MixtureView::from_slice_unchecked(
            &self.posterior[start..start + len],
        ))
    }

    #[inline]
    pub(crate) fn stage_posterior(
        &mut self,
        variable: usize,
        items: &[Gaussian; MAX_MIXTURE_COMPONENTS],
        len: usize,
    ) {
        let start = variable * self.max_components;
        self.posterior[start..start + len].copy_from_slice(&items[..len]);
        self.posterior_len[variable] = u8::try_from(len).expect("len <= 16 fits u8");
    }
}
