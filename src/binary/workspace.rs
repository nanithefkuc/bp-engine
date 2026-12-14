//! Reusable scratch workspace for binary belief-propagation decoders.

use crate::DecodeError;
use crate::error::alloc_slice;
use alloc::boxed::Box;
use alloc::vec;
use core::any::TypeId;
use softmetric::llr::{Evidence, Llr};

/// Reusable resident buffers for binary [`Decoder`](super::Decoder).
///
/// Structurally compatible with any graph sharing at most the configured max
/// check degree and matching variable and edge counts.
#[derive(Debug, Clone)]
pub struct Workspace<L: Llr> {
    pub(crate) variables: usize,
    pub(crate) edges: usize,
    pub(crate) max_check_degree: usize,
    pub(crate) check_message: Box<[L]>,
    pub(crate) variable_message: Box<[L]>,
    pub(crate) evidence: Box<[Evidence<L>]>,
    pub(crate) pos_inf: Box<[u32]>,
    pub(crate) neg_inf: Box<[u32]>,
    pub(crate) aposteriori: Box<[L]>,
    pub(crate) hard: Box<[u8]>,
    pub(crate) check_scratch: Box<[L]>,
    pub(crate) sp_scratch: Box<[f64]>,
    pub(crate) fast_i32: Box<[i32]>,
    pub(crate) fast_f64: Box<[f64]>,
    pub(crate) channel_cache: Box<[L]>,
    pub(crate) has_output: bool,
}

impl<L: Llr> Workspace<L> {
    pub(crate) fn new(
        variables: usize,
        edges: usize,
        max_check_degree: usize,
        with_sp_scratch: bool,
    ) -> Result<Self, DecodeError> {
        let sp_len = if with_sp_scratch {
            max_check_degree * 2
        } else {
            0
        };
        let is_f32 = TypeId::of::<L>() == TypeId::of::<f32>();
        let is_int =
            TypeId::of::<L>() == TypeId::of::<i8>() || TypeId::of::<L>() == TypeId::of::<i16>();
        let fast_i32 = if is_int {
            alloc_slice(variables, 0)?
        } else {
            vec![].into_boxed_slice()
        };
        let fast_f64 = if is_f32 {
            alloc_slice(variables, 0.0)?
        } else {
            vec![].into_boxed_slice()
        };
        Ok(Self {
            variables,
            edges,
            max_check_degree,
            check_message: alloc_slice(edges, L::default())?,
            variable_message: alloc_slice(edges, L::default())?,
            evidence: alloc_slice(variables, Evidence::new(L::default()))?,
            pos_inf: alloc_slice(variables, 0)?,
            neg_inf: alloc_slice(variables, 0)?,
            aposteriori: alloc_slice(variables, L::default())?,
            hard: alloc_slice(variables, 0)?,
            check_scratch: alloc_slice(max_check_degree, L::default())?,
            sp_scratch: alloc_slice(sp_len, 0.0)?,
            fast_i32,
            fast_f64,
            channel_cache: alloc_slice(variables, L::default())?,
            has_output: false,
        })
    }

    /// Clear all resident buffers while retaining heap allocations.
    pub fn reset(&mut self) {
        self.check_message.fill(L::default());
        self.variable_message.fill(L::default());
        self.evidence.fill(Evidence::new(L::default()));
        self.pos_inf.fill(0);
        self.neg_inf.fill(0);
        self.aposteriori.fill(L::default());
        self.hard.fill(0);
        self.check_scratch.fill(L::default());
        self.sp_scratch.fill(0.0);
        self.fast_i32.fill(0);
        self.fast_f64.fill(0.0);
        self.channel_cache.fill(L::default());
        self.has_output = false;
    }

    /// Most recent a-posteriori LLRs if a decode succeeded cleanly.
    ///
    /// Returns `None` before the first successful decode or after a mid-decode
    /// contradiction failure.
    #[inline]
    #[must_use]
    pub fn aposteriori(&self) -> Option<&[L]> {
        self.has_output.then_some(&self.aposteriori)
    }

    /// Most recent hard bit decisions (`0 | 1`) if a decode succeeded cleanly.
    #[inline]
    #[must_use]
    pub fn hard_decisions(&self) -> Option<&[u8]> {
        self.has_output.then_some(&self.hard)
    }

    /// Configured variable count capacity.
    #[inline]
    #[must_use]
    pub const fn variables(&self) -> usize {
        self.variables
    }

    /// Configured edge count capacity.
    #[inline]
    #[must_use]
    pub const fn edges(&self) -> usize {
        self.edges
    }

    /// Maximum check degree accommodated without reallocation.
    #[inline]
    #[must_use]
    pub const fn max_check_degree(&self) -> usize {
        self.max_check_degree
    }

    #[cfg(feature = "internals")]
    #[inline]
    pub(crate) fn check_messages(&self) -> &[L] {
        &self.check_message
    }

    #[cfg(feature = "internals")]
    #[inline]
    pub(crate) fn variable_messages(&self) -> &[L] {
        &self.variable_message
    }
}
