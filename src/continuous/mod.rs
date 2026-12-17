//! Continuous Gaussian-mixture belief-propagation decoders over [`fgraph::topology::TannerGraph`].
//!
//! Designed for sparse continuous lattice constraints (`H x in Z^n` or `H x = 0`)
//! while exposing an open [`CheckNode`] seam for generalized multi-dimensional check
//! constraints.
//!
//! - [`Gaussian`], [`MixtureConfig`], [`CheckEnvelope`], [`MixtureView`],
//!   [`MixtureSlabView`], [`CheckSlabViewMut`], and [`CheckScratch`] define
//!   normalized parametric Gaussian-mixture messages and workspace views.
//! - [`LinearPeriodicCheck`] implements the default scalar linear periodic (or
//!   pinned-zero) check node via Runnalls KL moment-matching prefix/suffix convolution.
//! - [`Decoder`], [`Workspace`], [`decode_batch_into`], and (with feature
//!   `parallel`) [`decode_batch_par_into`] execute Flooding, Layered, Shuffled,
//!   and LayeredWindow message passing without steady-state heap allocation.

mod batch;
mod check;
mod decoder;
mod mixture;
mod workspace;

pub use batch::decode_batch_into;
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
pub use batch::decode_batch_par_into;
pub use check::{CheckNode, LinearPeriodicCheck};
pub use decoder::Decoder;
pub use mixture::{
    CheckEnvelope, CheckScratch, CheckSlabViewMut, Gaussian, MAX_MIXTURE_COMPONENTS,
    MAX_PERIODIC_RADIUS, MixtureConfig, MixtureSlabView, MixtureView,
};
pub use workspace::Workspace;
