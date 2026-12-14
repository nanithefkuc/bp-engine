//! Binary belief-propagation decoders over [`fgraph::topology::TannerGraph`].

mod batch;
mod check;
mod decoder;
mod fast;
mod workspace;

pub use batch::decode_batch_into;
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
pub use batch::decode_batch_par_into;
pub use check::{
    CheckNode, OMS_BETA_F32, OMS_BETA_I8, OMS_BETA_I16, SingleParity, SingleParityAlgorithm,
};
pub use decoder::Decoder;
pub use workspace::Workspace;
