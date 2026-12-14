//! Generic non-binary belief-propagation decoders over `GF(2^m)` Tanner graphs.

mod check;
mod decoder;
mod workspace;

pub use check::{CheckPlan, extended_min_sum_check, sum_product_check};
pub use decoder::Decoder;
pub use workspace::{Algorithm, CheckScratch, Workspace};
