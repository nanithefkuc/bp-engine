//! Binary belief-propagation decoding.

mod batch;
mod check;
mod decoder;
mod outcome;
mod schedule;
mod syndrome;
pub use batch::decode_batch;
pub use check::{
    CheckNode, OMS_BETA_F32, OMS_BETA_I8, OMS_BETA_I16, SingleParity, SingleParityAlgorithm,
};
pub use decoder::Decoder;
pub use outcome::Outcome;
pub use schedule::Schedule;
