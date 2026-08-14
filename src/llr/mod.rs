//! Log-likelihood-ratio representations and channel quantization.

mod quantize;
mod repr;

pub use quantize::{
    QuasiUniformQuantizer, UniformQuantizer, awgn_llr, bec_llr, bsc_llr,
};
pub use repr::Llr;
