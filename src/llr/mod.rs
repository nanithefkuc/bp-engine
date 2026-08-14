//! Log-likelihood-ratio representations and channel quantization.

mod quantize;
mod repr;

pub use quantize::{
    I16_SCALE, I8_SCALE, QUASI_GROWTH, QUASI_THRESHOLD, QuasiUniformQuantizer,
    UniformQuantizer, awgn_llr, bec_llr, bsc_llr,
};
pub use repr::Llr;
