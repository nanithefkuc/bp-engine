//! Independent frame-axis batch decoding.

use super::{CheckNode, Decoder, Outcome};
use crate::{DecodeError, Llr};
use alloc::vec::Vec;

/// Decode independent channel vectors with independent resident decoder states.
///
/// Results retain input order and borrow the corresponding decoder's resident
/// output buffers. The `parallel` feature changes only execution: it distributes
/// the indexed frame iterator through Rayon. Message passing within each frame
/// remains serial.
///
/// The function validates every frame length before starting any decode, so a
/// structural input error leaves every decoder unchanged. One result-vector
/// allocation is performed per call; decoder message storage remains resident.
///
/// # Errors
///
/// Returns [`DecodeError::BatchLenMismatch`] when `channels.len()` differs from
/// `decoders.len()`, or [`DecodeError::LlrLenMismatch`] when any channel length
/// differs from its decoder's variable count.
pub fn decode_batch<'decoder, L, C, B>(
    decoders: &'decoder mut [Decoder<L, C>],
    channels: &[B],
) -> Result<Vec<Outcome<'decoder, L>>, DecodeError>
where
    L: Llr,
    C: CheckNode<L> + Send,
    B: AsRef<[L]> + Sync,
{
    if channels.len() != decoders.len() {
        return Err(DecodeError::BatchLenMismatch {
            channels: channels.len(),
            decoders: decoders.len(),
        });
    }
    for (decoder, channel) in decoders.iter().zip(channels) {
        let expected = decoder.aposteriori().len();
        let got = channel.as_ref().len();
        if got != expected {
            return Err(DecodeError::LlrLenMismatch { got, expected });
        }
    }

    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        decoders
            .par_iter_mut()
            .zip(channels.par_iter())
            .map(|(decoder, channel)| decoder.decode(channel.as_ref()))
            .collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        decoders
            .iter_mut()
            .zip(channels)
            .map(|(decoder, channel)| decoder.decode(channel.as_ref()))
            .collect()
    }
}
