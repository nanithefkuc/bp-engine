//! Flat-slab serial and optional Rayon-parallel batch binary decoding.

use super::{CheckNode, Decoder, Workspace};
use crate::{DecodeError, DecodeReport};
use softmetric::llr::Llr;

fn validate_batch<L: Llr, C: CheckNode<L>>(
    decoder: &Decoder<'_, C>,
    channels: &[L],
    workspaces: &[Workspace<L>],
    out: &[u8],
    reports: &[DecodeReport],
) -> Result<(usize, usize), DecodeError> {
    let batch = workspaces.len();
    if reports.len() != batch {
        return Err(DecodeError::LengthMismatch {
            got: reports.len(),
            expected: batch,
        });
    }
    let vars = decoder.graph().variable_count() as usize;
    let expected_slab = batch
        .checked_mul(vars)
        .ok_or(DecodeError::GeometryOverflow {
            rows: batch,
            cols: vars,
        })?;
    if channels.len() != expected_slab {
        return Err(DecodeError::LengthMismatch {
            got: channels.len(),
            expected: expected_slab,
        });
    }
    if out.len() != expected_slab {
        return Err(DecodeError::LengthMismatch {
            got: out.len(),
            expected: expected_slab,
        });
    }
    for ws in workspaces {
        decoder.validate_workspace(ws)?;
    }
    Ok((batch, vars))
}

/// Decode `b = workspaces.len()` independent frames serially over flat `b * n` slabs.
///
/// Prevalidates all slab dimensions and workspaces before decoding any frame so
/// structural errors leave every `workspaces`, `out`, and `reports` entry untouched.
/// Handles `b == 0` and `n == 0` cleanly.
///
/// # Errors
///
/// Returns [`DecodeError::LengthMismatch`], [`DecodeError::IncompatibleWorkspace`],
/// [`DecodeError::GeometryOverflow`], or [`DecodeError::EmptySupport`].
pub fn decode_batch_into<L, C>(
    decoder: &Decoder<'_, C>,
    channels: &[L],
    workspaces: &mut [Workspace<L>],
    out: &mut [u8],
    reports: &mut [DecodeReport],
) -> Result<(), DecodeError>
where
    L: Llr,
    C: CheckNode<L>,
{
    let (batch, vars) = validate_batch(decoder, channels, workspaces, out, reports)?;
    if batch == 0 {
        return Ok(());
    }
    if vars == 0 {
        for (ws, report) in workspaces.iter_mut().zip(reports.iter_mut()) {
            *report = decoder.decode_into(&[], ws, &mut [])?;
        }
        return Ok(());
    }
    for (((channel, ws), dst), report) in channels
        .chunks_exact(vars)
        .zip(workspaces.iter_mut())
        .zip(out.chunks_exact_mut(vars))
        .zip(reports.iter_mut())
    {
        *report = decoder.decode_into(channel, ws, dst)?;
    }
    Ok(())
}

/// Decode `b = workspaces.len()` independent frames across a Rayon thread pool.
///
/// Produces bit-for-bit identical reports and decisions to [`decode_batch_into`].
/// Prevalidates all slab dimensions and workspaces before decoding any frame.
/// Handles `b == 0` and `n == 0` cleanly.
///
/// # Errors
///
/// Returns [`DecodeError::LengthMismatch`], [`DecodeError::IncompatibleWorkspace`],
/// [`DecodeError::GeometryOverflow`], or [`DecodeError::EmptySupport`].
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
pub fn decode_batch_par_into<L, C>(
    decoder: &Decoder<'_, C>,
    channels: &[L],
    workspaces: &mut [Workspace<L>],
    out: &mut [u8],
    reports: &mut [DecodeReport],
) -> Result<(), DecodeError>
where
    L: Llr,
    C: CheckNode<L> + Sync,
{
    use rayon::prelude::*;

    let (batch, vars) = validate_batch(decoder, channels, workspaces, out, reports)?;
    if batch == 0 {
        return Ok(());
    }
    if vars == 0 {
        return workspaces
            .par_iter_mut()
            .zip(reports.par_iter_mut())
            .try_for_each(|(ws, report)| -> Result<(), DecodeError> {
                *report = decoder.decode_into(&[], ws, &mut [])?;
                Ok(())
            });
    }
    channels
        .par_chunks_exact(vars)
        .zip(workspaces.par_iter_mut())
        .zip(out.par_chunks_exact_mut(vars))
        .zip(reports.par_iter_mut())
        .try_for_each(
            |(((channel, ws), dst), report)| -> Result<(), DecodeError> {
                *report = decoder.decode_into(channel, ws, dst)?;
                Ok(())
            },
        )
}
