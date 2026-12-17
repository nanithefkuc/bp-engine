//! Flat-slab serial and optional Rayon-parallel batch continuous decoding.

use super::{CheckNode, Decoder, Workspace};
use crate::{DecodeError, DecodeReport};

fn validate_batch<C: CheckNode>(
    decoder: &Decoder<'_, C>,
    observations: &[f64],
    noise_variances: &[f64],
    workspaces: &[Workspace],
    out: &[f64],
    reports: &[DecodeReport],
) -> Result<(usize, usize), DecodeError> {
    let batch = workspaces.len();
    if reports.len() != batch {
        return Err(DecodeError::LengthMismatch {
            got: reports.len(),
            expected: batch,
        });
    }
    if noise_variances.len() != batch {
        return Err(DecodeError::LengthMismatch {
            got: noise_variances.len(),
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
    if observations.len() != expected_slab {
        return Err(DecodeError::LengthMismatch {
            got: observations.len(),
            expected: expected_slab,
        });
    }
    if out.len() != expected_slab {
        return Err(DecodeError::LengthMismatch {
            got: out.len(),
            expected: expected_slab,
        });
    }
    for &sigma_sq in noise_variances {
        if !sigma_sq.is_finite() || sigma_sq <= 0.0 {
            return Err(DecodeError::InvalidNoiseVariance);
        }
    }
    for (variable, &y) in observations.iter().enumerate() {
        if !y.is_finite() {
            return Err(DecodeError::NumericalFailure { variable });
        }
    }
    for ws in workspaces {
        decoder.validate_workspace(ws)?;
    }
    Ok((batch, vars))
}

/// Decode `b = workspaces.len()` independent real observation frames serially over flat `b * n` slabs.
///
/// Prevalidates all slab dimensions, noise variances, finiteness, and workspaces
/// before mutating any workspace, `out`, or `reports`. Handles `b == 0` and `n == 0`.
///
/// # Errors
///
/// Returns [`DecodeError::LengthMismatch`], [`DecodeError::IncompatibleWorkspace`],
/// [`DecodeError::GeometryOverflow`], [`DecodeError::InvalidNoiseVariance`], or
/// [`DecodeError::NumericalFailure`].
pub fn decode_batch_into<C: CheckNode>(
    decoder: &Decoder<'_, C>,
    observations: &[f64],
    noise_variances: &[f64],
    workspaces: &mut [Workspace],
    out: &mut [f64],
    reports: &mut [DecodeReport],
) -> Result<(), DecodeError> {
    let (batch, vars) = validate_batch(
        decoder,
        observations,
        noise_variances,
        workspaces,
        out,
        reports,
    )?;
    if batch == 0 {
        return Ok(());
    }
    if vars == 0 {
        for ((&sigma_sq, ws), report) in noise_variances
            .iter()
            .zip(workspaces.iter_mut())
            .zip(reports.iter_mut())
        {
            *report = decoder.decode_into(&[], sigma_sq, ws, &mut [])?;
        }
        return Ok(());
    }
    for ((((obs, &sigma_sq), ws), dst), report) in observations
        .chunks_exact(vars)
        .zip(noise_variances.iter())
        .zip(workspaces.iter_mut())
        .zip(out.chunks_exact_mut(vars))
        .zip(reports.iter_mut())
    {
        *report = decoder.decode_into(obs, sigma_sq, ws, dst)?;
    }
    Ok(())
}

/// Decode `b = workspaces.len()` independent real observation frames across a Rayon thread pool.
///
/// Produces bit-for-bit identical reports and decisions to [`decode_batch_into`].
/// Prevalidates all inputs and workspaces before mutating any buffer. Handles `b == 0` and `n == 0`.
///
/// # Errors
///
/// Returns [`DecodeError::LengthMismatch`], [`DecodeError::IncompatibleWorkspace`],
/// [`DecodeError::GeometryOverflow`], [`DecodeError::InvalidNoiseVariance`], or
/// [`DecodeError::NumericalFailure`].
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
pub fn decode_batch_par_into<C: CheckNode + Sync>(
    decoder: &Decoder<'_, C>,
    observations: &[f64],
    noise_variances: &[f64],
    workspaces: &mut [Workspace],
    out: &mut [f64],
    reports: &mut [DecodeReport],
) -> Result<(), DecodeError> {
    use rayon::prelude::*;

    let (batch, vars) = validate_batch(
        decoder,
        observations,
        noise_variances,
        workspaces,
        out,
        reports,
    )?;
    if batch == 0 {
        return Ok(());
    }
    if vars == 0 {
        return noise_variances
            .par_iter()
            .zip(workspaces.par_iter_mut())
            .zip(reports.par_iter_mut())
            .try_for_each(|((&sigma_sq, ws), report)| -> Result<(), DecodeError> {
                *report = decoder.decode_into(&[], sigma_sq, ws, &mut [])?;
                Ok(())
            });
    }
    observations
        .par_chunks_exact(vars)
        .zip(noise_variances.par_iter())
        .zip(workspaces.par_iter_mut())
        .zip(out.par_chunks_exact_mut(vars))
        .zip(reports.par_iter_mut())
        .try_for_each(
            |((((obs, &sigma_sq), ws), dst), report)| -> Result<(), DecodeError> {
                *report = decoder.decode_into(obs, sigma_sq, ws, dst)?;
                Ok(())
            },
        )
}
