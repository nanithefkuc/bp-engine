//! Length-`q` log-reliability messages.

use crate::DecodeError;
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::marker::PhantomData;
use fgf::{Field, FieldKernels};

/// One GF(2^m) symbol's normalized log-likelihood vector.
///
/// Entry `i` describes the field element whose stable little-endian encoding is
/// `i`. The largest finite entry is normalized to zero; negative infinity marks
/// an impossible symbol.
#[derive(Debug, Clone, PartialEq)]
pub struct QaryMessage<F: FieldKernels> {
    values: Box<[f32]>,
    field: PhantomData<F>,
}

impl<F: FieldKernels> QaryMessage<F> {
    /// Construct a message from log likelihoods in field-element order.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::MessageLenMismatch`] when `values` is not exactly
    /// `q` entries long, or [`DecodeError::InvalidReliability`] for NaN,
    /// positive infinity, or a vector with no possible symbol.
    pub fn from_log_likelihoods(values: &[f32]) -> Result<Self, DecodeError> {
        let order = field_order::<F>()?;
        if values.len() != order {
            return Err(DecodeError::MessageLenMismatch {
                got: values.len(),
                expected: order,
            });
        }
        let mut values = values.to_vec();
        normalize_log(&mut values)?;
        Ok(Self {
            values: values.into_boxed_slice(),
            field: PhantomData,
        })
    }

    /// Construct a message from non-negative symbol probabilities.
    ///
    /// The probabilities need not sum to one. Zero marks an impossible symbol.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`QaryMessage::from_log_likelihoods`], and
    /// rejects negative or non-finite probabilities.
    pub fn from_probabilities(probabilities: &[f32]) -> Result<Self, DecodeError> {
        let order = field_order::<F>()?;
        if probabilities.len() != order {
            return Err(DecodeError::MessageLenMismatch {
                got: probabilities.len(),
                expected: order,
            });
        }
        let mut values = Vec::with_capacity(order);
        for (index, &probability) in probabilities.iter().enumerate() {
            if !probability.is_finite() || probability < 0.0 {
                return Err(DecodeError::InvalidReliability { index });
            }
            values.push(if probability == 0.0 {
                f32::NEG_INFINITY
            } else {
                probability.ln()
            });
        }
        normalize_log(&mut values)?;
        Ok(Self {
            values: values.into_boxed_slice(),
            field: PhantomData,
        })
    }

    /// A message assigning equal reliability to every symbol.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::GeometryOverflow`] when the field order does not
    /// fit this platform's address space.
    pub fn uniform() -> Result<Self, DecodeError> {
        let order = field_order::<F>()?;
        Ok(Self {
            values: alloc::vec![0.0; order].into_boxed_slice(),
            field: PhantomData,
        })
    }

    /// A certain message assigning all probability to `symbol`.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::GeometryOverflow`] when the field order or symbol
    /// index does not fit this platform's address space.
    pub fn certain(symbol: F::Elem) -> Result<Self, DecodeError> {
        let order = field_order::<F>()?;
        let index = element_index::<F>(symbol)?;
        let mut values = alloc::vec![f32::NEG_INFINITY; order];
        values[index] = 0.0;
        Ok(Self {
            values: values.into_boxed_slice(),
            field: PhantomData,
        })
    }

    /// Normalized log likelihoods in stable field-element order.
    #[inline]
    #[must_use]
    pub fn log_likelihoods(&self) -> &[f32] {
        &self.values
    }

    /// Number of symbols represented by this message.
    #[inline]
    #[must_use]
    pub fn order(&self) -> usize {
        self.values.len()
    }

    /// Most likely field element, breaking ties by stable element order.
    #[must_use]
    pub fn hard_decision(&self) -> F::Elem {
        let index = argmax(&self.values);
        element_from_index::<F>(index)
    }
}

pub(crate) fn field_order<F: Field>() -> Result<usize, DecodeError> {
    usize::try_from(F::ORDER).map_err(|_| DecodeError::GeometryOverflow {
        rows: usize::MAX,
        cols: F::BYTES,
    })
}

pub(crate) fn element_index<F: Field>(element: F::Elem) -> Result<usize, DecodeError> {
    let mut bytes = [0u8; size_of::<u64>()];
    F::write(&mut bytes[..F::BYTES], element);
    usize::try_from(u64::from_le_bytes(bytes)).map_err(|_| DecodeError::GeometryOverflow {
        rows: usize::MAX,
        cols: F::BYTES,
    })
}

pub(crate) fn element_from_index<F: Field>(index: usize) -> F::Elem {
    let bytes = u64::try_from(index)
        .expect("field order fits usize")
        .to_le_bytes();
    F::read(&bytes[..F::BYTES])
}

pub(crate) fn argmax(values: &[f32]) -> usize {
    let mut best = 0usize;
    for index in 1..values.len() {
        if values[index] > values[best] {
            best = index;
        }
    }
    best
}

pub(crate) fn normalize_log(values: &mut [f32]) -> Result<(), DecodeError> {
    let mut maximum = f32::NEG_INFINITY;
    for (index, &value) in values.iter().enumerate() {
        if value.is_nan() || value == f32::INFINITY {
            return Err(DecodeError::InvalidReliability { index });
        }
        maximum = maximum.max(value);
    }
    if maximum == f32::NEG_INFINITY {
        return Err(DecodeError::InvalidReliability { index: 0 });
    }
    for value in values {
        *value -= maximum;
    }
    Ok(())
}
