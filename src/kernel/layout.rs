//! Aligned, padded storage for resident messages.

#![allow(unsafe_code)]

use crate::DecodeError;
use alloc::alloc::{alloc, dealloc, handle_alloc_error};
use core::alloc::Layout;
use core::fmt;
use core::ops::{Deref, DerefMut};
use core::ptr::NonNull;
use core::slice;

/// A logical slice backed by a lane-aligned, lane-padded allocation.
///
/// Padding is initialized to `T::default()` and excluded from mutable logical
/// slice access, so kernels cannot accidentally make it non-neutral.
pub(crate) struct AlignedBuffer<T: Copy + Default + PartialEq> {
    pointer: NonNull<T>,
    logical_len: usize,
    padded_len: usize,
    layout: Layout,
    alignment: usize,
}

impl<T: Copy + Default + PartialEq> AlignedBuffer<T> {
    pub(crate) fn new(logical_len: usize, alignment: usize) -> Result<Self, DecodeError> {
        let element_size = core::mem::size_of::<T>();
        if element_size == 0 || !alignment.is_power_of_two() {
            return Err(DecodeError::GeometryOverflow {
                rows: logical_len,
                cols: element_size,
            });
        }
        let alignment = alignment.max(core::mem::align_of::<T>());
        let lane_elements = (alignment / element_size).max(1);
        let padded_len = logical_len
            .max(1)
            .checked_add(lane_elements - 1)
            .map(|length| length / lane_elements * lane_elements)
            .ok_or(DecodeError::GeometryOverflow {
                rows: logical_len,
                cols: element_size,
            })?;
        let size = padded_len
            .checked_mul(element_size)
            .ok_or(DecodeError::GeometryOverflow {
                rows: padded_len,
                cols: element_size,
            })?;
        let layout = Layout::from_size_align(size, alignment).map_err(|_| {
            DecodeError::GeometryOverflow {
                rows: padded_len,
                cols: element_size,
            }
        })?;

        // SAFETY: `layout` has non-zero size and valid power-of-two alignment.
        let allocation = unsafe { alloc(layout) };
        let pointer =
            NonNull::new(allocation.cast::<T>()).unwrap_or_else(|| handle_alloc_error(layout));
        for index in 0..padded_len {
            // SAFETY: the allocation contains `padded_len` properly aligned `T`
            // slots, each written exactly once before any slice is formed.
            unsafe { pointer.as_ptr().add(index).write(T::default()) };
        }

        Ok(Self {
            pointer,
            logical_len,
            padded_len,
            layout,
            alignment,
        })
    }

    #[cfg(feature = "internals")]
    #[inline]
    pub(crate) const fn alignment(&self) -> usize {
        self.alignment
    }

    #[cfg(feature = "internals")]
    #[inline]
    pub(crate) const fn padded_len(&self) -> usize {
        self.padded_len
    }

    #[cfg(feature = "internals")]
    #[inline]
    pub(crate) fn is_aligned(&self) -> bool {
        self.pointer.as_ptr().addr().is_multiple_of(self.alignment)
    }

    #[cfg(feature = "internals")]
    #[inline]
    pub(crate) fn padding_is_neutral(&self) -> bool {
        self.padded_slice()[self.logical_len..]
            .iter()
            .all(|value| *value == T::default())
    }

    #[inline]
    pub(crate) fn padded_slice(&self) -> &[T] {
        // SAFETY: every slot was initialized in `new`, and the allocation stays
        // live and immovable for `self`'s lifetime.
        unsafe { slice::from_raw_parts(self.pointer.as_ptr(), self.padded_len) }
    }

    #[inline]
    fn logical_slice(&self) -> &[T] {
        &self.padded_slice()[..self.logical_len]
    }

    #[inline]
    fn logical_slice_mut(&mut self) -> &mut [T] {
        // SAFETY: every slot is initialized and `&mut self` proves exclusive
        // access to the logical prefix.
        unsafe { slice::from_raw_parts_mut(self.pointer.as_ptr(), self.logical_len) }
    }
}

impl<T: Copy + Default + PartialEq> Deref for AlignedBuffer<T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.logical_slice()
    }
}

impl<T: Copy + Default + PartialEq> DerefMut for AlignedBuffer<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.logical_slice_mut()
    }
}

impl<T: Copy + Default + PartialEq + fmt::Debug> fmt::Debug for AlignedBuffer<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AlignedBuffer")
            .field("logical", &self.logical_slice())
            .field("padded_len", &self.padded_len)
            .field("alignment", &self.alignment)
            .finish_non_exhaustive()
    }
}

impl<T: Copy + Default + PartialEq> Drop for AlignedBuffer<T> {
    fn drop(&mut self) {
        // `T: Copy` cannot implement `Drop`; deallocating the original layout is
        // therefore sufficient.
        // SAFETY: `pointer` came from `alloc(self.layout)` and is deallocated
        // exactly once here.
        unsafe { dealloc(self.pointer.as_ptr().cast::<u8>(), self.layout) };
    }
}

// SAFETY: ownership is unique and access follows ordinary slice borrowing.
unsafe impl<T: Copy + Default + PartialEq + Send> Send for AlignedBuffer<T> {}
// SAFETY: shared access only exposes `&[T]`.
unsafe impl<T: Copy + Default + PartialEq + Sync> Sync for AlignedBuffer<T> {}
