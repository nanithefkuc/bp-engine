//! Standalone and shared check-node kernels for `GF(2^m)` belief propagation.

use super::workspace::{Algorithm, CheckScratch, ScratchKind, checked_geometry, field_order};
use crate::DecodeError;
use crate::error::map_metric_err;
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::marker::PhantomData;
use fgf::binary::BinaryField;
use fgf::{Elem, FieldElem};
use softmetric::ops;
use softmetric::qary::{QarySlab, QaryView, QaryViewMut};

pub(crate) type PermutationTables = (Box<[u32]>, Box<[u32]>);

/// Build flat `(edge, sym) -> (coeff * sym).to_index()` lookup tables generically over `F: BinaryField`.
///
/// When `with_inverse` is `true`, also builds `(edge, y) -> (coeff^-1 * y).to_index()`.
pub(crate) fn build_permutations<F: BinaryField>(
    coefficients: impl Iterator<Item = Elem<F>>,
    count: usize,
    order: usize,
    with_inverse: bool,
) -> Result<PermutationTables, DecodeError> {
    let output_len = checked_geometry(count, order)?;
    let mut permutations = Vec::new();
    permutations
        .try_reserve_exact(output_len)
        .map_err(|_| DecodeError::ReserveFailed {
            bytes: output_len.saturating_mul(core::mem::size_of::<u32>()),
        })?;
    let mut inv_permutations = Vec::new();
    if with_inverse {
        inv_permutations
            .try_reserve_exact(output_len)
            .map_err(|_| DecodeError::ReserveFailed {
                bytes: output_len.saturating_mul(core::mem::size_of::<u32>()),
            })?;
    }
    for (edge, coeff) in coefficients.enumerate() {
        if coeff.is_zero() {
            return Err(DecodeError::ZeroCoefficient { edge });
        }
        for sym in 0..order {
            let elem = Elem::<F>::from_index(sym as u128).expect("sym < F::ORDER");
            let product = coeff.mul(elem);
            permutations.push(product.to_index() as u32);
        }
        if with_inverse {
            let inv_coeff = coeff.inv();
            for sym in 0..order {
                let elem = Elem::<F>::from_index(sym as u128).expect("sym < F::ORDER");
                let product = inv_coeff.mul(elem);
                inv_permutations.push(product.to_index() as u32);
            }
        }
    }
    Ok((
        permutations.into_boxed_slice(),
        inv_permutations.into_boxed_slice(),
    ))
}

/// Prepared non-binary single parity-check equation `sum(h_i * x_i) = 0`.
///
/// Shares the exact same WHT / EMS check update core used inside [`Decoder`](super::Decoder)
/// without allocating per-check permutations inside full graph decoders.
#[derive(Debug, Clone)]
pub struct CheckPlan<F: BinaryField> {
    degree: usize,
    order: usize,
    algorithm: Algorithm,
    permutations: Box<[u32]>,
    inv_permutations: Box<[u32]>,
    _field: PhantomData<fn() -> F>,
}

impl<F: BinaryField> CheckPlan<F> {
    /// Prepare a check plan for non-zero edge `coefficients` and update `algorithm`.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::ZeroCoefficient`], [`DecodeError::RetainedCountOutOfRange`],
    /// [`DecodeError::Metric`] (`OrderTooLarge`), [`DecodeError::GeometryOverflow`],
    /// or [`DecodeError::ReserveFailed`].
    pub fn new(coefficients: &[Elem<F>], algorithm: Algorithm) -> Result<Self, DecodeError> {
        let order = field_order::<F>()?;
        validate_algorithm(algorithm, order)?;
        let with_inv = matches!(algorithm, Algorithm::ExtendedMinSum { .. });
        let (permutations, inv_permutations) = build_permutations::<F>(
            coefficients.iter().copied(),
            coefficients.len(),
            order,
            with_inv,
        )?;
        Ok(Self {
            degree: coefficients.len(),
            order,
            algorithm,
            permutations,
            inv_permutations,
            _field: PhantomData,
        })
    }

    /// Number of incident check edges.
    #[inline]
    #[must_use]
    pub const fn degree(&self) -> usize {
        self.degree
    }

    /// Field order `q`.
    #[inline]
    #[must_use]
    pub const fn order(&self) -> usize {
        self.order
    }

    /// Configured update algorithm.
    #[inline]
    #[must_use]
    pub const fn algorithm(&self) -> Algorithm {
        self.algorithm
    }

    /// Compute extrinsic outgoing messages into `outgoing` using caller `scratch`.
    ///
    /// Handles `degree == 0` and `degree == 1` explicitly without transforms and
    /// preserves valid normalized rows in `outgoing` even if validation fails.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::LengthMismatch`], [`DecodeError::IncompatibleWorkspace`],
    /// [`DecodeError::AlgorithmMismatch`], [`DecodeError::EmptySupport`],
    /// [`DecodeError::NumericalFailure`], or [`DecodeError::Metric`].
    pub fn update_into(
        &self,
        incoming: QaryView<'_, F>,
        mut outgoing: QaryViewMut<'_, F>,
        scratch: &mut CheckScratch,
    ) -> Result<(), DecodeError> {
        if incoming.rows() != self.degree {
            return Err(DecodeError::LengthMismatch {
                got: incoming.rows(),
                expected: self.degree,
            });
        }
        if outgoing.rows() != self.degree {
            return Err(DecodeError::LengthMismatch {
                got: outgoing.rows(),
                expected: self.degree,
            });
        }
        if scratch.order != self.order || scratch.max_degree < self.degree {
            return Err(DecodeError::IncompatibleWorkspace {
                expected_variables: self.degree,
                expected_edges: self.order,
                got_variables: scratch.max_degree,
                got_edges: scratch.order,
            });
        }
        match (self.algorithm, &scratch.kind) {
            (Algorithm::SumProduct, ScratchKind::Wht { .. })
            | (Algorithm::ExtendedMinSum { .. }, ScratchKind::Ems { .. }) => {}
            _ => return Err(DecodeError::AlgorithmMismatch),
        }

        if self.degree == 0 {
            return Ok(());
        }
        if self.degree == 1 {
            outgoing.set_row_certain(0, Elem::<F>::ZERO);
            return Ok(());
        }

        update_check_with_sink(
            incoming.as_slice(),
            &self.permutations,
            &self.inv_permutations,
            CheckShape {
                degree: self.degree,
                order: self.order,
                algorithm: self.algorithm,
                zero_index: usize::try_from(Elem::<F>::ZERO.to_index())
                    .expect("ZERO index fits usize"),
            },
            scratch,
            |target, row| {
                outgoing.set_row_log_likelihoods(target, row)?;
                Ok(())
            },
        )
    }
}

/// Allocating convenience wrapper for one exact q-ary sum-product check update.
///
/// # Errors
///
/// Returns the same structural or numerical errors as [`CheckPlan::update_into`].
pub fn sum_product_check<F: BinaryField>(
    incoming: QaryView<'_, F>,
    coefficients: &[Elem<F>],
) -> Result<QarySlab<F>, DecodeError> {
    let plan = CheckPlan::<F>::new(coefficients, Algorithm::SumProduct)?;
    let mut scratch = CheckScratch::for_sum_product::<F>(coefficients.len())?;
    let mut out = QarySlab::<F>::uniform(coefficients.len())?;
    plan.update_into(incoming, out.as_view_mut(), &mut scratch)?;
    Ok(out)
}

/// Allocating convenience wrapper for one Extended Min-Sum check update.
///
/// # Errors
///
/// Returns [`DecodeError::RetainedCountOutOfRange`] unless `1 <= retained <= q`,
/// or the structural/numerical errors of [`CheckPlan::update_into`].
pub fn extended_min_sum_check<F: BinaryField>(
    incoming: QaryView<'_, F>,
    coefficients: &[Elem<F>],
    retained: usize,
) -> Result<QarySlab<F>, DecodeError> {
    let plan = CheckPlan::<F>::new(coefficients, Algorithm::ExtendedMinSum { retained })?;
    let mut scratch = CheckScratch::for_extended_min_sum::<F>(coefficients.len())?;
    let mut out = QarySlab::<F>::uniform(coefficients.len())?;
    plan.update_into(incoming, out.as_view_mut(), &mut scratch)?;
    Ok(out)
}

#[derive(Clone, Copy)]
pub(crate) struct CheckShape {
    pub(crate) degree: usize,
    pub(crate) order: usize,
    pub(crate) algorithm: Algorithm,
    pub(crate) zero_index: usize,
}

pub(crate) fn validate_algorithm(algorithm: Algorithm, order: usize) -> Result<(), DecodeError> {
    if let Algorithm::ExtendedMinSum { retained } = algorithm
        && (retained == 0 || retained > order)
    {
        return Err(DecodeError::RetainedCountOutOfRange { retained, order });
    }
    Ok(())
}

pub(crate) fn update_check_with_sink<F>(
    incoming: &[f32],
    permutations: &[u32],
    inv_permutations: &[u32],
    shape: CheckShape,
    scratch: &mut CheckScratch,
    mut emit_row: F,
) -> Result<(), DecodeError>
where
    F: FnMut(usize, &[f32]) -> Result<(), DecodeError>,
{
    debug_assert_eq!(incoming.len(), shape.degree * shape.order);
    debug_assert_eq!(permutations.len(), shape.degree * shape.order);

    match shape.algorithm {
        Algorithm::SumProduct => {
            wht_update_core(incoming, permutations, shape, scratch, &mut emit_row)
        }
        Algorithm::ExtendedMinSum { retained } => ems_update_core(
            incoming,
            permutations,
            inv_permutations,
            shape,
            retained,
            scratch,
            &mut emit_row,
        ),
    }
}

fn wht_update_core<F>(
    incoming: &[f32],
    permutations: &[u32],
    shape: CheckShape,
    scratch: &mut CheckScratch,
    emit_row: &mut F,
) -> Result<(), DecodeError>
where
    F: FnMut(usize, &[f32]) -> Result<(), DecodeError>,
{
    let CheckShape {
        degree,
        order,
        zero_index,
        ..
    } = shape;
    let ScratchKind::Wht {
        transformed,
        product,
        zero_count,
        state,
        row_buf,
    } = &mut scratch.kind
    else {
        return Err(DecodeError::AlgorithmMismatch);
    };

    if degree == 0 {
        return Ok(());
    }
    if degree == 1 {
        row_buf[..order].fill(f32::NEG_INFINITY);
        row_buf[zero_index] = 0.0;
        return emit_row(0, &row_buf[..order]);
    }

    for edge in 0..degree {
        let range = edge * order..(edge + 1) * order;
        ops::log_to_probabilities(&incoming[range.clone()], &mut row_buf[..order])
            .map_err(|err| map_metric_err(err, edge))?;
        let t_slice = &mut transformed[range.clone()];
        let p_slice = &permutations[range];
        for sym in 0..order {
            t_slice[p_slice[sym] as usize] = row_buf[sym];
        }
        ops::hadamard_in_place(t_slice);
    }

    for frequency in 0..order {
        let mut prod = 1.0f32;
        let mut zeros = 0u32;
        for edge in 0..degree {
            let value = transformed[edge * order + frequency];
            if value == 0.0 {
                zeros += 1;
            } else {
                prod *= value;
            }
        }
        product[frequency] = prod;
        zero_count[frequency] = zeros;
    }

    for target in 0..degree {
        for frequency in 0..order {
            let own = transformed[target * order + frequency];
            let zeros = zero_count[frequency];
            state[frequency] = match (zeros, own == 0.0) {
                (0, false) => product[frequency] / own,
                (1, true) => product[frequency],
                _ => 0.0,
            };
        }
        ops::inverse_hadamard_in_place(&mut state[..order]);
        let p_slice = &permutations[target * order..(target + 1) * order];
        for sym in 0..order {
            let val = state[p_slice[sym] as usize];
            row_buf[sym] = if val.is_finite() && val < 0.0 {
                0.0
            } else {
                val
            };
        }
        ops::probabilities_to_log(&row_buf[..order], &mut state[..order])
            .map_err(|err| map_metric_err(err, target))?;
        emit_row(target, &state[..order])?;
    }
    Ok(())
}

#[inline]
fn cand_is_better(score_a: f32, sym_a: u32, score_b: f32, sym_b: u32) -> bool {
    match score_a.total_cmp(&score_b) {
        Ordering::Greater => true,
        Ordering::Equal => sym_a < sym_b,
        Ordering::Less => false,
    }
}

#[inline]
fn heap_sift_up(heap: &mut [(f32, u32, usize)], mut idx: usize) {
    let item = heap[idx];
    while idx > 0 {
        let parent = (idx - 1) >> 1;
        let p = heap[parent];
        if !cand_is_better(item.0, item.1, p.0, p.1) {
            break;
        }
        heap[idx] = p;
        idx = parent;
    }
    heap[idx] = item;
}

#[inline]
fn heap_sift_down(heap: &mut [(f32, u32, usize)], len: usize, mut idx: usize) {
    let item = heap[idx];
    loop {
        let left = (idx << 1) + 1;
        if left >= len {
            break;
        }
        let right = left + 1;
        let best_child = if right < len
            && cand_is_better(heap[right].0, heap[right].1, heap[left].0, heap[left].1)
        {
            right
        } else {
            left
        };
        let bc = heap[best_child];
        if !cand_is_better(bc.0, bc.1, item.0, item.1) {
            break;
        }
        heap[idx] = bc;
        idx = best_child;
    }
    heap[idx] = item;
}

struct BubbleScratch<'a> {
    seen_epoch: &'a mut [u32],
    epoch: &'a mut u32,
    next_j: &'a mut [usize],
    cand_score: &'a mut [f32],
    cand_sym: &'a mut [u32],
    heap: &'a mut [(f32, u32, usize)],
}

/// Exact top-`retained` Bubble-Check XOR convolution of two sorted descending
/// sparse candidate lists `(sym, score)`.
///
/// Guarantees identical output to evaluating all `a.len() * b.len()` pairs,
/// keeping the maximum score per XOR symbol, and taking the top `retained`
/// entries in descending score order (ties broken by lower symbol index).
fn bubble_merge_xor(
    a_in: &[(u32, f32)],
    b_in: &[(u32, f32)],
    retained: usize,
    bs: &mut BubbleScratch<'_>,
    out: &mut [(u32, f32)],
) -> usize {
    if a_in.is_empty() || b_in.is_empty() || retained == 0 {
        return 0;
    }
    let (a, b) = if a_in.len() <= b_in.len() {
        (a_in, b_in)
    } else {
        (b_in, a_in)
    };
    let na = a.len();
    let nb = b.len();

    if na == 1 {
        let (sym_a, score_a) = a[0];
        let limit = nb.min(retained);
        let mut out_len = 0usize;
        for &(sym_b, score_b) in &b[..limit] {
            let s = score_a + score_b;
            if s == f32::NEG_INFINITY {
                break;
            }
            out[out_len] = (sym_a ^ sym_b, if s == 0.0 { 0.0 } else { s });
            out_len += 1;
        }
        return out_len;
    }

    *bs.epoch = bs.epoch.wrapping_add(1);
    if *bs.epoch == 0 {
        bs.seen_epoch.fill(0);
        *bs.epoch = 1;
    }
    let cur_epoch = *bs.epoch;
    let mut out_len = 0usize;

    if na <= 32 {
        let b0 = b[0];
        for i in 0..na {
            bs.next_j[i] = 0;
            let s = a[i].1 + b0.1;
            bs.cand_score[i] = s;
            bs.cand_sym[i] = a[i].0 ^ b0.0;
        }
        loop {
            let mut best_i = usize::MAX;
            let mut best_score = f32::NEG_INFINITY;
            let mut best_sym = u32::MAX;
            for i in 0..na {
                let s = bs.cand_score[i];
                if s == f32::NEG_INFINITY {
                    continue;
                }
                let sym = bs.cand_sym[i];
                if best_i == usize::MAX || cand_is_better(s, sym, best_score, best_sym) {
                    best_i = i;
                    best_score = s;
                    best_sym = sym;
                }
            }
            if best_i == usize::MAX {
                break;
            }
            if bs.seen_epoch[best_sym as usize] != cur_epoch {
                bs.seen_epoch[best_sym as usize] = cur_epoch;
                out[out_len] = (best_sym, if best_score == 0.0 { 0.0 } else { best_score });
                out_len += 1;
                if out_len == retained {
                    break;
                }
            }
            let nj = bs.next_j[best_i] + 1;
            bs.next_j[best_i] = nj;
            if nj < nb {
                let s = a[best_i].1 + b[nj].1;
                bs.cand_score[best_i] = s;
                bs.cand_sym[best_i] = a[best_i].0 ^ b[nj].0;
            } else {
                bs.cand_score[best_i] = f32::NEG_INFINITY;
            }
        }
        return out_len;
    }

    let mut heap_len = 0usize;
    let b0 = b[0];
    for (i, &(sym_a, score_a)) in a.iter().enumerate() {
        bs.next_j[i] = 0;
        let s = score_a + b0.1;
        if s != f32::NEG_INFINITY {
            bs.heap[heap_len] = (s, sym_a ^ b0.0, i);
            heap_sift_up(&mut bs.heap[..=heap_len], heap_len);
            heap_len += 1;
        }
    }
    while heap_len > 0 {
        let (best_score, best_sym, best_i) = bs.heap[0];
        if bs.seen_epoch[best_sym as usize] != cur_epoch {
            bs.seen_epoch[best_sym as usize] = cur_epoch;
            out[out_len] = (best_sym, if best_score == 0.0 { 0.0 } else { best_score });
            out_len += 1;
            if out_len == retained {
                break;
            }
        }
        let nj = bs.next_j[best_i] + 1;
        bs.next_j[best_i] = nj;
        if nj < nb {
            let s = a[best_i].1 + b[nj].1;
            if s != f32::NEG_INFINITY {
                bs.heap[0] = (s, a[best_i].0 ^ b[nj].0, best_i);
                heap_sift_down(bs.heap, heap_len, 0);
                continue;
            }
        }
        heap_len -= 1;
        if heap_len > 0 {
            bs.heap[0] = bs.heap[heap_len];
            heap_sift_down(bs.heap, heap_len, 0);
        }
    }
    out_len
}

fn ems_emit_row<F>(
    target: usize,
    list: &[(u32, f32)],
    inv_perm: &[u32],
    order: usize,
    row_buf: &mut [f32],
    emit_row: &mut F,
) -> Result<(), DecodeError>
where
    F: FnMut(usize, &[f32]) -> Result<(), DecodeError>,
{
    if list.is_empty() {
        return Err(DecodeError::EmptySupport { variable: target });
    }
    let max_score = list[0].1;
    if !max_score.is_finite() {
        return Err(DecodeError::EmptySupport { variable: target });
    }
    let dst = &mut row_buf[..order];
    dst.fill(f32::NEG_INFINITY);
    for &(sym, score) in list {
        let norm = score - max_score;
        dst[inv_perm[sym as usize] as usize] = if norm == 0.0 { 0.0 } else { norm };
    }
    emit_row(target, dst)
}

fn ems_update_core<F>(
    incoming: &[f32],
    permutations: &[u32],
    inv_permutations: &[u32],
    shape: CheckShape,
    retained: usize,
    scratch: &mut CheckScratch,
    emit_row: &mut F,
) -> Result<(), DecodeError>
where
    F: FnMut(usize, &[f32]) -> Result<(), DecodeError>,
{
    let CheckShape {
        degree,
        order,
        zero_index,
        ..
    } = shape;
    let ScratchKind::Ems {
        sparse_in,
        sparse_in_len,
        prefix,
        prefix_len,
        suffix,
        suffix_len,
        merged,
        selected,
        sort_scratch,
        seen_epoch,
        epoch,
        next_j,
        cand_score,
        cand_sym,
        heap,
        row_buf,
    } = &mut scratch.kind
    else {
        return Err(DecodeError::AlgorithmMismatch);
    };

    if degree == 0 {
        return Ok(());
    }
    if degree == 1 {
        row_buf[..order].fill(f32::NEG_INFINITY);
        row_buf[zero_index] = 0.0;
        return emit_row(0, &row_buf[..order]);
    }

    // Validate all incoming entries before emitting any outgoing row.
    for edge in 0..degree {
        let row = &incoming[edge * order..(edge + 1) * order];
        if row.iter().any(|v| v.is_nan() || *v == f32::INFINITY) {
            return Err(DecodeError::NumericalFailure { variable: edge });
        }
        if row.iter().all(|&v| v == f32::NEG_INFINITY) {
            return Err(DecodeError::EmptySupport { variable: edge });
        }
    }

    for edge in 0..degree {
        let row_range = edge * order..(edge + 1) * order;
        let in_row = &incoming[row_range.clone()];
        let count = ops::select_top_indices(
            in_row,
            retained,
            &mut selected[..retained],
            &mut sort_scratch[..order],
        );
        let perm_row = &permutations[row_range.clone()];
        let dst = &mut sparse_in[row_range];
        for (slot, &sym) in dst[..count].iter_mut().zip(&selected[..count]) {
            let val = in_row[sym];
            *slot = (perm_row[sym], if val == 0.0 { 0.0 } else { val });
        }
        sparse_in_len[edge] = count;
    }

    if degree == 2 {
        let len1 = sparse_in_len[1];
        ems_emit_row(
            0,
            &sparse_in[order..order + len1],
            &inv_permutations[0..order],
            order,
            row_buf,
            emit_row,
        )?;
        let len0 = sparse_in_len[0];
        return ems_emit_row(
            1,
            &sparse_in[0..len0],
            &inv_permutations[order..2 * order],
            order,
            row_buf,
            emit_row,
        );
    }

    let mut bs = BubbleScratch {
        seen_epoch,
        epoch,
        next_j,
        cand_score,
        cand_sym,
        heap,
    };

    // Forward prefix lists: prefix[j] = sparse_in[0] (+) ... (+) sparse_in[j].
    let l0 = sparse_in_len[0];
    prefix[0..l0].copy_from_slice(&sparse_in[0..l0]);
    prefix_len[0] = l0;
    for j in 1..(degree - 1) {
        let prev_off = (j - 1) * order;
        let prev_len = prefix_len[j - 1];
        let cur_off = j * order;
        let cur_len = sparse_in_len[j];
        let (left, right) = prefix.split_at_mut(j * order);
        let new_len = bubble_merge_xor(
            &left[prev_off..prev_off + prev_len],
            &sparse_in[cur_off..cur_off + cur_len],
            retained,
            &mut bs,
            &mut right[0..order],
        );
        prefix_len[j] = new_len;
    }

    // Backward suffix lists: suffix[j] = sparse_in[j + 1] (+) ... (+) sparse_in[degree - 1].
    let last_src_off = (degree - 1) * order;
    let last_src_len = sparse_in_len[degree - 1];
    let last_dst_idx = degree - 2;
    let last_dst_off = last_dst_idx * order;
    suffix[last_dst_off..last_dst_off + last_src_len]
        .copy_from_slice(&sparse_in[last_src_off..last_src_off + last_src_len]);
    suffix_len[last_dst_idx] = last_src_len;
    for j in (1..(degree - 1)).rev() {
        let next_len = suffix_len[j];
        let cur_off = j * order;
        let cur_len = sparse_in_len[j];
        let (left, right) = suffix.split_at_mut(j * order);
        let new_len = bubble_merge_xor(
            &sparse_in[cur_off..cur_off + cur_len],
            &right[0..next_len],
            retained,
            &mut bs,
            &mut left[(j - 1) * order..j * order],
        );
        suffix_len[j - 1] = new_len;
    }

    // Emit extrinsic messages for each edge target using 1 merge for interior edges.
    for target in 0..degree {
        let inv_perm = &inv_permutations[target * order..(target + 1) * order];
        if target == 0 {
            let len = suffix_len[0];
            ems_emit_row(0, &suffix[0..len], inv_perm, order, row_buf, emit_row)?;
        } else if target == degree - 1 {
            let off = (degree - 2) * order;
            let len = prefix_len[degree - 2];
            ems_emit_row(
                target,
                &prefix[off..off + len],
                inv_perm,
                order,
                row_buf,
                emit_row,
            )?;
        } else {
            let p_off = (target - 1) * order;
            let p_len = prefix_len[target - 1];
            let s_off = target * order;
            let s_len = suffix_len[target];
            let len = bubble_merge_xor(
                &prefix[p_off..p_off + p_len],
                &suffix[s_off..s_off + s_len],
                retained,
                &mut bs,
                &mut merged[..order],
            );
            ems_emit_row(target, &merged[..len], inv_perm, order, row_buf, emit_row)?;
        }
    }
    Ok(())
}
