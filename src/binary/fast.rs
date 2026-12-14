//! Specialized finite-domain binary BP fast paths (`#![forbid(unsafe_code)]`).

use super::check::{SingleParityAlgorithm, spa_f32_check};
use super::workspace::Workspace;
use crate::{DecodeReport, Schedule};
use core::any::Any;
use core::num::NonZeroU32;
use fgraph::topology::TannerGraph;
use softmetric::llr::Llr;
use softmetric::ops;

const SIMD_CHECK_THRESHOLD: usize = 32;
const NEG_F32_THRESHOLD: f64 = -f64::from_bits(0x3690_0000_0000_0000);

struct DecodePlan {
    schedule: Schedule,
    max_iterations: u32,
    early_termination: bool,
    syndrome_cadence: NonZeroU32,
}

impl DecodePlan {
    #[inline]
    fn window_span(&self, check_count: u32) -> u32 {
        match self.schedule {
            Schedule::Layered => check_count.max(1),
            Schedule::LayeredWindow { span } => u32::try_from(span).unwrap_or(u32::MAX).max(1),
            Schedule::Flooding | Schedule::Shuffled => 0,
        }
    }
}

trait IntFast: Llr {
    const MAX_I32: i32;
    const MAX_U32: u32;
    fn to_i32(self) -> i32;
    fn clamp_i32(value: i32) -> Self;
    fn from_mag_sign(mag: i32, negative: bool) -> Self;
}

impl IntFast for i8 {
    const MAX_I32: i32 = 63;
    const MAX_U32: u32 = 63;

    #[inline]
    fn to_i32(self) -> i32 {
        i32::from(self)
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn clamp_i32(value: i32) -> Self {
        value.clamp(-63, 63) as i8
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn from_mag_sign(mag: i32, negative: bool) -> Self {
        (if negative { -mag } else { mag }) as i8
    }
}

impl IntFast for i16 {
    const MAX_I32: i32 = 16_383;
    const MAX_U32: u32 = 16_383;

    #[inline]
    fn to_i32(self) -> i32 {
        i32::from(self)
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn clamp_i32(value: i32) -> Self {
        value.clamp(-16_383, 16_383) as i16
    }

    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn from_mag_sign(mag: i32, negative: bool) -> Self {
        (if negative { -mag } else { mag }) as i16
    }
}

#[inline]
fn apply_sc_i32<L: IntFast>(enabled: bool, previous: L, next: L) -> L {
    let zero = L::default();
    if enabled && previous != zero && next != zero && previous.is_negative() != next.is_negative() {
        zero
    } else {
        next
    }
}

#[inline]
fn apply_sc_f32(enabled: bool, previous: f32, next: f32) -> f32 {
    if enabled && previous != 0.0 && next != 0.0 && previous.is_negative() != next.is_negative() {
        0.0
    } else {
        next
    }
}

#[inline]
fn adjusted_int_mag<L: IntFast>(source: u32, normalization: f32, offset: f32) -> i32 {
    if normalization == 1.0 && offset <= f32::from(u16::MAX) && f32::from(offset as u16) == offset {
        source.saturating_sub(offset as u32).min(L::MAX_U32) as i32
    } else {
        #[allow(clippy::cast_possible_truncation)]
        let scaled = ((f64::from(source) - f64::from(offset)).max(0.0) * f64::from(normalization))
            .min(f64::from(L::MAX_I32));
        L::from_f32(scaled as f32).to_i32()
    }
}

#[inline]
fn min_sum_params(rule: SingleParityAlgorithm) -> Option<(f32, f32, bool)> {
    match rule {
        SingleParityAlgorithm::MinSum => Some((1.0, 0.0, false)),
        SingleParityAlgorithm::NormalizedMinSum { alpha } => Some((alpha, 0.0, false)),
        SingleParityAlgorithm::OffsetMinSum { beta } => Some((1.0, beta, false)),
        SingleParityAlgorithm::SelfCorrectedMinSum { beta } => Some((1.0, beta, true)),
        SingleParityAlgorithm::SumProduct { .. } => None,
    }
}

#[inline]
fn run_min_sum_or_sp<L: Llr>(inbox: &mut [L], rule: SingleParityAlgorithm, sp_scratch: &mut [f64]) {
    match rule {
        SingleParityAlgorithm::SumProduct { scale } => {
            ops::sum_product_extrinsic_scaled_with_scratch(inbox, scale, sp_scratch);
        }
        SingleParityAlgorithm::MinSum => ops::min_sum_extrinsic(inbox, 1.0, 0.0),
        SingleParityAlgorithm::NormalizedMinSum { alpha } => {
            ops::min_sum_extrinsic(inbox, alpha, 0.0);
        }
        SingleParityAlgorithm::OffsetMinSum { beta }
        | SingleParityAlgorithm::SelfCorrectedMinSum { beta } => {
            ops::min_sum_extrinsic(inbox, 1.0, beta);
        }
    }
}

fn init_variable_messages<L: Llr>(
    graph: &TannerGraph,
    channel_cache: &[L],
    variable_message: &mut [L],
) {
    for check in 0..graph.check_count() {
        let range = graph.check_edge_range(check).expect("validated check");
        let neighbors = graph.check_neighbors(check).expect("validated check");
        for (&var, slot) in neighbors.iter().zip(&mut variable_message[range]) {
            *slot = channel_cache[var as usize];
        }
    }
}

fn is_codeword_i32(graph: &TannerGraph, fast_i32: &[i32]) -> bool {
    for check in 0..graph.check_count() {
        let neighbors = graph.check_neighbors(check).expect("validated check");
        let mut parity = 0u8;
        for &var in neighbors {
            parity ^= u8::from(fast_i32[var as usize] < 0);
        }
        if parity != 0 {
            return false;
        }
    }
    true
}

fn count_satisfied_i32(graph: &TannerGraph, fast_i32: &[i32]) -> u32 {
    let mut satisfied = 0u32;
    for check in 0..graph.check_count() {
        let neighbors = graph.check_neighbors(check).expect("validated check");
        let mut parity = 0u8;
        for &var in neighbors {
            parity ^= u8::from(fast_i32[var as usize] < 0);
        }
        if parity == 0 {
            satisfied += 1;
        }
    }
    satisfied
}

fn is_codeword_f64(graph: &TannerGraph, fast_f64: &[f64]) -> bool {
    for check in 0..graph.check_count() {
        let neighbors = graph.check_neighbors(check).expect("validated check");
        let mut parity = 0u8;
        for &var in neighbors {
            parity ^= u8::from(fast_f64[var as usize] < NEG_F32_THRESHOLD);
        }
        if parity != 0 {
            return false;
        }
    }
    true
}

fn count_satisfied_f64(graph: &TannerGraph, fast_f64: &[f64]) -> u32 {
    let mut satisfied = 0u32;
    for check in 0..graph.check_count() {
        let neighbors = graph.check_neighbors(check).expect("validated check");
        let mut parity = 0u8;
        for &var in neighbors {
            parity ^= u8::from(fast_f64[var as usize] < NEG_F32_THRESHOLD);
        }
        if parity == 0 {
            satisfied += 1;
        }
    }
    satisfied
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_finite<L: Llr>(
    graph: &TannerGraph,
    rule: SingleParityAlgorithm,
    schedule: Schedule,
    max_iterations: u32,
    early_termination: bool,
    syndrome_cadence: NonZeroU32,
    workspace: &mut Workspace<L>,
    out: &mut [u8],
) -> Option<DecodeReport> {
    let plan = DecodePlan {
        schedule,
        max_iterations,
        early_termination,
        syndrome_cadence,
    };
    let ws_any: &mut dyn Any = workspace;
    if let Some(ws_i8) = ws_any.downcast_mut::<Workspace<i8>>() {
        return Some(decode_int(graph, rule, &plan, ws_i8, out));
    }
    if let Some(ws_i16) = ws_any.downcast_mut::<Workspace<i16>>() {
        return Some(decode_int(graph, rule, &plan, ws_i16, out));
    }
    if let Some(ws_f32) = ws_any.downcast_mut::<Workspace<f32>>() {
        return Some(decode_f32(graph, rule, &plan, ws_f32, out));
    }
    None
}

fn decode_int<L: IntFast>(
    graph: &TannerGraph,
    rule: SingleParityAlgorithm,
    plan: &DecodePlan,
    ws: &mut Workspace<L>,
    out: &mut [u8],
) -> DecodeReport {
    ws.check_message.fill(L::default());
    for (dst, &ch) in ws.fast_i32.iter_mut().zip(ws.channel_cache.iter()) {
        *dst = ch.to_i32();
    }
    let self_corrected = matches!(rule, SingleParityAlgorithm::SelfCorrectedMinSum { .. });
    if matches!(plan.schedule, Schedule::Flooding) || self_corrected || cfg!(feature = "internals")
    {
        init_variable_messages(graph, &ws.channel_cache, &mut ws.variable_message);
    }

    let check_count = graph.check_count();
    let mut converged = plan.early_termination && is_codeword_i32(graph, &ws.fast_i32);
    let mut iterations = 0u32;

    if !converged {
        let span = plan.window_span(check_count);
        for iteration in 1..=plan.max_iterations {
            match plan.schedule {
                Schedule::Flooding => flooding_int(graph, rule, ws),
                Schedule::Layered | Schedule::LayeredWindow { .. } => {
                    layered_int(graph, rule, span, ws);
                }
                Schedule::Shuffled => unreachable!(),
            }
            iterations = iteration;
            if plan.early_termination
                && iteration.is_multiple_of(plan.syndrome_cadence.get())
                && is_codeword_i32(graph, &ws.fast_i32)
            {
                converged = true;
                break;
            }
        }
    }

    let satisfied = if converged {
        check_count
    } else {
        let count = count_satisfied_i32(graph, &ws.fast_i32);
        converged = count == check_count;
        count
    };

    for (((&acc, post_slot), hard_slot), out_slot) in ws
        .fast_i32
        .iter()
        .zip(ws.aposteriori.iter_mut())
        .zip(ws.hard.iter_mut())
        .zip(out.iter_mut())
    {
        let post = L::clamp_i32(acc);
        let bit = u8::from(post.is_negative());
        *post_slot = post;
        *hard_slot = bit;
        *out_slot = bit;
    }
    ws.has_output = true;

    DecodeReport {
        iterations,
        satisfied_checks: satisfied,
        converged,
    }
}

fn flooding_int<L: IntFast>(
    graph: &TannerGraph,
    rule: SingleParityAlgorithm,
    ws: &mut Workspace<L>,
) {
    let ms = min_sum_params(rule);
    let self_corrected = matches!(rule, SingleParityAlgorithm::SelfCorrectedMinSum { .. });

    for check in 0..graph.check_count() {
        let range = graph.check_edge_range(check).expect("validated check");
        let deg = range.len();
        let dst = &mut ws.check_message[range.clone()];
        dst.copy_from_slice(&ws.variable_message[range]);
        if let Some((norm, offset, _)) = ms
            && deg < SIMD_CHECK_THRESHOLD
        {
            scalar_int_min_sum(dst, norm, offset);
        } else {
            run_min_sum_or_sp(dst, rule, &mut ws.sp_scratch);
        }
    }

    for (var_idx, &ch) in ws.channel_cache.iter().enumerate() {
        let edges = graph
            .variable_edges(var_idx as u32)
            .expect("validated variable");
        let mut sum = ch.to_i32();
        for &edge in edges {
            sum += ws.check_message[edge.get() as usize].to_i32();
        }
        ws.fast_i32[var_idx] = sum;
        for &edge in edges {
            let eidx = edge.get() as usize;
            let next = L::clamp_i32(sum - ws.check_message[eidx].to_i32());
            ws.variable_message[eidx] =
                apply_sc_i32(self_corrected, ws.variable_message[eidx], next);
        }
    }
}

#[inline]
fn scalar_int_min_sum<L: IntFast>(messages: &mut [L], normalization: f32, offset: f32) {
    let mut min1 = u32::MAX;
    let mut min2 = u32::MAX;
    let mut min_pos = 0usize;
    let mut parity = false;
    for (pos, &raw) in messages.iter().enumerate() {
        let val = raw.to_i32();
        parity ^= val < 0;
        let mag = val.unsigned_abs();
        if mag < min1 {
            min2 = min1;
            min1 = mag;
            min_pos = pos;
        } else if mag < min2 {
            min2 = mag;
        }
    }
    let m1 = adjusted_int_mag::<L>(min1, normalization, offset);
    let m2 = adjusted_int_mag::<L>(min2, normalization, offset);
    for (pos, slot) in messages.iter_mut().enumerate() {
        let mag = if pos == min_pos { m2 } else { m1 };
        let neg = parity ^ slot.is_negative();
        *slot = L::from_mag_sign(mag, neg);
    }
}

fn layered_int<L: IntFast>(
    graph: &TannerGraph,
    rule: SingleParityAlgorithm,
    span: u32,
    ws: &mut Workspace<L>,
) {
    let ms = min_sum_params(rule);
    let check_count = graph.check_count();
    let mut start = 0u32;
    while start < check_count {
        let end = start.saturating_add(span).min(check_count);
        for check in start..end {
            let range = graph.check_edge_range(check).expect("validated check");
            let deg = range.len();
            let neighbors = graph.check_neighbors(check).expect("validated check");
            let edge_base = range.start;
            let chk_msgs = &mut ws.check_message[range];

            if let Some((norm, offset, false)) = ms
                && deg < SIMD_CHECK_THRESHOLD
            {
                let mut min1 = u32::MAX;
                let mut min2 = u32::MAX;
                let mut min_pos = 0usize;
                let mut parity = false;

                for (pos, (&var, &old_msg)) in neighbors.iter().zip(chk_msgs.iter()).enumerate() {
                    let var_idx = var as usize;
                    let ext = ws.fast_i32[var_idx] - old_msg.to_i32();
                    ws.fast_i32[var_idx] = ext;
                    #[cfg(feature = "internals")]
                    {
                        ws.variable_message[edge_base + pos] = L::clamp_i32(ext);
                    }
                    parity ^= ext < 0;
                    let mag = ext.clamp(-L::MAX_I32, L::MAX_I32).unsigned_abs();
                    if mag < min1 {
                        min2 = min1;
                        min1 = mag;
                        min_pos = pos;
                    } else if mag < min2 {
                        min2 = mag;
                    }
                }

                let m1 = adjusted_int_mag::<L>(min1, norm, offset);
                let m2 = adjusted_int_mag::<L>(min2, norm, offset);
                for (pos, (&var, slot)) in neighbors.iter().zip(chk_msgs.iter_mut()).enumerate() {
                    let var_idx = var as usize;
                    let ext = ws.fast_i32[var_idx];
                    let mag = if pos == min_pos { m2 } else { m1 };
                    let negative = parity ^ (ext < 0);
                    let new_msg = L::from_mag_sign(mag, negative);
                    *slot = new_msg;
                    ws.fast_i32[var_idx] = ext + new_msg.to_i32();
                }
            } else {
                let self_corrected =
                    matches!(rule, SingleParityAlgorithm::SelfCorrectedMinSum { .. });
                let inbox = &mut ws.check_scratch[..deg];
                for (pos, (&var, &old_msg)) in neighbors.iter().zip(chk_msgs.iter()).enumerate() {
                    let var_idx = var as usize;
                    let ext = ws.fast_i32[var_idx] - old_msg.to_i32();
                    ws.fast_i32[var_idx] = ext;
                    let next = L::clamp_i32(ext);
                    let updated = if self_corrected {
                        let res = apply_sc_i32(true, ws.variable_message[edge_base + pos], next);
                        ws.variable_message[edge_base + pos] = res;
                        res
                    } else {
                        #[cfg(feature = "internals")]
                        {
                            ws.variable_message[edge_base + pos] = next;
                        }
                        next
                    };
                    inbox[pos] = updated;
                }

                run_min_sum_or_sp(inbox, rule, &mut ws.sp_scratch);

                for (pos, (&var, slot)) in neighbors.iter().zip(chk_msgs.iter_mut()).enumerate() {
                    let new_msg = inbox[pos];
                    *slot = new_msg;
                    ws.fast_i32[var as usize] += new_msg.to_i32();
                }
            }
        }
        start = end;
    }
}

fn decode_f32(
    graph: &TannerGraph,
    rule: SingleParityAlgorithm,
    plan: &DecodePlan,
    ws: &mut Workspace<f32>,
    out: &mut [u8],
) -> DecodeReport {
    ws.check_message.fill(0.0);
    for (dst, &ch) in ws.fast_f64.iter_mut().zip(ws.channel_cache.iter()) {
        *dst = f64::from(ch);
    }
    let self_corrected = matches!(rule, SingleParityAlgorithm::SelfCorrectedMinSum { .. });
    if matches!(plan.schedule, Schedule::Flooding) || self_corrected || cfg!(feature = "internals")
    {
        init_variable_messages(graph, &ws.channel_cache, &mut ws.variable_message);
    }

    let check_count = graph.check_count();
    let mut converged = plan.early_termination && is_codeword_f64(graph, &ws.fast_f64);
    let mut iterations = 0u32;

    if !converged {
        let span = plan.window_span(check_count);
        for iteration in 1..=plan.max_iterations {
            match plan.schedule {
                Schedule::Flooding => flooding_f32(graph, rule, ws),
                Schedule::Layered | Schedule::LayeredWindow { .. } => {
                    layered_f32(graph, rule, span, ws);
                }
                Schedule::Shuffled => unreachable!(),
            }
            iterations = iteration;
            if plan.early_termination
                && iteration.is_multiple_of(plan.syndrome_cadence.get())
                && is_codeword_f64(graph, &ws.fast_f64)
            {
                converged = true;
                break;
            }
        }
    }

    let satisfied = if converged {
        check_count
    } else {
        let count = count_satisfied_f64(graph, &ws.fast_f64);
        converged = count == check_count;
        count
    };

    let bound = f64::from(<f32 as Llr>::MAX);
    for (((&acc, post_slot), hard_slot), out_slot) in ws
        .fast_f64
        .iter()
        .zip(ws.aposteriori.iter_mut())
        .zip(ws.hard.iter_mut())
        .zip(out.iter_mut())
    {
        #[allow(clippy::cast_possible_truncation)]
        let post = (acc.clamp(-bound, bound) as f32) + 0.0;
        let bit = u8::from(post < 0.0);
        *post_slot = post;
        *hard_slot = bit;
        *out_slot = bit;
    }
    ws.has_output = true;

    DecodeReport {
        iterations,
        satisfied_checks: satisfied,
        converged,
    }
}

#[inline]
fn adjust_f32_mag(mag: f32, normalization: f32, offset: f32) -> f32 {
    if normalization == 1.0 {
        let diff = mag - offset;
        if diff > 0.0 { diff } else { 0.0 }
    } else {
        (mag * normalization) + 0.0
    }
}

#[inline]
fn scalar_f32_min_sum(messages: &mut [f32], normalization: f32, offset: f32) {
    let mut min1_bits = f32::INFINITY.to_bits();
    let mut min2_bits = f32::INFINITY.to_bits();
    let mut min_pos = 0usize;
    let mut parity_sign = 0u32;
    for (pos, &val) in messages.iter().enumerate() {
        let bits = val.to_bits();
        parity_sign ^= bits & 0x8000_0000;
        let mag_bits = bits & 0x7fff_ffff;
        if mag_bits < min1_bits {
            min2_bits = min1_bits;
            min1_bits = mag_bits;
            min_pos = pos;
        } else if mag_bits < min2_bits {
            min2_bits = mag_bits;
        }
    }
    let m1_bits = adjust_f32_mag(f32::from_bits(min1_bits), normalization, offset).to_bits();
    let m2_bits = adjust_f32_mag(f32::from_bits(min2_bits), normalization, offset).to_bits();
    let m1_sign = if m1_bits == 0 { 0u32 } else { 0x8000_0000 };
    let m2_sign = if m2_bits == 0 { 0u32 } else { 0x8000_0000 };
    for (pos, slot) in messages.iter_mut().enumerate() {
        let is_min = pos == min_pos;
        let mag_bits = if is_min { m2_bits } else { m1_bits };
        let s_mask = if is_min { m2_sign } else { m1_sign };
        *slot = f32::from_bits(mag_bits | ((slot.to_bits() ^ parity_sign) & s_mask));
    }
}

fn flooding_f32(graph: &TannerGraph, rule: SingleParityAlgorithm, ws: &mut Workspace<f32>) {
    let ms = min_sum_params(rule);
    let self_corrected = matches!(rule, SingleParityAlgorithm::SelfCorrectedMinSum { .. });
    let bound = f64::from(<f32 as Llr>::MAX);

    for check in 0..graph.check_count() {
        let range = graph.check_edge_range(check).expect("validated check");
        let deg = range.len();
        let dst = &mut ws.check_message[range.clone()];
        dst.copy_from_slice(&ws.variable_message[range]);
        match rule {
            SingleParityAlgorithm::SumProduct { scale } => {
                spa_f32_check(dst, scale, &mut ws.sp_scratch);
            }
            _ => {
                if let Some((norm, offset, _)) = ms
                    && deg < SIMD_CHECK_THRESHOLD
                {
                    scalar_f32_min_sum(dst, norm, offset);
                } else {
                    run_min_sum_or_sp(dst, rule, &mut ws.sp_scratch);
                }
            }
        }
    }

    for (var_idx, &ch) in ws.channel_cache.iter().enumerate() {
        let edges = graph
            .variable_edges(var_idx as u32)
            .expect("validated variable");
        let mut sum = f64::from(ch);
        for &edge in edges {
            sum += f64::from(ws.check_message[edge.get() as usize]);
        }
        ws.fast_f64[var_idx] = sum;
        if self_corrected {
            for &edge in edges {
                let eidx = edge.get() as usize;
                #[allow(clippy::cast_possible_truncation)]
                let next =
                    ((sum - f64::from(ws.check_message[eidx])).clamp(-bound, bound) as f32) + 0.0;
                ws.variable_message[eidx] = apply_sc_f32(true, ws.variable_message[eidx], next);
            }
        } else {
            for &edge in edges {
                let eidx = edge.get() as usize;
                #[allow(clippy::cast_possible_truncation)]
                let next =
                    ((sum - f64::from(ws.check_message[eidx])).clamp(-bound, bound) as f32) + 0.0;
                ws.variable_message[eidx] = next;
            }
        }
    }
}

fn layered_f32(
    graph: &TannerGraph,
    rule: SingleParityAlgorithm,
    span: u32,
    ws: &mut Workspace<f32>,
) {
    let ms = min_sum_params(rule);
    let bound = f64::from(<f32 as Llr>::MAX);
    let check_count = graph.check_count();
    let mut start = 0u32;
    while start < check_count {
        let end = start.saturating_add(span).min(check_count);
        for check in start..end {
            let range = graph.check_edge_range(check).expect("validated check");
            let deg = range.len();
            let neighbors = graph.check_neighbors(check).expect("validated check");
            let edge_base = range.start;
            let chk_msgs = &mut ws.check_message[range];

            if let Some((norm, offset, false)) = ms
                && deg < SIMD_CHECK_THRESHOLD
            {
                let inbox = &mut ws.check_scratch[..deg];
                let mut min1 = f32::INFINITY;
                let mut min2 = f32::INFINITY;
                let mut parity_sign = 0.0f32;

                for (pos, ((&var, &old_msg), q_slot)) in neighbors
                    .iter()
                    .zip(chk_msgs.iter())
                    .zip(inbox.iter_mut())
                    .enumerate()
                {
                    let var_idx = var as usize;
                    let ext = ws.fast_f64[var_idx] - f64::from(old_msg);
                    ws.fast_f64[var_idx] = ext;
                    #[allow(clippy::cast_possible_truncation)]
                    let q = (ext.clamp(-bound, bound) as f32) + 0.0;
                    *q_slot = q;
                    let _ = (edge_base, pos);
                    #[cfg(feature = "internals")]
                    {
                        ws.variable_message[edge_base + pos] = q;
                    }
                    parity_sign = f32::from_bits(parity_sign.to_bits() ^ q.to_bits());
                    let mag = q.abs();
                    let hi = if mag > min1 { mag } else { min1 };
                    min1 = if mag < min1 { mag } else { min1 };
                    min2 = if hi < min2 { hi } else { min2 };
                }

                let min1_bits = min1.to_bits();
                let m1_bits = adjust_f32_mag(min1, norm, offset).to_bits();
                let m2_bits = adjust_f32_mag(min2, norm, offset).to_bits();
                let m1_sign = if m1_bits == 0 { 0u32 } else { 0x8000_0000 };
                let m2_sign = if m2_bits == 0 { 0u32 } else { 0x8000_0000 };
                let parity_mask = parity_sign.to_bits() & 0x8000_0000;

                for ((&var, slot), &q) in
                    neighbors.iter().zip(chk_msgs.iter_mut()).zip(inbox.iter())
                {
                    let q_bits = q.to_bits();
                    let is_min = (q_bits & 0x7fff_ffff) == min1_bits;
                    let mag_bits = if is_min { m2_bits } else { m1_bits };
                    let s_mask = if is_min { m2_sign } else { m1_sign };
                    let new_msg = f32::from_bits(mag_bits | ((q_bits ^ parity_mask) & s_mask));
                    *slot = new_msg;
                    ws.fast_f64[var as usize] += f64::from(new_msg);
                }
            } else if let SingleParityAlgorithm::SumProduct { scale } = rule {
                let inbox = &mut ws.check_scratch[..deg];
                for (pos, (&var, &old_msg)) in neighbors.iter().zip(chk_msgs.iter()).enumerate() {
                    let var_idx = var as usize;
                    let ext = ws.fast_f64[var_idx] - f64::from(old_msg);
                    ws.fast_f64[var_idx] = ext;
                    #[allow(clippy::cast_possible_truncation)]
                    let next = (ext.clamp(-bound, bound) as f32) + 0.0;
                    #[cfg(feature = "internals")]
                    {
                        ws.variable_message[edge_base + pos] = next;
                    }
                    inbox[pos] = next;
                }

                spa_f32_check(inbox, scale, &mut ws.sp_scratch);

                for (pos, (&var, slot)) in neighbors.iter().zip(chk_msgs.iter_mut()).enumerate() {
                    let new_msg = inbox[pos];
                    *slot = new_msg;
                    ws.fast_f64[var as usize] += f64::from(new_msg);
                }
            } else {
                let self_corrected =
                    matches!(rule, SingleParityAlgorithm::SelfCorrectedMinSum { .. });
                let inbox = &mut ws.check_scratch[..deg];
                for (pos, (&var, &old_msg)) in neighbors.iter().zip(chk_msgs.iter()).enumerate() {
                    let var_idx = var as usize;
                    let ext = ws.fast_f64[var_idx] - f64::from(old_msg);
                    ws.fast_f64[var_idx] = ext;
                    #[allow(clippy::cast_possible_truncation)]
                    let next = (ext.clamp(-bound, bound) as f32) + 0.0;
                    let updated = if self_corrected {
                        let res = apply_sc_f32(true, ws.variable_message[edge_base + pos], next);
                        ws.variable_message[edge_base + pos] = res;
                        res
                    } else {
                        #[cfg(feature = "internals")]
                        {
                            ws.variable_message[edge_base + pos] = next;
                        }
                        next
                    };
                    inbox[pos] = updated;
                }

                run_min_sum_or_sp(inbox, rule, &mut ws.sp_scratch);

                for (pos, (&var, slot)) in neighbors.iter().zip(chk_msgs.iter_mut()).enumerate() {
                    let new_msg = inbox[pos];
                    *slot = new_msg;
                    ws.fast_f64[var as usize] += f64::from(new_msg);
                }
            }
        }
        start = end;
    }
}
