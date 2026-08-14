//! Scratch-owning binary decoder.

use super::syndrome::count_satisfied;
use super::{CheckNode, Outcome, Schedule};
use crate::kernel::{self, AlignedBuffer};
use crate::{DecodeError, Llr, MessageGraph};
use alloc::boxed::Box;
use alloc::vec;
use core::num::NonZeroU32;

/// Reusable belief-propagation decoder and all of its steady-state scratch.
#[derive(Debug)]
pub struct Decoder<L: Llr, C: CheckNode<L>> {
    graph: MessageGraph,
    check_message: AlignedBuffer<L>,
    variable_message: AlignedBuffer<L>,
    aposteriori: AlignedBuffer<L>,
    hard: Box<[u8]>,
    check_scratch: AlignedBuffer<L>,
    check: C,
    schedule: Schedule,
    max_iterations: u32,
    early_termination: bool,
    syndrome_cadence: NonZeroU32,
}

impl<L: Llr, C: CheckNode<L>> Decoder<L, C> {
    /// Allocate a decoder for `graph`. Later calls to [`decode`](Self::decode)
    /// reuse these arrays.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::GeometryOverflow`] when the graph's message or
    /// node arrays cannot be sized for `L` on this platform.
    pub fn new(
        graph: MessageGraph,
        check: C,
        schedule: Schedule,
        max_iterations: u32,
    ) -> Result<Self, DecodeError> {
        let edges = usize::try_from(graph.edge_count()).map_err(|_| geometry::<L>(usize::MAX))?;
        let variables =
            usize::try_from(graph.variable_count()).map_err(|_| geometry::<L>(usize::MAX))?;
        let check_degree =
            usize::try_from(graph.max_check_degree()).map_err(|_| geometry::<L>(usize::MAX))?;
        checked_elements::<L>(edges)?;
        checked_elements::<L>(variables)?;
        checked_elements::<L>(check_degree)?;
        let alignment = kernel::backend().lane_bytes();

        Ok(Self {
            graph,
            check_message: AlignedBuffer::new(edges, alignment)?,
            variable_message: AlignedBuffer::new(edges, alignment)?,
            aposteriori: AlignedBuffer::new(variables, alignment)?,
            hard: vec![0u8; variables].into_boxed_slice(),
            check_scratch: AlignedBuffer::new(check_degree, alignment)?,
            check,
            schedule,
            max_iterations,
            early_termination: true,
            // Every-other was 1.060x every-iteration on V2 and 1.061x on V3;
            // see the syndrome-cadence table in BENCHMARKS.md.
            syndrome_cadence: NonZeroU32::new(2).unwrap_or(NonZeroU32::MIN),
        })
    }

    /// Decode one channel-LLR vector without allocating.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::LlrLenMismatch`] before changing decoder state when
    /// `channel.len()` differs from the graph's variable count.
    pub fn decode(&mut self, channel: &[L]) -> Result<Outcome<'_, L>, DecodeError> {
        let expected = self.aposteriori.len();
        if channel.len() != expected {
            return Err(DecodeError::LlrLenMismatch {
                got: channel.len(),
                expected,
            });
        }

        self.initialize(channel);
        let check_count = self.graph.check_count();
        let mut satisfied = if self.early_termination {
            count_satisfied(&self.graph, &self.check, &self.hard)
        } else {
            0
        };
        let mut iterations = 0u32;
        if !self.early_termination || satisfied != check_count {
            for iteration in 1..=self.max_iterations {
                match self.schedule {
                    Schedule::Flooding => self.flooding_iteration(channel),
                    Schedule::Layered => {
                        self.layered_iteration(channel, check_count.max(1));
                    }
                    Schedule::Shuffled => self.shuffled_iteration(channel),
                    Schedule::LayeredWindow { span } => {
                        self.layered_iteration(channel, span.max(1));
                    }
                }
                iterations = iteration;
                if self.early_termination && iteration.is_multiple_of(self.syndrome_cadence.get()) {
                    satisfied = count_satisfied(&self.graph, &self.check, &self.hard);
                    if satisfied == check_count {
                        break;
                    }
                }
            }
        }
        if !self.early_termination || !iterations.is_multiple_of(self.syndrome_cadence.get()) {
            satisfied = count_satisfied(&self.graph, &self.check, &self.hard);
        }

        Ok(Outcome {
            aposteriori: &self.aposteriori,
            hard: &self.hard,
            iterations,
            satisfied_checks: satisfied,
            converged: satisfied == self.graph.check_count(),
        })
    }

    /// Clear all resident messages and decisions, retaining allocations.
    pub fn reset(&mut self) {
        self.check_message.fill(L::default());
        self.variable_message.fill(L::default());
        self.aposteriori.fill(L::default());
        self.hard.fill(0);
        self.check_scratch.fill(L::default());
    }

    /// Borrow the resident graph.
    #[inline]
    #[must_use]
    pub const fn graph(&self) -> &MessageGraph {
        &self.graph
    }

    /// Current update schedule.
    #[inline]
    #[must_use]
    pub const fn schedule(&self) -> Schedule {
        self.schedule
    }

    /// Replace the update schedule without reallocating.
    #[inline]
    pub fn set_schedule(&mut self, schedule: Schedule) {
        self.schedule = schedule;
    }

    /// Maximum message-passing iterations.
    #[inline]
    #[must_use]
    pub const fn max_iterations(&self) -> u32 {
        self.max_iterations
    }

    /// Change the iteration budget without reallocating.
    #[inline]
    pub fn set_max_iterations(&mut self, max_iterations: u32) {
        self.max_iterations = max_iterations;
    }

    /// Enable or disable syndrome-based early termination.
    ///
    /// Disabling it is useful for obtaining fully propagated tree marginals and
    /// for controlled schedule comparisons.
    #[inline]
    pub fn set_early_termination(&mut self, enabled: bool) {
        self.early_termination = enabled;
    }

    /// Change how often early termination checks the syndrome.
    ///
    /// The default is every two iterations. The decoder also checks the final
    /// iteration, even when the cadence is larger than the iteration budget.
    #[inline]
    pub fn set_syndrome_cadence(&mut self, cadence: NonZeroU32) {
        self.syndrome_cadence = cadence;
    }

    /// Most recent a-posteriori LLRs.
    #[inline]
    #[must_use]
    pub fn aposteriori(&self) -> &[L] {
        &self.aposteriori
    }

    /// Most recent hard decisions.
    #[inline]
    #[must_use]
    pub fn hard_decisions(&self) -> &[u8] {
        &self.hard
    }

    /// Alignment of resident LLR buffers.
    #[cfg(feature = "internals")]
    #[must_use]
    pub fn message_alignment(&self) -> usize {
        self.check_message.alignment()
    }

    /// Whether every resident LLR buffer starts at the selected lane alignment.
    #[cfg(feature = "internals")]
    #[must_use]
    pub fn message_buffers_are_aligned(&self) -> bool {
        self.check_message.is_aligned()
            && self.variable_message.is_aligned()
            && self.aposteriori.is_aligned()
            && self.check_scratch.is_aligned()
    }

    /// Whether every lane-padding element retains its neutral value.
    #[cfg(feature = "internals")]
    #[must_use]
    pub fn message_padding_is_neutral(&self) -> bool {
        self.check_message.padding_is_neutral()
            && self.variable_message.padding_is_neutral()
            && self.aposteriori.padding_is_neutral()
            && self.check_scratch.padding_is_neutral()
    }

    /// Physical padded lengths of check, variable, posterior, and row scratch.
    #[cfg(feature = "internals")]
    #[must_use]
    pub fn message_padded_lengths(&self) -> [usize; 4] {
        [
            self.check_message.padded_len(),
            self.variable_message.padded_len(),
            self.aposteriori.padded_len(),
            self.check_scratch.padded_len(),
        ]
    }

    /// Most recent check-to-variable edge messages.
    #[cfg(feature = "internals")]
    #[must_use]
    pub fn check_messages(&self) -> &[L] {
        &self.check_message
    }

    /// Most recent variable-to-check edge messages.
    #[cfg(feature = "internals")]
    #[must_use]
    pub fn variable_messages(&self) -> &[L] {
        &self.variable_message
    }

    fn initialize(&mut self, channel: &[L]) {
        self.check_message.fill(L::default());
        self.aposteriori.copy_from_slice(channel);
        for (decision, value) in self.hard.iter_mut().zip(channel.iter().copied()) {
            *decision = u8::from(value.is_negative());
        }
        for (edge, destination) in self.variable_message.iter_mut().enumerate() {
            let edge = u32::try_from(edge).expect("validated edge count");
            let variable = self.graph.edge_variable(edge).expect("validated edge");
            *destination = channel[usize::try_from(variable).expect("validated variable count")];
        }
    }

    fn flooding_iteration(&mut self, channel: &[L]) {
        for check in 0..self.graph.check_count() {
            let range = self.graph.check_range(check).expect("validated check");
            let degree = range.len();
            self.check_scratch[..degree].copy_from_slice(&self.variable_message[range.clone()]);
            self.check.update(&mut self.check_scratch[..degree]);
            self.check_message[range].copy_from_slice(&self.check_scratch[..degree]);
        }

        if !self.check.self_corrected()
            && L::all_finite(channel)
            && L::all_finite(&self.check_message)
        {
            self.finite_flooding_variables(channel);
            return;
        }

        for variable in 0..self.graph.variable_count() {
            let variable_index = usize::try_from(variable).expect("validated variable count");
            let edges = self
                .graph
                .variable_edges(variable)
                .expect("validated variable");
            let channel_value = channel[variable_index];
            let mut finite_sum = if channel_value.is_infinite() {
                L::default()
            } else {
                channel_value
            };
            let mut positive_infinite =
                usize::from(channel_value.is_infinite() && !channel_value.is_negative());
            let mut negative_infinite =
                usize::from(channel_value.is_infinite() && channel_value.is_negative());
            for &edge in edges {
                let incoming =
                    self.check_message[usize::try_from(edge).expect("validated edge count")];
                if incoming.is_infinite() {
                    if incoming.is_negative() {
                        negative_infinite += 1;
                    } else {
                        positive_infinite += 1;
                    }
                } else {
                    finite_sum = finite_sum.saturating_add(incoming);
                }
            }

            let posterior = combine_infinite(positive_infinite, negative_infinite, finite_sum);
            self.aposteriori[variable_index] = posterior;
            self.hard[variable_index] = u8::from(posterior.is_negative());

            for &edge in edges {
                let edge_index = usize::try_from(edge).expect("validated edge count");
                let incoming = self.check_message[edge_index];
                let next = if channel_value.is_infinite() {
                    channel_value
                } else if incoming.is_infinite() {
                    let remaining_positive =
                        positive_infinite - usize::from(!incoming.is_negative());
                    let remaining_negative =
                        negative_infinite - usize::from(incoming.is_negative());
                    combine_infinite(remaining_positive, remaining_negative, finite_sum)
                } else {
                    combine_infinite(positive_infinite, negative_infinite, finite_sum)
                        .saturating_sub(incoming)
                };
                let previous = self.variable_message[edge_index];
                self.variable_message[edge_index] = if self.check.self_corrected()
                    && previous != L::default()
                    && next != L::default()
                    && previous.is_negative() != next.is_negative()
                {
                    L::default()
                } else {
                    next
                };
            }
        }
    }

    fn finite_flooding_variables(&mut self, channel: &[L]) {
        for variable in 0..self.graph.variable_count() {
            let variable_index = usize::try_from(variable).expect("validated variable count");
            let edges = self
                .graph
                .variable_edges(variable)
                .expect("validated variable");
            let posterior =
                aggregate_variable(channel[variable_index], edges, &self.check_message, None);
            self.aposteriori[variable_index] = posterior;
            self.hard[variable_index] = u8::from(posterior.is_negative());
            for &edge in edges {
                self.variable_message[usize::try_from(edge).expect("validated edge count")] =
                    posterior;
            }
        }
        L::extrinsic_sub_update(&mut self.variable_message, &self.check_message);
    }

    fn layered_iteration(&mut self, channel: &[L], span: u32) {
        let mut window_start = 0u32;
        while window_start < self.graph.check_count() {
            let window_end = window_start
                .saturating_add(span)
                .min(self.graph.check_count());
            for check in window_start..window_end {
                let range = self.graph.check_range(check).expect("validated check");
                for (position, edge_index) in range.clone().enumerate() {
                    let edge = u32::try_from(edge_index).expect("validated edge");
                    let variable = self.graph.edge_variable(edge).expect("validated edge");
                    let variable_index =
                        usize::try_from(variable).expect("u32 variable fits usize");
                    let posterior = self.aposteriori[variable_index];
                    let incoming = self.check_message[edge_index];
                    let next = if posterior.is_infinite() || incoming.is_infinite() {
                        aggregate_variable(
                            channel[variable_index],
                            self.graph
                                .variable_edges(variable)
                                .expect("validated variable"),
                            &self.check_message,
                            Some(edge),
                        )
                    } else {
                        posterior.saturating_sub(incoming)
                    };
                    let previous = self.variable_message[edge_index];
                    self.variable_message[edge_index] = if self.check.self_corrected()
                        && previous != L::default()
                        && next != L::default()
                        && previous.is_negative() != next.is_negative()
                    {
                        L::default()
                    } else {
                        next
                    };
                    self.check_scratch[position] = self.variable_message[edge_index];
                }

                let degree = range.len();
                self.check.update(&mut self.check_scratch[..degree]);
                for (position, edge_index) in range.enumerate() {
                    let edge = u32::try_from(edge_index).expect("validated edge");
                    let variable = self.graph.edge_variable(edge).expect("validated edge");
                    let variable_index =
                        usize::try_from(variable).expect("u32 variable fits usize");
                    let previous_posterior = self.aposteriori[variable_index];
                    let previous_message = self.check_message[edge_index];
                    let next_message = self.check_scratch[position];
                    self.check_message[edge_index] = next_message;
                    let posterior = if previous_posterior.is_infinite()
                        || previous_message.is_infinite()
                        || next_message.is_infinite()
                    {
                        aggregate_variable(
                            channel[variable_index],
                            self.graph
                                .variable_edges(variable)
                                .expect("validated variable"),
                            &self.check_message,
                            None,
                        )
                    } else {
                        previous_posterior
                            .saturating_sub(previous_message)
                            .saturating_add(next_message)
                    };
                    self.aposteriori[variable_index] = posterior;
                    self.hard[variable_index] = u8::from(posterior.is_negative());
                }
            }
            window_start = window_end;
        }
    }

    fn shuffled_iteration(&mut self, channel: &[L]) {
        for variable in 0..self.graph.variable_count() {
            let variable_index = usize::try_from(variable).expect("u32 variable fits usize");
            let edges = self
                .graph
                .variable_edges(variable)
                .expect("validated variable");
            for &edge in edges {
                let edge_index = usize::try_from(edge).expect("u32 edge fits usize");
                let next = aggregate_variable(
                    channel[variable_index],
                    edges,
                    &self.check_message,
                    Some(edge),
                );
                let previous = self.variable_message[edge_index];
                self.variable_message[edge_index] = if self.check.self_corrected()
                    && previous != L::default()
                    && next != L::default()
                    && previous.is_negative() != next.is_negative()
                {
                    L::default()
                } else {
                    next
                };
            }

            for &edge in edges {
                let check = self.graph.edge_check(edge).expect("validated edge");
                let range = self.graph.check_range(check).expect("validated check");
                let degree = range.len();
                self.check_scratch[..degree].copy_from_slice(&self.variable_message[range.clone()]);
                self.check.update(&mut self.check_scratch[..degree]);
                self.check_message[range.clone()].copy_from_slice(&self.check_scratch[..degree]);

                for affected_edge in range {
                    let affected_edge = u32::try_from(affected_edge).expect("validated edge");
                    let affected = self
                        .graph
                        .edge_variable(affected_edge)
                        .expect("validated edge");
                    let affected_index =
                        usize::try_from(affected).expect("u32 variable fits usize");
                    let posterior = aggregate_variable(
                        channel[affected_index],
                        self.graph
                            .variable_edges(affected)
                            .expect("validated variable"),
                        &self.check_message,
                        None,
                    );
                    self.aposteriori[affected_index] = posterior;
                    self.hard[affected_index] = u8::from(posterior.is_negative());
                }
            }
        }
    }
}

fn aggregate_variable<L: Llr>(
    channel: L,
    edges: &[u32],
    check_message: &[L],
    excluded: Option<u32>,
) -> L {
    let mut finite = if channel.is_infinite() {
        L::default()
    } else {
        channel
    };
    let mut positive = usize::from(channel.is_infinite() && !channel.is_negative());
    let mut negative = usize::from(channel.is_infinite() && channel.is_negative());
    for &edge in edges {
        if excluded == Some(edge) {
            continue;
        }
        let value = check_message[usize::try_from(edge).expect("u32 edge fits usize")];
        if value.is_infinite() {
            if value.is_negative() {
                negative += 1;
            } else {
                positive += 1;
            }
        } else {
            finite = finite.saturating_add(value);
        }
    }
    combine_infinite(positive, negative, finite)
}

fn combine_infinite<L: Llr>(positive: usize, negative: usize, finite: L) -> L {
    match (positive != 0, negative != 0) {
        (false, false) | (true, true) => {
            if positive != 0 {
                L::default()
            } else {
                finite
            }
        }
        (true, false) => L::INFINITY,
        (false, true) => L::from_f32(f32::NEG_INFINITY),
    }
}

fn checked_elements<L>(elements: usize) -> Result<(), DecodeError> {
    elements
        .checked_mul(core::mem::size_of::<L>())
        .map(|_| ())
        .ok_or_else(|| geometry::<L>(elements))
}

fn geometry<L>(elements: usize) -> DecodeError {
    DecodeError::GeometryOverflow {
        rows: elements,
        cols: core::mem::size_of::<L>(),
    }
}
