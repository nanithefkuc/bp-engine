//! Scratch-owning binary decoder.

use super::syndrome::count_satisfied;
use super::{CheckNode, Outcome, Schedule};
use crate::{DecodeError, Llr, MessageGraph};
use alloc::boxed::Box;
use alloc::vec;

/// Reusable belief-propagation decoder and all of its steady-state scratch.
#[derive(Debug)]
pub struct Decoder<L: Llr, C: CheckNode<L>> {
    graph: MessageGraph,
    check_message: Box<[L]>,
    variable_message: Box<[L]>,
    aposteriori: Box<[L]>,
    hard: Box<[u8]>,
    check_scratch: Box<[L]>,
    check: C,
    schedule: Schedule,
    max_iterations: u32,
    early_termination: bool,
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
        let variables = usize::try_from(graph.variable_count())
            .map_err(|_| geometry::<L>(usize::MAX))?;
        let check_degree = usize::try_from(graph.max_check_degree())
            .map_err(|_| geometry::<L>(usize::MAX))?;
        checked_elements::<L>(edges)?;
        checked_elements::<L>(variables)?;
        checked_elements::<L>(check_degree)?;

        Ok(Self {
            graph,
            check_message: vec![L::default(); edges].into_boxed_slice(),
            variable_message: vec![L::default(); edges].into_boxed_slice(),
            aposteriori: vec![L::default(); variables].into_boxed_slice(),
            hard: vec![0u8; variables].into_boxed_slice(),
            check_scratch: vec![L::default(); check_degree].into_boxed_slice(),
            check,
            schedule,
            max_iterations,
            early_termination: true,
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
        let mut satisfied = count_satisfied(&self.graph, &self.check, &self.hard);
        let mut iterations = 0u32;
        for iteration in 1..=self.max_iterations {
            match self.schedule {
                Schedule::Flooding => self.flooding_iteration(channel),
            }
            iterations = iteration;
            satisfied = count_satisfied(&self.graph, &self.check, &self.hard);
            if satisfied == self.graph.check_count() && self.early_termination {
                break;
            }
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

    fn initialize(&mut self, channel: &[L]) {
        self.check_message.fill(L::default());
        self.aposteriori.copy_from_slice(channel);
        for (decision, value) in self.hard.iter_mut().zip(channel.iter().copied()) {
            *decision = u8::from(value.is_negative());
        }
        for (edge, destination) in self.variable_message.iter_mut().enumerate() {
            let variable = self.graph.edge_variable(edge as u32).expect("validated edge");
            *destination = channel[variable as usize];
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

        for variable in 0..self.graph.variable_count() {
            let variable_index = variable as usize;
            let edges = self.graph.variable_edges(variable).expect("validated variable");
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
                let incoming = self.check_message[edge as usize];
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

            let posterior =
                combine_infinite(positive_infinite, negative_infinite, finite_sum);
            self.aposteriori[variable_index] = posterior;
            self.hard[variable_index] = u8::from(posterior.is_negative());

            for &edge in edges {
                let edge_index = edge as usize;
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
}

fn combine_infinite<L: Llr>(positive: usize, negative: usize, finite: L) -> L {
    match (positive != 0, negative != 0) {
        (false, false) | (true, true) => {
            if positive != 0 { L::default() } else { finite }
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
