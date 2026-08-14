//! Resident q-ary decoder and schedule execution.

use super::ems::{ems_update, validate_retained};
use super::graph::WeightedMessageGraph;
use super::outcome::NonBinaryOutcome;
use super::vector::{QaryMessage, argmax, element_from_index, field_order};
use super::wht::{CheckWorkspace, build_permutations, normalize_unchecked, wht_update};
use crate::{DecodeError, Schedule};
use alloc::boxed::Box;
use alloc::vec;
use fgf::FieldKernels;
use fgf::field::Elem;

/// Non-binary parity-check update rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NonBinaryAlgorithm {
    /// Exact q-ary sum-product using WHT-domain XOR convolution.
    SumProduct,
    /// Declercq-Fossorier Extended Min-Sum with top-`retained` truncation.
    ///
    /// `retained == q` is untruncated max-log/min-sum, not sum-product.
    ExtendedMinSum {
        /// Maximum active symbols after each elementary convolution.
        retained: usize,
    },
}

/// Scratch-owning non-binary belief-propagation decoder.
///
/// This has the binary [`crate::Decoder`]'s API shape and schedule semantics,
/// but owns separate length-`q` message loops as required by the domain split.
#[derive(Debug)]
pub struct NonBinaryDecoder<F: FieldKernels> {
    graph: WeightedMessageGraph<F>,
    algorithm: NonBinaryAlgorithm,
    schedule: Schedule,
    max_iterations: u32,
    early_termination: bool,
    order: usize,
    permutations: Box<[u32]>,
    check_message: Box<[f32]>,
    variable_message: Box<[f32]>,
    aposteriori: Box<[f32]>,
    hard: Box<[F::Elem]>,
    row_incoming: Box<[f32]>,
    row_outgoing: Box<[f32]>,
    row_permutations: Box<[u32]>,
    workspace: CheckWorkspace,
}

impl<F: FieldKernels> NonBinaryDecoder<F> {
    /// Construct a decoder and all steady-state message workspace.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::RetainedCountOutOfRange`] for an invalid EMS
    /// truncation count, or [`DecodeError::GeometryOverflow`] when length-`q`
    /// resident storage cannot be represented on this platform.
    pub fn new(
        graph: WeightedMessageGraph<F>,
        algorithm: NonBinaryAlgorithm,
        schedule: Schedule,
        max_iterations: u32,
    ) -> Result<Self, DecodeError> {
        let order = field_order::<F>()?;
        if let NonBinaryAlgorithm::ExtendedMinSum { retained } = algorithm {
            validate_retained(retained, order)?;
        }
        let edges =
            usize::try_from(graph.edge_count()).map_err(|_| DecodeError::GeometryOverflow {
                rows: usize::MAX,
                cols: order,
            })?;
        let variables =
            usize::try_from(graph.variable_count()).map_err(|_| DecodeError::GeometryOverflow {
                rows: usize::MAX,
                cols: order,
            })?;
        let max_degree = usize::try_from(graph.max_check_degree()).map_err(|_| {
            DecodeError::GeometryOverflow {
                rows: usize::MAX,
                cols: order,
            }
        })?;
        let edge_geometry = checked_geometry(edges, order)?;
        let variable_geometry = checked_geometry(variables, order)?;
        let row_geometry = checked_geometry(max_degree, order)?;
        let permutations = build_permutations::<F>(graph.coefficients(), order)?;
        debug_assert_eq!(permutations.len(), edge_geometry);

        Ok(Self {
            graph,
            algorithm,
            schedule,
            max_iterations,
            early_termination: true,
            order,
            permutations: permutations.into_boxed_slice(),
            check_message: vec![0.0; edge_geometry].into_boxed_slice(),
            variable_message: vec![0.0; edge_geometry].into_boxed_slice(),
            aposteriori: vec![0.0; variable_geometry].into_boxed_slice(),
            hard: vec![F::Elem::ZERO; variables].into_boxed_slice(),
            row_incoming: vec![0.0; row_geometry].into_boxed_slice(),
            row_outgoing: vec![0.0; row_geometry].into_boxed_slice(),
            row_permutations: vec![0; row_geometry].into_boxed_slice(),
            workspace: CheckWorkspace::new(order, max_degree)?,
        })
    }

    /// Decode one vector of q-ary channel messages without allocating.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::MessageCountMismatch`] before changing decoder
    /// state when the number of channel messages differs from the graph's
    /// variable count.
    pub fn decode(
        &mut self,
        channel: &[QaryMessage<F>],
    ) -> Result<NonBinaryOutcome<'_, F>, DecodeError> {
        let expected = self.hard.len();
        if channel.len() != expected {
            return Err(DecodeError::MessageCountMismatch {
                got: channel.len(),
                expected,
            });
        }
        self.initialize(channel);
        let check_count = self.graph.check_count();
        let mut satisfied = if self.early_termination {
            self.count_satisfied()
        } else {
            0
        };
        let mut iterations = 0u32;
        if !self.early_termination || satisfied != check_count {
            for iteration in 1..=self.max_iterations {
                match self.schedule {
                    Schedule::Flooding => self.flooding_iteration(channel),
                    Schedule::Layered => self.layered_iteration(channel, check_count.max(1)),
                    Schedule::Shuffled => self.shuffled_iteration(channel),
                    Schedule::LayeredWindow { span } => {
                        self.layered_iteration(channel, span.max(1));
                    }
                }
                iterations = iteration;
                if self.early_termination {
                    satisfied = self.count_satisfied();
                    if satisfied == check_count {
                        break;
                    }
                }
            }
        }
        if !self.early_termination {
            satisfied = self.count_satisfied();
        }
        Ok(NonBinaryOutcome::new(
            &self.aposteriori,
            &self.hard,
            iterations,
            satisfied,
            satisfied == check_count,
            self.order,
        ))
    }

    /// Clear resident messages and decisions while retaining every allocation.
    pub fn reset(&mut self) {
        self.check_message.fill(0.0);
        self.variable_message.fill(0.0);
        self.aposteriori.fill(0.0);
        self.hard.fill(F::Elem::ZERO);
        self.row_incoming.fill(0.0);
        self.row_outgoing.fill(0.0);
    }

    /// Borrow the resident weighted graph.
    #[inline]
    #[must_use]
    pub const fn graph(&self) -> &WeightedMessageGraph<F> {
        &self.graph
    }

    /// Selected check-node algorithm.
    #[inline]
    #[must_use]
    pub const fn algorithm(&self) -> NonBinaryAlgorithm {
        self.algorithm
    }

    /// Current message-update schedule.
    #[inline]
    #[must_use]
    pub const fn schedule(&self) -> Schedule {
        self.schedule
    }

    /// Change the schedule without reallocating.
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

    /// Enable or disable parity-check early termination.
    #[inline]
    pub fn set_early_termination(&mut self, enabled: bool) {
        self.early_termination = enabled;
    }

    /// Most recent variable-major a-posteriori log-likelihood vectors.
    #[inline]
    #[must_use]
    pub fn aposteriori(&self) -> &[f32] {
        &self.aposteriori
    }

    /// Most recent hard field-symbol decisions.
    #[inline]
    #[must_use]
    pub fn hard_decisions(&self) -> &[F::Elem] {
        &self.hard
    }

    fn initialize(&mut self, channel: &[QaryMessage<F>]) {
        self.check_message.fill(0.0);
        for (variable, message) in channel.iter().enumerate() {
            let range = variable * self.order..(variable + 1) * self.order;
            self.aposteriori[range].copy_from_slice(message.log_likelihoods());
            self.hard[variable] = message.hard_decision();
        }
        for edge in 0..usize::try_from(self.graph.edge_count()).expect("u32 fits usize") {
            let variable = usize::try_from(
                self.graph
                    .edge_variable(u32::try_from(edge).expect("edge fits u32"))
                    .expect("validated edge"),
            )
            .expect("u32 fits usize");
            self.variable_message[edge * self.order..(edge + 1) * self.order]
                .copy_from_slice(channel[variable].log_likelihoods());
        }
    }

    fn flooding_iteration(&mut self, channel: &[QaryMessage<F>]) {
        for check in 0..self.graph.check_count() {
            self.update_check(check);
        }
        for variable in 0..self.graph.variable_count() {
            self.refresh_variable(channel, variable);
        }
    }

    fn layered_iteration(&mut self, channel: &[QaryMessage<F>], span: u32) {
        let mut start = 0u32;
        while start < self.graph.check_count() {
            let end = start.saturating_add(span).min(self.graph.check_count());
            for check in start..end {
                let range = self.graph.check_range(check).expect("validated check");
                for edge_index in range.clone() {
                    self.refresh_edge(channel, edge_index);
                }
                self.update_check(check);
                for edge_index in range {
                    let variable = self
                        .graph
                        .edge_variable(u32::try_from(edge_index).expect("edge fits u32"))
                        .expect("validated edge");
                    self.refresh_posterior(channel, variable);
                }
            }
            start = end;
        }
    }

    fn shuffled_iteration(&mut self, channel: &[QaryMessage<F>]) {
        for variable in 0..self.graph.variable_count() {
            self.refresh_variable(channel, variable);
            let degree = self
                .graph
                .variable_edges(variable)
                .expect("validated variable")
                .len();
            for position in 0..degree {
                let edge = self
                    .graph
                    .variable_edges(variable)
                    .expect("validated variable")[position];
                let check = self.graph.edge_check(edge).expect("validated edge");
                let check_range = self.graph.check_range(check).expect("validated check");
                self.update_check(check);
                for affected_edge in check_range {
                    let affected = self
                        .graph
                        .edge_variable(u32::try_from(affected_edge).expect("edge fits u32"))
                        .expect("validated edge");
                    self.refresh_posterior(channel, affected);
                }
            }
        }
    }

    fn update_check(&mut self, check: u32) {
        let range = self.graph.check_range(check).expect("validated check");
        let degree = range.len();
        let row_len = degree * self.order;
        for (position, edge) in range.enumerate() {
            let source = edge * self.order..(edge + 1) * self.order;
            let destination = position * self.order..(position + 1) * self.order;
            self.row_incoming[destination.clone()]
                .copy_from_slice(&self.variable_message[source.clone()]);
            self.row_permutations[destination].copy_from_slice(&self.permutations[source]);
        }
        match self.algorithm {
            NonBinaryAlgorithm::SumProduct => wht_update(
                &self.row_incoming[..row_len],
                &self.row_permutations[..row_len],
                degree,
                self.order,
                &mut self.row_outgoing[..row_len],
                &mut self.workspace,
            ),
            NonBinaryAlgorithm::ExtendedMinSum { retained } => ems_update(
                &self.row_incoming[..row_len],
                &self.row_permutations[..row_len],
                degree,
                self.order,
                retained,
                &mut self.row_outgoing[..row_len],
                &mut self.workspace,
            ),
        }
        let range = self.graph.check_range(check).expect("validated check");
        for (position, edge) in range.enumerate() {
            self.check_message[edge * self.order..(edge + 1) * self.order].copy_from_slice(
                &self.row_outgoing[position * self.order..(position + 1) * self.order],
            );
        }
    }

    fn refresh_variable(&mut self, channel: &[QaryMessage<F>], variable: u32) {
        self.refresh_posterior(channel, variable);
        let degree = self
            .graph
            .variable_edges(variable)
            .expect("validated variable")
            .len();
        for position in 0..degree {
            let edge = usize::try_from(
                self.graph
                    .variable_edges(variable)
                    .expect("validated variable")[position],
            )
            .expect("u32 fits usize");
            self.refresh_edge(channel, edge);
        }
    }

    fn refresh_edge(&mut self, channel: &[QaryMessage<F>], edge: usize) {
        let variable = self
            .graph
            .edge_variable(u32::try_from(edge).expect("edge fits u32"))
            .expect("validated edge");
        let variable_index = usize::try_from(variable).expect("u32 fits usize");
        let edges = self
            .graph
            .variable_edges(variable)
            .expect("validated variable");
        aggregate(
            channel[variable_index].log_likelihoods(),
            edges,
            &self.check_message,
            self.order,
            Some(u32::try_from(edge).expect("edge fits u32")),
            &mut self.variable_message[edge * self.order..(edge + 1) * self.order],
        );
    }

    fn refresh_posterior(&mut self, channel: &[QaryMessage<F>], variable: u32) {
        let variable_index = usize::try_from(variable).expect("u32 fits usize");
        let range = variable_index * self.order..(variable_index + 1) * self.order;
        aggregate(
            channel[variable_index].log_likelihoods(),
            self.graph
                .variable_edges(variable)
                .expect("validated variable"),
            &self.check_message,
            self.order,
            None,
            &mut self.aposteriori[range.clone()],
        );
        let decision = argmax(&self.aposteriori[range]);
        self.hard[variable_index] = element_from_index::<F>(decision);
    }

    fn count_satisfied(&self) -> u32 {
        let mut satisfied = 0u32;
        for check in 0..self.graph.check_count() {
            let mut syndrome = F::Elem::ZERO;
            for edge in self.graph.check_range(check).expect("validated check") {
                let variable = usize::try_from(
                    self.graph
                        .edge_variable(u32::try_from(edge).expect("edge fits u32"))
                        .expect("validated edge"),
                )
                .expect("u32 fits usize");
                syndrome = syndrome.add(self.graph.coefficients()[edge].mul(self.hard[variable]));
            }
            satisfied += u32::from(syndrome.is_zero());
        }
        satisfied
    }
}

fn aggregate(
    channel: &[f32],
    edges: &[u32],
    check_message: &[f32],
    order: usize,
    excluded: Option<u32>,
    output: &mut [f32],
) {
    output.copy_from_slice(channel);
    for &edge in edges {
        if excluded == Some(edge) {
            continue;
        }
        let edge = usize::try_from(edge).expect("u32 fits usize");
        for symbol in 0..order {
            output[symbol] += check_message[edge * order + symbol];
        }
    }
    let maximum = output.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if maximum == f32::NEG_INFINITY {
        output.fill(0.0);
    } else {
        normalize_unchecked(output);
    }
}

fn checked_geometry(rows: usize, cols: usize) -> Result<usize, DecodeError> {
    rows.checked_mul(cols)
        .ok_or(DecodeError::GeometryOverflow { rows, cols })
}
