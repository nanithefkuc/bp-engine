//! Immutable prepared non-binary belief-propagation decoder over `WeightedTannerGraph`.

use super::check::{CheckShape, build_permutations, update_check_with_sink, validate_algorithm};
use super::workspace::{Algorithm, ScratchKind, Workspace, checked_geometry, field_order};
use crate::error::map_metric_err;
use crate::{DecodeError, DecodeReport, Schedule};
use alloc::boxed::Box;
use fgf::binary::BinaryField;
use fgf::{Elem, FieldElem};
use fgraph::EdgeId;
use fgraph::topology::WeightedTannerGraph;
use softmetric::ops;
use softmetric::qary::QaryView;

/// Immutable prepared non-binary decoder borrowing a `WeightedTannerGraph<F>`.
///
/// Mutable iteration state lives in [`Workspace<F>`], allowing one `Decoder` to
/// serve concurrent decodes across independent workspaces.
#[derive(Debug)]
pub struct Decoder<'g, F: BinaryField> {
    graph: &'g WeightedTannerGraph<F>,
    algorithm: Algorithm,
    schedule: Schedule,
    max_iterations: u32,
    early_termination: bool,
    order: usize,
    permutations: Box<[u32]>,
}

impl<'g, F: BinaryField> Decoder<'g, F> {
    /// Construct a prepared q-ary decoder over weighted `graph`.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::InvalidScheduleSpan`], [`DecodeError::RetainedCountOutOfRange`],
    /// [`DecodeError::ZeroCoefficient`], [`DecodeError::Metric`] (`OrderTooLarge`),
    /// [`DecodeError::GeometryOverflow`], or [`DecodeError::ReserveFailed`].
    pub fn new(
        graph: &'g WeightedTannerGraph<F>,
        algorithm: Algorithm,
        schedule: Schedule,
        max_iterations: u32,
    ) -> Result<Self, DecodeError> {
        validate_schedule(schedule)?;
        let order = field_order::<F>()?;
        validate_algorithm(algorithm, order)?;
        let edges = graph.edge_count() as usize;
        let _ = checked_geometry(edges, order)?;
        let _ = checked_geometry(graph.variable_count() as usize, order)?;
        let _ = checked_geometry(graph.max_check_degree() as usize, order)?;

        let permutations = build_permutations::<F>(
            (0..edges).map(|idx| {
                let eid = EdgeId::new(u32::try_from(idx).expect("validated edge count"));
                graph.edge_coefficient(eid).unwrap_or(Elem::<F>::ZERO)
            }),
            edges,
            order,
        )?;

        Ok(Self {
            graph,
            algorithm,
            schedule,
            max_iterations,
            early_termination: true,
            order,
            permutations,
        })
    }

    /// Allocate a compatible [`Workspace<F>`] for this decoder.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::ReserveFailed`] or [`DecodeError::GeometryOverflow`].
    pub fn workspace(&self) -> Result<Workspace<F>, DecodeError> {
        Workspace::<F>::new(
            self.graph.variable_count() as usize,
            self.graph.edge_count() as usize,
            self.graph.max_check_degree() as usize,
            self.algorithm,
        )
    }

    /// Validate that `workspace` matches this decoder's topology and algorithm.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::IncompatibleWorkspace`] or [`DecodeError::AlgorithmMismatch`].
    pub fn validate_workspace(&self, workspace: &Workspace<F>) -> Result<(), DecodeError> {
        let vars = self.graph.variable_count() as usize;
        let edges = self.graph.edge_count() as usize;
        let max_deg = self.graph.max_check_degree() as usize;
        if workspace.order != self.order
            || workspace.variables != vars
            || workspace.edges != edges
            || workspace.max_check_degree < max_deg
        {
            return Err(DecodeError::IncompatibleWorkspace {
                expected_variables: vars,
                expected_edges: edges,
                got_variables: workspace.variables,
                got_edges: workspace.edges,
            });
        }
        match (self.algorithm, &workspace.scratch.kind) {
            (Algorithm::SumProduct, ScratchKind::Wht { .. })
            | (Algorithm::ExtendedMinSum { .. }, ScratchKind::Ems { .. }) => Ok(()),
            _ => Err(DecodeError::AlgorithmMismatch),
        }
    }

    /// Borrow the weighted factor graph.
    #[inline]
    #[must_use]
    pub const fn graph(&self) -> &'g WeightedTannerGraph<F> {
        self.graph
    }

    /// Configured check-node algorithm.
    #[inline]
    #[must_use]
    pub const fn algorithm(&self) -> Algorithm {
        self.algorithm
    }

    /// Current message-update schedule.
    #[inline]
    #[must_use]
    pub const fn schedule(&self) -> Schedule {
        self.schedule
    }

    /// Replace the update schedule.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::InvalidScheduleSpan`] if `span == 0`.
    pub fn set_schedule(&mut self, schedule: Schedule) -> Result<(), DecodeError> {
        validate_schedule(schedule)?;
        self.schedule = schedule;
        Ok(())
    }

    /// Maximum message-passing iterations.
    #[inline]
    #[must_use]
    pub const fn max_iterations(&self) -> u32 {
        self.max_iterations
    }

    /// Set maximum message-passing iterations.
    #[inline]
    pub fn set_max_iterations(&mut self, max_iterations: u32) {
        self.max_iterations = max_iterations;
    }

    /// Whether early syndrome termination is enabled.
    #[inline]
    #[must_use]
    pub const fn early_termination(&self) -> bool {
        self.early_termination
    }

    /// Enable or disable parity-check early termination.
    #[inline]
    pub fn set_early_termination(&mut self, enabled: bool) {
        self.early_termination = enabled;
    }

    /// Decode `channel` q-ary likelihoods into `workspace` and write hard field symbols into `out`.
    ///
    /// Pre-decode validation failures leave `workspace` and `out` untouched. Mid-decode
    /// [`DecodeError::EmptySupport`] or [`DecodeError::NumericalFailure`] invalidates
    /// `workspace.aposteriori()` (`None`) and leaves `out` untouched.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::LengthMismatch`], [`DecodeError::IncompatibleWorkspace`],
    /// [`DecodeError::AlgorithmMismatch`], [`DecodeError::EmptySupport`], or
    /// [`DecodeError::NumericalFailure`].
    pub fn decode_into(
        &self,
        channel: QaryView<'_, F>,
        workspace: &mut Workspace<F>,
        out: &mut [Elem<F>],
    ) -> Result<DecodeReport, DecodeError> {
        self.validate_workspace(workspace)?;
        let vars = self.graph.variable_count() as usize;
        if channel.rows() != vars {
            return Err(DecodeError::LengthMismatch {
                got: channel.rows(),
                expected: vars,
            });
        }
        if out.len() != vars {
            return Err(DecodeError::LengthMismatch {
                got: out.len(),
                expected: vars,
            });
        }

        workspace.valid_output = false;
        self.initialize(channel, workspace);
        let check_count = self.graph.check_count();
        let mut satisfied = if self.early_termination {
            self.count_satisfied(workspace)
        } else {
            0
        };
        let mut iterations = 0u32;
        if !self.early_termination || satisfied != check_count {
            let ch_slice = channel.as_slice();
            for iteration in 1..=self.max_iterations {
                match self.schedule {
                    Schedule::Flooding => self.flooding_iteration(ch_slice, workspace)?,
                    Schedule::Layered => {
                        self.layered_iteration(ch_slice, workspace, check_count.max(1))?;
                    }
                    Schedule::Shuffled => self.shuffled_iteration(ch_slice, workspace)?,
                    Schedule::LayeredWindow { span } => {
                        let span_u32 = u32::try_from(span).unwrap_or(u32::MAX);
                        self.layered_iteration(ch_slice, workspace, span_u32.max(1))?;
                    }
                }
                iterations = iteration;
                if self.early_termination {
                    satisfied = self.count_satisfied(workspace);
                    if satisfied == check_count {
                        break;
                    }
                }
            }
        }
        if !self.early_termination {
            satisfied = self.count_satisfied(workspace);
        }

        workspace.valid_output = true;
        out.copy_from_slice(&workspace.hard);
        Ok(DecodeReport {
            iterations,
            satisfied_checks: satisfied,
            converged: satisfied == check_count,
        })
    }

    fn initialize(&self, channel: QaryView<'_, F>, workspace: &mut Workspace<F>) {
        workspace.check_message.fill(0.0);
        let ch_slice = channel.as_slice();
        workspace.aposteriori.copy_from_slice(ch_slice);
        channel.hard_into(&mut workspace.hard);
        let topo = self.graph.topology();
        let edges = topo.edge_count() as usize;
        for edge_idx in 0..edges {
            let var = topo
                .edge_variable(EdgeId::new(edge_idx as u32))
                .expect("validated edge") as usize;
            workspace.variable_message[edge_idx * self.order..(edge_idx + 1) * self.order]
                .copy_from_slice(&ch_slice[var * self.order..(var + 1) * self.order]);
        }
    }

    fn flooding_iteration(
        &self,
        channel: &[f32],
        workspace: &mut Workspace<F>,
    ) -> Result<(), DecodeError> {
        for check in 0..self.graph.check_count() {
            self.update_check(check, workspace)?;
        }
        for var in 0..self.graph.variable_count() {
            self.refresh_variable(channel, var, workspace)?;
        }
        Ok(())
    }

    fn layered_iteration(
        &self,
        channel: &[f32],
        workspace: &mut Workspace<F>,
        span: u32,
    ) -> Result<(), DecodeError> {
        let topo = self.graph.topology();
        let check_count = topo.check_count();
        let mut start = 0u32;
        while start < check_count {
            let end = start.saturating_add(span).min(check_count);
            for check in start..end {
                let range = topo.check_edge_range(check).expect("validated check");
                for edge_idx in range.clone() {
                    self.refresh_edge(channel, EdgeId::new(edge_idx as u32), workspace)?;
                }
                self.update_check(check, workspace)?;
                for edge_idx in range {
                    let var = topo
                        .edge_variable(EdgeId::new(edge_idx as u32))
                        .expect("validated edge");
                    self.refresh_posterior(channel, var, workspace)?;
                }
            }
            start = end;
        }
        Ok(())
    }

    fn shuffled_iteration(
        &self,
        channel: &[f32],
        workspace: &mut Workspace<F>,
    ) -> Result<(), DecodeError> {
        let topo = self.graph.topology();
        for var in 0..topo.variable_count() {
            self.refresh_variable(channel, var, workspace)?;
            let var_edges = topo.variable_edges(var).expect("validated variable");
            for &edge in var_edges {
                let check = topo.edge_check(edge).expect("validated edge");
                self.update_check(check, workspace)?;
                let check_range = topo.check_edge_range(check).expect("validated check");
                for affected_edge_idx in check_range {
                    let affected = topo
                        .edge_variable(EdgeId::new(affected_edge_idx as u32))
                        .expect("validated edge");
                    self.refresh_posterior(channel, affected, workspace)?;
                }
            }
        }
        Ok(())
    }

    fn update_check(&self, check: u32, workspace: &mut Workspace<F>) -> Result<(), DecodeError> {
        let topo = self.graph.topology();
        let range = topo.check_edge_range(check).expect("validated check");
        let degree = range.len();
        let slice_range = range.start * self.order..range.end * self.order;
        let incoming = &workspace.variable_message[slice_range.clone()];
        let perms = &self.permutations[slice_range.clone()];
        let outgoing = &mut workspace.check_message[slice_range];
        let order = self.order;
        let edge_start = range.start;

        update_check_with_sink(
            incoming,
            perms,
            CheckShape {
                degree,
                order,
                algorithm: self.algorithm,
                zero_index: usize::try_from(Elem::<F>::ZERO.to_index())
                    .expect("ZERO index fits usize"),
            },
            &mut workspace.scratch,
            |target, row| {
                outgoing[target * order..(target + 1) * order].copy_from_slice(row);
                Ok(())
            },
        )
        .map_err(|err| match err {
            DecodeError::EmptySupport { variable } => DecodeError::EmptySupport {
                variable: topo
                    .edge_variable(EdgeId::new((edge_start + variable) as u32))
                    .map(|v| v as usize)
                    .unwrap_or(variable),
            },
            DecodeError::NumericalFailure { variable } => DecodeError::NumericalFailure {
                variable: topo
                    .edge_variable(EdgeId::new((edge_start + variable) as u32))
                    .map(|v| v as usize)
                    .unwrap_or(variable),
            },
            other => other,
        })
    }

    fn refresh_variable(
        &self,
        channel: &[f32],
        variable: u32,
        workspace: &mut Workspace<F>,
    ) -> Result<(), DecodeError> {
        self.refresh_posterior(channel, variable, workspace)?;
        for &edge in self
            .graph
            .topology()
            .variable_edges(variable)
            .expect("validated variable")
        {
            self.refresh_edge(channel, edge, workspace)?;
        }
        Ok(())
    }

    fn refresh_edge(
        &self,
        channel: &[f32],
        edge: EdgeId,
        workspace: &mut Workspace<F>,
    ) -> Result<(), DecodeError> {
        let topo = self.graph.topology();
        let var = topo.edge_variable(edge).expect("validated edge");
        let var_idx = var as usize;
        let edges = topo.variable_edges(var).expect("validated variable");
        let eidx = edge.get() as usize;
        aggregate_row(
            &channel[var_idx * self.order..(var_idx + 1) * self.order],
            edges,
            &workspace.check_message,
            self.order,
            Some(edge),
            var_idx,
            &mut workspace.variable_message[eidx * self.order..(eidx + 1) * self.order],
        )
    }

    fn refresh_posterior(
        &self,
        channel: &[f32],
        variable: u32,
        workspace: &mut Workspace<F>,
    ) -> Result<(), DecodeError> {
        let var_idx = variable as usize;
        let range = var_idx * self.order..(var_idx + 1) * self.order;
        aggregate_row(
            &channel[range.clone()],
            self.graph
                .topology()
                .variable_edges(variable)
                .expect("validated variable"),
            &workspace.check_message,
            self.order,
            None,
            var_idx,
            &mut workspace.aposteriori[range.clone()],
        )?;
        let decision_idx = argmax_normalized(&workspace.aposteriori[range]);
        workspace.hard[var_idx] =
            Elem::<F>::from_index(decision_idx as u128).expect("decision index fits field order");
        Ok(())
    }

    fn count_satisfied(&self, workspace: &Workspace<F>) -> u32 {
        let mut satisfied = 0u32;
        for check in 0..self.graph.check_count() {
            if self
                .graph
                .eval_check_scalar(check, &workspace.hard)
                .is_zero()
            {
                satisfied += 1;
            }
        }
        satisfied
    }
}

#[inline]
fn validate_schedule(schedule: Schedule) -> Result<(), DecodeError> {
    if matches!(schedule, Schedule::LayeredWindow { span: 0 }) {
        return Err(DecodeError::InvalidScheduleSpan);
    }
    Ok(())
}

fn aggregate_row(
    channel: &[f32],
    edges: &[EdgeId],
    check_message: &[f32],
    order: usize,
    excluded: Option<EdgeId>,
    variable: usize,
    output: &mut [f32],
) -> Result<(), DecodeError> {
    output.copy_from_slice(channel);
    for &edge in edges {
        if excluded == Some(edge) {
            continue;
        }
        let base = (edge.get() as usize) * order;
        for (dst, &src) in output.iter_mut().zip(&check_message[base..base + order]) {
            *dst += src;
        }
    }
    ops::normalize_log(output).map_err(|err| map_metric_err(err, variable))
}

#[inline]
fn argmax_normalized(row: &[f32]) -> usize {
    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = 0usize;
    for (idx, &val) in row.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx
}
