//! Immutable binary belief-propagation decoder plan over `TannerGraph`.

use super::{CheckNode, Workspace, fast};
use crate::schedule::build_shuffled_var_check;
use crate::{DecodeError, DecodeReport, Schedule};
use alloc::boxed::Box;
use core::num::NonZeroU32;
use fgraph::EdgeId;
use fgraph::topology::TannerGraph;
use softmetric::llr::{Evidence, Llr};
use softmetric::ops;

/// Immutable prepared binary belief-propagation decoder borrowing a `TannerGraph`.
///
/// Mutable iteration state lives in [`Workspace<L>`], allowing one `Decoder` to
/// serve concurrent threads or frame-axis batches.
#[derive(Debug)]
pub struct Decoder<'g, C> {
    graph: &'g TannerGraph,
    check: C,
    schedule: Schedule,
    max_iterations: u32,
    early_termination: bool,
    syndrome_cadence: NonZeroU32,
    has_deg1_check: bool,
    shuffled_var_check: Option<Box<[u32]>>,
}

impl<'g, C> Decoder<'g, C> {
    /// Construct a prepared binary decoder over `graph`.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::InvalidScheduleSpan`] if `schedule` is
    /// [`Schedule::LayeredWindow`] with `span == 0`, or
    /// [`DecodeError::ReserveFailed`] if [`Schedule::Shuffled`] lookup allocation
    /// fails.
    pub fn new(
        graph: &'g TannerGraph,
        check: C,
        schedule: Schedule,
        max_iterations: u32,
    ) -> Result<Self, DecodeError> {
        validate_schedule(schedule)?;
        let has_deg1_check = (0..graph.check_count()).any(|check_idx| {
            graph
                .check_edge_range(check_idx)
                .is_some_and(|r| r.len() <= 1)
        });
        let shuffled_var_check = if matches!(schedule, Schedule::Shuffled) {
            Some(build_shuffled_var_check(graph)?)
        } else {
            None
        };
        Ok(Self {
            graph,
            check,
            schedule,
            max_iterations,
            early_termination: true,
            syndrome_cadence: NonZeroU32::new(2).unwrap_or(NonZeroU32::MIN),
            has_deg1_check,
            shuffled_var_check,
        })
    }

    /// Allocate a compatible [`Workspace<L>`] for this decoder.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::ReserveFailed`] if the allocator rejects any buffer.
    pub fn workspace<L: Llr>(&self) -> Result<Workspace<L>, DecodeError>
    where
        C: CheckNode<L>,
    {
        Workspace::new(
            self.graph.variable_count() as usize,
            self.graph.edge_count() as usize,
            self.graph.max_check_degree() as usize,
            self.check.needs_sum_product_scratch(),
        )
    }

    /// Validate that `workspace` satisfies this decoder's structural shape.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::IncompatibleWorkspace`] on variable, edge, degree,
    /// or scratch layout mismatch.
    pub fn validate_workspace<L: Llr>(&self, workspace: &Workspace<L>) -> Result<(), DecodeError>
    where
        C: CheckNode<L>,
    {
        let vars = self.graph.variable_count() as usize;
        let edges = self.graph.edge_count() as usize;
        let max_deg = self.graph.max_check_degree() as usize;
        if workspace.variables != vars
            || workspace.edges != edges
            || workspace.max_check_degree < max_deg
            || (self.check.needs_sum_product_scratch() && workspace.sp_scratch.len() < max_deg * 2)
        {
            return Err(DecodeError::IncompatibleWorkspace {
                expected_variables: vars,
                expected_edges: edges,
                got_variables: workspace.variables,
                got_edges: workspace.edges,
            });
        }
        Ok(())
    }

    /// Borrow the underlying graph topology.
    #[inline]
    #[must_use]
    pub const fn graph(&self) -> &'g TannerGraph {
        self.graph
    }

    /// Borrow the configured check-node rule.
    #[inline]
    #[must_use]
    pub const fn check(&self) -> &C {
        &self.check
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
    /// Returns [`DecodeError::InvalidScheduleSpan`] if `span == 0`, or
    /// [`DecodeError::ReserveFailed`] if [`Schedule::Shuffled`] lookup allocation
    /// fails.
    pub fn set_schedule(&mut self, schedule: Schedule) -> Result<(), DecodeError> {
        validate_schedule(schedule)?;
        if matches!(schedule, Schedule::Shuffled) && self.shuffled_var_check.is_none() {
            self.shuffled_var_check = Some(build_shuffled_var_check(self.graph)?);
        }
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

    /// Whether early syndrome-based termination is enabled.
    #[inline]
    #[must_use]
    pub const fn early_termination(&self) -> bool {
        self.early_termination
    }

    /// Enable or disable syndrome-based early termination.
    #[inline]
    pub fn set_early_termination(&mut self, enabled: bool) {
        self.early_termination = enabled;
    }

    /// Syndrome inspection cadence when early termination is enabled.
    #[inline]
    #[must_use]
    pub const fn syndrome_cadence(&self) -> NonZeroU32 {
        self.syndrome_cadence
    }

    /// Configure how frequently early termination evaluates check satisfaction.
    #[inline]
    pub fn set_syndrome_cadence(&mut self, cadence: NonZeroU32) {
        self.syndrome_cadence = cadence;
    }

    /// Decode `channel` into `workspace` and write hard decisions (`0 | 1`) into `out`.
    ///
    /// Validation errors (`LengthMismatch`, `IncompatibleWorkspace`) leave both
    /// `workspace` and `out` untouched. A mid-decode [`DecodeError::EmptySupport`]
    /// clears workspace output visibility (`aposteriori() == None`) and leaves
    /// `out` completely untouched.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::LengthMismatch`], [`DecodeError::IncompatibleWorkspace`],
    /// or [`DecodeError::EmptySupport`].
    pub fn decode_into<L: Llr>(
        &self,
        channel: &[L],
        workspace: &mut Workspace<L>,
        out: &mut [u8],
    ) -> Result<DecodeReport, DecodeError>
    where
        C: CheckNode<L>,
    {
        self.validate_workspace(workspace)?;
        let expected = self.graph.variable_count() as usize;
        if channel.len() != expected {
            return Err(DecodeError::LengthMismatch {
                got: channel.len(),
                expected,
            });
        }
        if out.len() != expected {
            return Err(DecodeError::LengthMismatch {
                got: out.len(),
                expected,
            });
        }

        workspace.has_output = false;
        if !self.has_deg1_check
            && self.graph.max_variable_degree() <= 65_535
            && let Some(rule) = self.check.single_parity_algorithm()
            && !matches!(self.schedule, Schedule::Shuffled)
        {
            let mut any_inf = false;
            for (dst, &raw) in workspace.channel_cache.iter_mut().zip(channel) {
                let ch = raw.canonicalize();
                any_inf |= ch.is_infinite();
                *dst = ch;
            }
            if !any_inf
                && let Some(report) = fast::decode_finite(
                    self.graph,
                    rule,
                    self.schedule,
                    self.max_iterations,
                    self.early_termination,
                    self.syndrome_cadence,
                    workspace,
                    out,
                )
            {
                return Ok(report);
            }
        }

        self.initialize(channel, workspace);
        let check_count = self.graph.check_count();
        let mut satisfied = if self.early_termination {
            self.check.satisfied_checks(self.graph, &workspace.hard)
        } else {
            0
        };
        let mut iterations = 0u32;
        if !self.early_termination || satisfied != check_count {
            for iteration in 1..=self.max_iterations {
                match self.schedule {
                    Schedule::Flooding => self.flooding_iteration(channel, workspace)?,
                    Schedule::Layered => {
                        self.layered_iteration(channel, workspace, check_count.max(1))?;
                    }
                    Schedule::Shuffled => self.shuffled_iteration(workspace)?,
                    Schedule::LayeredWindow { span } => {
                        let span_u32 = u32::try_from(span).unwrap_or(u32::MAX);
                        self.layered_iteration(channel, workspace, span_u32.max(1))?;
                    }
                }
                iterations = iteration;
                if self.early_termination && iteration.is_multiple_of(self.syndrome_cadence.get()) {
                    satisfied = self.check.satisfied_checks(self.graph, &workspace.hard);
                    if satisfied == check_count {
                        break;
                    }
                }
            }
        }
        if !self.early_termination || !iterations.is_multiple_of(self.syndrome_cadence.get()) {
            satisfied = self.check.satisfied_checks(self.graph, &workspace.hard);
        }

        workspace.has_output = true;
        out.copy_from_slice(&workspace.hard);
        Ok(DecodeReport {
            iterations,
            satisfied_checks: satisfied,
            converged: satisfied == check_count,
        })
    }

    fn initialize<L: Llr>(&self, channel: &[L], workspace: &mut Workspace<L>) {
        workspace.check_message.fill(L::default());
        workspace.check_scratch.fill(L::default());
        for (var_idx, &raw) in channel.iter().enumerate() {
            let ch = raw.canonicalize();
            let neg = ch.is_negative();
            let inf = ch.is_infinite();
            workspace.pos_inf[var_idx] = u32::from(inf && !neg);
            workspace.neg_inf[var_idx] = u32::from(inf && neg);
            workspace.evidence[var_idx] = Evidence::new(ch);
            workspace.aposteriori[var_idx] = ch;
            workspace.hard[var_idx] = u8::from(neg);
            if let Some(edges) = self.graph.variable_edges(var_idx as u32) {
                for &edge in edges {
                    workspace.variable_message[edge.get() as usize] = ch;
                }
            }
        }
    }

    fn flooding_iteration<L: Llr>(
        &self,
        channel: &[L],
        workspace: &mut Workspace<L>,
    ) -> Result<(), DecodeError>
    where
        C: CheckNode<L>,
    {
        let canonical = self.check.output_is_canonical();
        for check in 0..self.graph.check_count() {
            let range = self.graph.check_edge_range(check).expect("validated check");
            let src = &workspace.variable_message[range.clone()];
            let dst = &mut workspace.check_message[range];
            dst.copy_from_slice(src);
            self.check
                .update_with_scratch(dst, &mut workspace.sp_scratch);
            if !canonical {
                ops::canonicalize_in_place(dst);
            }
        }

        let self_corrected = self.check.self_corrected();
        for var in 0..self.graph.variable_count() {
            let var_idx = var as usize;
            let ch = channel[var_idx].canonicalize();
            let ch_neg = ch.is_negative();
            let ch_inf = ch.is_infinite();
            let mut pos_inf = u32::from(ch_inf && !ch_neg);
            let mut neg_inf = u32::from(ch_inf && ch_neg);
            let mut ev = Evidence::new(ch);

            let edges = self.graph.variable_edges(var).expect("validated variable");
            for &edge in edges {
                let incoming = workspace.check_message[edge.get() as usize];
                if incoming.is_infinite() {
                    if incoming.is_negative() {
                        neg_inf += 1;
                    } else {
                        pos_inf += 1;
                    }
                }
                ev.add(incoming);
            }
            if pos_inf > 0 && neg_inf > 0 {
                return Err(DecodeError::EmptySupport { variable: var_idx });
            }

            workspace.pos_inf[var_idx] = pos_inf;
            workspace.neg_inf[var_idx] = neg_inf;
            workspace.evidence[var_idx] = ev;
            let posterior = ev.posterior();
            workspace.aposteriori[var_idx] = posterior;
            workspace.hard[var_idx] = u8::from(posterior.is_negative());

            for &edge in edges {
                let edge_idx = edge.get() as usize;
                let incoming = workspace.check_message[edge_idx];
                let next = ev.excluding(incoming);
                workspace.variable_message[edge_idx] = apply_self_correction(
                    self_corrected,
                    workspace.variable_message[edge_idx],
                    next,
                );
            }
        }
        Ok(())
    }

    fn layered_iteration<L: Llr>(
        &self,
        _channel: &[L],
        workspace: &mut Workspace<L>,
        span: u32,
    ) -> Result<(), DecodeError>
    where
        C: CheckNode<L>,
    {
        let self_corrected = self.check.self_corrected();
        let check_count = self.graph.check_count();
        let mut window_start = 0u32;
        while window_start < check_count {
            let window_end = window_start.saturating_add(span).min(check_count);
            for check in window_start..window_end {
                let range = self.graph.check_edge_range(check).expect("validated check");
                let degree = range.len();
                for (pos, edge_idx) in range.clone().enumerate() {
                    let edge = EdgeId::new(u32::try_from(edge_idx).expect("edge fits u32"));
                    let var_idx = self.graph.edge_variable(edge).expect("validated edge") as usize;
                    let incoming = workspace.check_message[edge_idx];
                    let next = workspace.evidence[var_idx].excluding(incoming);
                    let updated = apply_self_correction(
                        self_corrected,
                        workspace.variable_message[edge_idx],
                        next,
                    );
                    workspace.variable_message[edge_idx] = updated;
                    workspace.check_scratch[pos] = updated;
                }

                let inbox = &mut workspace.check_scratch[..degree];
                self.check
                    .update_with_scratch(inbox, &mut workspace.sp_scratch);
                if !self.check.output_is_canonical() {
                    ops::canonicalize_in_place(inbox);
                }

                for (pos, edge_idx) in range.enumerate() {
                    let edge = EdgeId::new(u32::try_from(edge_idx).expect("edge fits u32"));
                    let var_idx = self.graph.edge_variable(edge).expect("validated edge") as usize;
                    let old_msg = workspace.check_message[edge_idx];
                    let new_msg = workspace.check_scratch[pos];
                    workspace.check_message[edge_idx] = new_msg;
                    workspace.evidence[var_idx].replace(old_msg, new_msg);
                    update_inf_pair(
                        &mut workspace.pos_inf[var_idx],
                        &mut workspace.neg_inf[var_idx],
                        old_msg,
                        new_msg,
                    );
                    if workspace.pos_inf[var_idx] > 0 && workspace.neg_inf[var_idx] > 0 {
                        return Err(DecodeError::EmptySupport { variable: var_idx });
                    }
                    let posterior = workspace.evidence[var_idx].posterior();
                    workspace.aposteriori[var_idx] = posterior;
                    workspace.hard[var_idx] = u8::from(posterior.is_negative());
                }
            }
            window_start = window_end;
        }
        Ok(())
    }

    fn shuffled_iteration<L: Llr>(&self, workspace: &mut Workspace<L>) -> Result<(), DecodeError>
    where
        C: CheckNode<L>,
    {
        let self_corrected = self.check.self_corrected();
        let var_check = self
            .shuffled_var_check
            .as_deref()
            .expect("shuffled schedule initializes var-check lookup");
        let mut edge_pos = 0usize;
        for var in 0..self.graph.variable_count() {
            let var_idx = var as usize;
            if workspace.pos_inf[var_idx] > 0 && workspace.neg_inf[var_idx] > 0 {
                return Err(DecodeError::EmptySupport { variable: var_idx });
            }
            let edges = self.graph.variable_edges(var).expect("validated variable");
            let ev = workspace.evidence[var_idx];
            for &edge in edges {
                let edge_idx = edge.get() as usize;
                let next = ev.excluding(workspace.check_message[edge_idx]);
                workspace.variable_message[edge_idx] = apply_self_correction(
                    self_corrected,
                    workspace.variable_message[edge_idx],
                    next,
                );
            }

            let checks = &var_check[edge_pos..edge_pos + edges.len()];
            edge_pos += edges.len();
            for &check in checks {
                let range = self.graph.check_edge_range(check).expect("validated check");
                let degree = range.len();
                let inbox = &mut workspace.check_scratch[..degree];
                inbox.copy_from_slice(&workspace.variable_message[range.clone()]);
                self.check
                    .update_with_scratch(inbox, &mut workspace.sp_scratch);
                if !self.check.output_is_canonical() {
                    ops::canonicalize_in_place(inbox);
                }

                for (pos, affected_edge_idx) in range.enumerate() {
                    let affected_edge =
                        EdgeId::new(u32::try_from(affected_edge_idx).expect("edge fits u32"));
                    let affected_var = self
                        .graph
                        .edge_variable(affected_edge)
                        .expect("validated edge") as usize;
                    let old_msg = workspace.check_message[affected_edge_idx];
                    let new_msg = workspace.check_scratch[pos];
                    workspace.check_message[affected_edge_idx] = new_msg;
                    workspace.evidence[affected_var].replace(old_msg, new_msg);
                    update_inf_pair(
                        &mut workspace.pos_inf[affected_var],
                        &mut workspace.neg_inf[affected_var],
                        old_msg,
                        new_msg,
                    );
                    if workspace.pos_inf[affected_var] > 0 && workspace.neg_inf[affected_var] > 0 {
                        return Err(DecodeError::EmptySupport {
                            variable: affected_var,
                        });
                    }
                    let posterior = workspace.evidence[affected_var].posterior();
                    workspace.aposteriori[affected_var] = posterior;
                    workspace.hard[affected_var] = u8::from(posterior.is_negative());
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn validate_schedule(schedule: Schedule) -> Result<(), DecodeError> {
    if matches!(schedule, Schedule::LayeredWindow { span: 0 }) {
        return Err(DecodeError::InvalidScheduleSpan);
    }
    Ok(())
}

#[inline]
fn apply_self_correction<L: Llr>(enabled: bool, previous: L, next: L) -> L {
    if enabled
        && previous != L::default()
        && next != L::default()
        && previous.is_negative() != next.is_negative()
    {
        L::default()
    } else {
        next
    }
}

#[inline]
fn update_inf_pair<L: Llr>(pos_inf: &mut u32, neg_inf: &mut u32, old: L, new: L) {
    if old.is_infinite() {
        if old.is_negative() {
            *neg_inf = neg_inf.saturating_sub(1);
        } else {
            *pos_inf = pos_inf.saturating_sub(1);
        }
    }
    if new.is_infinite() {
        if new.is_negative() {
            *neg_inf += 1;
        } else {
            *pos_inf += 1;
        }
    }
}
