//! Prepared continuous Gaussian-mixture belief-propagation decoder over `TannerGraph`.

use super::check::CheckNode;
use super::mixture::{
    CheckEnvelope, CheckSlabViewMut, Gaussian, MAX_MIXTURE_COMPONENTS, MAX_VARIANCE, MIN_VARIANCE,
    MixtureConfig, MixtureSlabView, map_mode_estimate, multiply_localized_pair,
    multiply_localized_with_check,
};
use super::workspace::Workspace;
use crate::schedule::build_shuffled_var_check;
use crate::{DecodeError, DecodeReport, Schedule};
use alloc::boxed::Box;
use core::num::NonZeroU32;
use fgraph::topology::TannerGraph;

/// Immutable prepared continuous belief-propagation decoder borrowing a [`TannerGraph`].
///
/// Mutable iteration slabs live in [`Workspace`], allowing one `Decoder` to serve
/// concurrent threads and frame-axis batches.
#[derive(Debug)]
pub struct Decoder<'g, C> {
    graph: &'g TannerGraph,
    check: C,
    schedule: Schedule,
    max_iterations: u32,
    early_termination: bool,
    syndrome_cadence: NonZeroU32,
    config: MixtureConfig,
    shuffled_var_check: Option<Box<[u32]>>,
}

impl<'g, C> Decoder<'g, C> {
    /// Construct a prepared continuous decoder over `graph` using default [`MixtureConfig`].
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
        Self::with_config(
            graph,
            check,
            schedule,
            max_iterations,
            MixtureConfig::default(),
        )
    }

    /// Construct a prepared continuous decoder with an explicit validated [`MixtureConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::InvalidScheduleSpan`] if `schedule` is
    /// [`Schedule::LayeredWindow`] with `span == 0`, or
    /// [`DecodeError::ReserveFailed`] if [`Schedule::Shuffled`] lookup allocation
    /// fails.
    pub fn with_config(
        graph: &'g TannerGraph,
        check: C,
        schedule: Schedule,
        max_iterations: u32,
        config: MixtureConfig,
    ) -> Result<Self, DecodeError> {
        if matches!(schedule, Schedule::LayeredWindow { span: 0 }) {
            return Err(DecodeError::InvalidScheduleSpan);
        }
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
            syndrome_cadence: NonZeroU32::new(1).unwrap_or(NonZeroU32::MIN),
            config,
            shuffled_var_check,
        })
    }

    /// Allocate a compatible [`Workspace`] sized for this decoder's graph and [`MixtureConfig`].
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::ReserveFailed`] or [`DecodeError::GeometryOverflow`].
    pub fn workspace(&self) -> Result<Workspace, DecodeError> {
        Workspace::new(
            self.graph.variable_count() as usize,
            self.graph.edge_count() as usize,
            self.graph.max_check_degree() as usize,
            self.graph.max_variable_degree() as usize,
            &self.config,
        )
    }

    /// Validate that `workspace` can execute this decoder without heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`DecodeError::IncompatibleWorkspace`] on structural or mixture-bound mismatch.
    pub fn validate_workspace(&self, workspace: &Workspace) -> Result<(), DecodeError> {
        let vars = self.graph.variable_count() as usize;
        let edges = self.graph.edge_count() as usize;
        let max_chk = self.graph.max_check_degree() as usize;
        let max_var = self.graph.max_variable_degree() as usize;
        if workspace.variables != vars
            || workspace.edges != edges
            || workspace.max_check_degree < max_chk
            || workspace.max_var_degree < max_var
            || workspace.max_components < self.config.max_components()
            || workspace.max_periodic_radius < self.config.max_periodic_radius()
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

    /// Active Gaussian-mixture parameters and stopping tolerances.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> &MixtureConfig {
        &self.config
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
        if matches!(schedule, Schedule::LayeredWindow { span: 0 }) {
            return Err(DecodeError::InvalidScheduleSpan);
        }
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

    /// Whether early syndrome + step-tolerance convergence checks are active.
    #[inline]
    #[must_use]
    pub const fn early_termination(&self) -> bool {
        self.early_termination
    }

    /// Enable or disable early stopping when all checks and step tolerances pass.
    #[inline]
    pub fn set_early_termination(&mut self, enabled: bool) {
        self.early_termination = enabled;
    }

    /// Cadence (in iterations) for early check-satisfaction evaluation.
    #[inline]
    #[must_use]
    pub const fn syndrome_cadence(&self) -> NonZeroU32 {
        self.syndrome_cadence
    }

    /// Set early-termination inspection cadence.
    #[inline]
    pub fn set_syndrome_cadence(&mut self, cadence: NonZeroU32) {
        self.syndrome_cadence = cadence;
    }

    /// Decode real channel observations `observations` with i.i.d. AWGN variance
    /// `noise_variance` (`> 0`), writing hard MAP-mode estimates into `out`.
    ///
    /// Validation errors leave `workspace` and `out` completely untouched. Reaching
    /// `max_iterations` without full check convergence is normal and returns
    /// `Ok(DecodeReport { converged: false, .. })`.
    ///
    /// # Errors
    ///
    /// - [`DecodeError::IncompatibleWorkspace`] if `workspace` does not match the graph/config.
    /// - [`DecodeError::LengthMismatch`] if `observations.len() != vars` or `out.len() != vars`.
    /// - [`DecodeError::InvalidNoiseVariance`] if `noise_variance` is non-finite or `<= 0.0`.
    /// - [`DecodeError::NumericalFailure`] if any observation is non-finite.
    pub fn decode_into(
        &self,
        observations: &[f64],
        noise_variance: f64,
        workspace: &mut Workspace,
        out: &mut [f64],
    ) -> Result<DecodeReport, DecodeError>
    where
        C: CheckNode,
    {
        self.validate_workspace(workspace)?;
        let vars = self.graph.variable_count() as usize;
        if observations.len() != vars {
            return Err(DecodeError::LengthMismatch {
                got: observations.len(),
                expected: vars,
            });
        }
        if out.len() != vars {
            return Err(DecodeError::LengthMismatch {
                got: out.len(),
                expected: vars,
            });
        }
        if !noise_variance.is_finite() || noise_variance <= 0.0 {
            return Err(DecodeError::InvalidNoiseVariance);
        }
        for (variable, &y) in observations.iter().enumerate() {
            if !y.is_finite() {
                return Err(DecodeError::NumericalFailure { variable });
            }
        }

        workspace.has_output = false;
        self.initialize(observations, noise_variance, workspace);

        let check_count = self.graph.check_count();
        let syn_tol = self.config.syndrome_tolerance();
        let step_tol = self.config.step_tolerance();
        let mut satisfied = if self.early_termination {
            self.check
                .satisfied_checks(self.graph, &workspace.hard, syn_tol)
        } else {
            0
        };
        let mut iterations = 0u32;

        if !self.early_termination || (self.max_iterations > 0 && satisfied != check_count) {
            for iteration in 1..=self.max_iterations {
                workspace.prev_hard.copy_from_slice(&workspace.hard);
                match self.schedule {
                    Schedule::Flooding => {
                        self.flooding_iteration(observations, noise_variance, workspace)?;
                    }
                    Schedule::Layered => {
                        self.layered_iteration(observations, noise_variance, workspace, 1)?;
                    }
                    Schedule::Shuffled => {
                        self.shuffled_iteration(observations, noise_variance, workspace)?;
                    }
                    Schedule::LayeredWindow { span } => {
                        let span_u32 = u32::try_from(span).unwrap_or(u32::MAX);
                        self.layered_iteration(
                            observations,
                            noise_variance,
                            workspace,
                            span_u32.max(1),
                        )?;
                    }
                }
                iterations = iteration;
                if self.early_termination && iteration.is_multiple_of(self.syndrome_cadence.get()) {
                    satisfied = self
                        .check
                        .satisfied_checks(self.graph, &workspace.hard, syn_tol);
                    if satisfied == check_count
                        && max_abs_diff(&workspace.hard, &workspace.prev_hard) <= step_tol
                    {
                        break;
                    }
                }
            }
        }
        if !self.early_termination || !iterations.is_multiple_of(self.syndrome_cadence.get()) {
            satisfied = self
                .check
                .satisfied_checks(self.graph, &workspace.hard, syn_tol);
        }

        workspace.has_output = true;
        out.copy_from_slice(&workspace.hard);
        Ok(DecodeReport {
            iterations,
            satisfied_checks: satisfied,
            converged: satisfied == check_count,
        })
    }

    fn initialize(&self, observations: &[f64], noise_variance: f64, workspace: &mut Workspace) {
        let clamped_var = noise_variance.clamp(MIN_VARIANCE, MAX_VARIANCE);
        workspace.chk_env.fill(CheckEnvelope::Identity);
        workspace.chk_len.fill(1);
        workspace.touched_epoch.fill(0);
        workspace.epoch = 0;

        for (var_idx, &raw_y) in observations.iter().enumerate() {
            let y = if raw_y == 0.0 { 0.0 } else { raw_y };
            let prior = Gaussian::new_unchecked(1.0, y, clamped_var);
            let p_start = var_idx * workspace.max_components;
            workspace.posterior[p_start] = prior;
            workspace.posterior_len[var_idx] = 1;
            workspace.hard[var_idx] = y;
            workspace.prev_hard[var_idx] = y;

            if let Some(edges) = self.graph.variable_edges(var_idx as u32) {
                for &edge in edges {
                    let e_idx = edge.get() as usize;
                    workspace.var_msg[e_idx * workspace.max_components] = prior;
                    workspace.var_len[e_idx] = 1;
                }
            }
        }
    }

    fn update_check(&self, check: u32, workspace: &mut Workspace) -> Result<(), DecodeError>
    where
        C: CheckNode,
    {
        let Some(range) = self.graph.check_edge_range(check) else {
            return Ok(());
        };
        let degree = range.len();
        let stride = workspace.max_components;
        let data_start = range.start * stride;
        let data_end = range.end * stride;
        let inbox = MixtureSlabView::from_raw(
            stride,
            degree,
            &workspace.var_msg[data_start..data_end],
            &workspace.var_len[range.clone()],
        );
        let mut outbox = CheckSlabViewMut::from_raw(
            stride,
            degree,
            &mut workspace.chk_msg[data_start..data_end],
            &mut workspace.chk_len[range.clone()],
            &mut workspace.chk_env[range.clone()],
        );
        self.check.update(
            check,
            &self.config,
            inbox,
            &mut outbox,
            &mut workspace.check_scratch,
        )?;
        for e_idx in range {
            if let CheckEnvelope::Periodic { period } = workspace.chk_env[e_idx]
                && workspace.chk_cached_period[e_idx] != period
            {
                workspace.chk_cached_period[e_idx] = period;
                workspace.chk_inv_period[e_idx] = 1.0 / period;
                workspace.chk_neg_ln_period[e_idx] = -period.ln();
            }
        }
        Ok(())
    }

    fn update_variable(
        &self,
        var: u32,
        observations: &[f64],
        noise_variance: f64,
        workspace: &mut Workspace,
    ) {
        let var_idx = var as usize;
        let y = if observations[var_idx] == 0.0 {
            0.0
        } else {
            observations[var_idx]
        };
        let prior_var = noise_variance.clamp(MIN_VARIANCE, MAX_VARIANCE);
        let sigma0_sq = noise_variance.clamp(MIN_VARIANCE, MAX_VARIANCE * 0.5);
        let half_var = (2.0 * sigma0_sq).clamp(MIN_VARIANCE, MAX_VARIANCE);
        let max_comp = self.config.max_components();
        let stride = workspace.max_components;
        let edges = self.graph.variable_edges(var).expect("validated variable");
        let degree = edges.len();

        let dummy = Gaussian::new_unchecked(1.0, 0.0, 1.0);
        let mut staged = [dummy; MAX_MIXTURE_COMPONENTS];

        if degree == 0 {
            staged[0] = Gaussian::new_unchecked(1.0, y, prior_var);
            workspace.stage_posterior(var_idx, &staged, 1);
            workspace.hard[var_idx] = y;
            return;
        }

        if degree == 1 {
            let e_idx = edges[0].get() as usize;
            let prior = Gaussian::new_unchecked(1.0, y, prior_var);
            workspace.var_msg[e_idx * stride] = prior;
            workspace.var_len[e_idx] = 1;

            let chk_len = usize::from(workspace.chk_len[e_idx]);
            let chk_start = e_idx * stride;
            let post_len = multiply_localized_with_check(
                &[prior],
                &workspace.chk_msg[chk_start..chk_start + chk_len],
                workspace.chk_env[e_idx],
                Some((
                    workspace.chk_inv_period[e_idx],
                    workspace.chk_neg_ln_period[e_idx],
                )),
                &self.config,
                &mut workspace.check_scratch.log_raw,
                &mut workspace.check_scratch.raw,
                &mut staged,
            );
            workspace.stage_posterior(var_idx, &staged, post_len);
            workspace.hard[var_idx] = map_mode_estimate(&staged[..post_len]);
            return;
        }

        let half_prior = Gaussian::new_unchecked(1.0, y, half_var);
        let log_raw = &mut workspace.check_scratch.log_raw;
        let raw_buf = &mut workspace.check_scratch.raw;

        workspace.var_prefix[0] = half_prior;
        workspace.var_prefix_len[0] = 1;
        for (k, &edge) in edges[..degree - 1].iter().enumerate() {
            let e_idx = edge.get() as usize;
            let prev_len = usize::from(workspace.var_prefix_len[k]);
            let prev_off = k * stride;
            let chk_len = usize::from(workspace.chk_len[e_idx]);
            let chk_off = e_idx * stride;
            let new_len = multiply_localized_with_check(
                &workspace.var_prefix[prev_off..prev_off + prev_len],
                &workspace.chk_msg[chk_off..chk_off + chk_len],
                workspace.chk_env[e_idx],
                Some((
                    workspace.chk_inv_period[e_idx],
                    workspace.chk_neg_ln_period[e_idx],
                )),
                &self.config,
                log_raw,
                raw_buf,
                &mut staged,
            );
            let next_off = (k + 1) * stride;
            workspace.var_prefix[next_off..next_off + new_len].copy_from_slice(&staged[..new_len]);
            workspace.var_prefix_len[k + 1] = u8::try_from(new_len).expect("new_len <= 16");
        }

        workspace.var_suffix[degree * stride] = half_prior;
        workspace.var_suffix_len[degree] = 1;
        for k in (1..degree).rev() {
            let e_idx = edges[k].get() as usize;
            let prev_len = usize::from(workspace.var_suffix_len[k + 1]);
            let prev_off = (k + 1) * stride;
            let chk_len = usize::from(workspace.chk_len[e_idx]);
            let chk_off = e_idx * stride;
            let new_len = multiply_localized_with_check(
                &workspace.var_suffix[prev_off..prev_off + prev_len],
                &workspace.chk_msg[chk_off..chk_off + chk_len],
                workspace.chk_env[e_idx],
                Some((
                    workspace.chk_inv_period[e_idx],
                    workspace.chk_neg_ln_period[e_idx],
                )),
                &self.config,
                log_raw,
                raw_buf,
                &mut staged,
            );
            let next_off = k * stride;
            workspace.var_suffix[next_off..next_off + new_len].copy_from_slice(&staged[..new_len]);
            workspace.var_suffix_len[k] = u8::try_from(new_len).expect("new_len <= 16");
        }

        for (k, &edge) in edges.iter().enumerate() {
            let p_off = k * stride;
            let p_len = usize::from(workspace.var_prefix_len[k]);
            let s_off = (k + 1) * stride;
            let s_len = usize::from(workspace.var_suffix_len[k + 1]);
            let ext_len = multiply_localized_pair(
                &workspace.var_prefix[p_off..p_off + p_len],
                &workspace.var_suffix[s_off..s_off + s_len],
                max_comp,
                log_raw,
                raw_buf,
                &mut staged,
            );
            let e_idx = edge.get() as usize;
            workspace.var_msg[e_idx * stride..e_idx * stride + ext_len]
                .copy_from_slice(&staged[..ext_len]);
            workspace.var_len[e_idx] = u8::try_from(ext_len).expect("ext_len <= 16");
        }

        let last = degree - 1;
        let p_off = last * stride;
        let p_len = usize::from(workspace.var_prefix_len[last]);
        let s_off = last * stride;
        let s_len = usize::from(workspace.var_suffix_len[last]);
        let post_len = multiply_localized_pair(
            &workspace.var_prefix[p_off..p_off + p_len],
            &workspace.var_suffix[s_off..s_off + s_len],
            max_comp,
            log_raw,
            raw_buf,
            &mut staged,
        );
        workspace.stage_posterior(var_idx, &staged, post_len);
        workspace.hard[var_idx] = map_mode_estimate(&staged[..post_len]);
    }

    fn flooding_iteration(
        &self,
        observations: &[f64],
        noise_variance: f64,
        workspace: &mut Workspace,
    ) -> Result<(), DecodeError>
    where
        C: CheckNode,
    {
        for check in 0..self.graph.check_count() {
            self.update_check(check, workspace)?;
        }
        for var in 0..self.graph.variable_count() {
            self.update_variable(var, observations, noise_variance, workspace);
        }
        Ok(())
    }

    fn layered_iteration(
        &self,
        observations: &[f64],
        noise_variance: f64,
        workspace: &mut Workspace,
        span: u32,
    ) -> Result<(), DecodeError>
    where
        C: CheckNode,
    {
        let check_count = self.graph.check_count();
        let mut window_start = 0u32;
        while window_start < check_count {
            let window_end = window_start.saturating_add(span).min(check_count);
            for check in window_start..window_end {
                self.update_check(check, workspace)?;
            }
            workspace.epoch = workspace.epoch.wrapping_add(1);
            if workspace.epoch == 0 {
                workspace.touched_epoch.fill(0);
                workspace.epoch = 1;
            }
            let epoch = workspace.epoch;
            for check in window_start..window_end {
                if let Some(neighbors) = self.graph.check_neighbors(check) {
                    for &var in neighbors {
                        let var_idx = var as usize;
                        if workspace.touched_epoch[var_idx] != epoch {
                            workspace.touched_epoch[var_idx] = epoch;
                            self.update_variable(var, observations, noise_variance, workspace);
                        }
                    }
                }
            }
            window_start = window_end;
        }
        Ok(())
    }

    fn shuffled_iteration(
        &self,
        observations: &[f64],
        noise_variance: f64,
        workspace: &mut Workspace,
    ) -> Result<(), DecodeError>
    where
        C: CheckNode,
    {
        let var_check = self
            .shuffled_var_check
            .as_deref()
            .expect("shuffled schedule initializes var-check lookup");
        let mut edge_pos = 0usize;
        for var in 0..self.graph.variable_count() {
            self.update_variable(var, observations, noise_variance, workspace);
            let edge_count = self
                .graph
                .variable_edges(var)
                .map_or(0, |edges| edges.len());
            let checks = &var_check[edge_pos..edge_pos + edge_count];
            edge_pos += edge_count;
            for &check in checks {
                self.update_check(check, workspace)?;
            }
            if edge_count > 0 {
                self.update_variable(var, observations, noise_variance, workspace);
            }
        }
        Ok(())
    }
}

#[inline]
fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    let mut best = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = (x - y).abs();
        if d > best {
            best = d;
        }
    }
    best
}
