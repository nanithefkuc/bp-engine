#[cfg(feature = "parallel")]
use bp_engine::continuous::decode_batch_par_into;
use bp_engine::continuous::{
    CheckEnvelope, CheckNode, CheckScratch, CheckSlabViewMut, Decoder, Gaussian,
    LinearPeriodicCheck, MixtureConfig, MixtureSlabView, MixtureView, decode_batch_into,
};
use bp_engine::{DecodeError, DecodeReport, Schedule};
use core::f64::consts::PI;
use core::num::NonZeroU32;
use fgraph::generate::ExplicitMatrix;
use fgraph::topology::TannerGraph;

fn eval_mixture(mix: &[Gaussian], x: f64) -> f64 {
    let mut total = 0.0;
    for &g in mix {
        let var = g.variance();
        let d = x - g.mean();
        total += g.weight() * (-0.5 * d * d / var).exp() / (2.0 * PI * var).sqrt();
    }
    total
}

fn eval_periodic_mixture(mix: &[Gaussian], period: f64, x: f64) -> f64 {
    let mut total = 0.0;
    for &g in mix {
        let var = g.variance();
        let norm = (2.0 * PI * var).sqrt();
        for z in -12..=12 {
            let shift = f64::from(z) * period;
            let d = x - (g.mean() + shift);
            total += g.weight() * (-0.5 * d * d / var).exp() / norm;
        }
    }
    total
}

#[derive(Debug)]
struct FixedPeriodicCheck {
    period: f64,
    variance: f64,
    mean: f64,
}

impl CheckNode for FixedPeriodicCheck {
    fn update(
        &self,
        _check: u32,
        _config: &MixtureConfig,
        _inbox: MixtureSlabView<'_>,
        outbox: &mut CheckSlabViewMut<'_>,
        _scratch: &mut CheckScratch,
    ) -> Result<(), DecodeError> {
        let msg = [Gaussian::new(1.0, self.mean, self.variance)?];
        for pos in 0..outbox.degree() {
            outbox.set(
                pos,
                CheckEnvelope::Periodic {
                    period: self.period,
                },
                &msg,
            )?;
        }
        Ok(())
    }

    fn check_satisfied(
        &self,
        _check: u32,
        _graph: &TannerGraph,
        _hard: &[f64],
        _tolerance: f64,
    ) -> bool {
        false
    }
}

#[test]
fn linear_periodic_check_matches_quadrature_oracle_on_multimodal_inputs() {
    // Degree 3 check: h0 * x0 + h1 * x1 + h2 * x2 in Z (and pinned == 0).
    let matrix = ExplicitMatrix::new(vec![0, 3], vec![0, 1, 2], 3).unwrap();
    let graph = TannerGraph::from_explicit(&matrix).unwrap();
    let h = [1.0_f64, 0.5_f64, -0.4_f64];
    let config = MixtureConfig::default().with_max_components(16).unwrap();

    // Bimodal non-trivial incoming mixtures on vars 1 and 2.
    let g0 = [Gaussian::new(1.0, 0.0, 0.1).unwrap()];
    let g1 = [
        Gaussian::new(0.6, 0.12, 0.025).unwrap(),
        Gaussian::new(0.4, -0.28, 0.035).unwrap(),
    ];
    let g2 = [
        Gaussian::new(0.7, -0.15, 0.02).unwrap(),
        Gaussian::new(0.3, 0.35, 0.03).unwrap(),
    ];

    let mut in_data = vec![Gaussian::new(1.0, 0.0, 1.0).unwrap(); 3 * 16];
    in_data[0] = g0[0];
    in_data[16..18].copy_from_slice(&g1);
    in_data[32..34].copy_from_slice(&g2);
    let in_len = [1u8, 2u8, 2u8];
    let inbox = MixtureSlabView::from_parts(16, 3, &in_data, &in_len).unwrap();

    let mut out_data = vec![Gaussian::new(1.0, 0.0, 1.0).unwrap(); 3 * 16];
    let mut out_len = [1u8; 3];
    let mut out_env = [CheckEnvelope::Identity; 3];
    let mut scratch = CheckScratch::new(3, &config).unwrap();

    // 1. Periodic check oracle.
    let rule_periodic = LinearPeriodicCheck::new(&graph, Box::new(h)).unwrap();
    {
        let mut outbox =
            CheckSlabViewMut::from_parts(16, 3, &mut out_data, &mut out_len, &mut out_env).unwrap();
        rule_periodic
            .update(0, &config, inbox, &mut outbox, &mut scratch)
            .unwrap();
        let (env0, view0) = outbox.get(0).unwrap();
        assert_eq!(env0, CheckEnvelope::Periodic { period: 1.0 });

        // Exact analytical 4-component periodic convolution for x0 = -(h1*x1 + h2*x2) / h0 (mod 1).
        let mut exact = Vec::new();
        for &a in &g1 {
            for &b in &g2 {
                let nu = -(h[1] * a.mean() + h[2] * b.mean()) / h[0];
                let tau = (h[1] * h[1] * a.variance() + h[2] * h[2] * b.variance()) / (h[0] * h[0]);
                exact.push(Gaussian::new(a.weight() * b.weight(), nu, tau).unwrap());
            }
        }

        // Verify L1 density error over 4096-point quadrature grid on [-0.5, 0.5).
        let grid = 4096usize;
        let dx = 1.0 / (grid as f64);
        let mut l1_err = 0.0;
        let mut quad_integral = 0.0;
        for idx in 0..grid {
            let x = -0.5 + (idx as f64 + 0.5) * dx;
            let p_rule = eval_periodic_mixture(view0.as_slice(), 1.0, x);
            let p_ref = eval_periodic_mixture(&exact, 1.0, x);
            quad_integral += p_rule * dx;
            l1_err += (p_rule - p_ref).abs() * dx;
        }
        assert!((quad_integral - 1.0).abs() < 1e-6);
        assert!(l1_err < 1e-4, "periodic quadrature L1 err = {l1_err}");
    }

    // 2. PinnedZero (Localized) check oracle.
    let rule_pinned =
        LinearPeriodicCheck::with_pinned_checks(&graph, Box::new(h), Box::new([true])).unwrap();
    let mut outbox =
        CheckSlabViewMut::from_parts(16, 3, &mut out_data, &mut out_len, &mut out_env).unwrap();
    rule_pinned
        .update(0, &config, inbox, &mut outbox, &mut scratch)
        .unwrap();
    let (env0, view0) = outbox.get(0).unwrap();
    assert_eq!(env0, CheckEnvelope::Localized);

    let mut exact_loc = Vec::new();
    for &a in &g1 {
        for &b in &g2 {
            let nu = -(h[1] * a.mean() + h[2] * b.mean()) / h[0];
            let tau = (h[1] * h[1] * a.variance() + h[2] * h[2] * b.variance()) / (h[0] * h[0]);
            exact_loc.push(Gaussian::new(a.weight() * b.weight(), nu, tau).unwrap());
        }
    }
    let grid = 4096usize;
    let dx = 4.0 / (grid as f64);
    let mut l1_loc = 0.0;
    for idx in 0..grid {
        let x = -2.0 + (idx as f64 + 0.5) * dx;
        let p_rule = eval_mixture(view0.as_slice(), x);
        let p_ref = eval_mixture(&exact_loc, x);
        l1_loc += (p_rule - p_ref).abs() * dx;
    }
    assert!(l1_loc < 1e-6, "localized quadrature L1 err = {l1_loc}");
}

#[test]
fn variable_node_product_matches_quadrature_and_is_continuous_at_flat_comb_threshold() {
    let matrix = ExplicitMatrix::new(vec![0, 1], vec![0], 1).unwrap();
    let graph = TannerGraph::from_explicit(&matrix).unwrap();
    let config = MixtureConfig::default()
        .with_max_components(16)
        .unwrap()
        .with_max_periodic_radius(16)
        .unwrap();

    // 1. Compare d_v=1 posterior against 4096-point Bayesian product quadrature on [-3.0, 3.0].
    let period = 1.0_f64;
    let chk_mean = 0.25_f64;
    let chk_var = 0.08_f64;
    let obs = [0.35_f64];
    let sigma_sq = 0.22_f64;
    let dec = Decoder::with_config(
        &graph,
        FixedPeriodicCheck {
            period,
            variance: chk_var,
            mean: chk_mean,
        },
        Schedule::Flooding,
        1,
        config,
    )
    .unwrap();
    let mut ws = dec.workspace().unwrap();
    let mut out = [0.0_f64; 1];
    dec.decode_into(&obs, sigma_sq, &mut ws, &mut out).unwrap();
    let post = ws.posterior(0).unwrap();

    let grid = 4096usize;
    let dx = 6.0 / (grid as f64);
    let mut z_norm = 0.0;
    let mut ref_vals = vec![0.0_f64; grid];
    let prior = [Gaussian::new(1.0, obs[0], sigma_sq).unwrap()];
    let chk = [Gaussian::new(1.0, chk_mean, chk_var).unwrap()];
    for (idx, slot) in ref_vals.iter_mut().enumerate() {
        let x = -3.0 + (idx as f64 + 0.5) * dx;
        let val = eval_mixture(&prior, x) * eval_periodic_mixture(&chk, period, x);
        *slot = val;
        z_norm += val * dx;
    }
    let mut l1_post = 0.0;
    for (idx, &ref_v) in ref_vals.iter().enumerate() {
        let x = -3.0 + (idx as f64 + 0.5) * dx;
        let p_dec = eval_mixture(post.as_slice(), x);
        l1_post += (p_dec - ref_v / z_norm).abs() * dx;
    }
    assert!(l1_post < 1e-6, "variable bayesian product L1 = {l1_post}");

    // 2. Boundary continuity across tau_m = 2.0 * P_e^2 even when v_a = 3.0 >> P_e^2 (Audit B regression).
    // If shortcut triggered on v_a + tau_m, tau_m = 0.02 with v_a = 3.0 would collapse falsely.
    let broad_obs = [0.1_f64];
    let dec_sharp = Decoder::with_config(
        &graph,
        FixedPeriodicCheck {
            period: 1.0,
            variance: 0.02,
            mean: 0.35,
        },
        Schedule::Flooding,
        1,
        config,
    )
    .unwrap();
    let mut ws_sharp = dec_sharp.workspace().unwrap();
    dec_sharp
        .decode_into(&broad_obs, 3.0, &mut ws_sharp, &mut out)
        .unwrap();
    assert!(ws_sharp.posterior(0).unwrap().len() >= 2);

    // Continuity across tau_m = 2.0 * P^2: 16-component periodic product density and MAP output
    // match the Poisson flat-comb single-Gaussian shortcut closely across the threshold.
    let p = 0.8_f64;
    let thresh = 2.0 * p * p;
    let mut hard_outs = [0.0_f64; 2];
    let mut posts: [Vec<Gaussian>; 2] = [Vec::new(), Vec::new()];
    for (i, &tau) in [thresh - 1e-6, thresh + 1e-6].iter().enumerate() {
        let d = Decoder::with_config(
            &graph,
            FixedPeriodicCheck {
                period: p,
                variance: tau,
                mean: 0.17,
            },
            Schedule::Flooding,
            1,
            config,
        )
        .unwrap();
        let mut w = d.workspace().unwrap();
        let mut o = [0.0_f64; 1];
        d.decode_into(&[0.25], 0.4, &mut w, &mut o).unwrap();
        hard_outs[i] = o[0];
        posts[i] = w.posterior(0).unwrap().as_slice().to_vec();
    }
    // Fixed-point 2-step EM mode refinement from shifted teeth leaves O((1 - v_post/v_a)^2) mode
    // offset (~1e-3), while the full posterior mixture density is continuous to < 1e-7 L1.
    assert!(
        (hard_outs[0] - hard_outs[1]).abs() < 2e-3,
        "hard mode delta = {}",
        (hard_outs[0] - hard_outs[1]).abs()
    );
    let mut l1_thresh = 0.0;
    for idx in 0..grid {
        let x = -3.0 + (idx as f64 + 0.5) * dx;
        l1_thresh += (eval_mixture(&posts[0], x) - eval_mixture(&posts[1], x)).abs() * dx;
    }
    assert!(
        l1_thresh < 1e-7,
        "flat-comb continuity L1 err = {l1_thresh}"
    );
}

#[test]
fn continuous_decoder_converges_across_all_schedules_and_batch_modes() {
    // 4-var, 4-check unit lower-triangular system with known lattice point x = H^-1 b:
    // H = [1 0 0 0; -0.5 1 0 0; 0.25 -0.5 1 0; 0 0.25 0.5 1], row 3 pinned zero.
    let matrix =
        ExplicitMatrix::new(vec![0, 1, 3, 6, 9], vec![0, 0, 1, 0, 1, 2, 1, 2, 3], 4).unwrap();
    let graph = TannerGraph::from_explicit(&matrix).unwrap();
    let weights: Box<[f64]> = vec![1.0, -0.5, 1.0, 0.25, -0.5, 1.0, 0.25, 0.5, 1.0].into();
    let pinned: Box<[bool]> = vec![false, false, false, true].into();

    // True b = [1, -1, 1, 0] -> x0 = 1, x1 = -0.5, x2 = 0.5, x3 = -0.125.
    let true_x = [1.0, -0.5, 0.5, -0.125];
    let noisy = [1.06, -0.55, 0.44, -0.11];
    let sigma_sq = 0.02;

    let rule =
        LinearPeriodicCheck::with_pinned_checks(&graph, weights.clone(), pinned.clone()).unwrap();
    assert_eq!(rule.weights(), &*weights);
    assert_eq!(rule.pinned_zero(), &*pinned);
    assert_eq!(rule.check_count(), 4);

    for schedule in [
        Schedule::Flooding,
        Schedule::Layered,
        Schedule::Shuffled,
        Schedule::LayeredWindow { span: 2 },
    ] {
        let mut dec = Decoder::new(&graph, rule.clone(), schedule, 16).unwrap();
        dec.set_early_termination(true);
        dec.set_syndrome_cadence(NonZeroU32::new(1).unwrap());
        let mut ws = dec.workspace().unwrap();
        let mut out = [0.0_f64; 4];
        let report = dec
            .decode_into(&noisy, sigma_sq, &mut ws, &mut out)
            .unwrap();
        assert!(
            report.converged,
            "schedule {schedule:?} did not converge: {report:?}"
        );
        for (a, b) in out.iter().zip(&true_x) {
            assert!((a - b).abs() < 0.02, "schedule {schedule:?} got {out:?}");
        }
        assert!(ws.posterior(0).is_some());
        assert!(ws.posterior(4).is_none());
        ws.reset();
        assert!(ws.posterior(0).is_none());
    }

    // Batch serial vs parallel agreement & n = 0 / batch = 0 handling.
    let dec = Decoder::new(&graph, rule, Schedule::Layered, 12).unwrap();
    let batch_obs = [1.06, -0.55, 0.44, -0.11, 0.95, -0.48, 0.52, -0.14];
    let vars = [sigma_sq, sigma_sq];
    let mut wss_ser = [dec.workspace().unwrap(), dec.workspace().unwrap()];
    let mut out_ser = [0.0_f64; 8];
    let mut rep_ser = [DecodeReport {
        iterations: 0,
        satisfied_checks: 0,
        converged: false,
    }; 2];
    decode_batch_into(
        &dec,
        &batch_obs,
        &vars,
        &mut wss_ser,
        &mut out_ser,
        &mut rep_ser,
    )
    .unwrap();
    assert!(rep_ser.iter().all(|r| r.converged));

    #[cfg(feature = "parallel")]
    {
        let mut wss_par = [dec.workspace().unwrap(), dec.workspace().unwrap()];
        let mut out_par = [0.0_f64; 8];
        let mut rep_par = [DecodeReport {
            iterations: 0,
            satisfied_checks: 0,
            converged: false,
        }; 2];
        decode_batch_par_into(
            &dec,
            &batch_obs,
            &vars,
            &mut wss_par,
            &mut out_par,
            &mut rep_par,
        )
        .unwrap();
        assert_eq!(out_ser, out_par);
        assert_eq!(rep_ser, rep_par);
    }
}

#[test]
fn handles_isolated_variables_and_all_error_variants() {
    // Variable 0 has degree 0; variable 1 has degree 5 across 5 checks (check 0 pinned zero).
    let matrix = ExplicitMatrix::new(vec![0, 1, 2, 3, 4, 5], vec![1, 1, 1, 1, 1], 2).unwrap();
    let graph = TannerGraph::from_explicit(&matrix).unwrap();
    let weights: Box<[f64]> = vec![1.0, 1.0, 1.0, 1.0, 1.0].into();
    let pinned: Box<[bool]> = vec![true, false, false, false, false].into();
    let rule = LinearPeriodicCheck::with_pinned_checks(&graph, weights, pinned).unwrap();
    let mut dec = Decoder::new(&graph, rule, Schedule::Flooding, 3).unwrap();
    dec.set_max_iterations(2);
    dec.set_early_termination(false);

    let mut ws = dec.workspace().unwrap();
    let mut out = [9.0_f64; 2];
    let rep = dec
        .decode_into(&[2.25, 0.1], 0.05, &mut ws, &mut out)
        .unwrap();
    assert_eq!(rep.iterations, 2);
    assert!((out[0] - 2.25).abs() < 1e-12);
    assert!(out[1].abs() < 0.05);
    let post0: MixtureView<'_> = ws.posterior(0).unwrap();
    assert_eq!(post0.len(), 1);
    assert!(ws.posterior(2).is_none());

    // Transactional error paths.
    assert_eq!(
        Decoder::new(
            &graph,
            LinearPeriodicCheck::new(&graph, vec![1.0; 5].into()).unwrap(),
            Schedule::LayeredWindow { span: 0 },
            1
        )
        .unwrap_err(),
        DecodeError::InvalidScheduleSpan
    );
    assert_eq!(
        dec.set_schedule(Schedule::LayeredWindow { span: 0 }),
        Err(DecodeError::InvalidScheduleSpan)
    );
    assert_eq!(
        LinearPeriodicCheck::new(&graph, vec![1.0, 0.0, 1.0, 1.0, 1.0].into()).unwrap_err(),
        DecodeError::ZeroCoefficient { edge: 1 }
    );
    assert_eq!(
        LinearPeriodicCheck::new(&graph, vec![1.0, f64::NAN, 1.0, 1.0, 1.0].into()).unwrap_err(),
        DecodeError::NumericalFailure { variable: 1 }
    );
    assert_eq!(
        LinearPeriodicCheck::new(&graph, vec![1.0; 4].into()).unwrap_err(),
        DecodeError::LengthMismatch {
            got: 4,
            expected: 5
        }
    );
    assert_eq!(
        LinearPeriodicCheck::with_pinned_checks(&graph, vec![1.0; 5].into(), vec![false].into())
            .unwrap_err(),
        DecodeError::LengthMismatch {
            got: 1,
            expected: 5
        }
    );

    let mut guarded = [42.0_f64; 2];
    assert_eq!(
        dec.decode_into(&[0.0, 0.0], 0.0, &mut ws, &mut guarded),
        Err(DecodeError::InvalidNoiseVariance)
    );
    assert_eq!(guarded, [42.0; 2]);
    assert_eq!(
        dec.decode_into(&[0.0, f64::INFINITY], 0.1, &mut ws, &mut guarded),
        Err(DecodeError::NumericalFailure { variable: 1 })
    );
    assert_eq!(guarded, [42.0; 2]);
    assert_eq!(
        dec.decode_into(&[0.0], 0.1, &mut ws, &mut guarded),
        Err(DecodeError::LengthMismatch {
            got: 1,
            expected: 2
        })
    );

    let cfg = MixtureConfig::default().with_max_components(8).unwrap();
    let dec_big = Decoder::with_config(
        &graph,
        LinearPeriodicCheck::new(&graph, vec![1.0; 5].into()).unwrap(),
        Schedule::Layered,
        2,
        cfg,
    )
    .unwrap();
    assert!(matches!(
        dec_big.validate_workspace(&ws),
        Err(DecodeError::IncompatibleWorkspace { .. })
    ));

    // Error Display strings remain non-empty and informative.
    assert!(!DecodeError::InvalidNoiseVariance.to_string().is_empty());
    assert!(!DecodeError::InvalidMixtureConfig.to_string().is_empty());
}

#[test]
fn exercises_continuous_api_validation_batch_errors_and_edge_cases() {
    let g = Gaussian::new(0.5, 0.25, 0.5).unwrap();
    assert_eq!(
        MixtureConfig::new(0, 4, 1e-3, 1e-4).unwrap_err(),
        DecodeError::InvalidMixtureConfig
    );
    assert_eq!(
        MixtureConfig::new(4, 4, -1.0, 1e-4).unwrap_err(),
        DecodeError::InvalidMixtureConfig
    );
    let cfg = MixtureConfig::new(6, 4, 1e-3, 1e-4)
        .unwrap()
        .with_tolerances(1e-3, 1e-4)
        .unwrap();
    assert_eq!(cfg.max_components(), 6);
    assert_eq!(cfg.max_periodic_radius(), 4);
    assert!((cfg.syndrome_tolerance() - 1e-3).abs() < 1e-15);
    assert!((cfg.step_tolerance() - 1e-4).abs() < 1e-15);
    assert_eq!(
        cfg.with_tolerances(f64::NAN, 1e-4).unwrap_err(),
        DecodeError::InvalidMixtureConfig
    );

    assert_eq!(
        MixtureView::new(&[]).unwrap_err(),
        DecodeError::InvalidMixtureConfig
    );
    assert_eq!(
        Gaussian::new(0.0, 0.0, 1.0).unwrap_err(),
        DecodeError::InvalidMixtureConfig
    );
    let mv_slice = [g];
    let mv_ok = MixtureView::new(&mv_slice).unwrap();
    assert_eq!(mv_ok.len(), 1);
    assert!(!mv_ok.is_empty());

    let in_data = [g; 6];
    let bad_len = [0u8];
    assert_eq!(
        MixtureSlabView::from_parts(0, 1, &in_data, &[1]).unwrap_err(),
        DecodeError::InvalidMixtureConfig
    );
    assert_eq!(
        MixtureSlabView::from_parts(6, 1, &in_data[..5], &[1]).unwrap_err(),
        DecodeError::LengthMismatch {
            got: 5,
            expected: 6
        }
    );
    assert_eq!(
        MixtureSlabView::from_parts(6, 1, &in_data, &bad_len).unwrap_err(),
        DecodeError::LengthMismatch {
            got: 0,
            expected: 6
        }
    );
    let slab = MixtureSlabView::from_parts(6, 1, &in_data, &[1]).unwrap();
    assert!(slab.get(1).is_none());

    let mut out_data = [g; 6];
    let mut out_len = [1u8; 1];
    let mut out_env = [CheckEnvelope::Identity; 1];
    assert_eq!(
        CheckSlabViewMut::from_parts(0, 1, &mut out_data, &mut out_len, &mut out_env).unwrap_err(),
        DecodeError::InvalidMixtureConfig
    );
    assert_eq!(
        CheckSlabViewMut::from_parts(6, 1, &mut out_data[..5], &mut out_len, &mut out_env)
            .unwrap_err(),
        DecodeError::LengthMismatch {
            got: 5,
            expected: 6
        }
    );
    let mut outbox =
        CheckSlabViewMut::from_parts(6, 1, &mut out_data, &mut out_len, &mut out_env).unwrap();
    assert_eq!(
        outbox.set(1, CheckEnvelope::Localized, &[g]).unwrap_err(),
        DecodeError::LengthMismatch {
            got: 1,
            expected: 1
        }
    );
    assert_eq!(
        outbox.set(0, CheckEnvelope::Localized, &[]).unwrap_err(),
        DecodeError::LengthMismatch {
            got: 0,
            expected: 6
        }
    );
    assert_eq!(
        outbox
            .set(0, CheckEnvelope::Periodic { period: 0.0 }, &[g])
            .unwrap_err(),
        DecodeError::InvalidMixtureConfig
    );

    // Check validation & degree-1 pinned / periodic + check_satisfied bounds + all_flat shortcut.
    let matrix = ExplicitMatrix::new(vec![0, 2, 3], vec![0, 1, 0], 2).unwrap();
    let graph = TannerGraph::from_explicit(&matrix).unwrap();
    let rule = LinearPeriodicCheck::with_pinned_checks(
        &graph,
        Box::new([1.0, 1.0, 2.0]),
        Box::new([false, true]),
    )
    .unwrap();
    assert!(!rule.check_satisfied(9, &graph, &[0.0, 0.0], 1e-3));
    assert!(!rule.check_satisfied(0, &graph, &[0.0], 1e-3));

    let mut flat_scratch = CheckScratch::new(2, &cfg).unwrap();
    let flat_in_data = [Gaussian::new(1.0, 0.0, 3.0).unwrap(); 12];
    let flat_in = MixtureSlabView::from_parts(6, 2, &flat_in_data, &[1, 1]).unwrap();
    let mut flat_out_data = [g; 12];
    let mut flat_out_len = [1u8; 2];
    let mut flat_out_env = [CheckEnvelope::Identity; 2];
    let mut flat_out = CheckSlabViewMut::from_parts(
        6,
        2,
        &mut flat_out_data,
        &mut flat_out_len,
        &mut flat_out_env,
    )
    .unwrap();
    rule.update(0, &cfg, flat_in, &mut flat_out, &mut flat_scratch)
        .unwrap();
    assert_eq!(flat_out.get(0).unwrap().1.len(), 1);
    assert_eq!(
        rule.update(9, &cfg, flat_in, &mut flat_out, &mut flat_scratch)
            .unwrap_err(),
        DecodeError::LengthMismatch {
            got: 9,
            expected: 2
        }
    );
    assert_eq!(
        rule.update(1, &cfg, flat_in, &mut flat_out, &mut flat_scratch)
            .unwrap_err(),
        DecodeError::LengthMismatch {
            got: 2,
            expected: 1
        }
    );
    assert_eq!(
        rule.update(0, &cfg, flat_in, &mut outbox, &mut flat_scratch)
            .unwrap_err(),
        DecodeError::LengthMismatch {
            got: 1,
            expected: 2
        }
    );
    let tiny_data = [g; 2];
    let tiny_in = MixtureSlabView::from_parts(1, 2, &tiny_data, &[1, 1]).unwrap();
    assert!(matches!(
        rule.update(0, &cfg, tiny_in, &mut flat_out, &mut flat_scratch),
        Err(DecodeError::IncompatibleWorkspace { .. })
    ));
    let tiny_cfg = MixtureConfig::default().with_max_components(1).unwrap();
    let mut tiny_scratch = CheckScratch::new(1, &tiny_cfg).unwrap();
    assert!(matches!(
        rule.update(0, &cfg, flat_in, &mut flat_out, &mut tiny_scratch),
        Err(DecodeError::IncompatibleWorkspace { .. })
    ));

    // Degree-1 periodic check update + Decoder getters/setters + cadence > max_iterations.
    let rule_deg1_per = LinearPeriodicCheck::with_pinned_checks(
        &graph,
        Box::new([1.0, 1.0, 2.0]),
        Box::new([false, false]),
    )
    .unwrap();
    let in1 = MixtureSlabView::from_parts(6, 1, &in_data, &[1]).unwrap();
    rule_deg1_per
        .update(1, &cfg, in1, &mut outbox, &mut flat_scratch)
        .unwrap();

    let mut dec = Decoder::with_config(&graph, rule, Schedule::Flooding, 2, cfg).unwrap();
    let _ = dec.check();
    let _ = dec.config();
    assert_eq!(dec.schedule(), Schedule::Flooding);
    assert_eq!(dec.max_iterations(), 2);
    assert!(dec.early_termination());
    dec.set_syndrome_cadence(NonZeroU32::new(5).unwrap());
    assert_eq!(dec.syndrome_cadence().get(), 5);
    dec.set_schedule(Schedule::Layered).unwrap();

    let mut ws = dec.workspace().unwrap();
    assert!(ws.posterior(0).is_none());
    let mut out = [0.0_f64; 2];
    assert_eq!(
        dec.decode_into(&[0.1, 0.2], 0.1, &mut ws, &mut out[..1])
            .unwrap_err(),
        DecodeError::LengthMismatch {
            got: 1,
            expected: 2
        }
    );
    let _nonconv = dec
        .decode_into(&[0.5, 0.5], 0.5, &mut ws, &mut out)
        .unwrap();
    ws.reset();
    assert!(ws.posterior(0).is_none());

    // Batch edge cases (batch == 0, vars == 0, and validation error arms).
    let mut empty_ws: [bp_engine::continuous::Workspace; 0] = [];
    let mut empty_rep: [DecodeReport; 0] = [];
    decode_batch_into(&dec, &[], &[], &mut empty_ws, &mut [], &mut empty_rep).unwrap();
    #[cfg(feature = "parallel")]
    decode_batch_par_into(&dec, &[], &[], &mut empty_ws, &mut [], &mut empty_rep).unwrap();

    let g0 = TannerGraph::from_csr(0, &[0], &[]).unwrap();
    let r0 = LinearPeriodicCheck::new(&g0, Box::new([])).unwrap();
    let d0 = Decoder::new(&g0, r0, Schedule::Flooding, 1).unwrap();
    let mut w0 = [d0.workspace().unwrap()];
    let mut rep0 = [DecodeReport {
        iterations: 0,
        satisfied_checks: 0,
        converged: false,
    }];
    decode_batch_into(&d0, &[], &[0.1], &mut w0, &mut [], &mut rep0).unwrap();
    #[cfg(feature = "parallel")]
    decode_batch_par_into(&d0, &[], &[0.1], &mut w0, &mut [], &mut rep0).unwrap();

    let mut b_ws = [dec.workspace().unwrap()];
    let mut b_rep = [DecodeReport {
        iterations: 0,
        satisfied_checks: 0,
        converged: false,
    }];
    let mut b_out = [0.0_f64; 2];
    assert!(matches!(
        decode_batch_into(&dec, &[0.0, 0.0], &[0.1], &mut b_ws, &mut b_out, &mut []),
        Err(DecodeError::LengthMismatch {
            got: 0,
            expected: 1
        })
    ));
    assert!(matches!(
        decode_batch_into(&dec, &[0.0, 0.0], &[], &mut b_ws, &mut b_out, &mut b_rep),
        Err(DecodeError::LengthMismatch {
            got: 0,
            expected: 1
        })
    ));
    assert!(matches!(
        decode_batch_into(&dec, &[0.0], &[0.1], &mut b_ws, &mut b_out, &mut b_rep),
        Err(DecodeError::LengthMismatch {
            got: 1,
            expected: 2
        })
    ));
    assert!(matches!(
        decode_batch_into(
            &dec,
            &[0.0, 0.0],
            &[0.1],
            &mut b_ws,
            &mut b_out[..1],
            &mut b_rep
        ),
        Err(DecodeError::LengthMismatch {
            got: 1,
            expected: 2
        })
    ));
    assert!(matches!(
        decode_batch_into(&dec, &[0.0, 0.0], &[0.0], &mut b_ws, &mut b_out, &mut b_rep),
        Err(DecodeError::InvalidNoiseVariance)
    ));
    assert!(matches!(
        decode_batch_into(
            &dec,
            &[0.0, f64::NAN],
            &[0.1],
            &mut b_ws,
            &mut b_out,
            &mut b_rep
        ),
        Err(DecodeError::NumericalFailure { variable: 1 })
    ));
}

#[test]
fn layered_window_matches_layered_at_span_1_and_covers_multimodal_localized() {
    let matrix =
        ExplicitMatrix::new(vec![0, 1, 3, 6, 9], vec![0, 0, 1, 0, 1, 2, 1, 2, 3], 4).unwrap();
    let graph = TannerGraph::from_explicit(&matrix).unwrap();
    let weights: Box<[f64]> = vec![1.0, -0.5, 1.0, 0.25, -0.5, 1.0, 0.25, 0.5, 1.0].into();
    let pinned: Box<[bool]> = vec![false, false, false, true].into();
    let rule = LinearPeriodicCheck::with_pinned_checks(&graph, weights, pinned).unwrap();
    let obs = [1.06, -0.55, 0.44, -0.11];

    let mut d_layer = Decoder::new(&graph, rule.clone(), Schedule::Layered, 4).unwrap();
    d_layer.set_early_termination(false);
    let mut d_win1 =
        Decoder::new(&graph, rule.clone(), Schedule::LayeredWindow { span: 1 }, 4).unwrap();
    d_win1.set_early_termination(false);
    let mut w_l = d_layer.workspace().unwrap();
    let mut w_w = d_win1.workspace().unwrap();
    let mut o_l = [0.0; 4];
    let mut o_w = [0.0; 4];
    let rl = d_layer.decode_into(&obs, 0.04, &mut w_l, &mut o_l).unwrap();
    let rw = d_win1.decode_into(&obs, 0.04, &mut w_w, &mut o_w).unwrap();
    assert_eq!(rl, rw);
    for (a, b) in o_l.iter().zip(&o_w) {
        assert!((a - b).abs() < 1e-12);
    }

    // Exercise span > 1 and verify convergence + zero redundant sweep regressions.
    let d_win2 = Decoder::new(&graph, rule, Schedule::LayeredWindow { span: 2 }, 12).unwrap();
    let mut w_w2 = d_win2.workspace().unwrap();
    let mut o_w2 = [0.0; 4];
    let rw2 = d_win2
        .decode_into(&obs, 0.02, &mut w_w2, &mut o_w2)
        .unwrap();
    assert!(rw2.converged);
}

fn snapshot_posteriors(
    ws: &bp_engine::continuous::Workspace,
    vars: usize,
) -> Vec<Vec<(u64, u64, u64)>> {
    (0..vars)
        .map(|v| {
            ws.posterior(v)
                .unwrap()
                .as_slice()
                .iter()
                .map(|g| {
                    (
                        g.weight().to_bits(),
                        g.mean().to_bits(),
                        g.variance().to_bits(),
                    )
                })
                .collect()
        })
        .collect()
}

#[test]
fn continuous_shuffled_set_schedule_round_trip_matches_bit_exact() {
    let matrix =
        ExplicitMatrix::new(vec![0, 1, 3, 6, 9], vec![0, 0, 1, 0, 1, 2, 1, 2, 3], 4).unwrap();
    let graph = TannerGraph::from_explicit(&matrix).unwrap();
    let weights: Box<[f64]> = vec![1.0, -0.5, 1.0, 0.25, -0.5, 1.0, 0.25, 0.5, 1.0].into();
    let pinned: Box<[bool]> = vec![false, false, false, true].into();
    let rule = LinearPeriodicCheck::with_pinned_checks(&graph, weights, pinned).unwrap();
    let obs = [1.06, -0.55, 0.44, -0.11];

    let mut fresh_shuf = Decoder::new(&graph, rule.clone(), Schedule::Shuffled, 4).unwrap();
    fresh_shuf.set_early_termination(false);
    let mut ws_ref = fresh_shuf.workspace().unwrap();
    let mut out_ref = [0.0_f64; 4];
    let rep_ref = fresh_shuf
        .decode_into(&obs, 0.04, &mut ws_ref, &mut out_ref)
        .unwrap();
    let ref_post = snapshot_posteriors(&ws_ref, 4);

    let mut dec = Decoder::new(&graph, rule, Schedule::Flooding, 4).unwrap();
    dec.set_early_termination(false);
    let mut ws = dec.workspace().unwrap();
    let mut out_flood = [0.0_f64; 4];
    let rep_flood = dec
        .decode_into(&obs, 0.04, &mut ws, &mut out_flood)
        .unwrap();
    let flood_post = snapshot_posteriors(&ws, 4);

    assert_eq!(
        dec.set_schedule(Schedule::LayeredWindow { span: 0 }),
        Err(DecodeError::InvalidScheduleSpan)
    );
    assert_eq!(dec.schedule(), Schedule::Flooding);

    // Flooding -> Shuffled
    dec.set_schedule(Schedule::Shuffled).unwrap();
    let mut out_shuf1 = [0.0_f64; 4];
    let rep_shuf1 = dec
        .decode_into(&obs, 0.04, &mut ws, &mut out_shuf1)
        .unwrap();
    assert_eq!(rep_shuf1, rep_ref);
    assert_eq!(out_shuf1.map(f64::to_bits), out_ref.map(f64::to_bits));
    assert_eq!(snapshot_posteriors(&ws, 4), ref_post);

    // Shuffled -> Flooding
    dec.set_schedule(Schedule::Flooding).unwrap();
    let mut out_flood2 = [0.0_f64; 4];
    let rep_flood2 = dec
        .decode_into(&obs, 0.04, &mut ws, &mut out_flood2)
        .unwrap();
    assert_eq!(rep_flood2, rep_flood);
    assert_eq!(out_flood2.map(f64::to_bits), out_flood.map(f64::to_bits));
    assert_eq!(snapshot_posteriors(&ws, 4), flood_post);

    // Flooding -> Shuffled again (reuses cached lookup table)
    dec.set_schedule(Schedule::Shuffled).unwrap();
    let mut out_shuf2 = [0.0_f64; 4];
    let rep_shuf2 = dec
        .decode_into(&obs, 0.04, &mut ws, &mut out_shuf2)
        .unwrap();
    assert_eq!(rep_shuf2, rep_ref);
    assert_eq!(out_shuf2.map(f64::to_bits), out_ref.map(f64::to_bits));
    assert_eq!(snapshot_posteriors(&ws, 4), ref_post);
}

#[test]
fn workspace_reset_clears_posterior_state() {
    let matrix =
        ExplicitMatrix::new(vec![0, 1, 3, 6, 9], vec![0, 0, 1, 0, 1, 2, 1, 2, 3], 4).unwrap();
    let graph = TannerGraph::from_explicit(&matrix).unwrap();
    let weights: Box<[f64]> = vec![1.0, -0.5, 1.0, 0.25, -0.5, 1.0, 0.25, 0.5, 1.0].into();
    let pinned: Box<[bool]> = vec![false, false, false, true].into();
    let rule = LinearPeriodicCheck::with_pinned_checks(&graph, weights, pinned).unwrap();
    let obs = [1.06, -0.55, 0.44, -0.11];

    let dec = Decoder::new(&graph, rule, Schedule::Flooding, 4).unwrap();
    let mut ws = dec.workspace().unwrap();
    let mut out1 = [0.0_f64; 4];
    let rep1 = dec.decode_into(&obs, 0.04, &mut ws, &mut out1).unwrap();
    assert!(ws.posterior(0).is_some());
    let post1 = snapshot_posteriors(&ws, 4);

    ws.reset();
    assert!(ws.posterior(0).is_none());
    assert!(ws.posterior(usize::MAX).is_none());

    let mut out2 = [0.0_f64; 4];
    let rep2 = dec.decode_into(&obs, 0.04, &mut ws, &mut out2).unwrap();
    assert_eq!(rep2, rep1);
    assert_eq!(out2.map(f64::to_bits), out1.map(f64::to_bits));
    assert_eq!(snapshot_posteriors(&ws, 4), post1);
}
