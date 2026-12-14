use bp_engine::binary::{Decoder, SingleParity};
use bp_engine::{DecodeError, DecodeReport, Schedule};
use core::error::Error;
use core::num::NonZeroU32;
use fgraph::generate::ExplicitMatrix;
use fgraph::topology::TannerGraph;
use softmetric::MetricError;

fn tree_graph() -> TannerGraph {
    let matrix = ExplicitMatrix::new(vec![0, 3, 6, 8], vec![0, 1, 2, 2, 3, 4, 4, 5], 6).unwrap();
    TannerGraph::from_explicit(&matrix).unwrap()
}

fn exact_marginals(channel: &[f32]) -> Vec<f32> {
    let mut zero = vec![0.0f64; channel.len()];
    let mut one = vec![0.0f64; channel.len()];
    for word in 0u32..1 << channel.len() {
        let bit = |index: usize| (word >> index) & 1 != 0;
        if bit(0) ^ bit(1) ^ bit(2) || bit(2) ^ bit(3) ^ bit(4) || bit(4) ^ bit(5) {
            continue;
        }
        let exponent: f64 = channel
            .iter()
            .enumerate()
            .map(|(index, &llr)| {
                if bit(index) {
                    -0.5 * f64::from(llr)
                } else {
                    0.5 * f64::from(llr)
                }
            })
            .sum();
        let weight = exponent.exp();
        for index in 0..channel.len() {
            if bit(index) {
                one[index] += weight;
            } else {
                zero[index] += weight;
            }
        }
    }
    zero.iter()
        .zip(one)
        .map(|(&p0, p1)| (p0 / p1).ln() as f32)
        .collect()
}

#[test]
fn tree_sum_product_matches_brute_force_map() {
    let graph = tree_graph();
    let channel = [0.7, -1.1, 0.35, 1.6, -0.4, 0.9];
    let expected = exact_marginals(&channel);
    let mut decoder =
        Decoder::new(&graph, SingleParity::sum_product(), Schedule::Flooding, 8).unwrap();
    decoder.set_early_termination(false);
    let mut ws = decoder.workspace::<f32>().unwrap();
    assert!(ws.aposteriori().is_none());
    assert!(ws.hard_decisions().is_none());

    let mut out = [0u8; 6];
    let report = decoder.decode_into(&channel, &mut ws, &mut out).unwrap();
    assert!(!decoder.early_termination());
    assert_eq!(report.iterations, 8);
    let post = ws.aposteriori().unwrap();
    assert_eq!(ws.hard_decisions().unwrap(), &out);

    for (index, (&actual, &oracle)) in post.iter().zip(&expected).enumerate() {
        assert_eq!(
            actual.is_sign_negative(),
            oracle.is_sign_negative(),
            "bit {index}"
        );
        assert!(
            (actual - oracle).abs() < 3.0e-4,
            "bit {index}: {actual} != {oracle}"
        );
    }
}

#[test]
fn initially_valid_hard_decision_terminates_without_message_passing() {
    let graph = tree_graph();
    let decoder = Decoder::new(
        &graph,
        SingleParity::offset_min_sum(0.25),
        Schedule::Flooding,
        8,
    )
    .unwrap();
    let mut ws = decoder.workspace::<f32>().unwrap();
    let mut out = [0u8; 6];
    let report = decoder.decode_into(&[2.0; 6], &mut ws, &mut out).unwrap();
    assert_eq!(
        report,
        DecodeReport {
            iterations: 0,
            satisfied_checks: 3,
            converged: true,
        }
    );
    assert_eq!(ws.aposteriori().unwrap(), &[2.0; 6]);
}

#[test]
fn syndrome_cadence_larger_than_budget_checks_final_iteration() {
    let graph = tree_graph();
    let channel = [-1.0, 1.0, 1.0, 1.0, 1.0, 1.0];

    let mut every = Decoder::new(
        &graph,
        SingleParity::offset_min_sum(0.25),
        Schedule::Flooding,
        1,
    )
    .unwrap();
    every.set_syndrome_cadence(NonZeroU32::MIN);
    assert_eq!(every.syndrome_cadence(), NonZeroU32::MIN);
    let mut ws1 = every.workspace::<f32>().unwrap();
    let mut out1 = [0u8; 6];
    let r1 = every.decode_into(&channel, &mut ws1, &mut out1).unwrap();

    let mut after_budget = Decoder::new(
        &graph,
        SingleParity::offset_min_sum(0.25),
        Schedule::Flooding,
        1,
    )
    .unwrap();
    after_budget.set_syndrome_cadence(NonZeroU32::new(2).unwrap());
    let mut ws2 = after_budget.workspace::<f32>().unwrap();
    let mut out2 = [0u8; 6];
    let r2 = after_budget
        .decode_into(&channel, &mut ws2, &mut out2)
        .unwrap();
    assert_eq!((out2, r2), (out1, r1));
}

#[test]
fn mismatch_and_nonconvergence_are_distinct_and_transactional() {
    let graph = tree_graph();
    let mut decoder = Decoder::new(
        &graph,
        SingleParity::offset_min_sum(0.25),
        Schedule::Flooding,
        4,
    )
    .unwrap();
    let mut ws = decoder.workspace::<f32>().unwrap();
    let mut out = [9u8; 6];
    decoder.decode_into(&[2.0; 6], &mut ws, &mut out).unwrap();
    let llrs = ws.aposteriori().unwrap().to_vec();
    let hard = ws.hard_decisions().unwrap().to_vec();

    // Wrong channel length leaves workspace and out unchanged.
    assert_eq!(
        decoder.decode_into(&[1.0; 5], &mut ws, &mut out),
        Err(DecodeError::LengthMismatch {
            got: 5,
            expected: 6
        })
    );
    assert_eq!(ws.aposteriori().unwrap(), llrs);
    assert_eq!(ws.hard_decisions().unwrap(), hard);
    assert_eq!(out, hard.as_slice());

    // Wrong output slice length leaves workspace and out unchanged.
    let mut bad_out = [7u8; 5];
    assert_eq!(
        decoder.decode_into(&[2.0; 6], &mut ws, &mut bad_out),
        Err(DecodeError::LengthMismatch {
            got: 5,
            expected: 6
        })
    );
    assert_eq!(bad_out, [7u8; 5]);

    // Incompatible workspace (missing SumProduct scratch / wrong variable count).
    let wrong_sp =
        Decoder::new(&graph, SingleParity::sum_product(), Schedule::Flooding, 2).unwrap();
    assert!(matches!(
        wrong_sp.decode_into(&[2.0; 6], &mut ws, &mut out),
        Err(DecodeError::IncompatibleWorkspace { .. })
    ));

    // Non-convergence is Ok(converged: false), not an Err.
    decoder.set_max_iterations(0);
    assert_eq!(decoder.max_iterations(), 0);
    let r = decoder
        .decode_into(&[-1.0, 1.0, 1.0, 1.0, 1.0, 1.0], &mut ws, &mut out)
        .unwrap();
    assert!(!r.converged);
    assert_eq!(r.iterations, 0);
}

#[test]
fn contradictory_evidence_returns_empty_support_transactionally_across_all_schedules() {
    // Variable 0 is in single-variable checks 0 and 1, or contradictory pair in 3-check cycle:
    // Check 0: v0 ^ v1 = 0, Check 1: v0 ^ v2 = 0.
    // v1 = +inf (bit 0), v2 = -inf (bit 1), v0 = +inf (bit 0) -> check 1 sends -inf to v0 while v0 has +inf!
    let matrix = ExplicitMatrix::new(vec![0, 2, 4], vec![0, 1, 0, 2], 3).unwrap();
    let graph = TannerGraph::from_explicit(&matrix).unwrap();
    let bad_channel = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY];
    let good_channel = [4.0f32, 4.0, 4.0];

    for schedule in [
        Schedule::Flooding,
        Schedule::Layered,
        Schedule::Shuffled,
        Schedule::LayeredWindow { span: 1 },
    ] {
        let mut decoder = Decoder::new(&graph, SingleParity::min_sum(), schedule, 4).unwrap();
        decoder.set_early_termination(false);
        let mut ws = decoder.workspace::<f32>().unwrap();
        let mut out = [0u8; 3];
        decoder
            .decode_into(&good_channel, &mut ws, &mut out)
            .unwrap();
        assert_eq!(out, [0, 0, 0]);
        out = [9, 9, 9];

        let err = decoder
            .decode_into(&bad_channel, &mut ws, &mut out)
            .unwrap_err();
        assert!(
            matches!(err, DecodeError::EmptySupport { .. }),
            "schedule {schedule:?}: {err}"
        );
        // Transactional out slice AND invalidated mid-decode workspace.
        assert_eq!(out, [9, 9, 9]);
        assert!(ws.aposteriori().is_none());
        assert!(ws.hard_decisions().is_none());

        // Valid multi-iteration decodes with +/-inf channel overwrite previous infinite check msgs cleanly.
        let inf_pos = [f32::INFINITY, 2.0, 2.0];
        let rep = decoder.decode_into(&inf_pos, &mut ws, &mut out).unwrap();
        assert!(rep.converged);
        assert_eq!(out, [0, 0, 0]);
        let inf_neg = [f32::NEG_INFINITY, -2.0, -2.0];
        let rep_neg = decoder.decode_into(&inf_neg, &mut ws, &mut out).unwrap();
        assert!(rep_neg.converged);
        assert_eq!(out, [1, 1, 1]);
    }
}

#[test]
fn structural_workspace_reuse_and_schedule_validation() {
    let m1 = ExplicitMatrix::new(vec![0, 3, 6], vec![0, 1, 2, 2, 3, 4], 5).unwrap();
    let g1 = TannerGraph::from_explicit(&m1).unwrap();
    let m2 = ExplicitMatrix::new(vec![0, 3, 6], vec![0, 2, 4, 1, 3, 4], 5).unwrap();
    let g2 = TannerGraph::from_explicit(&m2).unwrap();

    assert_eq!(
        Decoder::new(
            &g1,
            SingleParity::min_sum(),
            Schedule::LayeredWindow { span: 0 },
            4
        )
        .unwrap_err(),
        DecodeError::InvalidScheduleSpan
    );

    let mut d1 = Decoder::new(&g1, SingleParity::min_sum(), Schedule::Flooding, 6).unwrap();
    assert_eq!(d1.schedule(), Schedule::Flooding);
    assert_eq!(d1.max_iterations(), 6);
    assert!(d1.early_termination());
    assert_eq!(d1.syndrome_cadence(), NonZeroU32::new(2).unwrap());
    d1.set_max_iterations(4);
    d1.set_early_termination(false);
    d1.set_syndrome_cadence(NonZeroU32::new(3).unwrap());
    assert_eq!(d1.max_iterations(), 4);
    assert!(!d1.early_termination());
    assert_eq!(d1.syndrome_cadence(), NonZeroU32::new(3).unwrap());
    d1.set_max_iterations(6);
    d1.set_early_termination(true);
    d1.set_syndrome_cadence(NonZeroU32::new(1).unwrap());
    assert_eq!(
        d1.set_schedule(Schedule::LayeredWindow { span: 0 }),
        Err(DecodeError::InvalidScheduleSpan)
    );
    d1.set_schedule(Schedule::Layered).unwrap();

    let d2 = Decoder::new(
        &g2,
        SingleParity::offset_min_sum(0.5),
        Schedule::Shuffled,
        6,
    )
    .unwrap();
    let mut ws = d1.workspace::<f32>().unwrap();
    assert_eq!(ws.variables(), 5);
    assert_eq!(ws.edges(), 6);
    assert_eq!(ws.max_check_degree(), 3);

    let mut out = [0u8; 5];
    assert!(
        d1.decode_into(&[2.0, 2.0, -2.0, 2.0, 2.0], &mut ws, &mut out)
            .unwrap()
            .converged
    );
    #[cfg(feature = "internals")]
    {
        assert_eq!(bp_engine::internals::check_messages(&ws).len(), 6);
        assert_eq!(bp_engine::internals::variable_messages(&ws).len(), 6);
    }
    assert!(
        d2.decode_into(&[2.0, 2.0, 2.0, -1.0, 2.0], &mut ws, &mut out)
            .unwrap()
            .converged
    );
    ws.reset();
    assert!(ws.aposteriori().is_none());

    // Error Display + source() smoke checks across all variants.
    let m_err = MetricError::ImpossibleRow { row: 3 };
    let wrapped = DecodeError::from(m_err);
    assert!(wrapped.source().is_some());
    let all_errors = [
        DecodeError::LengthMismatch {
            got: 3,
            expected: 5,
        },
        DecodeError::IncompatibleWorkspace {
            expected_variables: 5,
            expected_edges: 6,
            got_variables: 4,
            got_edges: 5,
        },
        DecodeError::AlgorithmMismatch,
        DecodeError::InvalidScheduleSpan,
        DecodeError::GeometryOverflow { rows: 2, cols: 3 },
        DecodeError::ReserveFailed { bytes: usize::MAX },
        DecodeError::RetainedCountOutOfRange {
            retained: 9,
            order: 8,
        },
        DecodeError::ZeroCoefficient { edge: 0 },
        DecodeError::EmptySupport { variable: 1 },
        DecodeError::NumericalFailure { variable: 2 },
        wrapped,
    ];
    for err in all_errors {
        assert!(!err.to_string().is_empty());
        assert_eq!(
            err.source().is_some(),
            matches!(err, DecodeError::Metric(_))
        );
    }
}
