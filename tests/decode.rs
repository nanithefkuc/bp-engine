use bp_engine::{DecodeError, Decoder, MessageGraph, Schedule, SingleParity};
use core::num::NonZeroU32;
use sgraph::ExplicitMatrix;

fn tree_graph() -> MessageGraph {
    let matrix = ExplicitMatrix::new(vec![0, 3, 6, 8], vec![0, 1, 2, 2, 3, 4, 4, 5], 6).unwrap();
    MessageGraph::from_explicit(&matrix).unwrap()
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
    let channel = [0.7, -1.1, 0.35, 1.6, -0.4, 0.9];
    let expected = exact_marginals(&channel);
    let mut decoder = Decoder::new(
        tree_graph(),
        SingleParity::sum_product(),
        Schedule::Flooding,
        8,
    )
    .unwrap();
    decoder.set_early_termination(false);
    let outcome = decoder.decode(&channel).unwrap();

    for (index, (&actual, &oracle)) in outcome.aposteriori.iter().zip(&expected).enumerate() {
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
    let mut decoder = Decoder::new(
        tree_graph(),
        SingleParity::offset_min_sum(0.25),
        Schedule::Flooding,
        8,
    )
    .unwrap();
    let outcome = decoder.decode(&[2.0; 6]).unwrap();
    assert!(outcome.converged);
    assert_eq!(outcome.iterations, 0);
    assert_eq!(outcome.aposteriori, &[2.0; 6]);
}

#[test]
fn syndrome_cadence_larger_than_budget_checks_final_iteration() {
    let channel = [-1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let mut every = Decoder::new(
        tree_graph(),
        SingleParity::offset_min_sum(0.25),
        Schedule::Flooding,
        1,
    )
    .unwrap();
    every.set_syndrome_cadence(NonZeroU32::MIN);
    let first = every.decode(&channel).unwrap();
    let expected = (first.hard.to_vec(), first.satisfied_checks, first.converged);

    let mut after_budget = Decoder::new(
        tree_graph(),
        SingleParity::offset_min_sum(0.25),
        Schedule::Flooding,
        1,
    )
    .unwrap();
    after_budget.set_syndrome_cadence(NonZeroU32::new(2).unwrap());
    let actual = after_budget.decode(&channel).unwrap();
    assert_eq!(
        (
            actual.hard.to_vec(),
            actual.satisfied_checks,
            actual.converged
        ),
        expected
    );
}

#[test]
fn mismatch_and_nonconvergence_are_distinct_and_transactional() {
    let mut decoder = Decoder::new(
        tree_graph(),
        SingleParity::offset_min_sum(0.25),
        Schedule::Flooding,
        4,
    )
    .unwrap();
    decoder.decode(&[2.0; 6]).unwrap();
    let llrs = decoder.aposteriori().to_vec();
    let hard = decoder.hard_decisions().to_vec();

    let error = decoder.decode(&[1.0; 5]).unwrap_err();
    assert_eq!(
        error,
        DecodeError::LlrLenMismatch {
            got: 5,
            expected: 6,
        }
    );
    assert_eq!(decoder.aposteriori(), llrs);
    assert_eq!(decoder.hard_decisions(), hard);

    decoder.set_max_iterations(0);
    let outcome = decoder.decode(&[-1.0, 1.0, 1.0, 1.0, 1.0, 1.0]).unwrap();
    assert!(!outcome.converged);
    assert_eq!(outcome.iterations, 0);
}
