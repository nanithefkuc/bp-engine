#[cfg(feature = "internals")]
use bp_engine::sum_product_check;
use bp_engine::{
    DecodeError, NonBinaryAlgorithm, NonBinaryDecoder, QaryMessage, Schedule, WeightedMessageGraph,
    extended_min_sum_check,
};
use fgf::{Gf8, gf8};
use sgraph::{CheckId, GraphError, NeighborBuf, NeighborGen, VarId, Weighted};

#[derive(Debug)]
struct RepetitionGraph;

impl NeighborGen for RepetitionGraph {
    type Weight = Weighted<Gf8>;

    fn neighbors(
        &self,
        check: CheckId,
        out: &mut NeighborBuf<Self::Weight>,
    ) -> Result<(), GraphError> {
        out.clear();
        let one = Weighted::new(gf8::Elem::ONE).unwrap();
        match check.get() {
            0 => {
                out.push(VarId::new(0), one);
                out.push(VarId::new(1), one);
            }
            1 => {
                out.push(VarId::new(1), one);
                out.push(VarId::new(2), one);
            }
            value => {
                return Err(GraphError::CheckOutOfRange {
                    check: value,
                    rows: 2,
                });
            }
        }
        Ok(())
    }

    fn max_degree(&self) -> u32 {
        2
    }
}

fn message(seed: usize) -> QaryMessage<Gf8> {
    let values: Vec<f32> = (0..256)
        .map(|symbol| -(((symbol * (seed * 2 + 1) + seed * 17) % 251) as f32) / 19.0)
        .collect();
    QaryMessage::from_log_likelihoods(&values).unwrap()
}

fn peaked(best: u8, runner_up: u8) -> QaryMessage<Gf8> {
    let mut values = vec![-12.0f32; 256];
    values[usize::from(best)] = 0.0;
    values[usize::from(runner_up)] = -1.0;
    QaryMessage::from_log_likelihoods(&values).unwrap()
}

#[cfg(feature = "internals")]
#[test]
fn wht_matches_naive_field_convolution() {
    let incoming = vec![message(1), message(2), message(3), message(4)];
    let coefficients = [
        gf8::Elem::from_raw(1),
        gf8::Elem::from_raw(2),
        gf8::Elem::from_raw(7),
        gf8::Elem::from_raw(29),
    ];
    let wht = sum_product_check(&incoming, &coefficients).unwrap();
    let naive = bp_engine::naive_sum_product_check(&incoming, &coefficients).unwrap();

    for (actual, expected) in wht.iter().zip(&naive) {
        for (&actual, &expected) in actual
            .log_likelihoods()
            .iter()
            .zip(expected.log_likelihoods())
        {
            assert!((actual - expected).abs() < 2.0e-4, "{actual} != {expected}");
        }
    }
}

#[test]
fn full_ems_matches_independent_untruncated_min_sum() {
    let incoming = vec![message(5), message(6), message(7)];
    let coefficients = [
        gf8::Elem::from_raw(1),
        gf8::Elem::from_raw(3),
        gf8::Elem::from_raw(11),
    ];
    let actual = extended_min_sum_check(&incoming, &coefficients, 256).unwrap();

    for target in 0..incoming.len() {
        let mut state = vec![f32::NEG_INFINITY; 256];
        state[0] = 0.0;
        for edge in 0..incoming.len() {
            if edge == target {
                continue;
            }
            let mut next = vec![f32::NEG_INFINITY; 256];
            for (sum, &left) in state.iter().enumerate() {
                if left == f32::NEG_INFINITY {
                    continue;
                }
                let sum = gf8::Elem::from_raw(sum as u8);
                for (symbol, &right) in incoming[edge].log_likelihoods().iter().enumerate() {
                    let weighted = coefficients[edge].mul(gf8::Elem::from_raw(symbol as u8));
                    let destination = sum.add(weighted).to_raw() as usize;
                    next[destination] = next[destination].max(left + right);
                }
            }
            state = next;
        }
        let mut expected = vec![f32::NEG_INFINITY; 256];
        for (symbol, value) in expected.iter_mut().enumerate() {
            let weighted = coefficients[target].mul(gf8::Elem::from_raw(symbol as u8));
            *value = state[weighted.to_raw() as usize];
        }
        let maximum = expected.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for value in &mut expected {
            *value -= maximum;
        }
        assert_eq!(actual[target].log_likelihoods(), expected);
    }
}

#[test]
fn ems_truncation_preserves_dominant_decisions() {
    let incoming = vec![peaked(7, 19), peaked(41, 3), peaked(90, 12), peaked(55, 8)];
    let coefficients = [
        gf8::Elem::from_raw(1),
        gf8::Elem::from_raw(2),
        gf8::Elem::from_raw(7),
        gf8::Elem::from_raw(29),
    ];
    let full = extended_min_sum_check(&incoming, &coefficients, 256).unwrap();
    for retained in [128, 64, 32, 16] {
        let truncated = extended_min_sum_check(&incoming, &coefficients, retained).unwrap();
        for (actual, expected) in truncated.iter().zip(&full) {
            assert_eq!(actual.hard_decision(), expected.hard_decision());
            assert_eq!(
                actual
                    .log_likelihoods()
                    .iter()
                    .filter(|value| value.is_finite())
                    .count(),
                retained
            );
        }
    }
}

#[test]
fn weighted_graph_preserves_coefficients_and_decoder_schedules_agree() {
    let graph = WeightedMessageGraph::from_generator(&RepetitionGraph, 3, 2).unwrap();
    assert_eq!(graph.variable_count(), 3);
    assert_eq!(graph.check_count(), 2);
    assert_eq!(graph.edge_count(), 4);
    assert_eq!(graph.edge_coefficient(0), Some(gf8::Elem::ONE));

    let expected = gf8::Elem::from_raw(0x53);
    let wrong = gf8::Elem::from_raw(0x27);
    let channels = [
        peaked(expected.to_raw(), 1),
        peaked(wrong.to_raw(), expected.to_raw()),
        peaked(expected.to_raw(), 2),
    ];
    let schedules = [
        Schedule::Flooding,
        Schedule::Layered,
        Schedule::Shuffled,
        Schedule::LayeredWindow { span: 1 },
    ];
    for schedule in schedules {
        let mut decoder =
            NonBinaryDecoder::new(graph.clone(), NonBinaryAlgorithm::SumProduct, schedule, 6)
                .unwrap();
        let outcome = decoder.decode(&channels).unwrap();
        assert!(outcome.converged);
        assert_eq!(outcome.hard, [expected; 3]);
        assert_eq!(outcome.message(0).unwrap().len(), 256);
    }
}

#[test]
fn nonbinary_input_errors_are_transactional() {
    let graph = WeightedMessageGraph::from_generator(&RepetitionGraph, 3, 2).unwrap();
    let mut decoder = NonBinaryDecoder::new(
        graph,
        NonBinaryAlgorithm::ExtendedMinSum { retained: 32 },
        Schedule::Flooding,
        4,
    )
    .unwrap();
    let channels = [peaked(0, 1), peaked(0, 1), peaked(0, 1)];
    decoder.decode(&channels).unwrap();
    let posterior = decoder.aposteriori().to_vec();
    let hard = decoder.hard_decisions().to_vec();

    let error = decoder.decode(&channels[..2]).unwrap_err();
    assert_eq!(
        error,
        DecodeError::MessageCountMismatch {
            got: 2,
            expected: 3
        }
    );
    assert_eq!(decoder.aposteriori(), posterior);
    assert_eq!(decoder.hard_decisions(), hard);

    assert!(matches!(
        NonBinaryDecoder::new(
            WeightedMessageGraph::from_generator(&RepetitionGraph, 3, 2).unwrap(),
            NonBinaryAlgorithm::ExtendedMinSum { retained: 0 },
            Schedule::Flooding,
            1,
        ),
        Err(DecodeError::RetainedCountOutOfRange { .. })
    ));
    assert_eq!(
        extended_min_sum_check(&channels[..1], &[gf8::Elem::ZERO], 32).unwrap_err(),
        DecodeError::ZeroCoefficient { edge: 0 }
    );
}
