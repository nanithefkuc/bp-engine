use bp_engine::{
    DecodeError, Decoder, MessageGraph, Outcome, Schedule, SingleParity, decode_batch,
};
use sgraph::ExplicitMatrix;

fn graph() -> MessageGraph {
    let matrix = ExplicitMatrix::new(
        vec![0, 3, 6, 9, 12],
        vec![0, 1, 2, 2, 3, 4, 1, 4, 5, 0, 3, 5],
        6,
    )
    .unwrap();
    MessageGraph::from_explicit(&matrix).unwrap()
}

fn decoder(schedule: Schedule) -> Decoder<f32, SingleParity> {
    Decoder::new(graph(), SingleParity::offset_min_sum(0.25), schedule, 6).unwrap()
}

#[derive(Debug, PartialEq)]
struct Snapshot {
    aposteriori: Vec<f32>,
    hard: Vec<u8>,
    iterations: u32,
    satisfied_checks: u32,
    converged: bool,
}

impl Snapshot {
    fn from_outcome(outcome: &Outcome<'_, f32>) -> Self {
        Self {
            aposteriori: outcome.aposteriori.to_vec(),
            hard: outcome.hard.to_vec(),
            iterations: outcome.iterations,
            satisfied_checks: outcome.satisfied_checks,
            converged: outcome.converged,
        }
    }
}

fn channels() -> Vec<Vec<f32>> {
    vec![
        vec![1.4, -0.2, 0.8, 1.7, 0.9, 1.1],
        vec![-0.8, 1.2, 0.4, -0.3, 1.6, 0.7],
        vec![0.1, 0.3, -1.4, 0.8, -0.5, 1.9],
        vec![2.0, 1.7, 1.5, 1.2, 0.9, 0.6],
    ]
}

#[test]
fn batch_matches_serial_for_every_schedule() {
    for schedule in [
        Schedule::Flooding,
        Schedule::Layered,
        Schedule::Shuffled,
        Schedule::LayeredWindow { span: 2 },
    ] {
        let channels = channels();
        let mut serial = (0..channels.len())
            .map(|_| decoder(schedule))
            .collect::<Vec<_>>();
        let expected = serial
            .iter_mut()
            .zip(&channels)
            .map(|(decoder, channel)| Snapshot::from_outcome(&decoder.decode(channel).unwrap()))
            .collect::<Vec<_>>();

        let mut batched = (0..channels.len())
            .map(|_| decoder(schedule))
            .collect::<Vec<_>>();
        let actual = decode_batch(&mut batched, &channels)
            .unwrap()
            .iter()
            .map(Snapshot::from_outcome)
            .collect::<Vec<_>>();
        assert_eq!(actual, expected, "schedule={schedule:?}");
    }
}

#[test]
fn batch_input_errors_are_transactional() {
    let mut decoders = vec![decoder(Schedule::Flooding), decoder(Schedule::Flooding)];
    let initial = channels();
    decoders[0].decode(&initial[0]).unwrap();
    decoders[1].decode(&initial[1]).unwrap();
    let before = decoders
        .iter()
        .map(|decoder| {
            (
                decoder.aposteriori().to_vec(),
                decoder.hard_decisions().to_vec(),
            )
        })
        .collect::<Vec<_>>();

    let error = decode_batch(&mut decoders, &initial[..1]).unwrap_err();
    assert_eq!(
        error,
        DecodeError::BatchLenMismatch {
            channels: 1,
            decoders: 2,
        }
    );
    let malformed = vec![initial[2].clone(), vec![0.0; 5]];
    let error = decode_batch(&mut decoders, &malformed).unwrap_err();
    assert_eq!(
        error,
        DecodeError::LlrLenMismatch {
            got: 5,
            expected: 6,
        }
    );

    let after = decoders
        .iter()
        .map(|decoder| {
            (
                decoder.aposteriori().to_vec(),
                decoder.hard_decisions().to_vec(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(after, before);
}

#[test]
fn batch_decoder_states_remain_independent() {
    let channels = channels();
    let mut decoders = vec![decoder(Schedule::Layered), decoder(Schedule::Layered)];
    let outcomes = decode_batch(&mut decoders, &channels[..2]).unwrap();
    let second = Snapshot::from_outcome(&outcomes[1]);
    drop(outcomes);

    decoders[0].decode(&channels[2]).unwrap();
    assert_eq!(decoders[1].aposteriori(), second.aposteriori);
    assert_eq!(decoders[1].hard_decisions(), second.hard);
}
