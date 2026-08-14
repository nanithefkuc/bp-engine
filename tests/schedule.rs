use bp_engine::{Decoder, MessageGraph, Schedule, SingleParity};
use sgraph::ExplicitMatrix;

fn coupled_chain() -> MessageGraph {
    let matrix = ExplicitMatrix::new(
        vec![0, 3, 6, 9, 12, 15, 17],
        vec![0, 1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 8, 8, 9, 10, 10, 11],
        12,
    )
    .unwrap();
    MessageGraph::from_explicit(&matrix).unwrap()
}

const CHANNELS: [[f32; 12]; 8] = [
    [2.0, 1.7, -0.4, 1.2, 2.2, 1.5, 1.1, 2.3, 1.4, 1.8, 2.0, 1.6],
    [1.2, -0.6, 1.8, 2.1, 1.3, 0.8, 2.4, 1.5, -0.3, 2.0, 1.7, 1.1],
    [2.1, 1.4, 1.0, -0.5, 1.8, 2.0, 1.2, 0.9, 2.2, 1.6, 1.3, 2.4],
    [1.5, 2.2, -0.8, 1.0, 1.7, -0.2, 2.3, 1.9, 1.1, 2.1, 1.4, 1.8],
    [1.8, 1.1, 2.0, 1.4, -0.7, 2.2, 1.6, 1.3, 2.4, -0.3, 1.9, 1.5],
    [2.3, -0.4, 1.3, 1.8, 2.0, 1.2, -0.5, 2.1, 1.4, 1.7, 2.2, 1.0],
    [1.0, 1.9, 1.5, 2.4, -0.6, 1.3, 1.8, 2.0, 1.1, 1.6, -0.2, 2.2],
    [1.7, 2.0, 1.2, -0.4, 2.3, 1.6, 1.4, 2.1, -0.5, 1.8, 1.0, 2.4],
];

fn decode(schedule: Schedule, channel: &[f32]) -> (Vec<u8>, u32, bool) {
    let mut decoder = Decoder::new(
        coupled_chain(),
        SingleParity::offset_min_sum(0.25),
        schedule,
        20,
    )
    .unwrap();
    let outcome = decoder.decode(channel).unwrap();
    (outcome.hard.to_vec(), outcome.iterations, outcome.converged)
}

#[test]
fn all_schedules_converge_to_flooding_codeword() {
    for channel in CHANNELS {
        let flooding = decode(Schedule::Flooding, &channel);
        assert!(flooding.2);
        for schedule in [
            Schedule::Layered,
            Schedule::Shuffled,
            Schedule::LayeredWindow { span: 2 },
        ] {
            let candidate = decode(schedule, &channel);
            assert!(candidate.2, "{schedule:?}");
            assert_eq!(candidate.0, flooding.0, "{schedule:?}");
        }
    }
}

#[test]
fn layered_and_shuffled_do_not_need_more_iterations_on_average() {
    let flooding: u32 = CHANNELS
        .iter()
        .map(|channel| decode(Schedule::Flooding, channel).1)
        .sum();
    let layered: u32 = CHANNELS
        .iter()
        .map(|channel| decode(Schedule::Layered, channel).1)
        .sum();
    let shuffled: u32 = CHANNELS
        .iter()
        .map(|channel| decode(Schedule::Shuffled, channel).1)
        .sum();
    println!("iteration totals: flooding={flooding}, layered={layered}, shuffled={shuffled}");
    assert!(
        layered <= flooding,
        "layered {layered} > flooding {flooding}"
    );
    assert!(
        shuffled <= flooding,
        "shuffled {shuffled} > flooding {flooding}"
    );
}

#[test]
fn layered_window_matches_full_flooding_on_coupled_chain() {
    for channel in CHANNELS {
        let flooding = decode(Schedule::Flooding, &channel);
        let window = decode(Schedule::LayeredWindow { span: 2 }, &channel);
        assert_eq!(window.0, flooding.0);
        assert_eq!(window.2, flooding.2);
    }
}
