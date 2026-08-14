use bp_engine::{Decoder, MessageGraph, Schedule, SingleParity};
#[cfg(feature = "internals")]
use bp_engine::{Llr, kernel};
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

#[cfg(feature = "internals")]
fn layered_reference(
    graph: &MessageGraph,
    channel: &[i8],
    iterations: usize,
) -> (Vec<i8>, Vec<i8>, Vec<i8>) {
    let mut variable = (0..graph.edge_count())
        .map(|edge| channel[graph.edge_variable(edge).unwrap() as usize])
        .collect::<Vec<_>>();
    let mut check_messages = vec![0i8; graph.edge_count() as usize];
    let mut posterior = channel.to_vec();
    let mut scratch = vec![0i8; graph.max_check_degree() as usize];

    for _ in 0..iterations {
        let mut row_start = 0usize;
        for check in 0..graph.check_count() {
            let degree = graph.check_neighbors(check).unwrap().len();
            let range = row_start..row_start + degree;
            row_start += degree;
            for (position, edge_index) in range.clone().enumerate() {
                let edge = u32::try_from(edge_index).unwrap();
                let variable_index = graph.edge_variable(edge).unwrap() as usize;
                let mut message = channel[variable_index];
                for &incident in graph.variable_edges(variable_index as u32).unwrap() {
                    if incident != edge {
                        message =
                            <i8 as Llr>::saturating_add(message, check_messages[incident as usize]);
                    }
                }
                variable[edge_index] = message;
                scratch[position] = message;
            }
            kernel::scalar::min_sum_i8(&mut scratch[..degree], 1.0, 1.0);
            for (position, edge_index) in range.enumerate() {
                check_messages[edge_index] = scratch[position];
                let edge = u32::try_from(edge_index).unwrap();
                let variable_index = graph.edge_variable(edge).unwrap() as usize;
                let mut value = channel[variable_index];
                for &incident in graph.variable_edges(variable_index as u32).unwrap() {
                    value = <i8 as Llr>::saturating_add(value, check_messages[incident as usize]);
                }
                posterior[variable_index] = value;
            }
        }
    }
    (check_messages, variable, posterior)
}

#[cfg(feature = "internals")]
#[test]
fn layered_fast_path_matches_naive_messages_at_every_iteration() {
    let graph = coupled_chain();
    let channel = [12, 9, -3, 8, 11, 7, 10, -2, 9, 6, 8, 13];
    for iterations in 1..=6 {
        let expected = layered_reference(&graph, &channel, iterations);
        let mut decoder = Decoder::new(
            graph.clone(),
            SingleParity::offset_min_sum(1.0),
            Schedule::Layered,
            iterations as u32,
        )
        .unwrap();
        decoder.set_early_termination(false);
        let actual_posterior = decoder.decode(&channel).unwrap().aposteriori.to_vec();
        assert_eq!(decoder.check_messages(), expected.0);
        assert_eq!(decoder.variable_messages(), expected.1);
        assert_eq!(actual_posterior, expected.2);
    }
}
