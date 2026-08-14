#![cfg(feature = "internals")]

use bp_engine::kernel;
use bp_engine::{Decoder, Llr, MessageGraph, Schedule, SingleParity};
use sgraph::ExplicitMatrix;

fn graph() -> MessageGraph {
    MessageGraph::from_explicit(
        &ExplicitMatrix::new(vec![0, 3, 7, 10], vec![0, 2, 5, 1, 2, 4, 6, 0, 3, 6], 7).unwrap(),
    )
    .unwrap()
}

fn check_layout<L: Llr>(channel: &[L], beta: f32) {
    let graph = graph();
    for check in 0..graph.check_count() {
        assert!(graph.check_neighbors(check).is_some());
    }
    for variable in 0..graph.variable_count() {
        let edges = graph.variable_edges(variable).unwrap();
        assert!(edges.windows(2).all(|pair| pair[0] < pair[1]));
    }

    let mut decoder = Decoder::new(
        graph,
        SingleParity::offset_min_sum(beta),
        Schedule::Flooding,
        7,
    )
    .unwrap();
    let alignment = kernel::backend().lane_bytes();
    assert_eq!(decoder.message_alignment(), alignment);
    assert!(decoder.message_buffers_are_aligned());
    let lane_elements = (alignment / core::mem::size_of::<L>()).max(1);
    assert!(
        decoder
            .message_padded_lengths()
            .into_iter()
            .all(|length| length.is_multiple_of(lane_elements))
    );
    assert!(decoder.message_padding_is_neutral());
    decoder.decode(channel).unwrap();
    assert!(decoder.message_padding_is_neutral());
}

#[test]
fn message_buffers_are_lane_aligned_and_neutrally_padded() {
    check_layout::<i8>(&[8, -2, 5, 7, -1, 6, 4], 1.0);
    check_layout::<i16>(&[2048, -512, 1280, 1792, -256, 1536, 1024], 64.0);
    check_layout::<f32>(&[2.0, -0.5, 1.25, 1.75, -0.25, 1.5, 1.0], 0.25);
}
