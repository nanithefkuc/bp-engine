#![cfg(feature = "internals")]

use bp_engine::kernel::{self, BP_ENGINE_TIERS, Backend};
use bp_engine::{Decoder, Llr, MessageGraph, Schedule, SingleParity};
use sgraph::ExplicitMatrix;

fn fixture(len: usize, seed: u64) -> Vec<i8> {
    let mut state = seed;
    (0..len)
        .map(|index| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15).rotate_left(17)
                ^ state.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            if index.is_multiple_of(47) {
                if state & 1 == 0 { 127 } else { -127 }
            } else {
                let magnitude = i8::try_from((state % 63) + 1).unwrap();
                if state & 2 == 0 {
                    magnitude
                } else {
                    -magnitude
                }
            }
        })
        .collect()
}

#[test]
fn active_backend_matches_scalar_for_lanes_and_tails() {
    for len in 0..=129 {
        for &(normalization, offset) in &[(1.0, 0.0), (1.0, 1.0), (0.75, 0.0), (1.0, 0.25)] {
            let mut expected = fixture(len, 0x4250_4b45_524e_454c ^ len as u64);
            let mut actual = expected.clone();
            let mut forced = expected.clone();
            kernel::scalar::min_sum_i8(&mut expected, normalization, offset);
            kernel::min_sum_i8(&mut actual, normalization, offset);
            kernel::forced_min_sum_i8(&mut forced, normalization, offset);
            assert_eq!(
                actual, expected,
                "len={len}, norm={normalization}, offset={offset}"
            );
            assert_eq!(
                forced, expected,
                "forced len={len}, norm={normalization}, offset={offset}"
            );
        }
    }
}

#[test]
fn packed_and_wide_check_state_twins_are_byte_identical() {
    for len in 0..=257 {
        for &(normalization, offset) in &[(1.0, 0.0), (1.0, 1.0), (0.75, 0.0)] {
            let mut wide = fixture(len, 0x5354_4154_4554_574e ^ len as u64);
            let mut packed = wide.clone();
            kernel::scalar::min_sum_i8_wide_state(&mut wide, normalization, offset);
            kernel::scalar::min_sum_i8(&mut packed, normalization, offset);
            assert_eq!(packed, wide, "len={len}");
        }
    }
}

#[test]
fn active_backend_matches_scalar_for_finite_extrinsic_subtraction() {
    for len in 0..=257 {
        let mut expected = fixture(len, 0x4558_5452_494e_5349 ^ len as u64)
            .into_iter()
            .map(|value| value.clamp(-63, 63))
            .collect::<Vec<_>>();
        let mut actual = expected.clone();
        let incoming = fixture(len, 0x434f_4d50_5245_5353 ^ len as u64)
            .into_iter()
            .map(|value| value.clamp(-63, 63))
            .collect::<Vec<_>>();
        kernel::scalar::extrinsic_sub(&mut expected, &incoming);
        kernel::finite_extrinsic_sub_i8(&mut actual, &incoming);
        assert_eq!(actual, expected, "len={len}");
    }
}

#[test]
fn active_backend_finds_sentinels_in_every_lane_and_tail() {
    for len in 0..=65 {
        let mut values = vec![0i8; len];
        assert!(kernel::all_finite_i8(&values));
        for index in 0..len {
            values[index] = if index.is_multiple_of(2) { 127 } else { -127 };
            assert!(!kernel::all_finite_i8(&values), "len={len}, index={index}");
            values[index] = 0;
        }
    }
}

#[test]
fn forced_backend_is_the_active_supported_tier() {
    assert!(BP_ENGINE_TIERS.contains(&kernel::backend()));
    let Ok(requested) = std::env::var("SIMD_BACKEND") else {
        return;
    };
    let Some(requested) = Backend::from_name(requested.trim()) else {
        return;
    };
    if matches!(
        requested,
        Backend::V3 | Backend::V2 | Backend::V1 | Backend::Scalar
    ) {
        assert_eq!(kernel::backend(), requested);
    }
}

fn graph() -> MessageGraph {
    MessageGraph::from_explicit(
        &ExplicitMatrix::new(
            vec![0, 4, 8, 12, 16, 20],
            vec![0, 1, 2, 3, 2, 3, 4, 5, 0, 4, 6, 7, 1, 5, 7, 8, 3, 6, 8, 9],
            10,
        )
        .unwrap(),
    )
    .unwrap()
}

fn scalar_iterations(
    graph: &MessageGraph,
    channel: &[i8],
    iterations: usize,
) -> (Vec<i8>, Vec<i8>) {
    let edges = graph.edge_count() as usize;
    let mut variable = vec![0i8; edges];
    let mut check = vec![0i8; edges];
    let mut cursor = 0usize;
    for check_index in 0..graph.check_count() {
        for &node in graph.check_neighbors(check_index).unwrap() {
            variable[cursor] = channel[node as usize];
            cursor += 1;
        }
    }

    for _ in 0..iterations {
        let mut start = 0usize;
        for check_index in 0..graph.check_count() {
            let degree = graph.check_neighbors(check_index).unwrap().len();
            let end = start + degree;
            check[start..end].copy_from_slice(&variable[start..end]);
            kernel::scalar::min_sum_i8(&mut check[start..end], 1.0, 1.0);
            start = end;
        }
        for node in 0..graph.variable_count() {
            let node_index = node as usize;
            let incident = graph.variable_edges(node).unwrap();
            let mut posterior = channel[node_index];
            for &edge in incident {
                posterior = <i8 as Llr>::saturating_add(posterior, check[edge as usize]);
            }
            for &edge in incident {
                variable[edge as usize] =
                    <i8 as Llr>::saturating_sub(posterior, check[edge as usize]);
            }
        }
    }
    (check, variable)
}

#[test]
fn decoder_messages_match_scalar_at_every_iteration() {
    let graph = graph();
    let channel = [12, -3, 8, 5, -2, 9, 6, -1, 7, 4];
    for iterations in 1..=6 {
        let expected = scalar_iterations(&graph, &channel, iterations);
        let mut decoder = Decoder::new(
            graph.clone(),
            SingleParity::offset_min_sum(1.0),
            Schedule::Flooding,
            iterations as u32,
        )
        .unwrap();
        decoder.set_early_termination(false);
        decoder.decode(&channel).unwrap();
        assert_eq!(decoder.check_messages(), expected.0);
        assert_eq!(decoder.variable_messages(), expected.1);
    }
}
