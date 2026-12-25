use bp_engine::Schedule;
use bp_engine::binary::{Decoder, SingleParity};
use fgraph::generate::ExplicitMatrix;
use fgraph::topology::TannerGraph;
use softmetric::llr::{Evidence, Llr};
use softmetric::ops;

fn coupled_chain() -> TannerGraph {
    let matrix = ExplicitMatrix::new(
        vec![0, 4, 8, 12, 16],
        vec![0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7, 8, 9],
        10,
    )
    .unwrap();
    TannerGraph::from_explicit(&matrix).unwrap()
}

fn oracle_decode<L: Llr>(
    graph: &TannerGraph,
    channel: &[L],
    check: &impl bp_engine::binary::CheckNode<L>,
    schedule: Schedule,
    iterations: u32,
) -> Vec<L> {
    let vars = graph.variable_count() as usize;
    let edges = graph.edge_count() as usize;
    let max_deg = graph.max_check_degree() as usize;

    let mut check_msg = vec![L::default(); edges];
    let mut var_msg = vec![L::default(); edges];
    let mut evidence: Vec<Evidence<L>> = channel.iter().map(|&c| Evidence::new(c)).collect();
    let mut scratch = vec![L::default(); max_deg];
    let mut posterior: Vec<L> = channel.iter().map(|&c| c.canonicalize()).collect();

    for (e, slot) in var_msg.iter_mut().enumerate() {
        let v = graph.edge_variable(fgraph::EdgeId::new(e as u32)).unwrap() as usize;
        *slot = channel[v].canonicalize();
    }

    for _ in 0..iterations {
        match schedule {
            Schedule::Flooding => {
                for c in 0..graph.check_count() {
                    let r = graph.check_edge_range(c).unwrap();
                    let d = r.len();
                    scratch[..d].copy_from_slice(&var_msg[r.clone()]);
                    check.update(&mut scratch[..d]);
                    check_msg[r].copy_from_slice(&scratch[..d]);
                }
                for v in 0..vars {
                    let mut ev = Evidence::new(channel[v]);
                    for &edge in graph.variable_edges(v as u32).unwrap() {
                        ev.add(check_msg[edge.get() as usize]);
                    }
                    posterior[v] = ev.posterior();
                    for &edge in graph.variable_edges(v as u32).unwrap() {
                        let eidx = edge.get() as usize;
                        let next = ev.excluding(check_msg[eidx]);
                        var_msg[eidx] = if check.self_corrected()
                            && var_msg[eidx] != L::default()
                            && next != L::default()
                            && var_msg[eidx].is_negative() != next.is_negative()
                        {
                            L::default()
                        } else {
                            next
                        };
                    }
                    evidence[v] = ev;
                }
            }
            Schedule::Layered | Schedule::LayeredWindow { .. } => {
                for c in 0..graph.check_count() {
                    let r = graph.check_edge_range(c).unwrap();
                    let d = r.len();
                    for (pos, eidx) in r.clone().enumerate() {
                        let v = graph
                            .edge_variable(fgraph::EdgeId::new(eidx as u32))
                            .unwrap() as usize;
                        let next = evidence[v].excluding(check_msg[eidx]);
                        var_msg[eidx] = if check.self_corrected()
                            && var_msg[eidx] != L::default()
                            && next != L::default()
                            && var_msg[eidx].is_negative() != next.is_negative()
                        {
                            L::default()
                        } else {
                            next
                        };
                        scratch[pos] = var_msg[eidx];
                    }
                    check.update(&mut scratch[..d]);
                    for (pos, eidx) in r.enumerate() {
                        let v = graph
                            .edge_variable(fgraph::EdgeId::new(eidx as u32))
                            .unwrap() as usize;
                        let old = check_msg[eidx];
                        let new = scratch[pos];
                        check_msg[eidx] = new;
                        evidence[v].replace(old, new);
                        posterior[v] = evidence[v].posterior();
                    }
                }
            }
            Schedule::Shuffled => {
                for v in 0..vars {
                    for &edge in graph.variable_edges(v as u32).unwrap() {
                        let eidx = edge.get() as usize;
                        let next = evidence[v].excluding(check_msg[eidx]);
                        var_msg[eidx] = if check.self_corrected()
                            && var_msg[eidx] != L::default()
                            && next != L::default()
                            && var_msg[eidx].is_negative() != next.is_negative()
                        {
                            L::default()
                        } else {
                            next
                        };
                    }
                    for &edge in graph.variable_edges(v as u32).unwrap() {
                        let c = graph.edge_check(edge).unwrap();
                        let r = graph.check_edge_range(c).unwrap();
                        let d = r.len();
                        scratch[..d].copy_from_slice(&var_msg[r.clone()]);
                        check.update(&mut scratch[..d]);
                        for (pos, aidx) in r.enumerate() {
                            let av = graph
                                .edge_variable(fgraph::EdgeId::new(aidx as u32))
                                .unwrap() as usize;
                            let old = check_msg[aidx];
                            let new = scratch[pos];
                            check_msg[aidx] = new;
                            evidence[av].replace(old, new);
                            posterior[av] = evidence[av].posterior();
                        }
                    }
                }
            }
        }
    }
    posterior
}

#[test]
fn all_four_schedules_match_widened_evidence_oracle_even_under_saturation() {
    let graph = coupled_chain();
    // Large i8 channel values force intermediate saturation on shared variables.
    let channel: [i8; 10] = [55, 42, -12, 38, 50, 44, -9, 41, 48, 52];

    for check in [
        SingleParity::offset_min_sum(1.0),
        SingleParity::self_corrected_min_sum(1.0),
        SingleParity::sum_product(),
    ] {
        for schedule in [
            Schedule::Flooding,
            Schedule::Layered,
            Schedule::Shuffled,
            Schedule::LayeredWindow { span: 2 },
        ] {
            for iterations in [1u32, 3, 6] {
                let mut decoder = Decoder::new(&graph, check, schedule, iterations).unwrap();
                decoder.set_early_termination(false);
                let mut ws = decoder.workspace::<i8>().unwrap();
                let mut out = [0u8; 10];
                decoder.decode_into(&channel, &mut ws, &mut out).unwrap();

                let expected = oracle_decode(&graph, &channel, &check, schedule, iterations);
                assert_eq!(
                    ws.aposteriori().unwrap(),
                    expected.as_slice(),
                    "schedule={schedule:?} check={check:?} iterations={iterations}"
                );
            }
        }
    }

    // Layered fast check consistency across `softmetric::ops`.
    let mut tmp = [20i8, -10, 15, 25];
    ops::min_sum_extrinsic(&mut tmp, 1.0, 1.0);
    assert_eq!(tmp, [-9, 14, -9, -9]);
}

#[test]
fn fast_path_matches_evidence_oracle_across_types_rules_and_high_degree() {
    let graph = coupled_chain();
    let ch_i16: [i16; 10] = [1200, -400, 950, 1100, -300, 880, 1300, 750, -500, 1050];
    let ch_f32_small: [f32; 10] = [1.8, -0.7, 2.2, 1.5, 0.0, 1.9, -1.2, 2.5, 1.4, 2.0];
    let ch_f32_mid: [f32; 10] = [14.0, 15.0, -13.0, 16.0, 14.5, 13.5, 18.0, 12.0, -14.0, 15.0];
    let ch_f32_hi: [f32; 10] = [34.0, 35.0, 32.0, 36.0, 33.0, 31.0, 38.0, 34.0, 35.0, 37.0];

    for check in [
        SingleParity::min_sum(),
        SingleParity::normalized_min_sum(0.75),
        SingleParity::offset_min_sum(0.5),
        SingleParity::self_corrected_min_sum(0.5),
    ] {
        for schedule in [
            Schedule::Flooding,
            Schedule::Layered,
            Schedule::LayeredWindow { span: 2 },
        ] {
            let mut dec_i16 = Decoder::new(&graph, check, schedule, 3).unwrap();
            dec_i16.set_early_termination(false);
            let mut ws16 = dec_i16.workspace::<i16>().unwrap();
            let mut out16 = [0u8; 10];
            dec_i16.decode_into(&ch_i16, &mut ws16, &mut out16).unwrap();
            assert_eq!(
                ws16.aposteriori().unwrap(),
                oracle_decode(&graph, &ch_i16, &check, schedule, 3).as_slice(),
                "i16 {check:?} {schedule:?}"
            );

            let mut dec_f32 = Decoder::new(&graph, check, schedule, 3).unwrap();
            dec_f32.set_early_termination(false);
            let mut ws32 = dec_f32.workspace::<f32>().unwrap();
            let mut out32 = [0u8; 10];
            dec_f32
                .decode_into(&ch_f32_small, &mut ws32, &mut out32)
                .unwrap();
            assert_eq!(
                ws32.aposteriori().unwrap(),
                oracle_decode(&graph, &ch_f32_small, &check, schedule, 3).as_slice(),
                "f32 {check:?} {schedule:?}"
            );
        }
    }

    // f32 SumProduct across small (<=10), mid (10..=28), and >28 fallback regimes + scale!=1.
    for (ch, tol) in [
        (&ch_f32_small[..], 1.0e-4f32),
        (&ch_f32_mid[..], 1.0e-4f32),
        (&ch_f32_hi[..], 1.0e-4f32),
    ] {
        for check in [
            SingleParity::sum_product(),
            SingleParity::sum_product_scaled(4.0),
        ] {
            for schedule in [Schedule::Flooding, Schedule::Layered] {
                let mut dec = Decoder::new(&graph, check, schedule, 2).unwrap();
                dec.set_early_termination(false);
                let mut ws = dec.workspace::<f32>().unwrap();
                let mut out = [0u8; 10];
                dec.decode_into(ch, &mut ws, &mut out).unwrap();
                let expected = oracle_decode(&graph, ch, &check, schedule, 2);
                for (&actual, &exp) in ws.aposteriori().unwrap().iter().zip(&expected) {
                    assert!(
                        (actual - exp).abs() <= tol * (1.0 + exp.abs()),
                        "{check:?} {schedule:?}: {actual} vs {exp}"
                    );
                }
            }
        }
    }

    // Degree >= 32 check graph exercises SIMD delegation inside fast paths.
    let deg36 = ExplicitMatrix::new(vec![0, 36], (0..36).collect(), 36).unwrap();
    let big_graph = TannerGraph::from_explicit(&deg36).unwrap();
    let ch36_i8: Vec<i8> = (0..36).map(|i| if i == 5 { -8 } else { 14 }).collect();
    let ch36_f32: Vec<f32> = (0..36).map(|i| if i == 5 { -1.5 } else { 3.5 }).collect();
    for schedule in [Schedule::Flooding, Schedule::Layered] {
        let mut d8 =
            Decoder::new(&big_graph, SingleParity::offset_min_sum(1.0), schedule, 2).unwrap();
        d8.set_early_termination(false);
        let mut w8 = d8.workspace::<i8>().unwrap();
        let mut o8 = [0u8; 36];
        d8.decode_into(&ch36_i8, &mut w8, &mut o8).unwrap();
        assert_eq!(
            w8.aposteriori().unwrap(),
            oracle_decode(
                &big_graph,
                &ch36_i8,
                &SingleParity::offset_min_sum(1.0),
                schedule,
                2
            )
            .as_slice()
        );

        let mut d32 = Decoder::new(&big_graph, SingleParity::min_sum(), schedule, 2).unwrap();
        d32.set_early_termination(false);
        let mut w32 = d32.workspace::<f32>().unwrap();
        let mut o32 = [0u8; 36];
        d32.decode_into(&ch36_f32, &mut w32, &mut o32).unwrap();
        assert_eq!(
            w32.aposteriori().unwrap(),
            oracle_decode(&big_graph, &ch36_f32, &SingleParity::min_sum(), schedule, 2).as_slice()
        );
    }
}

#[test]
fn shuffled_set_schedule_round_trip_and_empty_graph() {
    let graph = coupled_chain();
    let channel: [i8; 10] = [55, 42, -12, 38, 50, 44, -9, 41, 48, 52];

    for check in [
        SingleParity::offset_min_sum(1.0),
        SingleParity::self_corrected_min_sum(1.0),
        SingleParity::sum_product(),
    ] {
        let mut fresh_shuffled = Decoder::new(&graph, check, Schedule::Shuffled, 4).unwrap();
        fresh_shuffled.set_early_termination(false);
        let mut ws_ref = fresh_shuffled.workspace::<i8>().unwrap();
        let mut out_ref = [0u8; 10];
        let rep_ref = fresh_shuffled
            .decode_into(&channel, &mut ws_ref, &mut out_ref)
            .unwrap();
        let expected_shuffled = oracle_decode(&graph, &channel, &check, Schedule::Shuffled, 4);
        assert_eq!(ws_ref.aposteriori().unwrap(), expected_shuffled.as_slice());

        let mut dec = Decoder::new(&graph, check, Schedule::Flooding, 4).unwrap();
        dec.set_early_termination(false);
        let mut ws = dec.workspace::<i8>().unwrap();
        let mut out_flood = [0u8; 10];
        let rep_flood = dec.decode_into(&channel, &mut ws, &mut out_flood).unwrap();
        let post_flood = ws.aposteriori().unwrap().to_vec();

        // Flooding -> Shuffled
        dec.set_schedule(Schedule::Shuffled).unwrap();
        let mut out_shuf1 = [0u8; 10];
        let rep_shuf1 = dec.decode_into(&channel, &mut ws, &mut out_shuf1).unwrap();
        assert_eq!(rep_shuf1, rep_ref);
        assert_eq!(out_shuf1, out_ref);
        assert_eq!(ws.aposteriori().unwrap(), expected_shuffled.as_slice());

        // Shuffled -> Flooding
        dec.set_schedule(Schedule::Flooding).unwrap();
        let mut out_flood2 = [0u8; 10];
        let rep_flood2 = dec.decode_into(&channel, &mut ws, &mut out_flood2).unwrap();
        assert_eq!(rep_flood2, rep_flood);
        assert_eq!(out_flood2, out_flood);
        assert_eq!(ws.aposteriori().unwrap(), post_flood.as_slice());

        // Flooding -> Shuffled again (reuses cached lookup table)
        dec.set_schedule(Schedule::Shuffled).unwrap();
        let mut out_shuf2 = [0u8; 10];
        let rep_shuf2 = dec.decode_into(&channel, &mut ws, &mut out_shuf2).unwrap();
        assert_eq!(rep_shuf2, rep_ref);
        assert_eq!(out_shuf2, out_ref);
        assert_eq!(ws.aposteriori().unwrap(), expected_shuffled.as_slice());
    }

    // Empty graph (edge_count == 0) initializes shuffled lookup without allocating.
    let empty = TannerGraph::from_csr(2, &[0], &[]).unwrap();
    let mut dec_empty =
        Decoder::new(&empty, SingleParity::min_sum(), Schedule::Shuffled, 2).unwrap();
    dec_empty.set_early_termination(false);
    let mut ws_empty = dec_empty.workspace::<f32>().unwrap();
    let mut out_empty = [0u8; 2];
    let rep_empty = dec_empty
        .decode_into(&[1.0, -1.0], &mut ws_empty, &mut out_empty)
        .unwrap();
    assert!(rep_empty.converged);
    assert_eq!(out_empty, [0, 1]);
}
