use bp_engine::binary::{Decoder, SingleParity, decode_batch_into};
use bp_engine::{DecodeError, DecodeReport, Schedule};
use fgraph::generate::ExplicitMatrix;
use fgraph::topology::TannerGraph;

fn graph() -> TannerGraph {
    let matrix = ExplicitMatrix::new(vec![0, 3, 6, 8], vec![0, 1, 2, 2, 3, 4, 4, 5], 6).unwrap();
    TannerGraph::from_explicit(&matrix).unwrap()
}

fn channels() -> Vec<f32> {
    vec![
        2.0, 2.0, 2.0, 2.0, 2.0, 2.0, // frame 0
        -2.0, 2.0, -2.0, 2.0, 2.0, 2.0, // frame 1
        2.0, -2.0, 2.0, -2.0, 2.0, 2.0, // frame 2
        -2.0, -2.0, 2.0, 2.0, -2.0, -2.0, // frame 3
    ]
}

fn empty_report() -> DecodeReport {
    DecodeReport {
        iterations: 0,
        satisfied_checks: 0,
        converged: false,
    }
}

#[test]
fn batch_matches_sequential_decodes_across_schedules() {
    let g = graph();
    let ch = channels();
    let n = 6usize;
    let b = 4usize;

    for schedule in [
        Schedule::Flooding,
        Schedule::Layered,
        Schedule::Shuffled,
        Schedule::LayeredWindow { span: 2 },
    ] {
        let decoder = Decoder::new(&g, SingleParity::offset_min_sum(0.25), schedule, 8).unwrap();

        let mut seq_ws = decoder.workspace::<f32>().unwrap();
        let mut seq_out = vec![0u8; n];
        let mut seq_reports = Vec::with_capacity(b);
        let mut seq_posts = Vec::with_capacity(b);
        for f in 0..b {
            let r = decoder
                .decode_into(&ch[f * n..(f + 1) * n], &mut seq_ws, &mut seq_out)
                .unwrap();
            seq_reports.push(r);
            seq_posts.push(seq_ws.aposteriori().unwrap().to_vec());
        }

        let mut batch_ws: Vec<_> = (0..b)
            .map(|_| decoder.workspace::<f32>().unwrap())
            .collect();
        let mut batch_out = vec![0u8; b * n];
        let mut batch_reports = vec![empty_report(); b];
        decode_batch_into(
            &decoder,
            &ch,
            &mut batch_ws,
            &mut batch_out,
            &mut batch_reports,
        )
        .unwrap();

        assert_eq!(batch_reports, seq_reports);
        for f in 0..b {
            assert_eq!(batch_ws[f].aposteriori().unwrap(), seq_posts[f].as_slice());
            assert_eq!(
                &batch_out[f * n..(f + 1) * n],
                batch_ws[f].hard_decisions().unwrap()
            );
        }

        #[cfg(feature = "parallel")]
        {
            use bp_engine::binary::decode_batch_par_into;
            let mut par_ws: Vec<_> = (0..b)
                .map(|_| decoder.workspace::<f32>().unwrap())
                .collect();
            let mut par_out = vec![0u8; b * n];
            let mut par_reports = vec![empty_report(); b];
            decode_batch_par_into(&decoder, &ch, &mut par_ws, &mut par_out, &mut par_reports)
                .unwrap();
            assert_eq!(par_reports, batch_reports);
            assert_eq!(par_out, batch_out);
        }
    }
}

#[test]
fn batch_handles_zero_frames_and_zero_variables_without_panicking() {
    let g = graph();
    let decoder = Decoder::new(&g, SingleParity::min_sum(), Schedule::Flooding, 4).unwrap();
    decode_batch_into::<f32, _>(&decoder, &[], &mut [], &mut [], &mut []).unwrap();
    #[cfg(feature = "parallel")]
    bp_engine::binary::decode_batch_par_into::<f32, _>(&decoder, &[], &mut [], &mut [], &mut [])
        .unwrap();

    // Zero-variable graph (n = 0, m = 0 checks) with b = 3 frames.
    let zero_matrix = ExplicitMatrix::new(vec![0], vec![], 0).unwrap();
    let zero_graph = TannerGraph::from_explicit(&zero_matrix).unwrap();
    let zdec = Decoder::new(&zero_graph, SingleParity::min_sum(), Schedule::Flooding, 2).unwrap();
    let mut zws: Vec<_> = (0..3).map(|_| zdec.workspace::<f32>().unwrap()).collect();
    let mut zrep = vec![empty_report(); 3];
    decode_batch_into(&zdec, &[], &mut zws, &mut [], &mut zrep).unwrap();
    assert!(zrep.iter().all(|r| r.converged));

    #[cfg(feature = "parallel")]
    {
        let mut pws: Vec<_> = (0..3).map(|_| zdec.workspace::<f32>().unwrap()).collect();
        let mut prep = vec![empty_report(); 3];
        bp_engine::binary::decode_batch_par_into(&zdec, &[], &mut pws, &mut [], &mut prep).unwrap();
        assert_eq!(prep, zrep);
    }
}

#[test]
fn batch_prevalidates_all_slabs_and_workspaces_transactionally() {
    let g = graph();
    let decoder =
        Decoder::new(&g, SingleParity::offset_min_sum(0.25), Schedule::Layered, 4).unwrap();
    let mut ws = [
        decoder.workspace::<f32>().unwrap(),
        decoder.workspace::<f32>().unwrap(),
    ];
    let mut out = vec![7u8; 12];
    let mut reports = vec![empty_report(); 2];
    let ch = vec![2.0f32; 12];

    // Wrong reports length
    assert_eq!(
        decode_batch_into(&decoder, &ch, &mut ws, &mut out, &mut reports[..1]),
        Err(DecodeError::LengthMismatch {
            got: 1,
            expected: 2
        })
    );
    assert_eq!(out, vec![7u8; 12]);

    // Wrong channels length
    assert_eq!(
        decode_batch_into(&decoder, &ch[..11], &mut ws, &mut out, &mut reports),
        Err(DecodeError::LengthMismatch {
            got: 11,
            expected: 12
        })
    );
    assert_eq!(out, vec![7u8; 12]);

    // Wrong out length
    assert_eq!(
        decode_batch_into(&decoder, &ch, &mut ws, &mut out[..10], &mut reports),
        Err(DecodeError::LengthMismatch {
            got: 10,
            expected: 12
        })
    );

    // Incompatible second workspace fails before decoding frame 0
    let m_small = ExplicitMatrix::new(vec![0, 2], vec![0, 1], 2).unwrap();
    let g_small = TannerGraph::from_explicit(&m_small).unwrap();
    let small_dec = Decoder::new(&g_small, SingleParity::min_sum(), Schedule::Flooding, 2).unwrap();
    ws[1] = small_dec.workspace::<f32>().unwrap();
    assert!(matches!(
        decode_batch_into(&decoder, &ch, &mut ws, &mut out, &mut reports),
        Err(DecodeError::IncompatibleWorkspace { .. })
    ));
    assert_eq!(out, vec![7u8; 12]);
    assert!(ws[0].aposteriori().is_none());
}

fn assert_striped_matches_seq<L: softmetric::llr::Llr + PartialEq + core::fmt::Debug>(
    g: &TannerGraph,
    rule: SingleParity,
    schedule: Schedule,
    early_termination: bool,
    base_frames: &[Vec<L>],
    batches: &[usize],
) {
    let n = g.variable_count() as usize;
    let mut decoder = Decoder::new(g, rule, schedule, 8).unwrap();
    decoder.set_early_termination(early_termination);

    for &b in batches {
        let mut ch = Vec::with_capacity(b * n);
        for f in 0..b {
            ch.extend_from_slice(&base_frames[f % base_frames.len()]);
        }

        let mut seq_ws = decoder.workspace::<L>().unwrap();
        let mut seq_out = vec![0u8; n];
        let mut seq_reports = Vec::with_capacity(b);
        let mut seq_posts = Vec::with_capacity(b);
        let mut seq_all_out = Vec::with_capacity(b * n);
        for f in 0..b {
            let r = decoder
                .decode_into(&ch[f * n..(f + 1) * n], &mut seq_ws, &mut seq_out)
                .unwrap();
            seq_reports.push(r);
            seq_posts.push(seq_ws.aposteriori().unwrap().to_vec());
            seq_all_out.extend_from_slice(&seq_out);
        }

        let mut batch_ws: Vec<_> = (0..b).map(|_| decoder.workspace::<L>().unwrap()).collect();
        let mut batch_out = vec![0u8; b * n];
        let mut batch_reports = vec![empty_report(); b];
        decode_batch_into(
            &decoder,
            &ch,
            &mut batch_ws,
            &mut batch_out,
            &mut batch_reports,
        )
        .unwrap();
        assert_eq!(batch_reports, seq_reports, "b={b} {rule:?} {schedule:?}");
        assert_eq!(batch_out, seq_all_out, "b={b} {rule:?} {schedule:?}");
        for f in 0..b {
            assert_eq!(batch_ws[f].aposteriori().unwrap(), seq_posts[f].as_slice());
        }

        #[cfg(feature = "parallel")]
        {
            use bp_engine::binary::decode_batch_par_into;
            let mut par_ws: Vec<_> = (0..b).map(|_| decoder.workspace::<L>().unwrap()).collect();
            let mut par_out = vec![0u8; b * n];
            let mut par_reports = vec![empty_report(); b];
            decode_batch_par_into(&decoder, &ch, &mut par_ws, &mut par_out, &mut par_reports)
                .unwrap();
            assert_eq!(par_reports, seq_reports, "par b={b} {rule:?} {schedule:?}");
            assert_eq!(par_out, seq_all_out, "par b={b} {rule:?} {schedule:?}");
        }
    }
}

#[test]
fn batch_matches_sequential_across_types_sizes_and_sentinels() {
    let g = graph();
    let f32_frames = vec![
        vec![2.0f32, 2.0, 2.0, 2.0, 2.0, 2.0], // already converged
        vec![-2.0, 2.0, -2.0, 2.0, 2.0, 2.0],
        vec![2.0, -2.0, 2.0, -2.0, 2.0, 2.0],
        vec![-0.4, 1.5, -0.3, 1.2, -0.2, 0.9],
    ];
    let i8_frames = vec![
        vec![8i8, 8, 8, 8, 8, 8],
        vec![-8, 8, -8, 8, 8, 8],
        vec![8, -8, 8, -8, 8, 8],
        vec![-2, 6, -1, 5, -1, 4],
    ];
    let i16_frames = vec![
        vec![200i16, 200, 200, 200, 200, 200],
        vec![-200, 200, -200, 200, 200, 200],
        vec![200, -200, 200, -200, 200, 200],
        vec![-40, 150, -30, 120, -20, 90],
    ];

    for schedule in [
        Schedule::Flooding,
        Schedule::Layered,
        Schedule::LayeredWindow { span: 2 },
    ] {
        for early in [false, true] {
            for rule in [
                SingleParity::min_sum(),
                SingleParity::normalized_min_sum(0.75),
                SingleParity::offset_min_sum(1.0),
            ] {
                assert_striped_matches_seq(&g, rule, schedule, early, &i8_frames, &[1, 3, 65]);
                assert_striped_matches_seq(&g, rule, schedule, early, &i16_frames, &[2, 33]);
                assert_striped_matches_seq(&g, rule, schedule, early, &f32_frames, &[2, 5, 17]);
            }
        }
    }

    // Fallback paths: ±INFINITY mixed into a stripe, SumProduct, SelfCorrectedMinSum.
    let inf_frames_f32 = vec![
        vec![f32::INFINITY, 2.0, 2.0, 2.0, 2.0, 2.0],
        vec![-2.0, 2.0, -2.0, 2.0, 2.0, 2.0],
    ];
    assert_striped_matches_seq(
        &g,
        SingleParity::offset_min_sum(0.25),
        Schedule::Layered,
        true,
        &inf_frames_f32,
        &[2],
    );
    let inf_frames_i8 = vec![vec![i8::MAX, 8, 8, 8, 8, 8], vec![-8, 8, -8, 8, 8, 8]];
    assert_striped_matches_seq(
        &g,
        SingleParity::offset_min_sum(1.0),
        Schedule::Layered,
        true,
        &inf_frames_i8,
        &[2],
    );
    assert_striped_matches_seq(
        &g,
        SingleParity::sum_product(),
        Schedule::Layered,
        true,
        &f32_frames,
        &[3],
    );
    assert_striped_matches_seq(
        &g,
        SingleParity::self_corrected_min_sum(0.25),
        Schedule::Layered,
        false,
        &f32_frames,
        &[3],
    );
}

#[test]
fn binary_large_check_degree_uses_softmetric_dispatch() {
    // Check degree 72 > FUSED_INT_MAX_DEG (64) and > FUSED_F32_MAX_DEG (16).
    let n = 72u64;
    let cols: Vec<u64> = (0..n).collect();
    let mat = ExplicitMatrix::new(vec![0, n as usize], cols, n).unwrap();
    let g = TannerGraph::from_explicit(&mat).unwrap();
    let ch_f32 = vec![2.5f32; n as usize];
    let ch_i8 = vec![10i8; n as usize];
    for schedule in [Schedule::Flooding, Schedule::Layered] {
        let mut d_f32 = Decoder::new(&g, SingleParity::offset_min_sum(0.25), schedule, 3).unwrap();
        d_f32.set_early_termination(false);
        let mut ws_f32 = d_f32.workspace::<f32>().unwrap();
        let mut out = vec![0u8; n as usize];
        assert!(
            d_f32
                .decode_into(&ch_f32, &mut ws_f32, &mut out)
                .unwrap()
                .converged
        );

        let mut d_i8 = Decoder::new(&g, SingleParity::offset_min_sum(1.0), schedule, 3).unwrap();
        d_i8.set_early_termination(false);
        let mut ws_i8 = d_i8.workspace::<i8>().unwrap();
        assert!(
            d_i8.decode_into(&ch_i8, &mut ws_i8, &mut out)
                .unwrap()
                .converged
        );
    }
}
