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
