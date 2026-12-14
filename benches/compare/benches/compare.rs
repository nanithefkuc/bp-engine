//! Criterion benchmark suite comparing `bp-engine` against permissive LDPC
//! competitors (`syndrome`, `ldpc-toolbox`, `aff3ct`) plus self-baselines.

use core::num::NonZeroU32;
use std::hint::black_box;
use std::time::Duration;

use bp_engine::binary::{Decoder, SingleParity, decode_batch_into, decode_batch_par_into};
use bp_engine::nonbinary::{Algorithm, Decoder as NonBinaryDecoder};
use bp_engine::{DecodeReport, Schedule};
use bp_engine_compare::{
    Aff3ctBridge, Gf256Rs, WIFI_I8_SCALE, WIFI_MAX_ITE, WIFI_OMS_BETA, WIFI_VARS, WIFI_Z,
    build_labsticc_graph, build_ldpc_toolbox_matrix, build_wifi_graph, build_wifi_raw_edges,
    make_labsticc_frame, make_wifi_frames, verify_all,
};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use fgf::Elem;
use ldpc_toolbox::decoder::arithmetic::Tanhf32;
use ldpc_toolbox::decoder::{flooding, horizontal_layered};
use rayon::ThreadPoolBuilder;
use syndrome::qc_ldpc::QcLdpcDecoder;
use syndrome::quantize::QuantParams;

const FRAME_COUNT: usize = 4;

fn bench_wifi_oms_i8_layered(c: &mut Criterion) {
    let graph = build_wifi_graph();
    let frames = make_wifi_frames(FRAME_COUNT, 0x5749_4649_3634_3801, 0.72);
    let edges = graph.edge_count() as u64;
    let cadence1 = NonZeroU32::new(1).unwrap();
    let max_ite = WIFI_MAX_ITE as u32;

    let mut group = c.benchmark_group("wifi648_oms_i8_layered");
    group.throughput(Throughput::Elements(edges));

    let mut dec_bp = Decoder::new(
        &graph,
        SingleParity::offset_min_sum(1.0),
        Schedule::Layered,
        max_ite,
    )
    .unwrap();
    dec_bp.set_early_termination(true);
    dec_bp.set_syndrome_cadence(cadence1);
    let mut ws_bp = dec_bp.workspace::<i8>().unwrap();
    let mut out_bp = vec![0u8; WIFI_VARS];
    let mut idx = 0usize;
    group.bench_function("bp_engine", |b| {
        b.iter(|| {
            let ch = &frames.bp_i8_frames[idx];
            idx = (idx + 1) % FRAME_COUNT;
            black_box(
                dec_bp
                    .decode_into(black_box(ch), &mut ws_bp, &mut out_bp)
                    .unwrap(),
            )
        });
    });

    let raw_edges = build_wifi_raw_edges();
    let dec_syn = QcLdpcDecoder::from_raw_edges(&raw_edges, 12, 24, WIFI_Z, WIFI_OMS_BETA).unwrap();
    let quant = QuantParams {
        scale: WIFI_I8_SCALE,
        ..QuantParams::default()
    };
    let mut syn_app = vec![0i16; WIFI_VARS];
    let mut syn_edge = vec![0i8; dec_syn.required_edge_buffer()];
    let mut syn_scratch = vec![0i8; dec_syn.required_layer_buffer()];
    let mut out_syn = vec![0u8; WIFI_VARS];
    idx = 0;
    group.bench_function("syndrome", |b| {
        b.iter(|| {
            syn_app.copy_from_slice(&frames.syn_i16_frames[idx]);
            idx = (idx + 1) % FRAME_COUNT;
            black_box(
                dec_syn
                    .decode_layered_offset_min_sum_i8(
                        black_box(&mut syn_app),
                        &mut syn_edge,
                        &mut syn_scratch,
                        &mut out_syn,
                        WIFI_MAX_ITE,
                        quant,
                    )
                    .unwrap(),
            )
        });
    });

    let mut aff_ctx = Aff3ctBridge::new(&graph);
    let mut out_aff = vec![0u8; WIFI_VARS];
    idx = 0;
    group.bench_function("aff3ct", |b| {
        b.iter(|| {
            let ch = &frames.aff_i8_frames[idx];
            idx = (idx + 1) % FRAME_COUNT;
            black_box(aff_ctx.layered_oms_i8(black_box(ch), max_ite, 1, true, &mut out_aff))
        });
    });

    group.finish();
}

fn bench_wifi_oms_f32_layered(c: &mut Criterion) {
    let graph = build_wifi_graph();
    let frames = make_wifi_frames(FRAME_COUNT, 0x5749_4649_3634_3801, 0.72);
    let edges = graph.edge_count() as u64;
    let cadence1 = NonZeroU32::new(1).unwrap();
    let max_ite = WIFI_MAX_ITE as u32;

    let mut group = c.benchmark_group("wifi648_oms_f32_layered");
    group.throughput(Throughput::Elements(edges));

    let mut dec_bp = Decoder::new(
        &graph,
        SingleParity::offset_min_sum(WIFI_OMS_BETA),
        Schedule::Layered,
        max_ite,
    )
    .unwrap();
    dec_bp.set_early_termination(true);
    dec_bp.set_syndrome_cadence(cadence1);
    let mut ws_bp = dec_bp.workspace::<f32>().unwrap();
    let mut out_bp = vec![0u8; WIFI_VARS];
    let mut idx = 0usize;
    group.bench_function("bp_engine", |b| {
        b.iter(|| {
            let ch = &frames.f32_frames[idx];
            idx = (idx + 1) % FRAME_COUNT;
            black_box(
                dec_bp
                    .decode_into(black_box(ch), &mut ws_bp, &mut out_bp)
                    .unwrap(),
            )
        });
    });

    let raw_edges = build_wifi_raw_edges();
    let dec_syn = QcLdpcDecoder::from_raw_edges(&raw_edges, 12, 24, WIFI_Z, WIFI_OMS_BETA).unwrap();
    let mut syn_llr = vec![0.0f32; WIFI_VARS];
    let mut syn_edge = vec![0.0f32; dec_syn.required_edge_buffer()];
    let mut syn_scratch = vec![0.0f32; dec_syn.required_layer_buffer()];
    let mut out_syn = vec![0u8; WIFI_VARS];
    idx = 0;
    group.bench_function("syndrome", |b| {
        b.iter(|| {
            syn_llr.copy_from_slice(&frames.f32_frames[idx]);
            idx = (idx + 1) % FRAME_COUNT;
            black_box(
                dec_syn
                    .decode_layered_offset_min_sum(
                        black_box(&mut syn_llr),
                        &mut syn_edge,
                        &mut syn_scratch,
                        &mut out_syn,
                        WIFI_MAX_ITE,
                    )
                    .unwrap(),
            )
        });
    });

    let mut aff_ctx = Aff3ctBridge::new(&graph);
    let mut out_aff = vec![0u8; WIFI_VARS];
    idx = 0;
    group.bench_function("aff3ct", |b| {
        b.iter(|| {
            let ch = &frames.f32_frames[idx];
            idx = (idx + 1) % FRAME_COUNT;
            black_box(aff_ctx.layered_oms_f32(
                black_box(ch),
                max_ite,
                WIFI_OMS_BETA,
                true,
                &mut out_aff,
            ))
        });
    });

    group.finish();
}

fn bench_wifi_spa_f32(c: &mut Criterion) {
    let graph = build_wifi_graph();
    let frames = make_wifi_frames(FRAME_COUNT, 0x5749_4649_3634_3801, 0.72);
    let edges = graph.edge_count() as u64;
    let cadence1 = NonZeroU32::new(1).unwrap();
    let max_ite = WIFI_MAX_ITE as u32;

    {
        let mut group = c.benchmark_group("wifi648_spa_f32_flooding");
        group.throughput(Throughput::Elements(edges));

        let mut dec_bp = Decoder::new(
            &graph,
            SingleParity::sum_product(),
            Schedule::Flooding,
            max_ite,
        )
        .unwrap();
        dec_bp.set_early_termination(true);
        dec_bp.set_syndrome_cadence(cadence1);
        let mut ws_bp = dec_bp.workspace::<f32>().unwrap();
        let mut out_bp = vec![0u8; WIFI_VARS];
        let mut idx = 0usize;
        group.bench_function("bp_engine", |b| {
            b.iter(|| {
                let ch = &frames.f32_frames[idx];
                idx = (idx + 1) % FRAME_COUNT;
                black_box(
                    dec_bp
                        .decode_into(black_box(ch), &mut ws_bp, &mut out_bp)
                        .unwrap(),
                )
            });
        });

        let mut ltb = flooding::Decoder::new(build_ldpc_toolbox_matrix(), Tanhf32::new());
        idx = 0;
        group.bench_function("ldpc_toolbox", |b| {
            b.iter(|| {
                let ch = &frames.f64_frames[idx];
                idx = (idx + 1) % FRAME_COUNT;
                black_box(ltb.decode(black_box(ch), WIFI_MAX_ITE).unwrap())
            });
        });

        let mut aff_ctx = Aff3ctBridge::new(&graph);
        let mut out_aff = vec![0u8; WIFI_VARS];
        idx = 0;
        group.bench_function("aff3ct", |b| {
            b.iter(|| {
                let ch = &frames.f32_frames[idx];
                idx = (idx + 1) % FRAME_COUNT;
                black_box(aff_ctx.flooding_spa_f32(black_box(ch), max_ite, true, &mut out_aff))
            });
        });

        group.finish();
    }

    {
        let mut group = c.benchmark_group("wifi648_spa_f32_layered");
        group.throughput(Throughput::Elements(edges));

        let mut dec_bp = Decoder::new(
            &graph,
            SingleParity::sum_product(),
            Schedule::Layered,
            max_ite,
        )
        .unwrap();
        dec_bp.set_early_termination(true);
        dec_bp.set_syndrome_cadence(cadence1);
        let mut ws_bp = dec_bp.workspace::<f32>().unwrap();
        let mut out_bp = vec![0u8; WIFI_VARS];
        let mut idx = 0usize;
        group.bench_function("bp_engine", |b| {
            b.iter(|| {
                let ch = &frames.f32_frames[idx];
                idx = (idx + 1) % FRAME_COUNT;
                black_box(
                    dec_bp
                        .decode_into(black_box(ch), &mut ws_bp, &mut out_bp)
                        .unwrap(),
                )
            });
        });

        let mut ltb = horizontal_layered::Decoder::new(build_ldpc_toolbox_matrix(), Tanhf32::new());
        idx = 0;
        group.bench_function("ldpc_toolbox", |b| {
            b.iter(|| {
                let ch = &frames.f64_frames[idx];
                idx = (idx + 1) % FRAME_COUNT;
                black_box(ltb.decode(black_box(ch), WIFI_MAX_ITE).unwrap())
            });
        });

        let mut aff_ctx = Aff3ctBridge::new(&graph);
        let mut out_aff = vec![0u8; WIFI_VARS];
        idx = 0;
        group.bench_function("aff3ct", |b| {
            b.iter(|| {
                let ch = &frames.f32_frames[idx];
                idx = (idx + 1) % FRAME_COUNT;
                black_box(aff_ctx.layered_spa_f32(black_box(ch), max_ite, true, &mut out_aff))
            });
        });

        group.finish();
    }
}

fn bench_nonbinary_self_baseline(c: &mut Criterion) {
    const NB_ITERS: u32 = 5;
    let graph = build_labsticc_graph();
    let frame = make_labsticc_frame(0.55);
    let mut hard = [Elem::<Gf256Rs>::ZERO; 16];

    let mut group = c.benchmark_group("nb_gf256_labsticc");
    group.throughput(Throughput::Elements(
        u64::from(graph.edge_count()) * u64::from(NB_ITERS),
    ));

    for (alg_name, alg) in [
        ("sum_product", Algorithm::SumProduct),
        ("ems_16", Algorithm::ExtendedMinSum { retained: 16 }),
    ] {
        for (sched_name, schedule) in [
            ("flooding", Schedule::Flooding),
            ("layered", Schedule::Layered),
        ] {
            let mut dec = NonBinaryDecoder::new(&graph, alg, schedule, NB_ITERS).unwrap();
            dec.set_early_termination(false);
            let mut ws = dec.workspace().unwrap();
            group.bench_function(format!("{alg_name}/{sched_name}"), |b| {
                b.iter(|| {
                    black_box(
                        dec.decode_into(black_box(frame.as_view()), &mut ws, &mut hard)
                            .unwrap(),
                    )
                });
            });
        }
    }

    group.finish();
}

fn bench_batch_scaling_self_baseline(c: &mut Criterion) {
    const BATCH_FRAMES: usize = 64;
    const ITERS: u32 = 10;

    let graph = build_wifi_graph();
    let frames = make_wifi_frames(BATCH_FRAMES, 0x4241_5443_4836_3400, 0.72);
    let mut flat_i8 = Vec::with_capacity(BATCH_FRAMES * WIFI_VARS);
    for frame in &frames.bp_i8_frames {
        flat_i8.extend_from_slice(frame);
    }

    let mut dec = Decoder::new(
        &graph,
        SingleParity::offset_min_sum(1.0),
        Schedule::Layered,
        ITERS,
    )
    .unwrap();
    dec.set_early_termination(false);

    let mut workspaces: Vec<_> = (0..BATCH_FRAMES)
        .map(|_| dec.workspace::<i8>().unwrap())
        .collect();
    let mut out = vec![0u8; BATCH_FRAMES * WIFI_VARS];
    let mut reports = vec![
        DecodeReport {
            iterations: 0,
            satisfied_checks: 0,
            converged: false,
        };
        BATCH_FRAMES
    ];

    let mut group = c.benchmark_group("batch_wifi648_oms_i8");
    group.throughput(Throughput::Elements(
        u64::from(graph.edge_count()) * u64::from(ITERS) * BATCH_FRAMES as u64,
    ));

    group.bench_function("serial", |b| {
        b.iter(|| {
            decode_batch_into(
                &dec,
                black_box(&flat_i8),
                &mut workspaces,
                &mut out,
                &mut reports,
            )
            .unwrap();
        });
    });

    for threads in [1usize, 2, 4, 8] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        group.bench_with_input(BenchmarkId::new("parallel", threads), &threads, |b, _| {
            b.iter(|| {
                pool.install(|| {
                    decode_batch_par_into(
                        &dec,
                        black_box(&flat_i8),
                        &mut workspaces,
                        &mut out,
                        &mut reports,
                    )
                    .unwrap();
                });
            });
        });
    }

    group.finish();
}

fn configured_criterion() -> Criterion {
    verify_all();
    Criterion::default()
        .sample_size(20)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_millis(1500))
        .configure_from_args()
}

criterion_group! {
    name = benches;
    config = configured_criterion();
    targets =
        bench_wifi_oms_i8_layered,
        bench_wifi_oms_f32_layered,
        bench_wifi_spa_f32,
        bench_nonbinary_self_baseline,
        bench_batch_scaling_self_baseline
}
criterion_main!(benches);
