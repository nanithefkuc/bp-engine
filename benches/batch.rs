//! Frame-axis serial vs Rayon parallel batch decoding scaling benchmark.

#[allow(dead_code)]
#[path = "../tests/common/mod.rs"]
mod common;

use bp_engine::DecodeReport;
use bp_engine::Schedule;
use bp_engine::binary::{
    Decoder, OMS_BETA_I8, SingleParity, decode_batch_into, decode_batch_par_into,
};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rayon::ThreadPoolBuilder;
use std::hint::black_box;

const FRAMES: usize = 256;
const ITERATIONS: u32 = 10;

fn batch_scaling(c: &mut Criterion) {
    let graph = common::wifi_rate_half();
    let vars = graph.variable_count() as usize;
    let edge_updates = u64::from(graph.edge_count()) * u64::from(ITERATIONS) * FRAMES as u64;
    let mut channels = vec![24i8; FRAMES * vars];
    for frame in 0..FRAMES {
        channels[frame * vars + (frame % vars)] = 16;
    }

    let mut decoder = Decoder::new(
        &graph,
        SingleParity::offset_min_sum(OMS_BETA_I8),
        Schedule::Flooding,
        ITERATIONS,
    )
    .unwrap();
    decoder.set_early_termination(false);

    let mut workspaces: Vec<_> = (0..FRAMES)
        .map(|_| decoder.workspace::<i8>().unwrap())
        .collect();
    let mut out = vec![0u8; FRAMES * vars];
    let mut reports = vec![
        DecodeReport {
            iterations: 0,
            satisfied_checks: 0,
            converged: false
        };
        FRAMES
    ];

    let mut group = c.benchmark_group("batch-scaling/wifi-648-oms-i8");
    group.throughput(Throughput::Elements(edge_updates));

    group.bench_function("serial", |bencher| {
        bencher.iter(|| {
            decode_batch_into(
                &decoder,
                black_box(&channels),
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
        group.bench_with_input(
            BenchmarkId::new("parallel", threads),
            &threads,
            |bencher, _| {
                bencher.iter(|| {
                    pool.install(|| {
                        decode_batch_par_into(
                            &decoder,
                            black_box(&channels),
                            &mut workspaces,
                            &mut out,
                            &mut reports,
                        )
                        .unwrap();
                    });
                });
            },
        );
    }
    group.finish();
}

criterion_group!(benches, batch_scaling);
criterion_main!(benches);
