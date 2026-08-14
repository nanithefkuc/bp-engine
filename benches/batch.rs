//! Frame-axis parallel scaling benchmark.

#[allow(dead_code)]
#[path = "../tests/common/mod.rs"]
mod common;

use bp_engine::{Decoder, OMS_BETA_I8, Schedule, SingleParity, decode_batch};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rayon::ThreadPoolBuilder;
use std::hint::black_box;

const FRAMES: usize = 256;
const ITERATIONS: u32 = 10;

fn batch_scaling(c: &mut Criterion) {
    let graph = common::wifi_rate_half();
    let edge_updates = u64::from(graph.edge_count()) * u64::from(ITERATIONS) * FRAMES as u64;
    let channels = (0..FRAMES)
        .map(|frame| {
            let mut channel = vec![24i8; common::WIFI_Z * 24];
            let index = frame % channel.len();
            channel[index] = 16;
            channel
        })
        .collect::<Vec<_>>();

    let mut group = c.benchmark_group("batch-scaling/wifi-648-oms-i8");
    group.throughput(Throughput::Elements(edge_updates));
    for threads in [1usize, 2, 4, 8, 16] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let mut decoders = (0..FRAMES)
            .map(|_| {
                let mut decoder = Decoder::new(
                    graph.clone(),
                    SingleParity::offset_min_sum(OMS_BETA_I8),
                    Schedule::Flooding,
                    ITERATIONS,
                )
                .unwrap();
                decoder.set_early_termination(false);
                decoder
            })
            .collect::<Vec<_>>();
        group.bench_with_input(
            BenchmarkId::new("threads", threads),
            &threads,
            |bencher, _| {
                bencher.iter(|| {
                    pool.install(|| {
                        let outcomes =
                            decode_batch(black_box(&mut decoders), black_box(&channels)).unwrap();
                        black_box(outcomes.len());
                    });
                });
            },
        );
    }
    group.finish();
}

criterion_group!(benches, batch_scaling);
criterion_main!(benches);
