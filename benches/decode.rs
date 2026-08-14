//! Decoder and message-kernel benchmarks.

#[allow(dead_code)]
#[path = "../tests/common/mod.rs"]
mod common;

use bp_engine::{Decoder, Schedule, SingleParity, kernel};
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;

fn kernel_min_sum(c: &mut Criterion) {
    let mut group = c.benchmark_group("kernels");
    for len in [4_096usize, 16_384] {
        group.throughput(Throughput::Elements(len as u64));
        let mut messages: Vec<i8> = (0..len)
            .map(|index| {
                let magnitude = i8::try_from(index % 63 + 1).unwrap();
                if index.is_multiple_of(3) {
                    -magnitude
                } else {
                    magnitude
                }
            })
            .collect();
        group.bench_with_input(
            BenchmarkId::new(kernel::backend().name(), len),
            &len,
            |bencher, _| {
                bencher.iter(|| {
                    kernel::min_sum_i8(black_box(&mut messages), 1.0, 1.0);
                    black_box(&messages);
                });
            },
        );
    }
    group.finish();
}

fn wifi_648_decode(c: &mut Criterion) {
    let graph = common::wifi_rate_half();
    let edge_updates = u64::from(graph.edge_count()) * 10;
    let mut decoder = Decoder::new(
        graph,
        SingleParity::offset_min_sum(1.0),
        Schedule::Flooding,
        10,
    )
    .unwrap();
    decoder.set_early_termination(false);
    let channel = vec![24i8; common::WIFI_Z * 24];
    decoder.decode(&channel).unwrap();

    let mut group = c.benchmark_group("wifi-648-oms-i8");
    group.throughput(Throughput::Elements(edge_updates));
    group.bench_function(kernel::backend().name(), |bencher| {
        bencher.iter(|| {
            black_box(decoder.decode(black_box(&channel)).unwrap());
        });
    });
    group.finish();
}

criterion_group!(benches, kernel_min_sum, wifi_648_decode);
criterion_main!(benches);
