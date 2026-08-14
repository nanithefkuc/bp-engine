//! Decoder and message-kernel benchmarks.

#[allow(dead_code)]
#[path = "../tests/common/mod.rs"]
mod common;

use bp_engine::{
    Decoder, MessageGraph, OMS_BETA_I8, Schedule, SingleParity, UniformQuantizer, kernel,
};
use core::num::NonZeroU32;
use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use sgraph::ExplicitMatrix;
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

fn kernel_crossover(c: &mut Criterion) {
    let mut group = c.benchmark_group("kernel-crossover");
    for len in [2usize, 4, 8, 16, 24, 32, 48, 64, 128, 256] {
        group.throughput(Throughput::Elements(len as u64));
        let input = (0..len)
            .map(|index| {
                let magnitude = i8::try_from(index % 63 + 1).unwrap();
                if index.is_multiple_of(3) {
                    -magnitude
                } else {
                    magnitude
                }
            })
            .collect::<Vec<_>>();
        let mut scalar = input.clone();
        group.bench_with_input(BenchmarkId::new("scalar", len), &len, |bencher, _| {
            bencher.iter(|| {
                kernel::scalar::min_sum_i8(black_box(&mut scalar), 1.0, 1.0);
            });
        });
        let mut forced = input;
        group.bench_with_input(
            BenchmarkId::new(format!("forced-{}", kernel::backend().name()), len),
            &len,
            |bencher, _| {
                bencher.iter(|| {
                    kernel::forced_min_sum_i8(black_box(&mut forced), 1.0, 1.0);
                });
            },
        );
    }
    group.finish();
}

fn check_state_layout(c: &mut Criterion) {
    let mut group = c.benchmark_group("check-state-layout");
    for degree in [6usize, 16, 32, 64, 256] {
        group.throughput(Throughput::Elements(degree as u64));
        let input = (0..degree)
            .map(|index| {
                let magnitude = i8::try_from(index % 63 + 1).unwrap();
                if index.is_multiple_of(3) {
                    -magnitude
                } else {
                    magnitude
                }
            })
            .collect::<Vec<_>>();
        let mut wide = input.clone();
        group.bench_with_input(BenchmarkId::new("wide", degree), &degree, |bencher, _| {
            bencher.iter(|| {
                kernel::scalar::min_sum_i8_wide_state(black_box(&mut wide), 1.0, 1.0);
            });
        });
        let mut packed = input;
        group.bench_with_input(BenchmarkId::new("packed", degree), &degree, |bencher, _| {
            bencher.iter(|| {
                kernel::scalar::min_sum_i8(black_box(&mut packed), 1.0, 1.0);
            });
        });
    }
    group.finish();
}

fn wifi_i8_channel(eb_n0_db: f32, seed: u64) -> Vec<i8> {
    let variance = 1.0 / 10.0f32.powf(eb_n0_db / 10.0);
    let sigma = variance.sqrt();
    let mut noise = common::SplitMix64(seed);
    let mut real = vec![0.0f32; common::WIFI_Z * 24];
    for llr in &mut real {
        let received = 1.0 + sigma * noise.gaussian();
        *llr = 2.0 * received / variance;
    }
    real.into_iter()
        .map(|llr| UniformQuantizer::<i8>::default().quantize(llr))
        .collect()
}

fn syndrome_cadence(c: &mut Criterion) {
    let graph = common::wifi_rate_half();
    let channel = wifi_i8_channel(2.0, 0x4250_4341_4445_4e43);
    let mut group = c.benchmark_group("syndrome-cadence");
    for (name, cadence) in [("every", 1), ("every-other", 2)] {
        let mut decoder = Decoder::new(
            graph.clone(),
            SingleParity::offset_min_sum(OMS_BETA_I8),
            Schedule::Flooding,
            30,
        )
        .unwrap();
        decoder.set_syndrome_cadence(NonZeroU32::new(cadence).unwrap());
        assert!(decoder.decode(&channel).unwrap().converged);
        group.bench_function(format!("{}/{name}", kernel::backend().name()), |bencher| {
            bencher.iter(|| {
                black_box(decoder.decode(black_box(&channel)).unwrap());
            });
        });
    }
    group.finish();
}

fn unstructured_graph() -> MessageGraph {
    const VARIABLES: u64 = 648;
    const CHECKS: usize = 324;
    const OFFSETS: [u64; 6] = [0, 1, 17, 73, 211, 389];
    let mut row_offsets = Vec::with_capacity(CHECKS + 1);
    let mut columns = Vec::with_capacity(CHECKS * OFFSETS.len());
    row_offsets.push(0);
    for check in 0..CHECKS {
        let base = u64::try_from(check).unwrap() * 37;
        columns.extend(OFFSETS.map(|offset| (base + offset) % VARIABLES));
        row_offsets.push(columns.len());
    }
    MessageGraph::from_explicit(&ExplicitMatrix::new(row_offsets, columns, VARIABLES).unwrap())
        .unwrap()
}

fn schedule_crossovers(c: &mut Criterion) {
    let mut group = c.benchmark_group("schedule-crossover");
    for (shape, graph) in [
        ("wifi-648-qc", common::wifi_rate_half()),
        ("unstructured-648", unstructured_graph()),
    ] {
        let channel = vec![24i8; usize::try_from(graph.variable_count()).unwrap()];
        group.throughput(Throughput::Elements(u64::from(graph.edge_count()) * 10));
        for (name, schedule) in [
            ("flooding", Schedule::Flooding),
            ("layered", Schedule::Layered),
        ] {
            let mut decoder = Decoder::new(
                graph.clone(),
                SingleParity::offset_min_sum(1.0),
                schedule,
                10,
            )
            .unwrap();
            decoder.set_early_termination(false);
            decoder.decode(&channel).unwrap();
            group.bench_with_input(
                BenchmarkId::new(format!("{}/{name}", kernel::backend().name()), shape),
                &schedule,
                |bencher, _| {
                    bencher.iter(|| {
                        black_box(decoder.decode(black_box(&channel)).unwrap());
                    });
                },
            );
        }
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

criterion_group!(
    benches,
    kernel_min_sum,
    kernel_crossover,
    check_state_layout,
    wifi_648_decode,
    schedule_crossovers,
    syndrome_cadence
);
criterion_main!(benches);
