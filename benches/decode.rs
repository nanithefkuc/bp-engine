//! Public-API single-frame throughput benchmarks for binary and non-binary decoders.

#[allow(dead_code)]
#[path = "../tests/common/mod.rs"]
mod common;

use bp_engine::Schedule;
use bp_engine::binary::{Decoder, OMS_BETA_F32, OMS_BETA_I8, SingleParity};
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use softmetric::channel::awgn_llr_into;
use softmetric::quantize::{I8_SCALE, UniformQuantizer};
use std::hint::black_box;
use wchannel::binary::Bits;
use wchannel::observation::BiAwgn;
use wchannel::rng::Seed;

fn bench_wifi_binary_decode(c: &mut Criterion) {
    let graph = common::wifi_rate_half();
    let var_count = graph.variable_count() as usize;
    let sigma = 0.65f32;
    let tx = vec![0u8; var_count];
    let mut received = vec![0.0f32; var_count];
    let mut ch = BiAwgn::new(Seed::new(0x9E37_79B9_7F4A_7C15).stream(0), sigma).unwrap();
    ch.apply_into(Bits::unpacked(&tx), &mut received).unwrap();
    let mut channel_f32 = vec![0.0f32; var_count];
    awgn_llr_into(&received, ch.variance(), &mut channel_f32);
    let q8 = UniformQuantizer::<i8>::new(I8_SCALE);
    let mut channel_i8 = vec![0i8; var_count];
    q8.quantize_into(&channel_f32, &mut channel_i8);

    let mut group = c.benchmark_group("wifi-648-decode");
    group.throughput(Throughput::Elements(u64::from(graph.edge_count()) * 10));

    for (name, schedule) in [
        ("flooding", Schedule::Flooding),
        ("layered", Schedule::Layered),
    ] {
        let mut dec_i8 = Decoder::new(
            &graph,
            SingleParity::offset_min_sum(OMS_BETA_I8),
            schedule,
            10,
        )
        .unwrap();
        dec_i8.set_early_termination(false);
        let mut ws_i8 = dec_i8.workspace::<i8>().unwrap();
        let mut out = vec![0u8; var_count];
        group.bench_function(format!("oms_i8/{name}"), |b| {
            b.iter(|| {
                black_box(
                    dec_i8
                        .decode_into(black_box(&channel_i8), &mut ws_i8, &mut out)
                        .unwrap(),
                );
            });
        });

        let mut dec_f32 = Decoder::new(
            &graph,
            SingleParity::offset_min_sum(OMS_BETA_F32),
            schedule,
            10,
        )
        .unwrap();
        dec_f32.set_early_termination(false);
        let mut ws_f32 = dec_f32.workspace::<f32>().unwrap();
        group.bench_function(format!("oms_f32/{name}"), |b| {
            b.iter(|| {
                black_box(
                    dec_f32
                        .decode_into(black_box(&channel_f32), &mut ws_f32, &mut out)
                        .unwrap(),
                );
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_wifi_binary_decode);
criterion_main!(benches);
