//! Public-API single-frame throughput benchmarks for binary and non-binary decoders.

#[allow(dead_code)]
#[path = "../tests/common/mod.rs"]
mod common;

use bp_engine::Schedule;
use bp_engine::binary::{Decoder, OMS_BETA_F32, OMS_BETA_I8, SingleParity};
use bp_engine::nonbinary::{Algorithm, Decoder as NonBinaryDecoder};
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use fgf::binary::{BinaryField, Polynomial, RS};
use fgf::{Elem, FieldElem, FiniteField, HasGenerator};
use fgraph::generate::{NeighborBuf, NeighborGen};
use fgraph::topology::WeightedTannerGraph;
use fgraph::weight::Weighted;
use fgraph::{CheckId, GraphError, VarId};
use softmetric::channel::awgn_llr_into;
use softmetric::qary::QarySlab;
use softmetric::quantize::{I8_SCALE, UniformQuantizer};
use std::hint::black_box;
use wchannel::binary::Bits;
use wchannel::observation::BiAwgn;
use wchannel::rng::Seed;

type Gf256Rs = FiniteField<2, 8, Polynomial<RS>>;

const NB_ROWS: [[(u64, u8); 4]; 8] = [
    [(3, 0), (6, 8), (9, 172), (15, 183)],
    [(3, 8), (4, 0), (8, 172), (14, 183)],
    [(1, 8), (5, 172), (6, 0), (13, 183)],
    [(0, 8), (7, 172), (10, 183), (15, 0)],
    [(2, 183), (8, 0), (10, 8), (13, 172)],
    [(0, 0), (5, 8), (11, 183), (14, 172)],
    [(1, 0), (4, 172), (7, 8), (12, 183)],
    [(2, 0), (9, 183), (11, 8), (12, 172)],
];

struct NbK64<F>(core::marker::PhantomData<fn() -> F>);

impl<F: BinaryField + HasGenerator> NeighborGen for NbK64<F> {
    type Weight = Weighted<F>;

    fn neighbors(
        &self,
        check: CheckId,
        out: &mut NeighborBuf<Self::Weight>,
    ) -> Result<(), GraphError> {
        out.clear();
        let row = NB_ROWS
            .get(usize::try_from(check.get()).unwrap_or(usize::MAX))
            .ok_or(GraphError::CheckOutOfRange {
                check: check.get(),
                rows: NB_ROWS.len() as u64,
            })?;
        for &(variable, exponent) in row {
            let coefficient = Elem::<F>::GENERATOR.pow(u128::from(exponent));
            out.push(VarId::new(variable), Weighted::new(coefficient).unwrap());
        }
        Ok(())
    }

    fn max_degree(&self) -> u32 {
        4
    }
}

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
        ("shuffled", Schedule::Shuffled),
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

fn bench_nonbinary_decode(c: &mut Criterion) {
    let graph = WeightedTannerGraph::<Gf256Rs>::from_generator(
        &NbK64::<Gf256Rs>(core::marker::PhantomData),
        16,
        8,
    )
    .unwrap();
    let tx_bits = [0u8; 16 * 8];
    let mut rx_bits = [0.0f32; 16 * 8];
    let mut bit_llrs = [0.0f32; 16 * 8];
    let mut ch =
        BiAwgn::from_eb_n0_db(Seed::new(0x4e42_4c44_5043_4b00).stream(0), 1.5, 0.5).unwrap();
    ch.apply_into(Bits::unpacked(&tx_bits), &mut rx_bits)
        .unwrap();
    awgn_llr_into(&rx_bits, ch.variance(), &mut bit_llrs);

    let mut channel_slab = QarySlab::<Gf256Rs>::uniform(16).unwrap();
    let mut log_likelihoods = vec![0.0f32; 256];
    {
        let mut view_mut = channel_slab.as_view_mut();
        for var in 0..16 {
            let var_llrs = &bit_llrs[var * 8..(var + 1) * 8];
            for (symbol, value) in log_likelihoods.iter_mut().enumerate() {
                *value = var_llrs
                    .iter()
                    .enumerate()
                    .filter(|&(bit, _)| symbol & (1 << bit) != 0)
                    .map(|(_, llr)| -*llr)
                    .sum();
            }
            view_mut
                .set_row_log_likelihoods(var, &log_likelihoods)
                .unwrap();
        }
    }

    let mut group = c.benchmark_group("nb-gf256-k64-decode");
    group.throughput(Throughput::Elements(u64::from(graph.edge_count()) * 10));
    let mut out = [Elem::<Gf256Rs>::ZERO; 16];

    for (name, schedule) in [
        ("flooding", Schedule::Flooding),
        ("layered", Schedule::Layered),
        ("shuffled", Schedule::Shuffled),
    ] {
        let mut dec = NonBinaryDecoder::new(&graph, Algorithm::SumProduct, schedule, 10).unwrap();
        dec.set_early_termination(false);
        let mut ws = dec.workspace().unwrap();
        group.bench_function(format!("sp/{name}"), |b| {
            b.iter(|| {
                black_box(
                    dec.decode_into(black_box(channel_slab.as_view()), &mut ws, &mut out)
                        .unwrap(),
                );
            });
        });
    }
    group.finish();
}

criterion_group!(benches, bench_wifi_binary_decode, bench_nonbinary_decode);
criterion_main!(benches);
