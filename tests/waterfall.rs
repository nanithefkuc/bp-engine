#[allow(dead_code)]
mod common;

use bp_engine::Schedule;
use bp_engine::binary::{Decoder, OMS_BETA_F32, OMS_BETA_I8, OMS_BETA_I16, SingleParity};
use softmetric::channel::awgn_llr_into;
use softmetric::llr::Llr;
use softmetric::quantize::{I8_SCALE, I16_SCALE, UniformQuantizer};
use wchannel::binary::Bits;
use wchannel::observation::BiAwgn;
use wchannel::rng::{FrameAddress, Seed};

fn simulate_ber<L: Llr>(
    check: SingleParity,
    quantize: impl Fn(&[f32], &mut [L]),
    eb_n0_db: f32,
    frames: usize,
) -> f64 {
    let graph = common::wifi_rate_half();
    let n = graph.variable_count() as usize;
    let decoder = Decoder::new(&graph, check, Schedule::Layered, 15).unwrap();
    let mut ws = decoder.workspace::<L>().unwrap();
    let tx = vec![0u8; n];
    let mut hard = vec![0u8; n];
    let mut received = vec![0.0f32; n];
    let mut f32_llrs = vec![0.0f32; n];
    let mut q_llrs = vec![L::default(); n];

    let master = Seed::new(0x5769_4669_5f36_3438);
    let mut errors = 0usize;

    for frame in 0..frames {
        let key = master.frame(FrameAddress {
            link: 0,
            frame: frame as u64,
        });
        let mut ch = BiAwgn::from_eb_n0_db(key, f64::from(eb_n0_db), 0.5).unwrap();
        ch.apply_into(Bits::unpacked(&tx), &mut received).unwrap();
        awgn_llr_into(&received, ch.variance(), &mut f32_llrs);
        quantize(&f32_llrs, &mut q_llrs);
        decoder.decode_into(&q_llrs, &mut ws, &mut hard).unwrap();
        errors += hard.iter().filter(|&&b| b != 0).count();
    }

    errors as f64 / (frames * n) as f64
}

#[test]
fn wifi_648_rate_half_waterfalls_across_llr_representations() {
    let points = [1.0f32, 2.0, 3.0];

    let q8 = UniformQuantizer::<i8>::new(I8_SCALE);
    let ber_i8: Vec<f64> = points
        .iter()
        .map(|&db| {
            simulate_ber(
                SingleParity::offset_min_sum(OMS_BETA_I8),
                |src, dst| q8.quantize_into(src, dst),
                db,
                96,
            )
        })
        .collect();
    assert!(
        ber_i8[1] < ber_i8[0] && ber_i8[2] < ber_i8[1],
        "i8 BER: {ber_i8:?}"
    );
    assert!(ber_i8[2] < 1.0e-3, "i8 @ 3dB too high: {ber_i8:?}");

    let q16 = UniformQuantizer::<i16>::new(I16_SCALE);
    let ber_i16: Vec<f64> = points
        .iter()
        .map(|&db| {
            simulate_ber(
                SingleParity::offset_min_sum(OMS_BETA_I16),
                |src, dst| q16.quantize_into(src, dst),
                db,
                96,
            )
        })
        .collect();
    assert!(
        ber_i16[1] < ber_i16[0] && ber_i16[2] < ber_i16[1],
        "i16 BER: {ber_i16:?}"
    );
    assert!(ber_i16[2] < 1.0e-3, "i16 @ 3dB too high: {ber_i16:?}");

    let ber_f32: Vec<f64> = points
        .iter()
        .map(|&db| {
            simulate_ber::<f32>(
                SingleParity::offset_min_sum(OMS_BETA_F32),
                |src, dst| dst.copy_from_slice(src),
                db,
                96,
            )
        })
        .collect();
    assert!(
        ber_f32[1] < ber_f32[0] && ber_f32[2] < ber_f32[1],
        "f32 BER: {ber_f32:?}"
    );
    assert!(ber_f32[2] < 1.0e-3, "f32 @ 3dB too high: {ber_f32:?}");
}
