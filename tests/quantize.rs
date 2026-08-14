mod common;

use bp_engine::{
    Decoder, I8_SCALE, I16_SCALE, Llr, OMS_BETA_F32, OMS_BETA_I8, OMS_BETA_I16, QUASI_GROWTH,
    QUASI_THRESHOLD, QuasiUniformQuantizer, Schedule, SingleParity, UniformQuantizer,
};
use common::{SplitMix64, wifi_rate_half};

#[test]
fn fixed_quantization_fixture_freezes_scale_limits_and_offsets() {
    assert_eq!(I8_SCALE, 4.0);
    assert_eq!(I16_SCALE, 256.0);
    assert_eq!(QUASI_THRESHOLD, 16.0);
    assert_eq!(QUASI_GROWTH, 4.0);
    assert_eq!(<i8 as Llr>::MAX, 63);
    assert_eq!(<i8 as Llr>::INFINITY, 127);
    assert_eq!(<i16 as Llr>::MAX, 16_383);
    assert_eq!(<i16 as Llr>::INFINITY, 32_767);
    assert_eq!(OMS_BETA_I8, 1.0);
    assert_eq!(OMS_BETA_I16, 64.0);
    assert_eq!(OMS_BETA_F32, 0.25);

    let fixture = [
        f32::NEG_INFINITY,
        -20.0,
        -4.0,
        -0.25,
        0.0,
        0.25,
        4.0,
        20.0,
        f32::INFINITY,
    ];
    let uniform = UniformQuantizer::<i8>::default();
    let quasi = QuasiUniformQuantizer::<i8>::default();
    assert_eq!(
        fixture.map(|value| uniform.quantize(value)),
        [-127, -63, -16, -1, 0, 1, 16, 63, 127],
    );
    assert_eq!(
        fixture.map(|value| quasi.quantize(value)),
        [-127, -32, -16, -1, 0, 1, 16, 32, 127],
    );
}

fn awgn_channel(frame: u64, eb_n0_db: f32, output: &mut [f32]) {
    let eb_n0 = 10.0f32.powf(eb_n0_db / 10.0);
    let variance = 1.0 / eb_n0;
    let sigma = variance.sqrt();
    let mut noise = SplitMix64(0x4250_5155_414e_5400 ^ frame);
    for llr in output {
        let received = 1.0 + sigma * noise.gaussian();
        *llr = 2.0 * received / variance;
    }
}

#[test]
fn fixed_point_tracks_float_waterfall_and_hard_decisions() {
    let graph = wifi_rate_half();
    let variables = graph.variable_count() as usize;
    let mut float = Decoder::new(
        graph.clone(),
        SingleParity::offset_min_sum(OMS_BETA_F32),
        Schedule::Flooding,
        30,
    )
    .unwrap();
    let mut int8 = Decoder::new(
        graph.clone(),
        SingleParity::offset_min_sum(OMS_BETA_I8),
        Schedule::Flooding,
        30,
    )
    .unwrap();
    let mut int16 = Decoder::new(
        graph,
        SingleParity::offset_min_sum(OMS_BETA_I16),
        Schedule::Flooding,
        30,
    )
    .unwrap();
    let q8 = UniformQuantizer::<i8>::default();
    let q16 = UniformQuantizer::<i16>::new(I16_SCALE);
    let mut real = vec![0.0f32; variables];
    let mut fixed8 = vec![0i8; variables];
    let mut fixed16 = vec![0i16; variables];
    let mut errors = [[0usize; 3]; 3];

    for (point, eb_n0_db) in [1.0, 2.0, 3.0].into_iter().enumerate() {
        for frame in 0..16 {
            awgn_channel(frame, eb_n0_db, &mut real);
            q8.quantize_into(&real, &mut fixed8);
            q16.quantize_into(&real, &mut fixed16);
            let float_outcome = float.decode(&real).unwrap();
            let float_hard = float_outcome.hard.to_vec();
            let int8_outcome = int8.decode(&fixed8).unwrap();
            let int8_hard = int8_outcome.hard.to_vec();
            let int16_outcome = int16.decode(&fixed16).unwrap();
            errors[point][0] += float_hard.iter().filter(|&&bit| bit != 0).count();
            errors[point][1] += int8_hard.iter().filter(|&&bit| bit != 0).count();
            errors[point][2] += int16_outcome.hard.iter().filter(|&&bit| bit != 0).count();
            if eb_n0_db == 3.0 {
                assert_eq!(int8_hard, float_hard);
                assert_eq!(int16_outcome.hard, float_hard);
            }
        }
    }
    println!("waterfall bit-error counts [f32, i8, i16]: {errors:?}");
    for counts in errors {
        let float = i64::try_from(counts[0]).unwrap();
        let int8 = i64::try_from(counts[1]).unwrap();
        let int16 = i64::try_from(counts[2]).unwrap();
        let margin = 128i64;
        assert!((int8 - float).abs() <= margin);
        assert!((int16 - float).abs() <= margin);
    }
}

#[test]
fn quasi_uniform_reduces_high_reliability_stress_failures() {
    let graph = wifi_rate_half();
    let variables = graph.variable_count() as usize;
    let mut uniform_decoder = Decoder::new(
        graph.clone(),
        SingleParity::offset_min_sum(OMS_BETA_I8),
        Schedule::Flooding,
        30,
    )
    .unwrap();
    let mut quasi_decoder = Decoder::new(
        graph,
        SingleParity::offset_min_sum(OMS_BETA_I8),
        Schedule::Flooding,
        30,
    )
    .unwrap();
    let uniform = UniformQuantizer::<i8>::default();
    let quasi = QuasiUniformQuantizer::<i8>::default();
    let mut real = vec![100.0f32; variables];
    let mut uniform_channel = vec![0i8; variables];
    let mut quasi_channel = vec![0i8; variables];
    let mut uniform_failures = 0usize;
    let mut quasi_failures = 0usize;

    for frame in 0..64u64 {
        real.fill(100.0);
        let mut positions = SplitMix64(0x4250_464c_4f4f_5200 ^ frame);
        for _ in 0..24 {
            real[positions.next() as usize % variables] = -30.0;
        }
        uniform.quantize_into(&real, &mut uniform_channel);
        quasi.quantize_into(&real, &mut quasi_channel);
        uniform_failures +=
            usize::from(!uniform_decoder.decode(&uniform_channel).unwrap().converged);
        quasi_failures += usize::from(!quasi_decoder.decode(&quasi_channel).unwrap().converged);
    }
    println!("high-reliability FER counts: uniform={uniform_failures}, quasi={quasi_failures}");
    assert!(quasi_failures < uniform_failures);
}
