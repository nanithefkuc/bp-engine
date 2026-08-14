mod common;

use bp_engine::{Decoder, Schedule, SingleParity};
use common::{SplitMix64, WIFI_Z, wifi_rate_half};

fn ber(rule: SingleParity, eb_n0_db: f32, frames: usize) -> f64 {
    let graph = wifi_rate_half();
    let variables = graph.variable_count() as usize;
    let mut decoder = Decoder::new(graph, rule, Schedule::Flooding, 30).unwrap();
    let eb_n0 = 10.0f32.powf(eb_n0_db / 10.0);
    let variance = 1.0 / eb_n0;
    let sigma = variance.sqrt();
    let mut errors = 0usize;
    let mut channel = vec![0.0f32; variables];
    for frame in 0..frames {
        let mut noise = SplitMix64(0x4250_5741_5445_5200 ^ frame as u64);
        for llr in &mut channel {
            let received = 1.0 + sigma * noise.gaussian();
            *llr = 2.0 * received / variance;
        }
        let outcome = decoder.decode(&channel).unwrap();
        errors += outcome.hard.iter().filter(|&&bit| bit != 0).count();
    }
    errors as f64 / (frames * variables) as f64
}

#[test]
fn wifi_648_rate_half_has_the_expected_waterfall() {
    let snr = [1.0, 2.0, 3.0];
    let spa = snr.map(|point| ber(SingleParity::sum_product(), point, 16));
    let oms = snr.map(|point| ber(SingleParity::offset_min_sum(0.25), point, 16));
    let plain = snr.map(|point| ber(SingleParity::min_sum(), point, 16));
    println!("SPA {spa:?}; OMS {oms:?}; min-sum {plain:?}");

    assert!(spa[0] > spa[1] && spa[1] >= spa[2], "SPA {spa:?}");
    assert!(oms[0] > oms[1] && oms[1] >= oms[2], "OMS {oms:?}");
    // Studer et al.'s published 802.11n curves place the steep rate-1/2
    // transition in this interval; finite-frame tolerance is deliberately broad.
    assert!((0.005..0.20).contains(&spa[0]), "SPA {spa:?}");
    assert!(spa[2] < 0.01, "SPA {spa:?}");
    assert!(
        (oms[0] - spa[0]).abs() <= (plain[0] - spa[0]).abs() + 0.002,
        "SPA {spa:?}; OMS {oms:?}; min-sum {plain:?}",
    );
}

#[test]
fn standard_code_schedule_iterations_are_not_worse_than_flooding() {
    let graph = wifi_rate_half();
    let mut flooding = Decoder::new(
        graph.clone(),
        SingleParity::offset_min_sum(0.25),
        Schedule::Flooding,
        30,
    )
    .unwrap();
    let mut layered = Decoder::new(
        graph.clone(),
        SingleParity::offset_min_sum(0.25),
        Schedule::Layered,
        30,
    )
    .unwrap();
    let mut shuffled = Decoder::new(
        graph,
        SingleParity::offset_min_sum(0.25),
        Schedule::Shuffled,
        30,
    )
    .unwrap();
    let variance = 1.0 / 10.0f32.powf(1.0 / 10.0);
    let sigma = variance.sqrt();
    let mut channel = vec![0.0f32; 24 * WIFI_Z];
    let mut iteration_totals = [0u32; 3];
    for frame in 0..8 {
        let mut noise = SplitMix64(0x4250_5343_4845_4400 ^ frame);
        for llr in &mut channel {
            let received = 1.0 + sigma * noise.gaussian();
            *llr = 2.0 * received / variance;
        }
        let flood = {
            let outcome = flooding.decode(&channel).unwrap();
            (outcome.hard.to_vec(), outcome.iterations, outcome.converged)
        };
        let layer = {
            let outcome = layered.decode(&channel).unwrap();
            (outcome.hard.to_vec(), outcome.iterations, outcome.converged)
        };
        let shuffle = {
            let outcome = shuffled.decode(&channel).unwrap();
            (outcome.hard.to_vec(), outcome.iterations, outcome.converged)
        };
        if flood.2 && layer.2 && shuffle.2 {
            assert_eq!(layer.0, flood.0);
            assert_eq!(shuffle.0, flood.0);
        }
        iteration_totals[0] += flood.1;
        iteration_totals[1] += layer.1;
        iteration_totals[2] += shuffle.1;
    }
    println!(
        "802.11n iteration totals: flooding={}, layered={}, shuffled={}",
        iteration_totals[0], iteration_totals[1], iteration_totals[2],
    );
    assert!(iteration_totals[1] <= iteration_totals[0]);
    assert!(iteration_totals[2] <= iteration_totals[0]);
}
