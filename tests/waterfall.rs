use bp_engine::{Decoder, MessageGraph, Schedule, SingleParity};
use sgraph::ExplicitMatrix;

const Z: usize = 27;
const BASE: [[i16; 24]; 12] = [
    [0, -1, -1, -1, 0, 0, -1, -1, 0, -1, -1, 0, 1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [22, 0, -1, -1, 17, -1, 0, 0, 12, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1],
    [6, -1, 0, -1, 10, -1, -1, -1, 24, -1, 0, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1],
    [2, -1, -1, 0, 20, -1, -1, -1, 25, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1],
    [23, -1, -1, -1, 3, -1, -1, -1, 0, -1, 9, 11, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1],
    [24, -1, 23, 1, 17, -1, 3, -1, 10, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1],
    [25, -1, -1, -1, 8, -1, -1, -1, 7, 18, -1, -1, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1],
    [13, 24, -1, -1, 0, -1, 8, -1, 6, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1],
    [7, 20, -1, 16, 22, 10, -1, -1, 23, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1],
    [11, -1, -1, -1, 19, -1, -1, -1, 13, -1, -1, 3, 17, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1],
    [25, -1, 8, -1, 23, 18, -1, 14, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0],
    [3, -1, -1, -1, 16, -1, -1, 2, 25, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0],
];

fn wifi_rate_half() -> MessageGraph {
    let mut offsets = Vec::with_capacity(12 * Z + 1);
    let mut columns = Vec::new();
    offsets.push(0);
    for base_row in BASE {
        for lift_row in 0..Z {
            for (base_column, shift) in base_row.iter().copied().enumerate() {
                if shift >= 0 {
                    columns.push((base_column * Z + (lift_row + shift as usize) % Z) as u64);
                }
            }
            offsets.push(columns.len());
        }
    }
    let matrix = ExplicitMatrix::new(offsets, columns, (24 * Z) as u64).unwrap();
    MessageGraph::from_explicit(&matrix).unwrap()
}

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn uniform(&mut self) -> f32 {
        let value = (self.next() >> 40) as u32;
        (value as f32 + 0.5) / 16_777_216.0
    }

    fn gaussian(&mut self) -> f32 {
        let radius = (-2.0 * self.uniform().ln()).sqrt();
        let angle = 2.0 * core::f32::consts::PI * self.uniform();
        radius * angle.cos()
    }
}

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
        (oms[1] - spa[1]).abs() <= (plain[1] - spa[1]).abs() + 0.002,
        "SPA {spa:?}; OMS {oms:?}; min-sum {plain:?}",
    );
}
