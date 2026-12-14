use fgraph::generate::ExplicitMatrix;
use fgraph::topology::TannerGraph;

pub const WIFI_Z: usize = 27;

const WIFI_RATE_HALF_BASE: [[i16; 24]; 12] = [
    [
        0, -1, -1, -1, 0, 0, -1, -1, 0, -1, -1, 0, 1, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    ],
    [
        22, 0, -1, -1, 17, -1, 0, 0, 12, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    ],
    [
        6, -1, 0, -1, 10, -1, -1, -1, 24, -1, 0, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1,
    ],
    [
        2, -1, -1, 0, 20, -1, -1, -1, 25, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, -1,
    ],
    [
        23, -1, -1, -1, 3, -1, -1, -1, 0, -1, 9, 11, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1,
    ],
    [
        24, -1, 23, 1, 17, -1, 3, -1, 10, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1,
    ],
    [
        25, -1, -1, -1, 8, -1, -1, -1, 7, 18, -1, -1, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1,
    ],
    [
        13, 24, -1, -1, 0, -1, 8, -1, 6, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1,
    ],
    [
        7, 20, -1, 16, 22, 10, -1, -1, 23, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1, -1, 0, 0, -1, -1,
    ],
    [
        11, -1, -1, -1, 19, -1, -1, -1, 13, -1, -1, 3, 17, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, -1,
    ],
    [
        25, -1, 8, -1, 23, 18, -1, 14, 9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0,
    ],
    [
        3, -1, -1, -1, 16, -1, -1, 2, 25, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0,
    ],
];

pub fn wifi_rate_half() -> TannerGraph {
    let mut offsets = Vec::with_capacity(12 * WIFI_Z + 1);
    let mut columns = Vec::new();
    offsets.push(0);
    for base_row in WIFI_RATE_HALF_BASE {
        for lift_row in 0..WIFI_Z {
            for (base_column, shift) in base_row.iter().copied().enumerate() {
                if shift >= 0 {
                    columns
                        .push((base_column * WIFI_Z + (lift_row + shift as usize) % WIFI_Z) as u64);
                }
            }
            offsets.push(columns.len());
        }
    }
    let matrix = ExplicitMatrix::new(offsets, columns, (24 * WIFI_Z) as u64).unwrap();
    TannerGraph::from_explicit(&matrix).unwrap()
}

#[derive(Clone, Copy)]
pub struct SplitMix64(pub u64);

impl SplitMix64 {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    pub fn uniform(&mut self) -> f32 {
        let value = (self.next() >> 40) as u32;
        (value as f32 + 0.5) / 16_777_216.0
    }

    pub fn gaussian(&mut self) -> f32 {
        let radius = (-2.0 * self.uniform().ln()).sqrt();
        let angle = 2.0 * core::f32::consts::PI * self.uniform();
        radius * angle.cos()
    }
}
