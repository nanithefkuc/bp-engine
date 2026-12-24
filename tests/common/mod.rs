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
