use bp_engine::{
    NonBinaryAlgorithm, NonBinaryDecoder, QaryMessage, Schedule, WeightedMessageGraph,
};
use fgf::{Gf8, gf8};
use sgraph::{CheckId, GraphError, NeighborBuf, NeighborGen, VarId, Weighted};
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

// Lab-STICC K=64-bit, N=16-symbol, dc=4 GF(256) topology. The database stores
// coefficients as powers of its primitive element; this fixture preserves the
// exponent labels under fgf's AES-field convention.
// Source and published EMS curve:
// https://labsticc.univ-ubs.fr/nb_ldpc/MatricesDir/GF256/K64/Dc4/1/
const ROWS: [[(u64, u8); 4]; 8] = [
    [(3, 0), (6, 8), (9, 172), (15, 183)],
    [(3, 8), (4, 0), (8, 172), (14, 183)],
    [(1, 8), (5, 172), (6, 0), (13, 183)],
    [(0, 8), (7, 172), (10, 183), (15, 0)],
    [(2, 183), (8, 0), (10, 8), (13, 172)],
    [(0, 0), (5, 8), (11, 183), (14, 172)],
    [(1, 0), (4, 172), (7, 8), (12, 183)],
    [(2, 0), (9, 183), (11, 8), (12, 172)],
];

#[derive(Debug)]
struct LabSticcK64;

impl NeighborGen for LabSticcK64 {
    type Weight = Weighted<Gf8>;

    fn neighbors(
        &self,
        check: CheckId,
        out: &mut NeighborBuf<Self::Weight>,
    ) -> Result<(), GraphError> {
        out.clear();
        let row = ROWS
            .get(usize::try_from(check.get()).unwrap_or(usize::MAX))
            .ok_or(GraphError::CheckOutOfRange {
                check: check.get(),
                rows: ROWS.len() as u64,
            })?;
        for &(variable, exponent) in row {
            let coefficient = gf8::GENERATOR.pow(u64::from(exponent));
            out.push(VarId::new(variable), Weighted::new(coefficient).unwrap());
        }
        Ok(())
    }

    fn max_degree(&self) -> u32 {
        4
    }
}

fn ber(eb_n0_db: f32, frames: usize) -> f64 {
    let graph = WeightedMessageGraph::from_generator(&LabSticcK64, 16, 8).unwrap();
    let mut decoder = NonBinaryDecoder::new(
        graph,
        NonBinaryAlgorithm::SumProduct,
        Schedule::Flooding,
        10,
    )
    .unwrap();
    let eb_n0 = 10.0f32.powf(eb_n0_db / 10.0);
    let variance = 1.0 / eb_n0;
    let sigma = variance.sqrt();
    let mut errors = 0usize;
    let mut messages = Vec::with_capacity(16);
    let mut log_likelihoods = vec![0.0f32; 256];
    for frame in 0..frames {
        let mut noise = SplitMix64(0x4e42_4c44_5043_4b00 ^ frame as u64);
        messages.clear();
        for _ in 0..16 {
            let mut bit_llrs = [0.0f32; 8];
            for llr in &mut bit_llrs {
                let received = 1.0 + sigma * noise.gaussian();
                *llr = 2.0 * received / variance;
            }
            for (symbol, value) in log_likelihoods.iter_mut().enumerate() {
                *value = bit_llrs
                    .iter()
                    .enumerate()
                    .filter(|&(bit, _)| symbol & (1 << bit) != 0)
                    .map(|(_, llr)| -*llr)
                    .sum();
            }
            messages.push(QaryMessage::from_log_likelihoods(&log_likelihoods).unwrap());
        }
        let outcome = decoder.decode(&messages).unwrap();
        errors += outcome
            .hard
            .iter()
            .map(|symbol| symbol.to_raw().count_ones() as usize)
            .sum::<usize>();
    }
    errors as f64 / (frames * 16 * 8) as f64
}

#[test]
fn lab_sticc_gf256_code_follows_its_published_waterfall() {
    // Lab-STICC reports BER 0.183630, 0.095026, 0.022572, and 0.001461 at
    // 0, 1, 2, and 3 dB respectively. This finite deterministic fixture uses
    // fgf's different AES field convention and fewer frames, so the tolerance
    // covers coefficient, binary-image, and Monte-Carlo variation.
    let measured = [0.0, 1.0, 2.0, 3.0].map(|point| ber(point, 128));
    println!("GF(256) BER: {measured:?}");
    assert!(
        measured.windows(2).all(|pair| pair[1] < pair[0]),
        "{measured:?}"
    );
    let published = [0.183_630, 0.095_026, 0.022_572, 0.001_461];
    for (&actual, expected) in measured.iter().zip(published) {
        assert!(
            (actual - expected).abs() <= expected * 0.5,
            "{actual} differs from published {expected}; curve {measured:?}"
        );
    }
}
