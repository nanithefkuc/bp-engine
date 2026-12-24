use bp_engine::Schedule;
use bp_engine::nonbinary::{Algorithm, Decoder};
use fgf::binary::{AES, BinaryField, Polynomial, RS};
use fgf::{Elem, FieldElem, FiniteField, HasGenerator};
use fgraph::generate::{NeighborBuf, NeighborGen};
use fgraph::topology::WeightedTannerGraph;
use fgraph::weight::Weighted;
use fgraph::{CheckId, GraphError, VarId};
use softmetric::channel::awgn_llr_into;
use softmetric::qary::QarySlab;
use wchannel::binary::Bits;
use wchannel::observation::BiAwgn;
use wchannel::rng::{FrameAddress, Seed};

type Gf256Aes = FiniteField<2, 8, Polynomial<AES>>;
type Gf256Rs = FiniteField<2, 8, Polynomial<RS>>;

// Lab-STICC K=64-bit, N=16-symbol, dc=4 GF(256) topology:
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

struct LabSticcK64<F>(core::marker::PhantomData<fn() -> F>);

impl<F: BinaryField + HasGenerator> NeighborGen for LabSticcK64<F> {
    type Weight = Weighted<F>;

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
            let coefficient = Elem::<F>::GENERATOR.pow(u128::from(exponent));
            out.push(VarId::new(variable), Weighted::new(coefficient).unwrap());
        }
        Ok(())
    }

    fn max_degree(&self) -> u32 {
        4
    }
}

fn ber<F: BinaryField + HasGenerator>(eb_n0_db: f32, frames: usize) -> f64 {
    let graph = WeightedTannerGraph::<F>::from_generator(
        &LabSticcK64::<F>(core::marker::PhantomData),
        16,
        8,
    )
    .unwrap();
    let decoder = Decoder::new(&graph, Algorithm::SumProduct, Schedule::Flooding, 10).unwrap();
    let mut ws = decoder.workspace().unwrap();
    let mut hard = [Elem::<F>::ZERO; 16];
    let mut channel_slab = QarySlab::<F>::uniform(16).unwrap();

    let master = Seed::new(0x4e42_4c44_5043_4b00);
    let tx_bits = [0u8; 16 * 8];
    let mut rx_bits = [0.0f32; 16 * 8];
    let mut bit_llrs = [0.0f32; 16 * 8];
    let mut errors = 0usize;
    let mut log_likelihoods = vec![0.0f32; 256];

    for frame in 0..frames {
        let key = master.frame(FrameAddress {
            link: 0,
            frame: frame as u64,
        });
        let mut ch = BiAwgn::from_eb_n0_db(key, f64::from(eb_n0_db), 0.5).unwrap();
        ch.apply_into(Bits::unpacked(&tx_bits), &mut rx_bits)
            .unwrap();
        awgn_llr_into(&rx_bits, ch.variance(), &mut bit_llrs);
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
        decoder
            .decode_into(channel_slab.as_view(), &mut ws, &mut hard)
            .unwrap();
        errors += hard
            .iter()
            .map(|symbol| symbol.to_index().count_ones() as usize)
            .sum::<usize>();
    }
    errors as f64 / (frames * 16 * 8) as f64
}

#[test]
fn lab_sticc_gf256_aes_and_rs_conventions_follow_published_waterfall() {
    let published = [0.183_630, 0.095_026, 0.022_572, 0.001_461];

    // Legacy 0x11B AES polynomial convention.
    let measured_aes = [0.0, 1.0, 2.0, 3.0].map(|point| ber::<Gf256Aes>(point, 512));
    assert!(
        measured_aes.windows(2).all(|pair| pair[1] < pair[0]),
        "AES 0x11B: {measured_aes:?}"
    );
    for (&actual, expected) in measured_aes.iter().zip(published) {
        assert!(
            (actual - expected).abs() <= expected * 0.5,
            "AES 0x11B {actual} differs from published {expected}; curve {measured_aes:?}"
        );
    }

    // Matched 0x11D Reed-Solomon polynomial convention (primitive generator 0x02).
    // Exact WHT SumProduct on 0x11D matches or improves on Lab-STICC's published EMS curve.
    let measured_rs = [0.0, 1.0, 2.0, 3.0].map(|point| ber::<Gf256Rs>(point, 512));
    assert!(
        measured_rs.windows(2).all(|pair| pair[1] < pair[0]),
        "RS 0x11D: {measured_rs:?}"
    );
    assert!(
        measured_rs[0] >= 0.05,
        "RS 0x11D 0 dB BER unexpectedly low: {measured_rs:?}"
    );
    for (&actual, expected) in measured_rs.iter().zip(published) {
        assert!(
            actual <= expected * 1.5,
            "RS 0x11D {actual} worse than 1.5x published {expected}; curve {measured_rs:?}"
        );
    }
}
