//! Consumer-fit check exercising prepared binary & non-binary BP plans,
//! structural workspace reuse across compatible graphs, and flat batch decoding.

use bp_engine::Schedule;
use bp_engine::binary::{Decoder, OMS_BETA_I8, SingleParity, decode_batch_into};
use bp_engine::nonbinary::{
    Algorithm, CheckPlan, CheckScratch, Decoder as NonBinaryDecoder, extended_min_sum_check,
    sum_product_check,
};
use fgf::binary::{AES, Polynomial};
use fgf::{Elem, FieldElem, FiniteField};
use fgraph::generate::{ExplicitMatrix, NeighborBuf, NeighborGen};
use fgraph::topology::{Edges, TannerGraph, WeightedTannerGraph};
use fgraph::weight::Weighted;
use fgraph::{CheckId, GraphError, VarId};
use softmetric::qary::QarySlab;

type Gf8 = FiniteField<2, 3, Polynomial<0xB>>;
type Gf256 = FiniteField<2, 8, Polynomial<AES>>;

struct TwoVarWeighted;

impl NeighborGen for TwoVarWeighted {
    type Weight = Weighted<Gf8>;

    fn neighbors(
        &self,
        check: CheckId,
        out: &mut NeighborBuf<Self::Weight>,
    ) -> Result<(), GraphError> {
        out.clear();
        let coeff = match check.get() {
            0 => Elem::<Gf8>::ONE,
            1 => Elem::<Gf8>::from_index(3).unwrap(),
            _ => {
                return Err(GraphError::CheckOutOfRange {
                    check: check.get(),
                    rows: 2,
                });
            }
        };
        out.push(VarId::new(0), Weighted::new(coeff).unwrap());
        out.push(VarId::new(1), Weighted::new(Elem::<Gf8>::ONE).unwrap());
        out.push(VarId::new(2), Weighted::new(coeff).unwrap());
        Ok(())
    }

    fn max_degree(&self) -> u32 {
        3
    }
}

fn run_binary_consumer_fit() {
    let m1 = ExplicitMatrix::new(vec![0, 3, 6], vec![0, 1, 2, 2, 3, 4], 5).unwrap();
    let g1 = TannerGraph::from_explicit(&m1).unwrap();

    // Compatible graph with different edges but identical variables=5, edges=6, max_degree=3.
    let m2 = ExplicitMatrix::new(vec![0, 3, 6], vec![0, 2, 4, 1, 3, 4], 5).unwrap();
    let g2 = TannerGraph::from_explicit(&m2).unwrap();

    let dec1 = Decoder::new(
        &g1,
        SingleParity::offset_min_sum(OMS_BETA_I8),
        Schedule::Layered,
        8,
    )
    .unwrap();
    let dec2 = Decoder::new(
        &g2,
        SingleParity::offset_min_sum(OMS_BETA_I8),
        Schedule::Flooding,
        8,
    )
    .unwrap();

    let mut ws = dec1.workspace::<i8>().unwrap();
    let ch1 = [12i8, 12, -10, 12, 12];
    let mut hard = [0u8; 5];
    let r1 = dec1.decode_into(&ch1, &mut ws, &mut hard).unwrap();
    assert!(r1.converged);
    assert!(ws.aposteriori().is_some());

    // Structural reuse on compatible second graph without reallocating.
    let ch2 = [12i8, 12, 12, -10, 12];
    let r2 = dec2.decode_into(&ch2, &mut ws, &mut hard).unwrap();
    assert!(r2.converged);

    // Flat slab batch decoding across 2 frames.
    let channels = [12i8, 12, -10, 12, 12, 12, -10, 12, 12, -10];
    let mut workspaces = [
        dec1.workspace::<i8>().unwrap(),
        dec1.workspace::<i8>().unwrap(),
    ];
    let mut out_batch = [0u8; 10];
    let mut reports = [r1, r1];
    decode_batch_into(
        &dec1,
        &channels,
        &mut workspaces,
        &mut out_batch,
        &mut reports,
    )
    .unwrap();
    assert!(reports.iter().all(|r| r.converged));
}

fn run_nonbinary_consumer_fit() {
    let wgraph = WeightedTannerGraph::<Gf8>::from_generator(&TwoVarWeighted, 3, 2).unwrap();
    let dec = NonBinaryDecoder::new(&wgraph, Algorithm::SumProduct, Schedule::Layered, 6).unwrap();
    let mut ws = dec.workspace().unwrap();

    let mut ch = QarySlab::<Gf8>::uniform(3).unwrap();
    {
        let mut vm = ch.as_view_mut();
        vm.set_row_certain(0, Elem::<Gf8>::from_index(2).unwrap());
        vm.set_row_certain(1, Elem::<Gf8>::ZERO);
        vm.set_row_certain(2, Elem::<Gf8>::from_index(2).unwrap());
    }
    let mut hard = [Elem::<Gf8>::ZERO; 3];
    let report = dec.decode_into(ch.as_view(), &mut ws, &mut hard).unwrap();
    assert!(report.converged);
    assert!(ws.aposteriori().is_some());

    // Standalone CheckPlan + convenience wrappers over GF(256).
    let coeffs = [Elem::<Gf256>::ONE, Elem::<Gf256>::from_index(3).unwrap()];
    let mut slab = QarySlab::<Gf256>::uniform(2).unwrap();
    slab.as_view_mut()
        .set_row_log_likelihoods(0, &[0.0; 256])
        .unwrap();
    let plan = CheckPlan::new(&coeffs, Algorithm::SumProduct).unwrap();
    let mut scratch = CheckScratch::for_sum_product::<Gf256>(2).unwrap();
    let mut out_slab = QarySlab::<Gf256>::uniform(2).unwrap();
    plan.update_into(slab.as_view(), out_slab.as_view_mut(), &mut scratch)
        .unwrap();

    let sp = sum_product_check(slab.as_view(), &coeffs).unwrap();
    assert_eq!(sp.rows(), 2);
    let ems = extended_min_sum_check(slab.as_view(), &coeffs, 16).unwrap();
    assert_eq!(ems.rows(), 2);

    // Confirm Edges unused warning avoided cleanly if constructed.
    let _e = Edges::new(&[VarId::new(0)], &[fgraph::weight::Unit]).unwrap();
}

fn main() {
    run_binary_consumer_fit();
    run_nonbinary_consumer_fit();
}
