use core::num::NonZeroUsize;

use bp_engine::Schedule;
use bp_engine::binary::{Decoder, SingleParity};
use fgraph::generate::ExplicitMatrix;
use fgraph::peel::{Peeler, PoolConfig, VariableState};
use fgraph::topology::{Edges, TannerGraph};
use fgraph::weight::{Bits, Unit};
use fgraph::{CheckId, VarId};
use softmetric::channel::bec_llr;

fn matrix() -> ExplicitMatrix {
    ExplicitMatrix::new(
        vec![0, 3, 6, 9, 12, 15],
        vec![0, 1, 2, 2, 3, 4, 4, 5, 6, 0, 6, 7, 1, 3, 7],
        8,
    )
    .unwrap()
}

#[test]
fn soft_bec_recovery_matches_fgraph_peeler() {
    let matrix = matrix();
    let graph = TannerGraph::from_explicit(&matrix).unwrap();
    let mut decoder =
        Decoder::new(&graph, SingleParity::sum_product(), Schedule::Flooding, 20).unwrap();
    decoder.set_early_termination(false);
    let mut ws = decoder.workspace::<f32>().unwrap();
    let mut out = [0u8; 8];
    let config = PoolConfig::new(NonZeroUsize::new(8).unwrap(), NonZeroUsize::new(5).unwrap());

    for word in (0u16..=255).filter(|&word| {
        (0..matrix.rows()).all(|row| {
            !matrix
                .row(row)
                .unwrap()
                .iter()
                .fold(false, |parity, &variable| {
                    parity ^ (word & (1 << variable) != 0)
                })
        })
    }) {
        for erasures in 0u16..=255 {
            let channel: Vec<f32> = (0..8)
                .map(|variable| {
                    let known = erasures & (1 << variable) == 0;
                    let bit = word & (1 << variable) != 0;
                    bec_llr(known.then_some(bit))
                })
                .collect();
            decoder.decode_into(&channel, &mut ws, &mut out).unwrap();
            let aposteriori = ws.aposteriori().unwrap();

            let mut peeler = Peeler::<Bits>::new(1, config).unwrap();
            for variable in 0..8 {
                if erasures & (1 << variable) == 0 {
                    let value = u8::from(word & (1 << variable) != 0);
                    peeler.learn_copy(VarId::new(variable), &[value]).unwrap();
                }
            }
            for check in 0..matrix.rows() {
                let row = matrix.row(check).unwrap();
                let support: Vec<VarId> = row.iter().map(|&v| VarId::new(v)).collect();
                let weights = vec![Unit; support.len()];
                peeler
                    .push_check(
                        CheckId::new(check as u64),
                        Edges::new(&support, &weights).unwrap(),
                        &[0],
                    )
                    .unwrap();
            }

            for (variable, &ll) in aposteriori.iter().enumerate() {
                let soft_known = ll.is_infinite();
                let peeled_known = matches!(
                    peeler.variable_state(VarId::new(variable as u64)),
                    VariableState::Known(_)
                );
                assert_eq!(
                    soft_known, peeled_known,
                    "word {word:#04x}, erasure mask {erasures:#04x}, variable {variable}"
                );
            }
        }
    }
}
