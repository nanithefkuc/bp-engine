use std::num::NonZeroUsize;

use bp_engine::{Decoder, MessageGraph, Schedule, SingleParity, bec_llr};
use sgraph::{Binary, CheckId, ExplicitMatrix, Peeler, PoolConfig, VarId, VariableState};

fn matrix() -> ExplicitMatrix {
    ExplicitMatrix::new(
        vec![0, 3, 6, 9, 12, 15],
        vec![0, 1, 2, 2, 3, 4, 4, 5, 6, 0, 6, 7, 1, 3, 7],
        8,
    )
    .unwrap()
}

#[test]
fn soft_bec_recovery_matches_sgraph_peeler() {
    let matrix = matrix();
    let graph = MessageGraph::from_explicit(&matrix).unwrap();
    let mut decoder = Decoder::new(
        graph,
        SingleParity::sum_product(),
        Schedule::Flooding,
        20,
    )
    .unwrap();
    decoder.set_early_termination(false);
    let config = PoolConfig::new(
        NonZeroUsize::new(8).unwrap(),
        NonZeroUsize::new(5).unwrap(),
    );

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
            let outcome = decoder.decode(&channel).unwrap();

            let mut peeler = Peeler::<Binary>::new(1, config).unwrap();
            for variable in 0..8 {
                if erasures & (1 << variable) == 0 {
                    let value = u8::from(word & (1 << variable) != 0);
                    peeler.learn_copy(VarId::new(variable), &[value]).unwrap();
                }
            }
            for check in 0..matrix.rows() {
                peeler
                    .push_check_with(CheckId::new(check as u64), &matrix, &[0])
                    .unwrap();
            }

            for variable in 0..8 {
                let soft_known = outcome.aposteriori[variable].is_infinite();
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
