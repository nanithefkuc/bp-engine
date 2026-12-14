use bp_engine::Schedule;
use bp_engine::binary::{
    CheckNode, Decoder, OMS_BETA_F32, OMS_BETA_I8, OMS_BETA_I16, SingleParity,
    SingleParityAlgorithm,
};
use fgraph::generate::ExplicitMatrix;
use fgraph::topology::TannerGraph;
use softmetric::llr::Llr;

#[derive(Debug)]
struct ClampingCustomCheck;

impl CheckNode<i8> for ClampingCustomCheck {
    fn update(&self, inbox: &mut [i8]) {
        // Deliberately emit noncanonical gap code (-100) to verify Decoder canonicalizes.
        for slot in inbox {
            *slot = -100;
        }
    }

    fn satisfied(&self, hard_bits: &mut dyn Iterator<Item = bool>) -> bool {
        // Require even weight parity via default CheckNode::satisfied_checks path.
        !hard_bits.fold(false, |p, b| p ^ b)
    }
}

#[test]
fn single_parity_constructors_and_variants() {
    assert_eq!(OMS_BETA_I8, 1.0);
    assert_eq!(OMS_BETA_I16, 64.0);
    assert_eq!(OMS_BETA_F32, 0.25);

    assert_eq!(
        SingleParity::sum_product().algorithm(),
        SingleParityAlgorithm::SumProduct { scale: 1.0 }
    );
    assert_eq!(
        SingleParity::sum_product_scaled(4.0).algorithm(),
        SingleParityAlgorithm::SumProduct { scale: 4.0 }
    );
    assert_eq!(
        SingleParity::min_sum().algorithm(),
        SingleParityAlgorithm::MinSum
    );
    assert_eq!(
        SingleParity::normalized_min_sum(0.75).algorithm(),
        SingleParityAlgorithm::NormalizedMinSum { alpha: 0.75 }
    );
    assert_eq!(
        SingleParity::offset_min_sum(OMS_BETA_I8).algorithm(),
        SingleParityAlgorithm::OffsetMinSum { beta: OMS_BETA_I8 }
    );
    assert_eq!(
        SingleParity::self_corrected_min_sum(OMS_BETA_I16).algorithm(),
        SingleParityAlgorithm::SelfCorrectedMinSum { beta: OMS_BETA_I16 }
    );

    for check in [
        SingleParity::sum_product(),
        SingleParity::min_sum(),
        SingleParity::normalized_min_sum(0.75),
        SingleParity::offset_min_sum(1.0),
        SingleParity::self_corrected_min_sum(1.0),
    ] {
        let mut msg = [10i8, -12, 8];
        check.update(&mut msg);
        assert!(msg.iter().all(|&v| v.abs() <= <i8 as Llr>::MAX));
        assert!(<SingleParity as CheckNode<i8>>::satisfied(
            &check,
            &mut [false, true, true].into_iter()
        ));
        assert!(!<SingleParity as CheckNode<i8>>::satisfied(
            &check,
            &mut [false, true, false].into_iter()
        ));
    }
}

#[test]
fn custom_check_node_uses_default_satisfied_checks_and_canonicalizes() {
    let matrix = ExplicitMatrix::new(vec![0, 2, 5], vec![0, 1, 1, 2, 3], 4).unwrap();
    let graph = TannerGraph::from_explicit(&matrix).unwrap();
    for schedule in [Schedule::Flooding, Schedule::Shuffled] {
        let mut decoder = Decoder::new(&graph, ClampingCustomCheck, schedule, 1).unwrap();
        decoder.set_early_termination(false);
        let mut ws = decoder.workspace::<i8>().unwrap();
        let mut out = [0u8; 4];
        let report = decoder
            .decode_into(&[5i8, 5, 5, -5], &mut ws, &mut out)
            .unwrap();
        assert!(!report.converged);
        // Custom check wrote -100 -> -63 per edge: check 0 {0,1} (even weight 2) satisfies, check 1 {1,2,3} (odd weight 3) does not.
        assert_eq!(report.satisfied_checks, 1);
        assert!(
            ws.aposteriori()
                .unwrap()
                .iter()
                .all(|&v| v.abs() <= <i8 as Llr>::MAX)
        );
    }
}
