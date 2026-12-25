#[cfg(feature = "internals")]
use bp_engine::internals::{naive_max_plus_check, naive_sum_product_check};
use bp_engine::nonbinary::{Algorithm, CheckPlan, CheckScratch, Decoder};
#[cfg(feature = "internals")]
use bp_engine::nonbinary::{extended_min_sum_check, sum_product_check};
use bp_engine::{DecodeError, Schedule};
#[cfg(feature = "internals")]
use fgf::binary::{AES, Cantor, FanPaar4, Normal};
use fgf::binary::{Polynomial, RS, Rijndael64};
use fgf::extension::Extension;
use fgf::{Elem, Field, FieldElem, FiniteField};
use fgraph::generate::{NeighborBuf, NeighborGen};
use fgraph::topology::WeightedTannerGraph;
use fgraph::weight::Weighted;
use fgraph::{CheckId, GraphError, VarId};
use softmetric::MetricError;
use softmetric::qary::{QarySlab, QaryView};

#[cfg(feature = "internals")]
type Gf4Normal = FiniteField<2, 2, Normal<0x7, 2>>;
type Gf8 = FiniteField<2, 3, Polynomial<0xB>>;
#[cfg(feature = "internals")]
type Gf16Tower = FiniteField<2, 4, Extension<FanPaar4, 2>>;
#[cfg(feature = "internals")]
type Gf256Aes = FiniteField<2, 8, Polynomial<AES>>;
type Gf256Rs = FiniteField<2, 8, Polynomial<RS>>;
#[cfg(feature = "internals")]
type Gf256Normal = FiniteField<2, 8, Normal<AES, 0x20>>;
#[cfg(feature = "internals")]
type Gf256Cantor = FiniteField<2, 8, Cantor<AES, 0x20>>;
type Gf64Tower = FiniteField<2, 64, Extension<Rijndael64, 2>>;

struct WeightedRepetition<F: fgf::binary::BinaryField> {
    c0: Elem<F>,
    c1: Elem<F>,
}

impl<F: fgf::binary::BinaryField> NeighborGen for WeightedRepetition<F> {
    type Weight = Weighted<F>;

    fn neighbors(
        &self,
        check: CheckId,
        out: &mut NeighborBuf<Self::Weight>,
    ) -> Result<(), GraphError> {
        out.clear();
        match check.get() {
            0 => {
                out.push(VarId::new(0), Weighted::new(self.c0).unwrap());
                out.push(VarId::new(1), Weighted::new(self.c1).unwrap());
            }
            1 => {
                out.push(VarId::new(1), Weighted::new(Elem::<F>::ONE).unwrap());
                out.push(VarId::new(2), Weighted::new(self.c0).unwrap());
            }
            other => {
                return Err(GraphError::CheckOutOfRange {
                    check: other,
                    rows: 2,
                });
            }
        }
        Ok(())
    }

    fn max_degree(&self) -> u32 {
        2
    }
}

#[cfg(feature = "internals")]
fn check_wht_and_ems_oracles<F: fgf::binary::BinaryField>(coeffs: [Elem<F>; 3]) {
    let order = usize::try_from(F::ORDER).unwrap();
    let mut slab = QarySlab::<F>::uniform(3).unwrap();
    {
        let mut vm = slab.as_view_mut();
        for row in 0..3 {
            let mut logs = vec![0.0f32; order];
            for (s, slot) in logs.iter_mut().enumerate() {
                *slot = -(((s * 7 + row * 3) % 13) as f32) * 0.25;
            }
            let max = logs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for slot in &mut logs {
                *slot -= max;
            }
            vm.set_row_log_likelihoods(row, &logs).unwrap();
        }
    }

    let sp = sum_product_check(slab.as_view(), &coeffs).unwrap();
    let oracle_sp = naive_sum_product_check(slab.as_view(), &coeffs).unwrap();
    for (row, (a, b)) in sp.as_slice().iter().zip(oracle_sp.as_slice()).enumerate() {
        assert!((a - b).abs() < 1.0e-4, "SP mismatch at {row}: {a} vs {b}");
    }

    let ems = extended_min_sum_check(slab.as_view(), &coeffs, order).unwrap();
    let oracle_ems = naive_max_plus_check(slab.as_view(), &coeffs).unwrap();
    for (row, (a, b)) in ems.as_slice().iter().zip(oracle_ems.as_slice()).enumerate() {
        assert!((a - b).abs() < 1.0e-5, "EMS mismatch at {row}: {a} vs {b}");
    }
}

#[cfg(feature = "internals")]
#[test]
fn wht_and_ems_match_naive_oracles_across_binary_field_bases() {
    check_wht_and_ems_oracles::<Gf4Normal>([
        Elem::<Gf4Normal>::ONE,
        Elem::<Gf4Normal>::from_index(2).unwrap(),
        Elem::<Gf4Normal>::from_index(3).unwrap(),
    ]);
    check_wht_and_ems_oracles::<Gf16Tower>([
        Elem::<Gf16Tower>::ONE,
        Elem::<Gf16Tower>::from_index(5).unwrap(),
        Elem::<Gf16Tower>::from_index(11).unwrap(),
    ]);
    check_wht_and_ems_oracles::<Gf256Aes>([
        Elem::<Gf256Aes>::from_index(3).unwrap(),
        Elem::<Gf256Aes>::from_index(27).unwrap(),
        Elem::<Gf256Aes>::from_index(141).unwrap(),
    ]);
    check_wht_and_ems_oracles::<Gf256Rs>([
        Elem::<Gf256Rs>::from_index(2).unwrap(),
        Elem::<Gf256Rs>::from_index(19).unwrap(),
        Elem::<Gf256Rs>::from_index(200).unwrap(),
    ]);
    check_wht_and_ems_oracles::<Gf256Normal>([
        Elem::<Gf256Normal>::ONE,
        Elem::<Gf256Normal>::from_index(9).unwrap(),
        Elem::<Gf256Normal>::from_index(77).unwrap(),
    ]);
    check_wht_and_ems_oracles::<Gf256Cantor>([
        Elem::<Gf256Cantor>::ONE,
        Elem::<Gf256Cantor>::from_index(15).unwrap(),
        Elem::<Gf256Cantor>::from_index(93).unwrap(),
    ]);
}

#[test]
fn check_plan_handles_degree_0_1_and_error_atomicity() {
    // Degree 0
    let p0 = CheckPlan::<Gf8>::new(&[], Algorithm::SumProduct).unwrap();
    assert_eq!(p0.degree(), 0);
    assert_eq!(p0.order(), 8);
    assert_eq!(p0.algorithm(), Algorithm::SumProduct);
    let mut s0 = CheckScratch::for_sum_product::<Gf8>(2).unwrap();
    assert_eq!(s0.order(), 8);
    assert_eq!(s0.max_degree(), 2);
    let empty_view = QaryView::<Gf8>::from_normalized(&[]).unwrap();
    let mut empty_out = QarySlab::<Gf8>::uniform(0).unwrap();
    p0.update_into(empty_view, empty_out.as_view_mut(), &mut s0)
        .unwrap();

    // Degree 1 forces symbol ZERO deterministically under both SumProduct and EMS.
    let coeff1 = [Elem::<Gf8>::from_index(5).unwrap()];
    for alg in [
        Algorithm::SumProduct,
        Algorithm::ExtendedMinSum { retained: 4 },
    ] {
        let p1 = CheckPlan::<Gf8>::new(&coeff1, alg).unwrap();
        let mut sc = CheckScratch::for_algorithm::<Gf8>(alg, 2).unwrap();
        let in_slab = QarySlab::<Gf8>::uniform(1).unwrap();
        let mut out_slab = QarySlab::<Gf8>::uniform(1).unwrap();
        p1.update_into(in_slab.as_view(), out_slab.as_view_mut(), &mut sc)
            .unwrap();
        let mut hard = [Elem::<Gf8>::ONE];
        out_slab.hard_into(&mut hard);
        assert_eq!(hard[0], Elem::<Gf8>::ZERO);
    }

    // Wrong scratch algorithm returns AlgorithmMismatch and preserves valid outgoing rows.
    let p2 = CheckPlan::<Gf8>::new(&[Elem::<Gf8>::ONE, Elem::<Gf8>::ONE], Algorithm::SumProduct)
        .unwrap();
    let mut ems_scratch = CheckScratch::for_extended_min_sum::<Gf8>(2).unwrap();
    let in2 = QarySlab::<Gf8>::uniform(2).unwrap();
    let mut out2 = QarySlab::<Gf8>::certain(&[
        Elem::<Gf8>::from_index(3).unwrap(),
        Elem::<Gf8>::from_index(4).unwrap(),
    ])
    .unwrap();
    assert_eq!(
        p2.update_into(in2.as_view(), out2.as_view_mut(), &mut ems_scratch),
        Err(DecodeError::AlgorithmMismatch)
    );
    let mut hard2 = [Elem::<Gf8>::ZERO; 2];
    out2.hard_into(&mut hard2);
    assert_eq!(hard2[0].to_index(), 3);
    assert_eq!(hard2[1].to_index(), 4);

    // Mismatched incoming/outgoing row count and undersized scratch.
    let mut s1 = CheckScratch::for_sum_product::<Gf8>(1).unwrap();
    assert!(matches!(
        p2.update_into(in2.as_view(), out2.as_view_mut(), &mut s1),
        Err(DecodeError::IncompatibleWorkspace { .. })
    ));
    let in1 = QarySlab::<Gf8>::uniform(1).unwrap();
    assert_eq!(
        p2.update_into(in1.as_view(), out2.as_view_mut(), &mut s0),
        Err(DecodeError::LengthMismatch {
            got: 1,
            expected: 2
        })
    );
}

#[test]
fn nonbinary_decoder_schedules_and_error_cases() {
    let generator = WeightedRepetition {
        c0: Elem::<Gf8>::from_index(3).unwrap(),
        c1: Elem::<Gf8>::from_index(5).unwrap(),
    };
    let graph = WeightedTannerGraph::<Gf8>::from_generator(&generator, 3, 2).unwrap();
    let mut ch = QarySlab::<Gf8>::uniform(3).unwrap();
    // Construct noisy but solvable codeword x0=2, check0: 3*2 + 5*x1 = 0, check1: x1 + 3*x2 = 0.
    let x0 = Elem::<Gf8>::from_index(2).unwrap();
    let x1 = generator.c0.mul(x0).div(generator.c1);
    let x2 = x1.div(generator.c0);
    {
        let mut vm = ch.as_view_mut();
        for (row, x) in [(0usize, x0), (1usize, x1), (2usize, x2)] {
            let mut logs = vec![-2.5f32; 8];
            logs[x.to_index() as usize] = 0.0;
            vm.set_row_log_likelihoods(row, &logs).unwrap();
        }
    }

    for alg in [
        Algorithm::SumProduct,
        Algorithm::ExtendedMinSum { retained: 8 },
    ] {
        for schedule in [
            Schedule::Flooding,
            Schedule::Layered,
            Schedule::Shuffled,
            Schedule::LayeredWindow { span: 1 },
        ] {
            let mut dec = Decoder::new(&graph, alg, schedule, 6).unwrap();
            dec.set_early_termination(false);
            let mut ws = dec.workspace().unwrap();
            let mut out = [Elem::<Gf8>::ZERO; 3];
            let report = dec.decode_into(ch.as_view(), &mut ws, &mut out).unwrap();
            assert!(report.converged, "{alg:?} {schedule:?}");
            assert_eq!(out, [x0, x1, x2]);
            assert!(ws.aposteriori().is_some());
            assert_eq!(ws.hard_decisions().unwrap(), &out);
        }
    }

    // Contradictory hard q-ary constraints yield EmptySupport and leave out untouched.
    let mut contra = QarySlab::<Gf8>::uniform(3).unwrap();
    {
        let mut vm = contra.as_view_mut();
        vm.set_row_certain(0, Elem::<Gf8>::from_index(1).unwrap());
        vm.set_row_certain(1, Elem::<Gf8>::from_index(0).unwrap()); // incompatible with check 0!
        vm.set_row_certain(2, Elem::<Gf8>::from_index(2).unwrap());
    }
    let dec = Decoder::new(&graph, Algorithm::SumProduct, Schedule::Flooding, 3).unwrap();
    let mut ws = dec.workspace().unwrap();
    let mut out = [Elem::<Gf8>::from_index(7).unwrap(); 3];
    let err = dec
        .decode_into(contra.as_view(), &mut ws, &mut out)
        .unwrap_err();
    assert!(matches!(err, DecodeError::EmptySupport { .. }));
    assert_eq!(out, [Elem::<Gf8>::from_index(7).unwrap(); 3]);
    assert!(ws.aposteriori().is_none());

    // Error boundary variants: ZeroCoefficient, RetainedCountOutOfRange, InvalidScheduleSpan, AlgorithmMismatch, OrderTooLarge
    assert_eq!(
        CheckPlan::<Gf8>::new(&[Elem::<Gf8>::ZERO], Algorithm::SumProduct).unwrap_err(),
        DecodeError::ZeroCoefficient { edge: 0 }
    );
    assert_eq!(
        CheckPlan::<Gf8>::new(
            &[Elem::<Gf8>::ONE],
            Algorithm::ExtendedMinSum { retained: 9 }
        )
        .unwrap_err(),
        DecodeError::RetainedCountOutOfRange {
            retained: 9,
            order: 8
        }
    );
    assert_eq!(
        Decoder::new(
            &graph,
            Algorithm::SumProduct,
            Schedule::LayeredWindow { span: 0 },
            2
        )
        .unwrap_err(),
        DecodeError::InvalidScheduleSpan
    );
    let dec_ems = Decoder::new(
        &graph,
        Algorithm::ExtendedMinSum { retained: 4 },
        Schedule::Flooding,
        2,
    )
    .unwrap();
    assert_eq!(
        dec_ems.decode_into(ch.as_view(), &mut ws, &mut out),
        Err(DecodeError::AlgorithmMismatch)
    );
    assert_eq!(
        CheckPlan::<Gf64Tower>::new(&[Elem::<Gf64Tower>::ONE], Algorithm::SumProduct).unwrap_err(),
        DecodeError::Metric(MetricError::OrderTooLarge {
            order: Gf64Tower::ORDER
        })
    );
}

#[test]
fn nonbinary_getters_boundaries_and_oracle_edges() {
    let generator = WeightedRepetition {
        c0: Elem::<Gf8>::from_index(3).unwrap(),
        c1: Elem::<Gf8>::from_index(5).unwrap(),
    };
    let graph = WeightedTannerGraph::<Gf8>::from_generator(&generator, 3, 2).unwrap();
    let mut dec = Decoder::new(&graph, Algorithm::SumProduct, Schedule::Flooding, 6).unwrap();
    assert_eq!(dec.graph().variable_count(), 3);
    assert_eq!(dec.algorithm(), Algorithm::SumProduct);
    assert_eq!(dec.schedule(), Schedule::Flooding);
    assert_eq!(dec.max_iterations(), 6);
    assert!(dec.early_termination());
    dec.set_max_iterations(2);
    dec.set_early_termination(false);
    dec.set_schedule(Schedule::Layered).unwrap();
    assert_eq!(
        dec.set_schedule(Schedule::LayeredWindow { span: 0 }),
        Err(DecodeError::InvalidScheduleSpan)
    );
    assert_eq!(dec.max_iterations(), 2);
    assert!(!dec.early_termination());
    assert_eq!(dec.schedule(), Schedule::Layered);

    let mut ws = dec.workspace().unwrap();
    assert_eq!(ws.variables(), 3);
    assert_eq!(ws.edges(), 4);
    assert_eq!(ws.max_check_degree(), 2);
    assert_eq!(ws.order(), 8);
    assert_eq!(ws.algorithm(), Algorithm::SumProduct);
    ws.reset();
    assert!(ws.aposteriori().is_none());
    assert!(ws.hard_decisions().is_none());

    // Decode input/output length mismatches and incompatible workspace validation.
    let short_ch = QarySlab::<Gf8>::uniform(2).unwrap();
    let full_ch = QarySlab::<Gf8>::uniform(3).unwrap();
    let mut out = [Elem::<Gf8>::ZERO; 3];
    let mut short_out = [Elem::<Gf8>::ZERO; 2];
    assert_eq!(
        dec.decode_into(short_ch.as_view(), &mut ws, &mut out),
        Err(DecodeError::LengthMismatch {
            got: 2,
            expected: 3
        })
    );
    assert_eq!(
        dec.decode_into(full_ch.as_view(), &mut ws, &mut short_out),
        Err(DecodeError::LengthMismatch {
            got: 2,
            expected: 3
        })
    );

    let big_graph = WeightedTannerGraph::<Gf8>::from_generator(&generator, 4, 2).unwrap();
    let big_dec = Decoder::new(&big_graph, Algorithm::SumProduct, Schedule::Flooding, 2).unwrap();
    let big_ws = big_dec.workspace().unwrap();
    assert!(matches!(
        dec.validate_workspace(&big_ws),
        Err(DecodeError::IncompatibleWorkspace { .. })
    ));
    assert!(matches!(
        Decoder::new(
            &graph,
            Algorithm::ExtendedMinSum { retained: 0 },
            Schedule::Flooding,
            2,
        )
        .unwrap_err(),
        DecodeError::RetainedCountOutOfRange {
            retained: 0,
            order: 8
        }
    ));
    assert!(matches!(
        CheckScratch::for_algorithm::<Gf8>(Algorithm::ExtendedMinSum { retained: 9 }, 2),
        Err(DecodeError::RetainedCountOutOfRange {
            retained: 9,
            order: 8
        })
    ));
    assert_eq!(
        CheckScratch::for_sum_product::<Gf8>(usize::MAX).unwrap_err(),
        DecodeError::GeometryOverflow {
            rows: usize::MAX,
            cols: 8
        }
    );

    // Degree-1 check inside nonbinary::Decoder exercises 1-edge WHT & EMS cores.
    struct OneEdgeCheck;
    impl NeighborGen for OneEdgeCheck {
        type Weight = Weighted<Gf8>;
        fn neighbors(
            &self,
            check: CheckId,
            out: &mut NeighborBuf<Self::Weight>,
        ) -> Result<(), GraphError> {
            assert_eq!(check.get(), 0);
            out.clear();
            out.push(VarId::new(0), Weighted::new(Elem::<Gf8>::ONE).unwrap());
            Ok(())
        }
        fn max_degree(&self) -> u32 {
            1
        }
    }
    let deg1_graph = WeightedTannerGraph::<Gf8>::from_generator(&OneEdgeCheck, 1, 1).unwrap();
    let deg1_ch = QarySlab::<Gf8>::uniform(1).unwrap();
    for alg in [
        Algorithm::SumProduct,
        Algorithm::ExtendedMinSum { retained: 4 },
    ] {
        let mut d1 = Decoder::new(&deg1_graph, alg, Schedule::Flooding, 2).unwrap();
        d1.set_early_termination(false);
        let mut w1 = d1.workspace().unwrap();
        let mut o1 = [Elem::<Gf8>::ONE];
        assert!(
            d1.decode_into(deg1_ch.as_view(), &mut w1, &mut o1)
                .unwrap()
                .converged
        );
        assert_eq!(o1[0], Elem::<Gf8>::ZERO);
    }

    // EMS degree-0 and degree-1 CheckPlan paths, outgoing LengthMismatch, and EmptySupport under both algorithms.
    let empty_view = QaryView::<Gf8>::from_normalized(&[]).unwrap();
    let mut empty_out = QarySlab::<Gf8>::uniform(0).unwrap();
    let p0_ems = CheckPlan::<Gf8>::new(&[], Algorithm::ExtendedMinSum { retained: 4 }).unwrap();
    let mut s0_ems = CheckScratch::for_extended_min_sum::<Gf8>(2).unwrap();
    p0_ems
        .update_into(empty_view, empty_out.as_view_mut(), &mut s0_ems)
        .unwrap();

    let p2_ems = CheckPlan::<Gf8>::new(
        &[Elem::<Gf8>::ONE, Elem::<Gf8>::ONE],
        Algorithm::ExtendedMinSum { retained: 4 },
    )
    .unwrap();
    assert_eq!(
        p2_ems.algorithm(),
        Algorithm::ExtendedMinSum { retained: 4 }
    );
    let in2 = QarySlab::<Gf8>::uniform(2).unwrap();
    let mut out1 = QarySlab::<Gf8>::uniform(1).unwrap();
    assert_eq!(
        p2_ems.update_into(in2.as_view(), out1.as_view_mut(), &mut s0_ems),
        Err(DecodeError::LengthMismatch {
            got: 1,
            expected: 2
        })
    );

    let mut swap_pair = QarySlab::<Gf8>::uniform(2).unwrap();
    swap_pair
        .as_view_mut()
        .set_row_certain(0, Elem::<Gf8>::from_index(1).unwrap());
    swap_pair
        .as_view_mut()
        .set_row_certain(1, Elem::<Gf8>::from_index(2).unwrap());
    let mut swap_out = QarySlab::<Gf8>::uniform(2).unwrap();
    let p2_sp = CheckPlan::<Gf8>::new(&[Elem::<Gf8>::ONE, Elem::<Gf8>::ONE], Algorithm::SumProduct)
        .unwrap();
    let mut s2_sp = CheckScratch::for_sum_product::<Gf8>(2).unwrap();
    p2_sp
        .update_into(swap_pair.as_view(), swap_out.as_view_mut(), &mut s2_sp)
        .unwrap();
    let mut pair_hard = [Elem::<Gf8>::ZERO; 2];
    swap_out.hard_into(&mut pair_hard);
    assert_eq!(
        pair_hard,
        [
            Elem::<Gf8>::from_index(2).unwrap(),
            Elem::<Gf8>::from_index(1).unwrap()
        ]
    );
    p2_ems
        .update_into(swap_pair.as_view(), swap_out.as_view_mut(), &mut s0_ems)
        .unwrap();
    swap_out.hard_into(&mut pair_hard);
    assert_eq!(
        pair_hard,
        [
            Elem::<Gf8>::from_index(2).unwrap(),
            Elem::<Gf8>::from_index(1).unwrap()
        ]
    );

    // Also trigger EmptySupport inside EMS Decoder::decode_into on contradictory hard evidence.
    let mut contra = QarySlab::<Gf8>::uniform(3).unwrap();
    {
        let mut vm = contra.as_view_mut();
        vm.set_row_certain(0, Elem::<Gf8>::from_index(1).unwrap());
        vm.set_row_certain(1, Elem::<Gf8>::ZERO);
        vm.set_row_certain(2, Elem::<Gf8>::from_index(2).unwrap());
    }
    let mut dec_ems = Decoder::new(
        &graph,
        Algorithm::ExtendedMinSum { retained: 4 },
        Schedule::Flooding,
        3,
    )
    .unwrap();
    let mut ems_ws = dec_ems.workspace().unwrap();
    assert!(matches!(
        dec_ems.decode_into(contra.as_view(), &mut ems_ws, &mut out),
        Err(DecodeError::EmptySupport { .. })
    ));
    dec_ems.set_early_termination(false);
    dec_ems.set_max_iterations(1);
    let _ = dec_ems
        .decode_into(full_ch.as_view(), &mut ems_ws, &mut out)
        .unwrap();

    #[cfg(feature = "internals")]
    {
        assert_eq!(
            naive_sum_product_check::<Gf8>(empty_view, &[])
                .unwrap()
                .rows(),
            0
        );
        assert_eq!(
            naive_max_plus_check::<Gf8>(empty_view, &[]).unwrap().rows(),
            0
        );
        let in1 = QarySlab::<Gf8>::uniform(1).unwrap();
        let coeff1 = [Elem::<Gf8>::ONE];
        let mut h1 = [Elem::<Gf8>::ONE];
        naive_sum_product_check::<Gf8>(in1.as_view(), &coeff1)
            .unwrap()
            .hard_into(&mut h1);
        assert_eq!(h1[0], Elem::<Gf8>::ZERO);
        naive_max_plus_check::<Gf8>(in1.as_view(), &coeff1)
            .unwrap()
            .hard_into(&mut h1);
        assert_eq!(h1[0], Elem::<Gf8>::ZERO);
        assert_eq!(
            naive_sum_product_check::<Gf8>(in1.as_view(), &[]).unwrap_err(),
            DecodeError::LengthMismatch {
                got: 0,
                expected: 1
            }
        );
        assert_eq!(
            naive_max_plus_check::<Gf8>(in1.as_view(), &[]).unwrap_err(),
            DecodeError::LengthMismatch {
                got: 0,
                expected: 1
            }
        );
        assert_eq!(
            naive_sum_product_check::<Gf8>(
                swap_pair.as_view(),
                &[Elem::<Gf8>::ONE, Elem::<Gf8>::ZERO]
            )
            .unwrap_err(),
            DecodeError::ZeroCoefficient { edge: 1 }
        );
        assert_eq!(
            naive_max_plus_check::<Gf8>(
                swap_pair.as_view(),
                &[Elem::<Gf8>::ONE, Elem::<Gf8>::ZERO]
            )
            .unwrap_err(),
            DecodeError::ZeroCoefficient { edge: 1 }
        );
        let sp_pair = naive_sum_product_check::<Gf8>(
            swap_pair.as_view(),
            &[Elem::<Gf8>::ONE, Elem::<Gf8>::ONE],
        )
        .unwrap();
        sp_pair.hard_into(&mut pair_hard);
        assert_eq!(
            pair_hard,
            [
                Elem::<Gf8>::from_index(2).unwrap(),
                Elem::<Gf8>::from_index(1).unwrap()
            ]
        );
        let mp_pair =
            naive_max_plus_check::<Gf8>(swap_pair.as_view(), &[Elem::<Gf8>::ONE, Elem::<Gf8>::ONE])
                .unwrap();
        mp_pair.hard_into(&mut pair_hard);
        assert_eq!(
            pair_hard,
            [
                Elem::<Gf8>::from_index(2).unwrap(),
                Elem::<Gf8>::from_index(1).unwrap()
            ]
        );
    }
}

fn naive_dense_merge(
    a: &[(usize, f32)],
    b: &[(usize, f32)],
    order: usize,
    retained: usize,
) -> Vec<(usize, f32)> {
    let mut next = vec![f32::NEG_INFINITY; order];
    for &(lsym, lscore) in a {
        for &(rsym, rscore) in b {
            let dst = lsym ^ rsym;
            let s = lscore + rscore;
            if s > next[dst] {
                next[dst] = s;
            }
        }
    }
    let mut items: Vec<(usize, f32)> = next
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(s, &v)| (s, if v == 0.0 { 0.0 } else { v }))
        .collect();
    items.sort_by(|x, y| y.1.total_cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
    items.truncate(retained);
    items
}

fn naive_truncated_ems_check<F: fgf::binary::BinaryField>(
    incoming: QaryView<'_, F>,
    coefficients: &[Elem<F>],
    retained: usize,
) -> QarySlab<F> {
    let degree = coefficients.len();
    let order = usize::try_from(F::ORDER).unwrap();
    let mut perms = Vec::with_capacity(degree * order);
    for &c in coefficients {
        for s in 0..order {
            perms.push(c.mul(Elem::<F>::from_index(s as u128).unwrap()).to_index() as usize);
        }
    }
    let mut sparse: Vec<Vec<(usize, f32)>> = Vec::with_capacity(degree);
    for e in 0..degree {
        let row = incoming.row(e).unwrap().as_slice();
        let mut items: Vec<(usize, f32)> = row
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(s, &v)| (s, if v == 0.0 { 0.0 } else { v }))
            .collect();
        items.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        items.truncate(retained);
        let permuted: Vec<(usize, f32)> = items
            .into_iter()
            .map(|(s, v)| (perms[e * order + s], v))
            .collect();
        sparse.push(permuted);
    }
    let mut prefix: Vec<Vec<(usize, f32)>> = vec![Vec::new(); degree - 1];
    prefix[0] = sparse[0].clone();
    for j in 1..(degree - 1) {
        prefix[j] = naive_dense_merge(&prefix[j - 1], &sparse[j], order, retained);
    }
    let mut suffix: Vec<Vec<(usize, f32)>> = vec![Vec::new(); degree - 1];
    suffix[degree - 2] = sparse[degree - 1].clone();
    for j in (1..(degree - 1)).rev() {
        suffix[j - 1] = naive_dense_merge(&sparse[j], &suffix[j], order, retained);
    }

    let mut out = QarySlab::<F>::uniform(degree).unwrap();
    for target in 0..degree {
        let state = if target == 0 {
            suffix[0].clone()
        } else if target == degree - 1 {
            prefix[degree - 2].clone()
        } else {
            naive_dense_merge(&prefix[target - 1], &suffix[target], order, retained)
        };
        let mut row_out = vec![f32::NEG_INFINITY; order];
        let max_s = state[0].1;
        let tperm = &perms[target * order..(target + 1) * order];
        let mut inv = vec![0usize; order];
        for (s, &p) in tperm.iter().enumerate() {
            inv[p] = s;
        }
        for &(sym, score) in &state {
            let n = score - max_s;
            row_out[inv[sym]] = if n == 0.0 { 0.0 } else { n };
        }
        out.as_view_mut()
            .set_row_log_likelihoods(target, &row_out)
            .unwrap();
    }
    out
}

#[test]
fn ems_prefix_suffix_bubble_check_matches_exact_truncated_oracle() {
    let coeffs = [
        Elem::<Gf256Rs>::from_index(1).unwrap(),
        Elem::<Gf256Rs>::from_index(7).unwrap(),
        Elem::<Gf256Rs>::from_index(19).unwrap(),
        Elem::<Gf256Rs>::from_index(141).unwrap(),
    ];
    let mut slab = QarySlab::<Gf256Rs>::uniform(4).unwrap();
    {
        let mut vm = slab.as_view_mut();
        for row in 0..4 {
            let mut logs = vec![0.0f32; 256];
            for (s, slot) in logs.iter_mut().enumerate() {
                let rank = (s * 13 + row * 29 + 5) % 256;
                *slot = -f32::from(rank as u16) * 0.0625
                    - (f32::from(rank as u16) * 0.001_37 * (row as f32 + 1.0))
                        .sin()
                        .abs()
                        * 0.01;
            }
            let max = logs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for slot in &mut logs {
                *slot -= max;
            }
            vm.set_row_log_likelihoods(row, &logs).unwrap();
        }
    }

    // Covers na == 1 (retained=1), linear frontier (retained=16), and max-heap (retained=40).
    for retained in [1usize, 16, 40] {
        let plan =
            CheckPlan::<Gf256Rs>::new(&coeffs, Algorithm::ExtendedMinSum { retained }).unwrap();
        let mut scratch = CheckScratch::for_extended_min_sum::<Gf256Rs>(4).unwrap();
        let mut actual = QarySlab::<Gf256Rs>::uniform(4).unwrap();
        plan.update_into(slab.as_view(), actual.as_view_mut(), &mut scratch)
            .unwrap();
        let expected = naive_truncated_ems_check(slab.as_view(), &coeffs, retained);
        for (idx, (&a, &b)) in actual
            .as_slice()
            .iter()
            .zip(expected.as_slice())
            .enumerate()
        {
            assert_eq!(
                a.is_finite(),
                b.is_finite(),
                "ret={retained} idx={idx} (target={}, sym={}): actual={a} expected={b}",
                idx / 256,
                idx % 256
            );
            if a.is_finite() {
                assert!((a - b).abs() < 1e-5, "ret={retained} idx={idx}: {a} vs {b}");
            }
        }
    }

    // Extreme finite negative rows and sparse -inf support inside EMS Decoder
    // exercise drift recompute and inf_cnt tracking across all schedules.
    let generator = WeightedRepetition {
        c0: Elem::<Gf8>::from_index(3).unwrap(),
        c1: Elem::<Gf8>::from_index(5).unwrap(),
    };
    let graph = WeightedTannerGraph::<Gf8>::from_generator(&generator, 3, 2).unwrap();
    let mut extreme = QarySlab::<Gf8>::uniform(3).unwrap();
    {
        let mut vm = extreme.as_view_mut();
        let mut row = vec![-2.0e6_f32; 8];
        row[0] = 0.0;
        for v in 0..3 {
            vm.set_row_log_likelihoods(v, &row).unwrap();
        }
    }
    let mut out = [Elem::<Gf8>::ZERO; 3];
    for schedule in [
        Schedule::Flooding,
        Schedule::Layered,
        Schedule::Shuffled,
        Schedule::LayeredWindow { span: 1 },
    ] {
        let mut dec = Decoder::new(
            &graph,
            Algorithm::ExtendedMinSum { retained: 4 },
            schedule,
            3,
        )
        .unwrap();
        dec.set_early_termination(false);
        let mut ws = dec.workspace().unwrap();
        let rep = dec
            .decode_into(extreme.as_view(), &mut ws, &mut out)
            .unwrap();
        assert!(rep.converged);
        assert_eq!(out, [Elem::<Gf8>::ZERO; 3]);
    }
}

struct InterleavedThreeCheck;

impl NeighborGen for InterleavedThreeCheck {
    type Weight = Weighted<Gf8>;

    fn neighbors(
        &self,
        check: CheckId,
        out: &mut NeighborBuf<Self::Weight>,
    ) -> Result<(), GraphError> {
        out.clear();
        match check.get() {
            0 => {
                out.push(
                    VarId::new(0),
                    Weighted::new(Elem::<Gf8>::from_index(3).unwrap()).unwrap(),
                );
                out.push(
                    VarId::new(2),
                    Weighted::new(Elem::<Gf8>::from_index(5).unwrap()).unwrap(),
                );
            }
            1 => {
                out.push(
                    VarId::new(1),
                    Weighted::new(Elem::<Gf8>::from_index(2).unwrap()).unwrap(),
                );
                out.push(
                    VarId::new(2),
                    Weighted::new(Elem::<Gf8>::from_index(7).unwrap()).unwrap(),
                );
            }
            2 => {
                out.push(VarId::new(0), Weighted::new(Elem::<Gf8>::ONE).unwrap());
                out.push(
                    VarId::new(1),
                    Weighted::new(Elem::<Gf8>::from_index(6).unwrap()).unwrap(),
                );
            }
            other => {
                return Err(GraphError::CheckOutOfRange {
                    check: other,
                    rows: 3,
                });
            }
        }
        Ok(())
    }

    fn max_degree(&self) -> u32 {
        2
    }
}

#[test]
fn nonbinary_shuffled_set_schedule_round_trip_matches_bit_exact() {
    let graph = WeightedTannerGraph::<Gf8>::from_generator(&InterleavedThreeCheck, 3, 3).unwrap();
    let mut ch = QarySlab::<Gf8>::uniform(3).unwrap();
    {
        let mut vm = ch.as_view_mut();
        for row in 0..3 {
            let mut logs = [0.0f32; 8];
            for (sym, slot) in logs.iter_mut().enumerate() {
                *slot = -(((sym * 5 + row * 3) % 8) as f32) * 0.35;
            }
            let max = logs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for slot in &mut logs {
                *slot -= max;
            }
            vm.set_row_log_likelihoods(row, &logs).unwrap();
        }
    }

    for alg in [
        Algorithm::SumProduct,
        Algorithm::ExtendedMinSum { retained: 5 },
    ] {
        let mut fresh_shuf = Decoder::new(&graph, alg, Schedule::Shuffled, 3).unwrap();
        fresh_shuf.set_early_termination(false);
        let mut ws_ref = fresh_shuf.workspace().unwrap();
        let mut out_ref = [Elem::<Gf8>::ZERO; 3];
        let rep_ref = fresh_shuf
            .decode_into(ch.as_view(), &mut ws_ref, &mut out_ref)
            .unwrap();
        let ref_bits: Vec<u32> = ws_ref
            .aposteriori()
            .unwrap()
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect();

        let mut dec = Decoder::new(&graph, alg, Schedule::Flooding, 3).unwrap();
        dec.set_early_termination(false);
        let mut ws = dec.workspace().unwrap();
        let mut out_flood = [Elem::<Gf8>::ZERO; 3];
        let rep_flood = dec
            .decode_into(ch.as_view(), &mut ws, &mut out_flood)
            .unwrap();
        let flood_bits: Vec<u32> = ws
            .aposteriori()
            .unwrap()
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect();

        // Invalid span leaves schedule unchanged.
        assert_eq!(
            dec.set_schedule(Schedule::LayeredWindow { span: 0 }),
            Err(DecodeError::InvalidScheduleSpan)
        );
        assert_eq!(dec.schedule(), Schedule::Flooding);

        // Flooding -> Shuffled
        dec.set_schedule(Schedule::Shuffled).unwrap();
        let mut out_shuf1 = [Elem::<Gf8>::ZERO; 3];
        let rep_shuf1 = dec
            .decode_into(ch.as_view(), &mut ws, &mut out_shuf1)
            .unwrap();
        let shuf1_bits: Vec<u32> = ws
            .aposteriori()
            .unwrap()
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(rep_shuf1, rep_ref);
        assert_eq!(out_shuf1, out_ref);
        assert_eq!(shuf1_bits, ref_bits);

        // Shuffled -> Flooding
        dec.set_schedule(Schedule::Flooding).unwrap();
        let mut out_flood2 = [Elem::<Gf8>::ZERO; 3];
        let rep_flood2 = dec
            .decode_into(ch.as_view(), &mut ws, &mut out_flood2)
            .unwrap();
        let flood2_bits: Vec<u32> = ws
            .aposteriori()
            .unwrap()
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(rep_flood2, rep_flood);
        assert_eq!(out_flood2, out_flood);
        assert_eq!(flood2_bits, flood_bits);

        // Flooding -> Shuffled again (reuses cached lookup table)
        dec.set_schedule(Schedule::Shuffled).unwrap();
        let mut out_shuf2 = [Elem::<Gf8>::ZERO; 3];
        let rep_shuf2 = dec
            .decode_into(ch.as_view(), &mut ws, &mut out_shuf2)
            .unwrap();
        let shuf2_bits: Vec<u32> = ws
            .aposteriori()
            .unwrap()
            .as_slice()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(rep_shuf2, rep_ref);
        assert_eq!(out_shuf2, out_ref);
        assert_eq!(shuf2_bits, ref_bits);
    }
}
